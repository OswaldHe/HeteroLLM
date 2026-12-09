#ifndef __INDEXER_HL_H__
#define __INDEXER_HL_H__
// HeteroLLM DSA lightning indexer + top-k on the U55C (DeepSeek-V3.2 sizes):
//   s_t = sum_h w_h * float(max(q_h . k_t, 0))     (64 heads, int16 dot products of
//                                                    128 dims, exact; float sum in head order)
//   ids = top-K of s (K = 2048), ties to the lower token id
// i.e. the functional definition of library/dsa.h, bit for bit.
//
// Keys: channel c holds tokens t = 4 i + c (L_pad = L rounded up to a multiple
// of 4 tokens; padding keys are scored and never selected), 4 lines of 32 int16 each. Each of the
// 4 PEs multiplies half a line (16 dims) by all 64 heads per cycle (1024 MACs),
// one key per 8 cycles; the 4 PEs together score one key every 2 cycles. One
// pipelined chain forms the head sum in head order. Scores stay on chip; the
// top-K is an exact radix select (4 passes of 8-bit digit histograms on the
// order-preserving score key, 16 scores per cycle) and a final selection pass.
// Query [64 x 128] int16, weights [64] float and the ids [K] int32 use the
// framework's layouts, so they can be P2P buffers passed in place.
#include <tapa.h>
#include <ap_int.h>
#include <cstdint>

constexpr int DSA_HEADS = 64;
constexpr int DSA_DIM = 128;
constexpr int DSA_TOP_K = 2048;
constexpr int DSA_KCH = 4;
constexpr int DSA_LANES = 32;                         // int16 per 512-bit line
constexpr int DSA_KEY_LINES = DSA_DIM / DSA_LANES;    // 4
constexpr int DSA_HALF = DSA_LANES / 2;               // dims per PE cycle
constexpr int DSA_STEPS = DSA_DIM / DSA_HALF;         // 8 cycles per key per PE
constexpr int DSA_MAX_L = 1 << 19;                    // 512K scores on chip
constexpr int DSA_SLANES = 16;                        // scores per cycle in the top-k

using dsa_line = tapa::vec_t<ap_int<16>, DSA_LANES>;
using dsa_wline = tapa::vec_t<float, 16>;
using dsa_ids = tapa::vec_t<int, 16>;
using dsa_dots = tapa::vec_t<ap_int<40>, DSA_HEADS>;

// Order-preserving unsigned key of a float (larger float -> larger key).
inline ap_uint<32> dsa_key(float s) {
#pragma HLS inline
    const ap_uint<32> b = tapa::bit_cast<ap_uint<32>>(s);
    return b[31] ? ap_uint<32>(~b) : ap_uint<32>(b | ap_uint<32>(0x80000000u));
}

template <typename T>
void dsa_read(const int n, tapa::async_mmap<T>& mem, tapa::ostream<T>& out) {
#pragma HLS inline
    for (int i_req = 0, i_resp = 0; i_resp < n;) {
#pragma HLS pipeline II=1
        if ((i_req < n) & !mem.read_addr.full()) {
            mem.read_addr.try_write(i_req);
            ++i_req;
        }
        if (!mem.read_data.empty()) {
            T tmp;
            mem.read_data.try_read(tmp);
            out.write(tmp);
            ++i_resp;
        }
    }
}

void dsa_read_q(tapa::async_mmap<dsa_line>& q_mem, tapa::ostreams<dsa_line, DSA_KCH>& q_out) {
    for (int i_req = 0, i_resp = 0; i_resp < DSA_HEADS * DSA_KEY_LINES;) {
#pragma HLS pipeline II=1
        if ((i_req < DSA_HEADS * DSA_KEY_LINES) & !q_mem.read_addr.full()) {
            q_mem.read_addr.try_write(i_req);
            ++i_req;
        }
        if (!q_mem.read_data.empty()) {
            dsa_line tmp;
            q_mem.read_data.try_read(tmp);
            for (int c = 0; c < DSA_KCH; ++c) {
#pragma HLS unroll
                q_out[c].write(tmp);
            }
            ++i_resp;
        }
    }
}

// Head weights (DSA_HEADS / 16 lines), to every PE's head sum.
void dsa_read_w(tapa::async_mmap<dsa_wline>& w_mem, tapa::ostreams<dsa_wline, DSA_KCH>& w_out) {
    for (int i_req = 0, i_resp = 0; i_resp < DSA_HEADS / 16;) {
#pragma HLS pipeline II=1
        if ((i_req < DSA_HEADS / 16) & !w_mem.read_addr.full()) {
            w_mem.read_addr.try_write(i_req);
            ++i_req;
        }
        if (!w_mem.read_data.empty()) {
            dsa_wline line;
            w_mem.read_data.try_read(line);
            for (int c = 0; c < DSA_KCH; ++c) {
#pragma HLS unroll
                w_out[c].write(line);
            }
            ++i_resp;
        }
    }
}

void dsa_read_keys(const int L_pad, tapa::async_mmap<dsa_line>& key_mem, tapa::ostream<dsa_line>& out) {
    dsa_read<dsa_line>(L_pad / DSA_KCH * DSA_KEY_LINES, key_mem, out);
}

// One PE per key channel: exact int dot products of its keys with all 64 heads.
void dsa_pe(const int L_pad, tapa::istream<dsa_line>& q_in, tapa::istream<dsa_line>& key_in,
            tapa::ostream<dsa_dots>& dots_out) {
    // 1024 banks of 8 x 16 bits: LUTRAM (as block RAM they took 4096 RAMB18 for the 4 PEs,
    // more than the U55C dynamic region has).
    ap_int<16> q[DSA_HEADS][DSA_DIM];
#pragma HLS array_partition variable=q complete dim=1
#pragma HLS array_partition variable=q cyclic factor=16 dim=2
#pragma HLS bind_storage variable=q type=ram_1p impl=lutram
    for (int i = 0; i < DSA_HEADS * DSA_KEY_LINES; ++i) {
#pragma HLS pipeline II=1
        const dsa_line line = q_in.read();
        for (int j = 0; j < DSA_LANES; ++j) {
#pragma HLS unroll
            q[i / DSA_KEY_LINES][(i % DSA_KEY_LINES) * DSA_LANES + j] = line[j];
        }
    }
    const int n_keys = L_pad / DSA_KCH;
    dsa_dots acc;
    dsa_line line;
    for (int i = 0; i < n_keys * DSA_STEPS; ++i) {
#pragma HLS pipeline II=1
        const int step = i % DSA_STEPS;
        if (step % 2 == 0) line = key_in.read();
        const int d0 = step * DSA_HALF;
        for (int h = 0; h < DSA_HEADS; ++h) {
#pragma HLS unroll
            ap_int<36> part = 0;
            for (int j = 0; j < DSA_HALF; ++j) {
#pragma HLS unroll
                part += q[h][d0 + j] * line[(step % 2) * DSA_HALF + j];
            }
            acc[h] = (step == 0 ? ap_int<40>(0) : acc[h]) + part;
        }
        if (step == DSA_STEPS - 1) dots_out.write(acc);
    }
}

// One per PE, next to it: the weighted head sum of each of its keys in head
// order (the functional definition's float order), one key every DSA_STEPS
// cycles, so the floating-point units are shared over those cycles. Only a
// float per key leaves the PE (64 x 40-bit dot vectors from all 4 PEs into one
// task did not route).
void dsa_head_sum(const int L_pad, tapa::istream<dsa_wline>& w_in, tapa::istream<dsa_dots>& dots_in,
                  tapa::ostream<float>& score_out) {
    float w[DSA_HEADS];
#pragma HLS array_partition variable=w complete
    for (int i = 0; i < DSA_HEADS / 16; ++i) {
#pragma HLS pipeline II=1
        const dsa_wline line = w_in.read();
        for (int j = 0; j < 16; ++j) {
#pragma HLS unroll
            w[i * 16 + j] = line[j];
        }
    }
    const int n_keys = L_pad / DSA_KCH;
    for (int n = 0; n < n_keys; ++n) {
#pragma HLS pipeline II=8
        const dsa_dots d = dots_in.read();
        float total = 0.0f;
        for (int h = 0; h < DSA_HEADS; ++h) {
#pragma HLS unroll
            const ap_int<40> v = d[h] > 0 ? d[h] : ap_int<40>(0);
            total = total + w[h] * float(v.to_int64());
        }
        score_out.write(total);
    }
}

// Scores in token order: token 4 i + c comes from PE c.
void dsa_score(const int L_pad, tapa::istreams<float, DSA_KCH>& part_in, tapa::ostream<float>& score_out) {
    for (int t = 0; t < L_pad; ++t) {
#pragma HLS pipeline II=1
        float v = 0.0f;
        for (int c = 0; c < DSA_KCH; ++c) {
#pragma HLS unroll
            if (c == (t & (DSA_KCH - 1))) v = part_in[c].read();
        }
        score_out.write(v);
    }
}

// Histogram of digit `shift` over the stored keys whose higher digits equal `prefix`
// (all keys when shift == 24); 4 copies per lane hide the BRAM update latency.
void dsa_hist(const int L, const int lines, const int shift, const ap_uint<32> prefix,
              ap_uint<32> keys[DSA_MAX_L / DSA_SLANES][DSA_SLANES], ap_uint<21> hist[4][DSA_SLANES][256]) {
#pragma HLS inline off
    for (int b = 0; b < 256; ++b) {
#pragma HLS pipeline II=1
        for (int c = 0; c < 4; ++c)
            for (int j = 0; j < DSA_SLANES; ++j) {
#pragma HLS unroll
                hist[c][j][b] = 0;
            }
    }
    for (int i = 0; i < lines; ++i) {
#pragma HLS pipeline II=1
#pragma HLS dependence variable=hist inter false
        for (int j = 0; j < DSA_SLANES; ++j) {
#pragma HLS unroll
            const ap_uint<32> k = keys[i][j];
            const bool live = i * DSA_SLANES + j < L && (shift == 24 || (k >> (shift + 8)) == prefix);
            if (live) hist[i % 4][j][k(shift + 7, shift)]++;
        }
    }
}

// Exact top-K: radix select of the K-th largest key (4 passes of 8-bit digits),
// then a selection pass, 16 scores per cycle throughout.
void dsa_topk(const int L, const int L_pad, tapa::istream<float>& score_in, tapa::ostream<dsa_ids>& ids_out) {
    static ap_uint<32> keys[DSA_MAX_L / DSA_SLANES][DSA_SLANES];
#pragma HLS array_partition variable=keys complete dim=2
#pragma HLS bind_storage variable=keys type=ram_2p impl=uram
    const int lines = (L + DSA_SLANES - 1) / DSA_SLANES;
    for (int i = 0; i < L_pad; ++i) {  // padding scores are read and dropped
#pragma HLS pipeline II=1
        const float sc = score_in.read();
        if (i < lines * DSA_SLANES) keys[i / DSA_SLANES][i % DSA_SLANES] = i < L ? dsa_key(sc) : ap_uint<32>(0);
    }
    ap_uint<21> hist[4][DSA_SLANES][256];
#pragma HLS array_partition variable=hist complete dim=1
#pragma HLS array_partition variable=hist complete dim=2
    ap_uint<32> prefix = 0;
    int need = DSA_TOP_K < L ? DSA_TOP_K : L;
    for (int pass = 0; pass < 4; ++pass) {
        const int shift = 24 - 8 * pass;
        dsa_hist(L, lines, shift, prefix, keys, hist);
        int above = 0;
        ap_uint<8> digit = 0;
        bool found = false;
        for (int b = 255; b >= 0; --b) {
#pragma HLS pipeline II=1
            int count = 0;
            for (int c = 0; c < 4; ++c)
                for (int j = 0; j < DSA_SLANES; ++j) {
#pragma HLS unroll
                    count += hist[c][j][b];
                }
            if (!found && above + count >= need) {
                digit = b;
                need -= above;
                found = true;
            }
            above += count;
        }
        prefix = (prefix << 8) | digit;
    }
    // prefix = K-th largest key; `need` keys equal to it are taken, lowest ids first.
    int ids_buf[DSA_SLANES][DSA_TOP_K / DSA_SLANES];
#pragma HLS array_partition variable=ids_buf complete dim=1
    int n_out = 0, n_eq = 0;
    for (int i = 0; i < lines; ++i) {
#pragma HLS pipeline II=1
#pragma HLS dependence variable=ids_buf inter false
        bool take[DSA_SLANES];
        ap_uint<5> rank[DSA_SLANES];  // taken lanes before lane j in this line
#pragma HLS array_partition variable=take complete
#pragma HLS array_partition variable=rank complete
        int eq_seen = n_eq;
        ap_uint<5> cnt = 0;
        for (int j = 0; j < DSA_SLANES; ++j) {
#pragma HLS unroll
            const ap_uint<32> k = keys[i][j];
            const bool valid = i * DSA_SLANES + j < L;
            const bool eq = valid && k == prefix;
            take[j] = (valid && k > prefix) || (eq && eq_seen < need);
            eq_seen += eq ? 1 : 0;
            rank[j] = cnt;
            cnt += take[j] ? 1 : 0;
        }
        n_eq = eq_seen;
        // Taken ids go to consecutive positions, which fall in distinct banks: bank b
        // receives the taken lane of rank (b - n_out) mod 16, one static write per bank.
        for (int b = 0; b < DSA_SLANES; ++b) {
#pragma HLS unroll
            const ap_uint<4> o = ap_uint<4>(b - n_out);
            const int pos = n_out + o;
            bool hit = false;
            int id = 0;
            for (int j = 0; j < DSA_SLANES; ++j) {
#pragma HLS unroll
                if (take[j] && rank[j] == o) {
                    hit = true;
                    id = i * DSA_SLANES + j;
                }
            }
            if (hit && pos < DSA_TOP_K) ids_buf[b][pos / DSA_SLANES] = id;
        }
        n_out += cnt;
    }
    for (int r = 0; r < DSA_TOP_K / DSA_SLANES; ++r) {
#pragma HLS pipeline II=1
        dsa_ids out;
        for (int j = 0; j < DSA_SLANES; ++j) {
#pragma HLS unroll
            const int pos = r * DSA_SLANES + j;
            out[j] = pos < n_out ? ids_buf[j][r] : -1;  // fewer than K tokens: -1
        }
        ids_out.write(out);
    }
}

void dsa_write_ids(tapa::async_mmap<dsa_ids>& id_mem, tapa::istream<dsa_ids>& ids_in) {
    for (int i_req = 0, i_resp = 0; i_resp < DSA_TOP_K / 16;) {
#pragma HLS pipeline II=1 style=stp
        if ((i_req < DSA_TOP_K / 16) & !ids_in.empty() & !id_mem.write_addr.full() & !id_mem.write_data.full()) {
            id_mem.write_addr.try_write(i_req);
            dsa_ids v;
            ids_in.try_read(v);
            id_mem.write_data.try_write(v);
            ++i_req;
        }
        bool ok = false;
        auto resp = id_mem.write_resp.read(ok);
        if (ok) i_resp += unsigned(resp) + 1;
    }
}

void dsa_indexer_top(const int L, const int L_pad, tapa::mmap<dsa_line> q_mem, tapa::mmap<dsa_wline> w_mem,
                     tapa::mmaps<dsa_line, DSA_KCH> key_mem, tapa::mmap<dsa_ids> topk_id_mem) {
    tapa::streams<dsa_line, DSA_KCH> q_fifo("q_fifo");
    tapa::streams<dsa_wline, DSA_KCH> w_fifo("w_fifo");
    tapa::streams<dsa_line, DSA_KCH, 16> key_fifo("key_fifo");
    tapa::streams<dsa_dots, DSA_KCH, 2> dots_fifo("dots_fifo");
    tapa::streams<float, DSA_KCH, 16> part_fifo("part_fifo");
    tapa::stream<float, 64> score_fifo("score_fifo");
    tapa::stream<dsa_ids> ids_fifo("ids_fifo");
    tapa::task()
        .invoke<tapa::join>(dsa_read_q, q_mem, q_fifo)
        .invoke<tapa::join>(dsa_read_w, w_mem, w_fifo)
        .invoke<tapa::join, DSA_KCH>(dsa_read_keys, L_pad, key_mem, key_fifo)
        .invoke<tapa::join, DSA_KCH>(dsa_pe, L_pad, q_fifo, key_fifo, dots_fifo)
        .invoke<tapa::join, DSA_KCH>(dsa_head_sum, L_pad, w_fifo, dots_fifo, part_fifo)
        .invoke<tapa::join>(dsa_score, L_pad, part_fifo, score_fifo)
        .invoke<tapa::join>(dsa_topk, L, L_pad, score_fifo, ids_fifo)
        .invoke<tapa::join>(dsa_write_ids, topk_id_mem, ids_fifo);
}

#endif  // __INDEXER_HL_H__
