#ifndef __INDEXER_HL_H__
#define __INDEXER_HL_H__
// HeteroLLM DSA lightning indexer + top-k on the U55C (DeepSeek-V3.2 sizes):
//   s_t = sum_h w_h * float(max(q_h . k_t, 0))     (64 heads, int16 dot products of
//                                                    128 dims, exact; float sum in head order)
//   ids = top-K of s (K = 2048), ties to the lower token id
// i.e. the functional definition of library/dsa.h, bit for bit.
//
// Keys: channel c holds tokens t = 6 i + c (L_pad = L rounded up to a multiple
// of 6 tokens; padding keys are scored and never selected), 4 lines of 32 int16 each. Each of the
// 6 key channels multiplies half a line (16 dims) by all 64 heads per cycle (1024 MACs, as
// 4 head groups of 16), one key per 8 cycles; the 6 channels together score one key every
// 1.33 cycles. One pipelined chain per channel forms the head sum in head order. Scores stay
// on chip; the top-K is an exact radix select (4 passes of 8-bit digit histograms on the
// order-preserving score key, the first one built as the scores arrive, 32 scores per cycle)
// and a final selection pass.
// Query [64 x 128] int16, weights [64] float and the ids [K] int32 use the
// framework's layouts, so they can be P2P buffers passed in place.
#include <tapa.h>
#include <ap_int.h>
#include <cstdint>

constexpr int DSA_HEADS = 64;
constexpr int DSA_DIM = 128;
constexpr int DSA_TOP_K = 2048;
constexpr int DSA_KCH = 6;                            // key channels (HBM ports)
constexpr int DSA_LANES = 32;                         // int16 per 512-bit line
constexpr int DSA_KEY_LINES = DSA_DIM / DSA_LANES;    // 4
constexpr int DSA_HALF = DSA_LANES / 2;               // dims per PE cycle
constexpr int DSA_STEPS = DSA_DIM / DSA_HALF;         // 8 cycles per key per PE
constexpr int DSA_MAX_L = 1 << 19;                    // 512K scores on chip
constexpr int DSA_SLANES = 32;                        // scores per cycle in the top-k

using dsa_line = tapa::vec_t<ap_int<16>, DSA_LANES>;
using dsa_wline = tapa::vec_t<float, 16>;
using dsa_ids = tapa::vec_t<int, 16>;
using dsa_dots = tapa::vec_t<ap_int<40>, DSA_HEADS>;
constexpr int DSA_HG = 4;                             // head groups per key channel
constexpr int DSA_GH = DSA_HEADS / DSA_HG;           // 16 heads per group
using dsa_gdots = tapa::vec_t<ap_int<40>, DSA_GH>;
static_assert(DSA_GH == 16, "one weight line per head group");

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

// ---- one key channel: its keys (tokens DSA_KCH i + c) against all heads, in 4 head
// groups of 16 (one PE of 1024 MACs with a 64-way key fanout and 64 adder trees
// in one place did not route). The head sum runs through the groups as a float
// chain in head order: the functional definition's order, 32 bits between groups.

// The channel's query lines (head-major, DSA_KEY_LINES per head) and head-weight
// lines (16 heads each) to the head groups.
void dsa_qw_fan(tapa::istream<dsa_line>& q_in, tapa::istream<dsa_wline>& w_in,
                tapa::ostreams<dsa_line, DSA_HG>& q_out, tapa::ostreams<dsa_wline, DSA_HG>& w_out) {
    for (int i = 0; i < DSA_HEADS * DSA_KEY_LINES; ++i) {
#pragma HLS pipeline II=1
        const dsa_line l = q_in.read();
        const int g = i / (DSA_GH * DSA_KEY_LINES);
        for (int k = 0; k < DSA_HG; ++k) {
#pragma HLS unroll
            if (k == g) q_out[k].write(l);
        }
    }
    for (int g = 0; g < DSA_HG; ++g) {
#pragma HLS pipeline II=1
        const dsa_wline l = w_in.read();
        for (int k = 0; k < DSA_HG; ++k) {
#pragma HLS unroll
            if (k == g) w_out[k].write(l);
        }
    }
}

// Each head group gets its own copy of the key lines.
void dsa_key_fan(const int L_pad, tapa::istream<dsa_line>& in, tapa::ostreams<dsa_line, DSA_HG>& out) {
    const int n = L_pad / DSA_KCH * DSA_KEY_LINES;
    for (int i = 0; i < n; ++i) {
#pragma HLS pipeline II=1
        const dsa_line l = in.read();
        for (int g = 0; g < DSA_HG; ++g) {
#pragma HLS unroll
            out[g].write(l);
        }
    }
}

// One per head group: exact int dot products of its 16 heads with each key,
// 256 MACs per cycle, DSA_STEPS cycles per key.
void dsa_mac(const int L_pad, tapa::istream<dsa_line>& q_in, tapa::istream<dsa_line>& key_in,
             tapa::ostream<dsa_gdots>& dots_out) {
    ap_int<16> q[DSA_GH][DSA_DIM];  // 256 banks of 8 x 16 bits
#pragma HLS array_partition variable=q complete dim=1
#pragma HLS array_partition variable=q cyclic factor=16 dim=2
#pragma HLS bind_storage variable=q type=ram_1p impl=lutram
    for (int i = 0; i < DSA_GH * DSA_KEY_LINES; ++i) {
#pragma HLS pipeline II=1
        const dsa_line line = q_in.read();
        for (int j = 0; j < DSA_LANES; ++j) {
#pragma HLS unroll
            q[i / DSA_KEY_LINES][(i % DSA_KEY_LINES) * DSA_LANES + j] = line[j];
        }
    }
    const int n_keys = L_pad / DSA_KCH;
    dsa_gdots acc;
    dsa_line line;
    for (int i = 0; i < n_keys * DSA_STEPS; ++i) {
#pragma HLS pipeline II=1
        const int step = i % DSA_STEPS;
        if (step % 2 == 0) line = key_in.read();
        const int d0 = step * DSA_HALF;
        for (int h = 0; h < DSA_GH; ++h) {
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

// One per head group, chained: total = total_in + w[h] * relu(dot[h]) for the
// group's 16 heads in order; one key every DSA_STEPS cycles (shared float units).
void dsa_gsum(const int L_pad, tapa::istream<dsa_wline>& w_in, tapa::istream<dsa_gdots>& dots_in,
              tapa::istream<float>& sum_in, tapa::ostream<float>& sum_out) {
    float w[DSA_GH];
#pragma HLS array_partition variable=w complete
    const dsa_wline wl = w_in.read();
    for (int h = 0; h < DSA_GH; ++h) {
#pragma HLS unroll
        w[h] = wl[h];
    }
    const int n_keys = L_pad / DSA_KCH;
    for (int n = 0; n < n_keys; ++n) {
#pragma HLS pipeline II=8
        const dsa_gdots d = dots_in.read();
        float total = sum_in.read();
        for (int h = 0; h < DSA_GH; ++h) {
#pragma HLS unroll
            const ap_int<40> v = d[h] > 0 ? d[h] : ap_int<40>(0);
            total = total + w[h] * float(v.to_int64());
        }
        sum_out.write(total);
    }
}

void dsa_seed(const int L_pad, tapa::ostream<float>& out) {
    for (int n = 0; n < L_pad / DSA_KCH; ++n) {
#pragma HLS pipeline II=1
        out.write(0.0f);
    }
}

void dsa_forward(const int L_pad, tapa::istream<float>& in, tapa::ostream<float>& out) {
    for (int n = 0; n < L_pad / DSA_KCH; ++n) {
#pragma HLS pipeline II=1
        out.write(in.read());
    }
}

void dsa_channel(const int L_pad, tapa::istream<dsa_line>& q_in, tapa::istream<dsa_wline>& w_in,
                 tapa::istream<dsa_line>& key_in, tapa::ostream<float>& score_out) {
    tapa::streams<dsa_line, DSA_HG> q_g("q_g");
    tapa::streams<dsa_wline, DSA_HG> w_g("w_g");
    tapa::streams<dsa_line, DSA_HG, 8> key_g("key_g");
    tapa::streams<dsa_gdots, DSA_HG, 2> dots_g("dots_g");
    tapa::streams<float, DSA_HG + 1, 32> chain("chain");
    tapa::task()
        .invoke<tapa::join>(dsa_qw_fan, q_in, w_in, q_g, w_g)
        .invoke<tapa::join>(dsa_key_fan, L_pad, key_in, key_g)
        .invoke<tapa::join, DSA_HG>(dsa_mac, L_pad, q_g, key_g, dots_g)
        .invoke<tapa::join>(dsa_seed, L_pad, chain)
        .invoke<tapa::join, DSA_HG>(dsa_gsum, L_pad, w_g, dots_g, chain, chain)
        .invoke<tapa::join>(dsa_forward, L_pad, chain, score_out);
}

// Scores in token order: token DSA_KCH i + c comes from channel c.
void dsa_score(const int L_pad, tapa::istreams<float, DSA_KCH>& part_in, tapa::ostream<float>& score_out) {
    int ch = 0;
    for (int t = 0; t < L_pad; ++t) {
#pragma HLS pipeline II=1
        float v = 0.0f;
        for (int c = 0; c < DSA_KCH; ++c) {
#pragma HLS unroll
            if (c == ch) v = part_in[c].read();
        }
        score_out.write(v);
        ch = ch == DSA_KCH - 1 ? 0 : ch + 1;
    }
}

static_assert(DSA_SLANES == 32, "lane masks are 32 bits, lane counts 6");
using dsa_lanes = ap_uint<DSA_SLANES>;
using dsa_count = ap_uint<6>;
// Number of set bits of a lane mask (a balanced adder tree when unrolled).
inline dsa_count dsa_popcount(dsa_lanes m) {
#pragma HLS inline
    dsa_count c = 0;
    for (int j = 0; j < DSA_SLANES; ++j) {
#pragma HLS unroll
        c += m[j];
    }
    return c;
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

// Exact top-K: radix select of the K-th largest key (4 passes of 8-bit digits,
// the first one built while the scores arrive), then a selection pass, DSA_SLANES
// scores per cycle throughout.
void dsa_topk(const int L, const int L_pad, tapa::istream<float>& score_in, tapa::ostream<dsa_ids>& ids_out) {
    static ap_uint<32> keys[DSA_MAX_L / DSA_SLANES][DSA_SLANES];
#pragma HLS array_partition variable=keys complete dim=2
#pragma HLS bind_storage variable=keys type=ram_2p impl=uram
    const int lines = (L + DSA_SLANES - 1) / DSA_SLANES;
    ap_uint<21> hist[4][DSA_SLANES][256];
#pragma HLS array_partition variable=hist complete dim=1
#pragma HLS array_partition variable=hist complete dim=2
    for (int b = 0; b < 256; ++b) {
#pragma HLS pipeline II=1
        for (int c = 0; c < 4; ++c)
            for (int j = 0; j < DSA_SLANES; ++j) {
#pragma HLS unroll
                hist[c][j][b] = 0;
            }
    }
    // Store the keys and build the first radix pass's histogram (top digit) as the
    // scores arrive: one pass over the stored keys fewer after scoring. Copy (c, j)
    // is updated once every 4 DSA_SLANES scores, beyond the block-RAM update latency.
    for (int i = 0; i < L_pad; ++i) {  // padding scores are read and dropped
#pragma HLS pipeline II=1
#pragma HLS dependence variable=hist inter false
        const float sc = score_in.read();
        const ap_uint<32> k = dsa_key(sc);
        if (i < lines * DSA_SLANES) keys[i / DSA_SLANES][i % DSA_SLANES] = i < L ? k : ap_uint<32>(0);
        if (i < L) hist[(i / DSA_SLANES) % 4][i % DSA_SLANES][k(31, 24)]++;
    }
    ap_uint<32> prefix = 0;
    int need = DSA_TOP_K < L ? DSA_TOP_K : L;
    for (int pass = 0; pass < 4; ++pass) {
        const int shift = 24 - 8 * pass;
        if (pass > 0) dsa_hist(L, lines, shift, prefix, keys, hist);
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
    int n_out = 0;
    int remaining = need;  // ties still to take (lowest ids first)
    for (int i = 0; i < lines; ++i) {
#pragma HLS pipeline II=1
#pragma HLS dependence variable=ids_buf inter false
        // Per-lane counts are popcounts of masked lane vectors (balanced trees), not a
        // running count through the lanes (a 20-level carry chain at -6 ns slack).
        dsa_lanes gt = 0, eq = 0;
        for (int j = 0; j < DSA_SLANES; ++j) {
#pragma HLS unroll
            const ap_uint<32> k = keys[i][j];
            const bool valid = i * DSA_SLANES + j < L;
            gt[j] = valid && k > prefix;
            eq[j] = valid && k == prefix;
        }
        const dsa_count rem = remaining > DSA_SLANES ? dsa_count(DSA_SLANES) : dsa_count(remaining);
        dsa_lanes take = 0;
        for (int j = 0; j < DSA_SLANES; ++j) {
#pragma HLS unroll
            const dsa_count eq_before = dsa_popcount(eq & ((dsa_lanes(1) << j) - 1));
            take[j] = gt[j] || (eq[j] && eq_before < rem);
        }
        const dsa_count n_eq = dsa_popcount(eq);
        remaining -= n_eq < rem ? int(n_eq) : int(rem);
        dsa_count rank[DSA_SLANES];  // taken lanes before lane j in this line
#pragma HLS array_partition variable=rank complete
        for (int j = 0; j < DSA_SLANES; ++j) {
#pragma HLS unroll
            rank[j] = dsa_popcount(take & ((dsa_lanes(1) << j) - 1));
        }
        const dsa_count cnt = dsa_popcount(take);
        // Taken ids go to consecutive positions, which fall in distinct banks: bank b
        // receives the taken lane of rank (b - n_out) mod DSA_SLANES, one static write per bank.
        for (int b = 0; b < DSA_SLANES; ++b) {
#pragma HLS unroll
            const ap_uint<5> o = ap_uint<5>(b - n_out);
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
    // Out in lines of 16 ids: position p is bank p % DSA_SLANES, entry p / DSA_SLANES.
    for (int r = 0; r < DSA_TOP_K / 16; ++r) {
#pragma HLS pipeline II=1
        dsa_ids out;
        for (int j = 0; j < 16; ++j) {
#pragma HLS unroll
            const int pos = r * 16 + j;
            out[j] = pos < n_out ? ids_buf[(r % (DSA_SLANES / 16)) * 16 + j][r / (DSA_SLANES / 16)] : -1;  // fewer than K: -1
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
    tapa::streams<float, DSA_KCH, 16> part_fifo("part_fifo");
    tapa::stream<float, 64> score_fifo("score_fifo");
    tapa::stream<dsa_ids> ids_fifo("ids_fifo");
    tapa::task()
        .invoke<tapa::join>(dsa_read_q, q_mem, q_fifo)
        .invoke<tapa::join>(dsa_read_w, w_mem, w_fifo)
        .invoke<tapa::join, DSA_KCH>(dsa_read_keys, L_pad, key_mem, key_fifo)
        .invoke<tapa::join, DSA_KCH>(dsa_channel, L_pad, q_fifo, w_fifo, key_fifo, part_fifo)
        .invoke<tapa::join>(dsa_score, L_pad, part_fifo, score_fifo)
        .invoke<tapa::join>(dsa_topk, L, L_pad, score_fifo, ids_fifo)
        .invoke<tapa::join>(dsa_write_ids, topk_id_mem, ids_fifo);
}

#endif  // __INDEXER_HL_H__
