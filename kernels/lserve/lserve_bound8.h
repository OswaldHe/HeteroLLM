#ifndef __LSERVE_BOUND8_H__
#define __LSERVE_BOUND8_H__

// HeteroLLM LServe indexer, int8 variant (precision=int8): page upper bound on on-chip int8
// page min/max, plus top-k pages.
//
//   q8 = q16 >> sq, min8/max8 = min16/max16 >> s_p   (power-of-two scale per vector / page)
//   bound(p) = sum_d q8_d * (q8_d >= 0 ? max8_{p,d} : min8_{p,d})   (= sum_d max(q8 min8, q8 max8))
//   score(p) = ldexp(float(bound(p)), s_p)   (exact: |bound| < 2^22; the definition's
//                                             ldexp(., s_p - sq) orders the same)
//
// Page p belongs to channel p % L8_CH at local index p / L8_CH. Each channel keeps its pages
// resident in on-chip memory across calls (URAM: four 512-bit lines per page, min dims 0-63,
// min 64-127, max 0-63, max 64-127; BRAM: the shift), up to L8_MAX_PPC pages per channel
// (65536 pages, 1M tokens at 16 tokens per page). A call first reloads the pages from local
// index reload_from on (from HBM records of L8_REC lines: the four lines plus a line whose
// lane 0 is the shift), normally the last page in decoding, then scores every page, one page
// per cycle per channel. The query (128 int8) arrives in 16 scalar arguments of 8 lanes.
// Each channel (one core instance, own on-chip memories) keeps the top-k of its pages in a sorted insertion network (one key per
// cycle); a final network merges the 16 lists. Keys order by (score desc, page id asc), so
// ties resolve to the lower page id like the functional definition; ids are written best first.

#include <tapa.h>
#include <ap_int.h>
#include <cstdint>

constexpr int L8_DIM = 128;
constexpr int L8_LANES = 64;  // int8 per 512-bit line
constexpr int L8_HALF = L8_DIM / L8_LANES;  // 2 lines per vector
constexpr int L8_REC = 2 * L8_HALF + 1;     // HBM record: min lo/hi, max lo/hi, shift line
constexpr int L8_CH = 16;
constexpr int L8_TOP_K = 64;
constexpr int L8_MAX_PPC = 4096;            // resident pages per channel

using l8_line = tapa::vec_t<ap_int<8>, L8_LANES>;
using l8_qvec = tapa::vec_t<ap_int<8>, L8_DIM>;
using l8_bits = ap_uint<L8_LANES * 8>;  // a resident line as raw bits: a vec_t is stored lane by
                                        // lane (64 URAMs per array instead of 8)

inline l8_bits l8_pack(const l8_line& l) {
#pragma HLS inline
    l8_bits b;
    for (int j = 0; j < L8_LANES; ++j) {
#pragma HLS unroll
        b(8 * j + 7, 8 * j) = ap_uint<8>(l[j]);
    }
    return b;
}
inline ap_int<8> l8_lane(const l8_bits& b, int j) {
#pragma HLS inline
    return ap_int<8>(b(8 * j + 7, 8 * j));
}

// Orderable key: higher score first, then lower page id.
inline ap_uint<64> l8_key(float score, int id) {
#pragma HLS inline
    ap_uint<32> bits = tapa::bit_cast<ap_uint<32>>(score);
    ap_uint<32> ord = bits[31] ? ap_uint<32>(~bits) : ap_uint<32>(bits | ap_uint<32>(0x80000000u));
    return (ap_uint<64>(ord) << 32) | ap_uint<64>(ap_uint<32>(~ap_uint<32>(id)));
}

// Sorted insertion into a channel's top-k. A slot holds a key of the current run iff its tag equals
// `epoch` (flipped once per run): other slots count as empty, so nothing is cleared between runs.
// (Clearing the 64 x 64-bit network at the start of the scan became a 4096-flop reset net driven
// by the pipeline's first-iteration flag: 5.6 ns of routing, the critical path at 300 MHz.)
inline void l8_insert(ap_uint<64> keys[L8_TOP_K], bool tag[L8_TOP_K], bool epoch, ap_uint<64> key) {
#pragma HLS inline
    bool gt[L8_TOP_K];
#pragma HLS array_partition variable=gt complete
    for (int s = 0; s < L8_TOP_K; ++s) {
#pragma HLS unroll
        gt[s] = tag[s] != epoch || key > keys[s];
    }
    for (int s = L8_TOP_K - 1; s >= 0; --s) {
#pragma HLS unroll
        if (gt[s]) {
            const bool here = s == 0 || !gt[s - 1];
            keys[s] = here ? key : keys[s - 1];
            tag[s] = here ? epoch : tag[s - 1];
        }
    }
}

// The query from 16 scalars of 8 int8 lanes (lane j of q<i> is dimension 8 i + j), to every channel.
void l8_query(ap_uint<64> q0, ap_uint<64> q1, ap_uint<64> q2, ap_uint<64> q3, ap_uint<64> q4, ap_uint<64> q5,
              ap_uint<64> q6, ap_uint<64> q7, ap_uint<64> q8, ap_uint<64> q9, ap_uint<64> q10, ap_uint<64> q11,
              ap_uint<64> q12, ap_uint<64> q13, ap_uint<64> q14, ap_uint<64> q15, tapa::ostreams<l8_qvec, L8_CH>& out) {
    const ap_uint<64> w[16] = {q0, q1, q2, q3, q4, q5, q6, q7, q8, q9, q10, q11, q12, q13, q14, q15};
    l8_qvec q;
    for (int i = 0; i < 16; ++i) {
#pragma HLS unroll
        for (int j = 0; j < 8; ++j) {
#pragma HLS unroll
            q[i * 8 + j] = ap_int<8>(w[i](8 * j + 7, 8 * j));
        }
    }
    for (int c = 0; c < L8_CH; ++c) {
#pragma HLS unroll
        out[c].write(q);
    }
}

// Page records [reload_from, pages_per_ch) of one channel, from HBM.
void l8_read_pages(const int pages_per_ch, const int reload_from, tapa::async_mmap<l8_line>& page_mem,
                   tapa::ostream<l8_line>& page_out) {
    const int first = reload_from * L8_REC, total = pages_per_ch * L8_REC;
    for (int i_req = first, i_resp = first; i_resp < total;) {
#pragma HLS pipeline II=1
        if ((i_req < total) & !page_mem.read_addr.full()) {
            page_mem.read_addr.try_write(i_req);
            ++i_req;
        }
        if (!page_mem.read_data.empty()) {
            l8_line line;
            page_mem.read_data.try_read(line);
            page_out.write(line);
            ++i_resp;
        }
    }
}

// Channel index of every core instance.
void l8_config(tapa::ostreams<int, L8_CH>& ch_out) {
    for (int c = 0; c < L8_CH; ++c) {
#pragma HLS unroll
        ch_out[c].write(c);
    }
}

// The resident pages of a channel. In hardware every core instance is its own module with
// its own memories; in software simulation the instances share a function's statics, so
// there they are indexed by channel.
#ifdef __SYNTHESIS__
#define L8_RESIDENT(name, type, n) \
    static type name[n];           \
    type(&name##_c)[n] = name;
#else
#define L8_RESIDENT(name, type, n)  \
    static type name##_all[L8_CH][n]; \
    type(&name##_c)[n] = name##_all[ch];
#endif

// One channel: reload the changed pages, then score all, one page per cycle, into the
// channel's top-k.
void l8_core(const int n_pages, const int pages_per_ch, const int reload_from, tapa::istream<int>& ch_in,
             tapa::istream<l8_qvec>& q_in, tapa::istream<l8_line>& page_in, tapa::ostream<ap_uint<64>>& cand_out) {
    const int ch = ch_in.read();
    L8_RESIDENT(min_lo, l8_bits, L8_MAX_PPC)
    L8_RESIDENT(min_hi, l8_bits, L8_MAX_PPC)
    L8_RESIDENT(max_lo, l8_bits, L8_MAX_PPC)
    L8_RESIDENT(max_hi, l8_bits, L8_MAX_PPC)
    L8_RESIDENT(shift, ap_uint<8>, L8_MAX_PPC)
#ifdef __SYNTHESIS__
#pragma HLS bind_storage variable=min_lo type=ram_2p impl=uram
#pragma HLS bind_storage variable=min_hi type=ram_2p impl=uram
#pragma HLS bind_storage variable=max_lo type=ram_2p impl=uram
#pragma HLS bind_storage variable=max_hi type=ram_2p impl=uram
#endif
    const l8_qvec q = q_in.read();
    // Reload the changed pages (records of L8_REC lines).
    l8_line rec[L8_REC];
#pragma HLS array_partition variable=rec complete
    for (int i = 0; i < (pages_per_ch - reload_from) * L8_REC; ++i) {
#pragma HLS pipeline II=1
        const int k = i % L8_REC, p = reload_from + i / L8_REC;
        rec[k] = page_in.read();
        if (k == L8_REC - 1) {
            min_lo_c[p] = l8_pack(rec[0]);
            min_hi_c[p] = l8_pack(rec[1]);
            max_lo_c[p] = l8_pack(rec[2]);
            max_hi_c[p] = l8_pack(rec[3]);
            shift_c[p] = ap_uint<8>(rec[4][0]);
        }
    }
    // The channel's top-k persists between runs (see l8_insert): a new run flips the epoch.
    L8_RESIDENT(keys, ap_uint<64>, L8_TOP_K)
    L8_RESIDENT(tag, bool, L8_TOP_K)
    L8_RESIDENT(epoch_of, bool, 1)
#pragma HLS array_partition variable=keys complete
#pragma HLS array_partition variable=tag complete
    const bool epoch = !epoch_of_c[0];
    epoch_of_c[0] = epoch;
    const int real = n_pages > ch ? (n_pages - ch + L8_CH - 1) / L8_CH : 0;
    for (int p = 0; p < real; ++p) {
#pragma HLS pipeline II=1
        const l8_bits mnl = min_lo_c[p], mnh = min_hi_c[p], mxl = max_lo_c[p], mxh = max_hi_c[p];
        ap_int<32> bound = 0;
        for (int d = 0; d < L8_DIM; ++d) {
#pragma HLS unroll
            const ap_int<8> qd = q[d];
            const ap_int<8> mx = d < L8_LANES ? l8_lane(mxl, d) : l8_lane(mxh, d - L8_LANES);
            const ap_int<8> mn = d < L8_LANES ? l8_lane(mnl, d) : l8_lane(mnh, d - L8_LANES);
            const ap_int<8> sel = qd >= 0 ? mx : mn;
            bound += ap_int<16>(qd * sel);
        }
        float sc = static_cast<float>(bound.to_int());
        if (bound != 0) {
            ap_uint<32> b = tapa::bit_cast<ap_uint<32>>(sc);
            b(30, 23) = b(30, 23) + shift_c[p];
            sc = tapa::bit_cast<float>(b);
        }
        l8_insert(keys_c, tag_c, epoch, l8_key(sc, p * L8_CH + ch));
    }
    for (int s = 0; s < L8_TOP_K; ++s) {
#pragma HLS pipeline II=1
        cand_out.write(tag_c[s] == epoch ? keys_c[s] : ap_uint<64>(0));  // empty: key 0
    }
}

// The channels' candidate lists reach the top-k through a merge tree (L8_CH -> L8_CH / L8_MERGE
// -> 1), each list forwarded whole in channel order: reading cand_in[c] for a variable c in the
// top-k put a 16-way mux of the streams' data and empty flags in front of its compares (15 logic
// levels, the slowest path at 223 MHz).
constexpr int L8_MERGE = 4;
static_assert(L8_CH == L8_MERGE * L8_MERGE, "two merge levels");

void l8_merge_ch(tapa::istreams<ap_uint<64>, L8_MERGE>& in, tapa::ostream<ap_uint<64>>& out) {
    for (int i = 0; i < L8_MERGE * L8_TOP_K; ++i) {
#pragma HLS pipeline II=1
        out.write(in[i / L8_TOP_K].read());
    }
}

void l8_merge_all(tapa::istreams<ap_uint<64>, L8_MERGE>& in, tapa::ostream<ap_uint<64>>& out) {
    for (int i = 0; i < L8_CH * L8_TOP_K; ++i) {
#pragma HLS pipeline II=1
        out.write(in[i / (L8_MERGE * L8_TOP_K)].read());
    }
}

// Final top-k over the channels' lists (keys carry global page ids).
void l8_topk(tapa::istream<ap_uint<64>>& cand_in, tapa::ostream<int>& id_out) {
    static ap_uint<64> keys[L8_TOP_K];  // persists between runs; current slots carry the epoch
    static bool tag[L8_TOP_K];
    static bool epoch_of = false;
#pragma HLS array_partition variable=keys complete
#pragma HLS array_partition variable=tag complete
    const bool epoch = !epoch_of;
    epoch_of = epoch;
    for (int i = 0; i < L8_CH * L8_TOP_K; ++i) {
#pragma HLS pipeline II=1
        const ap_uint<64> key = cand_in.read();
        if (key != 0) l8_insert(keys, tag, epoch, key);
    }
    for (int s = 0; s < L8_TOP_K; ++s) {
#pragma HLS pipeline II=1
        id_out.write(tag[s] != epoch || keys[s] == 0 ? -1 : int(ap_uint<32>(~ap_uint<32>(keys[s](31, 0)))));
    }
}

void l8_write_ids(tapa::async_mmap<int>& id_mem, tapa::istream<int>& id_in) {
    for (int i_req = 0, i_resp = 0; i_resp < L8_TOP_K;) {
#pragma HLS pipeline II=1 style=stp
        if ((i_req < L8_TOP_K) & !id_in.empty() & !id_mem.write_addr.full() & !id_mem.write_data.full()) {
            id_mem.write_addr.try_write(i_req);
            int v;
            id_in.try_read(v);
            id_mem.write_data.try_write(v);
            ++i_req;
        }
        bool ok = false;
        auto resp = id_mem.write_resp.read(ok);
        if (ok) i_resp += unsigned(resp) + 1;
    }
}

void lserve_bound8_top(const int n_pages, const int pages_per_ch, const int reload_from, ap_uint<64> q0,
                       ap_uint<64> q1, ap_uint<64> q2, ap_uint<64> q3, ap_uint<64> q4, ap_uint<64> q5, ap_uint<64> q6,
                       ap_uint<64> q7, ap_uint<64> q8, ap_uint<64> q9, ap_uint<64> q10, ap_uint<64> q11, ap_uint<64> q12,
                       ap_uint<64> q13, ap_uint<64> q14, ap_uint<64> q15, tapa::mmaps<l8_line, L8_CH> page_mem,
                       tapa::mmap<int> topk_id_mem) {
    tapa::streams<l8_qvec, L8_CH> q_fifo("q_fifo");
    tapa::streams<l8_line, L8_CH, 16> page_fifo("page_fifo");
    tapa::streams<ap_uint<64>, L8_CH, L8_TOP_K> cand_fifo("cand_fifo");
    tapa::streams<ap_uint<64>, L8_MERGE> merged("merged");
    tapa::stream<ap_uint<64>> cand_all("cand_all");
    tapa::streams<int, L8_CH> ch_fifo("ch_fifo");
    tapa::stream<int> ids("ids");
    tapa::task()
        .invoke<tapa::join>(l8_config, ch_fifo)
        .invoke<tapa::join>(l8_query, q0, q1, q2, q3, q4, q5, q6, q7, q8, q9, q10, q11, q12, q13, q14, q15, q_fifo)
        .invoke<tapa::join, L8_CH>(l8_read_pages, pages_per_ch, reload_from, page_mem, page_fifo)
        .invoke<tapa::join, L8_CH>(l8_core, n_pages, pages_per_ch, reload_from, ch_fifo, q_fifo, page_fifo, cand_fifo)
        .invoke<tapa::join, L8_MERGE>(l8_merge_ch, cand_fifo, merged)
        .invoke<tapa::join>(l8_merge_all, merged, cand_all)
        .invoke<tapa::join>(l8_topk, cand_all, ids)
        .invoke<tapa::join>(l8_write_ids, topk_id_mem, ids);
}

#endif  // __LSERVE_BOUND8_H__
