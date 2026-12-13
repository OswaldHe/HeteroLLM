#ifndef __LSERVE_BOUND_H__
#define __LSERVE_BOUND_H__

// HeteroLLM LServe indexer: the page upper bound of LServe over per-page
// min/max key vectors, plus top-k pages.
//
//   bound(p) = sum_d max(q_d * min_{p,d}, q_d * max_{p,d})   (int16 inputs, exact int64 sum)
//
// Page p lives in channel p % LB_CHANNELS at local index p / LB_CHANNELS. A
// page is 8 lines of 32 int16 lanes, interleaved as (min dims 0-31, max dims
// 0-31, min 32-63, max 32-63, ..., max 96-127). The query (128 int16) is 4
// lines in q_mem. Pages beyond n_pages (padding) score -inf.
//
// Each channel scores one page every 8 cycles; LB_GROUPS sorted insertion
// networks (one key per cycle) each keep the top-k of LB_CHANNELS / LB_GROUPS
// channels, taken round robin, and the final top-k inserts the groups'
// candidates. (Per-channel networks, idle 7 cycles in 8, did not route.) Keys order by (score desc, page id asc);
// within a channel the local order agrees with it, so the result is exactly
// the global top-k. Ties resolve to the lower page id like the functional
// definition; ids are written best first.

#include <tapa.h>
#include <ap_int.h>
#include <hls_vector.h>
#include <cstdint>

constexpr int LB_DIM = 128;
constexpr int LB_LANES = 32;
constexpr int LB_CHUNKS = LB_DIM / LB_LANES;  // 4
constexpr int LB_LINES_PER_PAGE = 2 * LB_CHUNKS;
constexpr int LB_CHANNELS = 16;
constexpr int LB_TOP_K = 64;
constexpr int LB_GROUPS = 2;
constexpr int LB_GROUP_CH = LB_CHANNELS / LB_GROUPS;

using lb_line = tapa::vec_t<ap_int<16>, LB_LANES>;

// Orderable key: higher score first, then lower page id.
inline ap_uint<64> lb_key(float score, int id) {
#pragma HLS inline
    ap_uint<32> bits = tapa::bit_cast<ap_uint<32>>(score);
    ap_uint<32> ord = bits[31] ? ap_uint<32>(~bits) : ap_uint<32>(bits | ap_uint<32>(0x80000000u));
    return (ap_uint<64>(ord) << 32) | ap_uint<64>(ap_uint<32>(~ap_uint<32>(id)));
}

void lb_read_query(tapa::async_mmap<lb_line>& q_mem, tapa::ostreams<lb_line, LB_CHANNELS>& q_out) {
    for (int i_req = 0, i_resp = 0; i_resp < LB_CHUNKS;) {
#pragma HLS pipeline II=1
        if ((i_req < LB_CHUNKS) & !q_mem.read_addr.full()) {
            q_mem.read_addr.try_write(i_req);
            ++i_req;
        }
        if (!q_mem.read_data.empty()) {
            lb_line line;
            q_mem.read_data.try_read(line);
            for (int c = 0; c < LB_CHANNELS; ++c) {
#pragma HLS unroll
                q_out[c].write(line);
            }
            ++i_resp;
        }
    }
}

void lb_read_pages(const int pages_per_ch, tapa::async_mmap<lb_line>& page_mem, tapa::ostream<lb_line>& page_out) {
    const int total = pages_per_ch * LB_LINES_PER_PAGE;
    for (int i_req = 0, i_resp = 0; i_resp < total;) {
#pragma HLS pipeline II=1
        if ((i_req < total) & !page_mem.read_addr.full()) {
            page_mem.read_addr.try_write(i_req);
            ++i_req;
        }
        if (!page_mem.read_data.empty()) {
            lb_line line;
            page_mem.read_data.try_read(line);
            page_out.write(line);
            ++i_resp;
        }
    }
}

// Sorted (descending) insertion of key into keys[LB_TOP_K]: all slots compare in
// parallel, the ones below the insertion point shift down; one key per cycle.
inline void lb_insert(ap_uint<64> keys[LB_TOP_K], ap_uint<64> key) {
#pragma HLS inline
    bool gt[LB_TOP_K];
#pragma HLS array_partition variable=gt complete
    for (int s = 0; s < LB_TOP_K; ++s) {
#pragma HLS unroll
        gt[s] = key > keys[s];
    }
    for (int s = LB_TOP_K - 1; s >= 0; --s) {
#pragma HLS unroll
        if (gt[s]) keys[s] = (s == 0 || !gt[s - 1]) ? key : keys[s - 1];
    }
}

// Number of real (non-padding) pages of every channel.
void lb_config(const int n_pages, tapa::ostreams<int, LB_CHANNELS>& real_out) {
    for (int c = 0; c < LB_CHANNELS; ++c) {
#pragma HLS pipeline II=1
        real_out[c].write(n_pages > c ? (n_pages - c + LB_CHANNELS - 1) / LB_CHANNELS : 0);
        real_out[c].write(c);
    }
}

// One instance per channel: page bound over 128 dimensions, one line per cycle;
// one key per page (score, global page id; 0 for padding pages).
void lb_core(const int pages_per_ch, tapa::istream<int>& real_in, tapa::istream<lb_line>& q_in,
             tapa::istream<lb_line>& page_in, tapa::ostream<ap_uint<64>>& cand_out) {
    const int real = real_in.read();
    const int ch = real_in.read();
    ap_int<16> q[LB_DIM];
#pragma HLS array_partition variable=q complete
    for (int c = 0; c < LB_CHUNKS; ++c) {
#pragma HLS pipeline II=1
        lb_line line = q_in.read();
        for (int j = 0; j < LB_LANES; ++j) {
#pragma HLS unroll
            q[c * LB_LANES + j] = line[j];
        }
    }
    ap_int<64> acc = 0;
    lb_line mins;
    const int total = pages_per_ch * LB_LINES_PER_PAGE;  // invoke() arguments must be plain values
    for (int i = 0; i < total; ++i) {
#pragma HLS pipeline II=1
        const int k = i % LB_LINES_PER_PAGE;
        lb_line line = page_in.read();
        if (k % 2 == 0) {
            mins = line;
        } else {
            const int c = k / 2;
            ap_int<64> part = 0;
            for (int j = 0; j < LB_LANES; ++j) {
#pragma HLS unroll
                ap_int<32> a = q[c * LB_LANES + j] * mins[j];
                ap_int<32> b = q[c * LB_LANES + j] * line[j];
                part += (a > b) ? a : b;
            }
            const ap_int<64> sum = (c == 0 ? ap_int<64>(0) : acc) + part;
            acc = sum;
            const int page = i / LB_LINES_PER_PAGE;
            if (c == LB_CHUNKS - 1)
                cand_out.write(page < real ? lb_key(float(sum.to_int64()), page * LB_CHANNELS + ch) : ap_uint<64>(0));
        }
    }

}

// One instance per group of LB_GROUP_CH channels: their keys round robin, one
// insertion per cycle; then the group's top-k.
void lb_group_topk(const int pages_per_ch, tapa::istreams<ap_uint<64>, LB_GROUP_CH>& key_in,
                   tapa::ostream<ap_uint<64>>& cand_out) {
    ap_uint<64> keys[LB_TOP_K];
#pragma HLS array_partition variable=keys complete
    for (int s = 0; s < LB_TOP_K; ++s) {
#pragma HLS unroll
        keys[s] = 0;
    }
    const int total = pages_per_ch * LB_GROUP_CH;
    int c = 0;
    for (int i = 0; i < total; ++i) {
#pragma HLS pipeline II=1
        ap_uint<64> key = 0;
        for (int k = 0; k < LB_GROUP_CH; ++k) {
#pragma HLS unroll
            if (k == c) key = key_in[k].read();
        }
        c = c == LB_GROUP_CH - 1 ? 0 : c + 1;
        if (key != 0) lb_insert(keys, key);
    }
    for (int s = 0; s < LB_TOP_K; ++s) {
#pragma HLS pipeline II=1
        cand_out.write(keys[s]);
    }
}

// Final top-k over the groups' candidates (keys carry global page ids).
void lb_topk(tapa::istreams<ap_uint<64>, LB_GROUPS>& cand_in, tapa::ostream<int>& id_out) {
    ap_uint<64> keys[LB_TOP_K];
#pragma HLS array_partition variable=keys complete
    for (int s = 0; s < LB_TOP_K; ++s) {
#pragma HLS unroll
        keys[s] = 0;
    }
    for (int g = 0; g < LB_GROUPS; ++g) {
        for (int s = 0; s < LB_TOP_K; ++s) {
#pragma HLS pipeline II=1
            const ap_uint<64> key = cand_in[g].read();
            if (key != 0) lb_insert(keys, key);
        }
    }
    for (int s = 0; s < LB_TOP_K; ++s) {
#pragma HLS pipeline II=1
        id_out.write(keys[s] == 0 ? -1 : int(ap_uint<32>(~ap_uint<32>(keys[s](31, 0)))));
    }
}

void lb_write_ids(tapa::async_mmap<int>& id_mem, tapa::istream<int>& id_in) {
    for (int i_req = 0, i_resp = 0; i_resp < LB_TOP_K;) {
#pragma HLS pipeline II=1 style=stp
        if ((i_req < LB_TOP_K) & !id_in.empty() & !id_mem.write_addr.full() & !id_mem.write_data.full()) {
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

void lserve_bound_top(const int n_pages, const int pages_per_ch, tapa::mmap<lb_line> q_mem,
                      tapa::mmaps<lb_line, LB_CHANNELS> page_mem, tapa::mmap<int> topk_id_mem) {
    tapa::streams<lb_line, LB_CHANNELS> q_fifo("q_fifo");
    tapa::streams<lb_line, LB_CHANNELS> page_fifo("page_fifo");
    tapa::streams<ap_uint<64>, LB_CHANNELS, 8> key_fifo("key_fifo");
    tapa::streams<ap_uint<64>, LB_GROUPS, LB_TOP_K> cand_fifo("cand_fifo");
    tapa::streams<int, LB_CHANNELS> real_fifo("real_fifo");
    tapa::stream<int> ids("ids");
    tapa::task()
        .invoke<tapa::join>(lb_config, n_pages, real_fifo)
        .invoke<tapa::join>(lb_read_query, q_mem, q_fifo)
        .invoke<tapa::join, LB_CHANNELS>(lb_read_pages, pages_per_ch, page_mem, page_fifo)
        .invoke<tapa::join, LB_CHANNELS>(lb_core, pages_per_ch, real_fifo, q_fifo, page_fifo, key_fifo)
        .invoke<tapa::join, LB_GROUPS>(lb_group_topk, pages_per_ch, key_fifo, cand_fifo)
        .invoke<tapa::join>(lb_topk, cand_fifo, ids)
        .invoke<tapa::join>(lb_write_ids, topk_id_mem, ids);
}

#endif  // __LSERVE_BOUND_H__
