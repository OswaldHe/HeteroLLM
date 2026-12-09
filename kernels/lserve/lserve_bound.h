#ifndef __LSERVE_BOUND_H__
#define __LSERVE_BOUND_H__

// HeteroLLM LServe indexer: the page upper bound of LServe over per-page
// min/max key vectors, plus top-k pages.
//
//   bound(p) = sum_d max(q_d * min_{p,d}, q_d * max_{p,d})   (int16 inputs, exact int64 sum)
//
// Page p lives in channel p % 8 at local index p / 8. A page is 8 lines of 32
// int16 lanes, interleaved as (min dims 0-31, max dims 0-31, min 32-63, max
// 32-63, ..., max 96-127). The query (128 int16) is 4 lines in q_mem. Pages
// beyond n_pages (padding up to a multiple of 8 and at least 64) score -inf.
// Top-k keeps the k best (score, -page id) keys, so ties resolve to the lower
// page id like the functional definition; ids are written in no particular order.

#include <tapa.h>
#include <ap_int.h>
#include <hls_vector.h>
#include <cfloat>
#include <cstdint>

constexpr int LB_DIM = 128;
constexpr int LB_LANES = 32;
constexpr int LB_CHUNKS = LB_DIM / LB_LANES;  // 4
constexpr int LB_LINES_PER_PAGE = 2 * LB_CHUNKS;
constexpr int LB_CHANNELS = 8;
constexpr int LB_TOP_K = 64;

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

// One instance per channel: page bound over 128 dimensions, one line per cycle.
void lb_core(const int n_pages, const int pages_per_ch, const int channel, tapa::istream<lb_line>& q_in,
             tapa::istream<lb_line>& page_in, tapa::ostream<float>& score_out) {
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
    for (int p = 0; p < pages_per_ch; ++p) {
        ap_int<64> acc = 0;
        lb_line mins;
        for (int i = 0; i < LB_LINES_PER_PAGE; ++i) {
#pragma HLS pipeline II=1
            lb_line line = page_in.read();
            if (i % 2 == 0) {
                mins = line;
            } else {
                const int c = i / 2;
                ap_int<64> part = 0;
                for (int j = 0; j < LB_LANES; ++j) {
#pragma HLS unroll
                    ap_int<32> a = q[c * LB_LANES + j] * mins[j];
                    ap_int<32> b = q[c * LB_LANES + j] * line[j];
                    part += (a > b) ? a : b;
                }
                acc += part;
            }
        }
        const int id = p * LB_CHANNELS + channel;
        score_out.write(id < n_pages ? float(acc.to_int64()) : -FLT_MAX);
    }
}

// Round-robin over the channels yields pages in increasing id order.
void lb_merge(const int pages_per_ch, tapa::istreams<float, LB_CHANNELS>& score_in, tapa::ostream<float>& score_out) {
    for (int p = 0; p < pages_per_ch; ++p)
        for (int c = 0; c < LB_CHANNELS; ++c) {
#pragma HLS pipeline II=1
            score_out.write(score_in[c].read());
        }
}

void lb_topk(const int pages_per_ch, tapa::istream<float>& score_in, tapa::ostream<int>& id_out) {
    const int total_pages = pages_per_ch * LB_CHANNELS;  // invoke() arguments must be plain values
    ap_uint<64> keys[LB_TOP_K];
#pragma HLS array_partition variable=keys complete
    int min_slot = 0;
    for (int i = 0; i < total_pages; ++i) {
        const ap_uint<64> key = lb_key(score_in.read(), i);
        if (i < LB_TOP_K) {
            keys[i] = key;
        } else if (key > keys[min_slot]) {
            keys[min_slot] = key;
        } else {
            continue;
        }
        if (i >= LB_TOP_K - 1) {  // locate the worst key (deterministic: smallest key)
            ap_uint<64> worst = keys[0];
            int slot = 0;
            for (int s = 1; s < LB_TOP_K; ++s) {
#pragma HLS unroll
                if (keys[s] < worst) {
                    worst = keys[s];
                    slot = s;
                }
            }
            min_slot = slot;
        }
    }
    for (int s = 0; s < LB_TOP_K; ++s) {
#pragma HLS pipeline II=1
        id_out.write(int(ap_uint<32>(~ap_uint<32>(keys[s](31, 0)))));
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
    tapa::streams<float, LB_CHANNELS, 16> score_fifo("score_fifo");
    tapa::stream<float, 16> merged("merged");
    tapa::stream<int> ids("ids");
    tapa::task()
        .invoke<tapa::join>(lb_read_query, q_mem, q_fifo)
        .invoke<tapa::join, LB_CHANNELS>(lb_read_pages, pages_per_ch, page_mem, page_fifo)
        .invoke<tapa::join>(lb_core, n_pages, pages_per_ch, 0, q_fifo, page_fifo, score_fifo)
        .invoke<tapa::join>(lb_core, n_pages, pages_per_ch, 1, q_fifo, page_fifo, score_fifo)
        .invoke<tapa::join>(lb_core, n_pages, pages_per_ch, 2, q_fifo, page_fifo, score_fifo)
        .invoke<tapa::join>(lb_core, n_pages, pages_per_ch, 3, q_fifo, page_fifo, score_fifo)
        .invoke<tapa::join>(lb_core, n_pages, pages_per_ch, 4, q_fifo, page_fifo, score_fifo)
        .invoke<tapa::join>(lb_core, n_pages, pages_per_ch, 5, q_fifo, page_fifo, score_fifo)
        .invoke<tapa::join>(lb_core, n_pages, pages_per_ch, 6, q_fifo, page_fifo, score_fifo)
        .invoke<tapa::join>(lb_core, n_pages, pages_per_ch, 7, q_fifo, page_fifo, score_fifo)
        .invoke<tapa::join>(lb_merge, pages_per_ch, score_fifo, merged)
        .invoke<tapa::join>(lb_topk, pages_per_ch, merged, ids)
        .invoke<tapa::join>(lb_write_ids, topk_id_mem, ids);
}

#endif  // __LSERVE_BOUND_H__
