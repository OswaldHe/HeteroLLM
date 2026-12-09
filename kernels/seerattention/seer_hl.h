#ifndef __SEER_HL_H__
#define __SEER_HL_H__

// HeteroLLM SeerAttention-R indexers (variant "int"): integer gate scores of the
// compressed block keys and top-k or threshold block selection.
//
//   score(n) = sum_d q_d * k_{n,d}        (int16 inputs, exact integer sum)
//
// Gate key n lives in channel n % SV_CH at local index n / SV_CH, as 4 lines of
// 32 int16 lanes (dims 0-31, ..., 96-127); the query (128 int16) is 4 lines in
// q_mem. The keys stay resident in HBM: per call only the query changes.
// Each channel scores one key every 4 cycles.
//
// seer_topk_hl_top: every channel keeps its own top-k in a sorted insertion
// network keyed by (score desc, key id asc); the final top-k inserts the
// SV_CH x k candidates, so the result is exactly the functional definition's
// (ties to the lower id). ids_mem[0..k) = ids best first, -1 past n_keys.
//
// seer_threshold_hl_top: keys with score > threshold. Every channel sends one
// hit flag per local index; the collector writes the global ids of the hits in
// ascending order to ids_mem[1..] and their count to ids_mem[0].

#include <tapa.h>
#include <ap_int.h>
#include <hls_vector.h>
#include <cstdint>

constexpr int SV_DIM = 128;
constexpr int SV_LANES = 32;
constexpr int SV_LINES = SV_DIM / SV_LANES;  // 4 lines per key
constexpr int SV_CH = 16;
constexpr int SV_TOP_K = 64;

using sv_line = tapa::vec_t<ap_int<16>, SV_LANES>;

// Orderable key: higher score first, then lower key id (0 = empty slot).
// Scores need at most 39 bits (128 int16 x int16 products); ids below 2^24.
inline ap_uint<64> sv_key(ap_int<40> score, int id) {
#pragma HLS inline
    ap_uint<40> ord = ap_uint<40>(score) ^ (ap_uint<40>(1) << 39);  // signed -> unsigned order
    return (ap_uint<64>(ord) << 24) | ap_uint<64>(ap_uint<24>(~ap_uint<24>(id)));
}

inline void sv_insert(ap_uint<64> keys[SV_TOP_K], ap_uint<64> key) {
#pragma HLS inline
    bool gt[SV_TOP_K];
#pragma HLS array_partition variable=gt complete
    for (int s = 0; s < SV_TOP_K; ++s) {
#pragma HLS unroll
        gt[s] = key > keys[s];
    }
    for (int s = SV_TOP_K - 1; s >= 0; --s) {
#pragma HLS unroll
        if (gt[s]) keys[s] = (s == 0 || !gt[s - 1]) ? key : keys[s - 1];
    }
}

// Number of real keys of every channel.
void sv_config(const int n_keys, tapa::ostreams<int, SV_CH>& real_out) {
    for (int c = 0; c < SV_CH; ++c) {
#pragma HLS pipeline II=1
        real_out[c].write(n_keys > c ? (n_keys - c + SV_CH - 1) / SV_CH : 0);
    }
}

void sv_read_query(tapa::async_mmap<sv_line>& q_mem, tapa::ostreams<sv_line, SV_CH>& q_out) {
    for (int i_req = 0, i_resp = 0; i_resp < SV_LINES;) {
#pragma HLS pipeline II=1
        if ((i_req < SV_LINES) & !q_mem.read_addr.full()) {
            q_mem.read_addr.try_write(i_req);
            ++i_req;
        }
        if (!q_mem.read_data.empty()) {
            sv_line line;
            q_mem.read_data.try_read(line);
            for (int c = 0; c < SV_CH; ++c) {
#pragma HLS unroll
                q_out[c].write(line);
            }
            ++i_resp;
        }
    }
}

void sv_read_keys(const int keys_per_ch, tapa::async_mmap<sv_line>& key_mem, tapa::ostream<sv_line>& key_out) {
    const int total = keys_per_ch * SV_LINES;
    for (int i_req = 0, i_resp = 0; i_resp < total;) {
#pragma HLS pipeline II=1
        if ((i_req < total) & !key_mem.read_addr.full()) {
            key_mem.read_addr.try_write(i_req);
            ++i_req;
        }
        if (!key_mem.read_data.empty()) {
            sv_line line;
            key_mem.read_data.try_read(line);
            key_out.write(line);
            ++i_resp;
        }
    }
}

// One instance per channel: integer scores, one key every SV_LINES cycles.
void sv_score(const int keys_per_ch, tapa::istream<int>& real_in, tapa::istream<sv_line>& q_in,
              tapa::istream<sv_line>& key_in, tapa::ostream<ap_int<40>>& score_out) {
    const int real = real_in.read();
    ap_int<16> q[SV_DIM];
#pragma HLS array_partition variable=q complete
    for (int c = 0; c < SV_LINES; ++c) {
#pragma HLS pipeline II=1
        sv_line line = q_in.read();
        for (int j = 0; j < SV_LANES; ++j) {
#pragma HLS unroll
            q[c * SV_LANES + j] = line[j];
        }
    }
    ap_int<40> acc = 0;
    const int total = keys_per_ch * SV_LINES;
    for (int i = 0; i < total; ++i) {
#pragma HLS pipeline II=1
        const int c = i % SV_LINES;
        const sv_line line = key_in.read();
        ap_int<40> part = 0;
        for (int j = 0; j < SV_LANES; ++j) {
#pragma HLS unroll
            part += ap_int<32>(q[c * SV_LANES + j] * line[j]);
        }
        const ap_int<40> sum = (c == 0 ? ap_int<40>(0) : acc) + part;
        acc = sum;
        if (c == SV_LINES - 1 && i / SV_LINES < real) score_out.write(sum);
    }
}

// ---------------------------------------------------------------- top-k

// One instance per channel: the channel's top-k over its real keys (local ids).
void sv_local_topk(tapa::istream<int>& real_in, tapa::istream<ap_int<40>>& score_in,
                   tapa::ostream<ap_uint<64>>& cand_out) {
    const int real = real_in.read();
    ap_uint<64> keys[SV_TOP_K];
#pragma HLS array_partition variable=keys complete
    for (int s = 0; s < SV_TOP_K; ++s) {
#pragma HLS unroll
        keys[s] = 0;
    }
    for (int n = 0; n < real; ++n) {
#pragma HLS pipeline II=1
        sv_insert(keys, sv_key(score_in.read(), n));
    }
    for (int s = 0; s < SV_TOP_K; ++s) {
#pragma HLS pipeline II=1
        cand_out.write(keys[s]);
    }
}

// Final top-k: local id l of channel c is key l * SV_CH + c.
void sv_merge_topk(tapa::istreams<ap_uint<64>, SV_CH>& cand_in, tapa::ostream<int>& id_out) {
    ap_uint<64> keys[SV_TOP_K];
#pragma HLS array_partition variable=keys complete
    for (int s = 0; s < SV_TOP_K; ++s) {
#pragma HLS unroll
        keys[s] = 0;
    }
    for (int c = 0; c < SV_CH; ++c) {
        for (int s = 0; s < SV_TOP_K; ++s) {
#pragma HLS pipeline II=1
            const ap_uint<64> local = cand_in[c].read();
            const int l = int(ap_uint<24>(~ap_uint<24>(local(23, 0))));
            const int id = l * SV_CH + c;
            const ap_uint<64> key = (ap_uint<64>(local(63, 24)) << 24) | ap_uint<64>(ap_uint<24>(~ap_uint<24>(id)));
            if (local != 0) sv_insert(keys, key);
        }
    }
    for (int s = 0; s < SV_TOP_K; ++s) {
#pragma HLS pipeline II=1
        id_out.write(keys[s] == 0 ? -1 : int(ap_uint<24>(~ap_uint<24>(keys[s](23, 0)))));
    }
}

// ---------------------------------------------------------------- threshold

// One instance per channel: a hit flag per local index (padding indices: no hit).
void sv_local_threshold(const int keys_per_ch, const ap_int<64> threshold, tapa::istream<int>& real_in,
                        tapa::istream<ap_int<40>>& score_in, tapa::ostream<bool>& hit_out) {
    const int real = real_in.read();
    for (int n = 0; n < keys_per_ch; ++n) {
#pragma HLS pipeline II=1
        bool hit = false;
        if (n < real) hit = ap_int<64>(score_in.read()) > threshold;
        hit_out.write(hit);
    }
}

// Global ids of the hits in ascending order (local index, then channel): one
// local index's 16 flags per cycle, then one id per cycle while any remain.
// Writes id + 1 positions; the count follows as a final (-count - 1) marker.
void sv_collect(const int keys_per_ch, tapa::istreams<bool, SV_CH>& hit_in, tapa::ostream<int>& id_out) {
    ap_uint<SV_CH> mask = 0;
    int l = 0, count = 0;
    while (l < keys_per_ch || mask != 0) {
#pragma HLS pipeline II=1
        if (mask == 0) {
            for (int c = 0; c < SV_CH; ++c) {
#pragma HLS unroll
                mask[c] = hit_in[c].read();
            }
            ++l;
        } else {
            int c = 0;
            for (int b = SV_CH - 1; b >= 0; --b) {
#pragma HLS unroll
                if (mask[b]) c = b;  // lowest set bit
            }
            mask[c] = 0;
            id_out.write((l - 1) * SV_CH + c);
            ++count;
        }
    }
    id_out.write(-count - 1);
}

void sv_write_ids(const int n_keys, tapa::async_mmap<int>& id_mem, tapa::istream<int>& id_in) {
    // ids at 1, 2, ... (at most n_keys); the closing marker -count - 1 becomes the count at 0.
    bool done = false;
    int next = 1, issued = 0, acked = 0;
    while (!done || acked < issued) {
#pragma HLS pipeline II=1 style=stp
        if (!done & !id_in.empty() & !id_mem.write_addr.full() & !id_mem.write_data.full()) {
            int v;
            id_in.try_read(v);
            if (v < 0) {
                id_mem.write_addr.try_write(0);
                id_mem.write_data.try_write(-v - 1);
                done = true;
            } else {
                id_mem.write_addr.try_write(next <= n_keys ? next : n_keys);
                id_mem.write_data.try_write(v);
                ++next;
            }
            ++issued;
        }
        bool ok = false;
        auto resp = id_mem.write_resp.read(ok);
        if (ok) acked += unsigned(resp) + 1;
    }
}

void sv_write_topk(tapa::async_mmap<int>& id_mem, tapa::istream<int>& id_in) {
    for (int i_req = 0, i_resp = 0; i_resp < SV_TOP_K;) {
#pragma HLS pipeline II=1 style=stp
        if ((i_req < SV_TOP_K) & !id_in.empty() & !id_mem.write_addr.full() & !id_mem.write_data.full()) {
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

void seer_topk_hl_top(const int n_keys, const int keys_per_ch, tapa::mmap<sv_line> q_mem,
                      tapa::mmaps<sv_line, SV_CH> key_mem, tapa::mmap<int> ids_mem) {
    tapa::streams<sv_line, SV_CH> q_fifo("q_fifo");
    tapa::streams<sv_line, SV_CH> key_fifo("key_fifo");
    tapa::streams<int, SV_CH> real_fifo("real_fifo");
    tapa::streams<int, SV_CH> real_fifo2("real_fifo2");
    tapa::streams<ap_int<40>, SV_CH> score_fifo("score_fifo");
    tapa::streams<ap_uint<64>, SV_CH, SV_TOP_K> cand_fifo("cand_fifo");
    tapa::stream<int> ids("ids");
    tapa::task()
        .invoke<tapa::join>(sv_config, n_keys, real_fifo)
        .invoke<tapa::join>(sv_config, n_keys, real_fifo2)
        .invoke<tapa::join>(sv_read_query, q_mem, q_fifo)
        .invoke<tapa::join, SV_CH>(sv_read_keys, keys_per_ch, key_mem, key_fifo)
        .invoke<tapa::join, SV_CH>(sv_score, keys_per_ch, real_fifo, q_fifo, key_fifo, score_fifo)
        .invoke<tapa::join, SV_CH>(sv_local_topk, real_fifo2, score_fifo, cand_fifo)
        .invoke<tapa::join>(sv_merge_topk, cand_fifo, ids)
        .invoke<tapa::join>(sv_write_topk, ids_mem, ids);
}

void seer_threshold_hl_top(const int n_keys, const int keys_per_ch, const ap_int<64> threshold,
                           tapa::mmap<sv_line> q_mem, tapa::mmaps<sv_line, SV_CH> key_mem, tapa::mmap<int> ids_mem) {
    tapa::streams<sv_line, SV_CH> q_fifo("q_fifo");
    tapa::streams<sv_line, SV_CH> key_fifo("key_fifo");
    tapa::streams<int, SV_CH> real_fifo("real_fifo");
    tapa::streams<int, SV_CH> real_fifo2("real_fifo2");
    tapa::streams<ap_int<40>, SV_CH> score_fifo("score_fifo");
    tapa::streams<bool, SV_CH, 64> hit_fifo("hit_fifo");
    tapa::stream<int, 64> ids("ids");
    tapa::task()
        .invoke<tapa::join>(sv_config, n_keys, real_fifo)
        .invoke<tapa::join>(sv_config, n_keys, real_fifo2)
        .invoke<tapa::join>(sv_read_query, q_mem, q_fifo)
        .invoke<tapa::join, SV_CH>(sv_read_keys, keys_per_ch, key_mem, key_fifo)
        .invoke<tapa::join, SV_CH>(sv_score, keys_per_ch, real_fifo, q_fifo, key_fifo, score_fifo)
        .invoke<tapa::join, SV_CH>(sv_local_threshold, keys_per_ch, threshold, real_fifo2, score_fifo, hit_fifo)
        .invoke<tapa::join>(sv_collect, keys_per_ch, hit_fifo, ids)
        .invoke<tapa::join>(sv_write_ids, n_keys, ids_mem, ids);
}

#endif  // __SEER_HL_H__
