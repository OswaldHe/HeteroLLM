#ifndef __INDEXER_BM25_PRE_H__
#define __INDEXER_BM25_PRE_H__

// HeteroLLM BM25 retrieval kernel with precomputed TF-IDF partial scores.
//
// The memory index stores, for every document, its (token id, partial BM25
// score) pairs; the partial score idf(t) * tf weight(t, d) (with document
// length normalization) is computed once in PrepareMem, so the kernel only
// streams the entries, tests query membership and accumulates:
//   score(d) = sum over entries (t, s) of d with t in the query: s
// Layout: documents are grouped in super-batches of BM25P_SB = 16 x
// BM25P_CHANNELS; channel c, lane j of a super-batch holds document
// BM25P_SB*sb + 16*c + j; line i carries each document's i-th entry as
// token[15:0] | fp16(partial)[31:16]; inst_mem[sb] = lines in super-batch sb
// (the host groups documents of similar length so little is padding).
// Unlike the manual kernel there is no df table, hence no token-id/lane
// restriction: every posting of every document is scored. Each lane tests
// query membership in its own 64-bit-wide copy of the 65536-bit query bitmap.
// Top-k: every channel keeps its own sorted top-64 (one insertion per cycle),
// merged into the global top-64 at the end (score, then lower slot, first).

#include <tapa.h>
#include <ap_int.h>
#include <hls_vector.h>
#include <cstdint>

constexpr int BM25P_VOCAB_SIZE = 65536;
constexpr int BM25P_VOCAB_DIV_512 = BM25P_VOCAB_SIZE / 512;
constexpr int BM25P_TOP_K = 64;
constexpr int BM25P_CHANNELS = 16;
constexpr int BM25P_SB = 16 * BM25P_CHANNELS;  // documents per super-batch
constexpr int BM25P_BITMAP_WORDS = BM25P_VOCAB_SIZE / 64;

// fp16 -> fp32 (subnormals flushed to zero; partial scores are non-negative).
inline float bm25p_half_to_float(ap_uint<16> h) {
#pragma HLS inline
    ap_uint<32> sign = h[15];
    ap_uint<32> exp = h(14, 10);
    ap_uint<32> man = h(9, 0);
    ap_uint<32> bits = 0;
    if (exp == 31) bits = (sign << 31) | (ap_uint<32>(0xFF) << 23) | (man << 13);
    else if (exp != 0) bits = (sign << 31) | ((exp + 112) << 23) | (man << 13);
    else bits = sign << 31;
    return tapa::bit_cast<float>(bits);
}

// fp16 -> unsigned fixed point with 24 fractional bits, exact (subnormals and
// inf/nan flushed to zero as above): (1024 + man) * 2^(exp - 25) = (1024 + man) << (exp - 1).
inline ap_uint<48> bm25p_half_to_fixed(ap_uint<16> h) {
#pragma HLS inline
    const ap_uint<5> exp = h(14, 10);
    const ap_uint<48> man = ap_uint<48>(1024) + ap_uint<48>(h(9, 0));
    return (exp == 0 || exp == 31) ? ap_uint<48>(0) : ap_uint<48>(man << (exp - 1));
}

template <typename data_t>
inline void bm25p_drain(tapa::istream<data_t>& q) {
#pragma HLS inline
    for (;;) {
#pragma HLS pipeline II=1
        data_t tmp;
        q.try_read(tmp);
    }
}
void bm25p_drain_bitmap(tapa::istream<ap_uint<512>>& q) { bm25p_drain(q); }
void bm25p_drain_int(tapa::istream<int>& q) { bm25p_drain(q); }

void bm25p_read_query(tapa::async_mmap<ap_uint<512>>& query_bitmap_mem, tapa::ostream<ap_uint<512>>& query_fifo) {
    for (int i_req = 0, i_resp = 0; i_resp < BM25P_VOCAB_DIV_512;) {
#pragma HLS pipeline II=1
        if ((i_req < BM25P_VOCAB_DIV_512) & !query_bitmap_mem.read_addr.full()) {
            query_bitmap_mem.read_addr.try_write(i_req);
            ++i_req;
        }
        if (!query_bitmap_mem.read_data.empty()) {
            ap_uint<512> tmp;
            query_bitmap_mem.read_data.try_read(tmp);
            query_fifo.write(tmp);
            ++i_resp;
        }
    }
}

void bm25p_read_inst(const int L, tapa::async_mmap<int>& inst_mem, tapa::ostream<int>& inst_fifo) {
    const int n_sb = L / BM25P_SB;
    for (int i_req = 0, i_resp = 0; i_resp < n_sb;) {
#pragma HLS pipeline II=1
        if ((i_req < n_sb) & !inst_mem.read_addr.full()) {
            inst_mem.read_addr.try_write(i_req);
            ++i_req;
        }
        if (!inst_mem.read_data.empty()) {
            int tmp;
            inst_mem.read_data.try_read(tmp);
            inst_fifo.write(tmp);
            ++i_resp;
        }
    }
}

void bm25p_read_doc(const int L_doc_total, tapa::async_mmap<tapa::vec_t<ap_uint<32>, 16>>& doc_mem,
                    tapa::ostream<tapa::vec_t<ap_uint<32>, 16>>& doc_fifo) {
    for (int i_req = 0, i_resp = 0; i_resp < L_doc_total;) {
#pragma HLS pipeline II=1
        if ((i_req < L_doc_total) & !doc_mem.read_addr.full()) {
            doc_mem.read_addr.try_write(i_req);
            ++i_req;
        }
        if (!doc_mem.read_data.empty()) {
            tapa::vec_t<ap_uint<32>, 16> tmp;
            doc_mem.read_data.try_read(tmp);
            doc_fifo.write(tmp);
            ++i_resp;
        }
    }
}

// One instance per channel: membership test against the replicated query
// bitmap and per-document accumulation in exact fixed point (one line per cycle).
void bm25p_core(const int L, tapa::istream<ap_uint<512>>& query_in, tapa::ostream<ap_uint<512>>& query_out,
                tapa::istream<int>& inst_in, tapa::ostream<int>& inst_next,
                tapa::istream<tapa::vec_t<ap_uint<32>, 16>>& doc_fifo,
                tapa::ostream<tapa::vec_t<float, 16>>& score_fifo) {
    ap_uint<64> query_bitmap[16][BM25P_BITMAP_WORDS];
#pragma HLS array_partition variable=query_bitmap complete dim=1
#pragma HLS bind_storage variable=query_bitmap type=ram_2p impl=bram
    ap_uint<512> line512 = 0;
    load_query:
    for (int i = 0; i < BM25P_BITMAP_WORDS; i++) {
#pragma HLS pipeline II=1
        if (i % 8 == 0) {
            line512 = query_in.read();
            query_out.write(line512);
        }
        const ap_uint<64> word = line512(64 * (i % 8) + 63, 64 * (i % 8));
        for (int j = 0; j < 16; j++) {
#pragma HLS unroll
            query_bitmap[j][i] = word;
        }
    }
    const int n_sb = L / BM25P_SB;
    for (int r = 0; r < n_sb; r++) {
        const int L_doc = inst_in.read();
        inst_next.write(L_doc);
        // Exact fixed-point sums (integer adds: one line per cycle, any order), one
        // conversion to float per document; scores are non-negative.
        ap_uint<48> acc[16];
#pragma HLS array_partition variable=acc complete
        for (int j = 0; j < 16; j++) {
#pragma HLS unroll
            acc[j] = 0;
        }
        accumulate:
        for (int i = 0; i < L_doc; i++) {
#pragma HLS pipeline II=1
            auto line = doc_fifo.read();
            for (int j = 0; j < 16; j++) {
#pragma HLS unroll
                ap_uint<32> entry = line[j];
                ap_uint<16> token = entry(15, 0);
                ap_uint<64> word = query_bitmap[j][token >> 6];
                if (word[ap_uint<6>(token(5, 0))]) acc[j] += bm25p_half_to_fixed(entry(31, 16));
            }
        }
        tapa::vec_t<float, 16> scores;
        for (int j = 0; j < 16; j++) {
#pragma HLS unroll
            scores[j] = float(acc[j].to_uint64()) * (1.0f / 16777216.0f);  // exact scaling by 2^-24
        }
        score_fifo.write(scores);
    }
}

// Orderable key: higher score first, then lower document slot (0 = empty).
inline ap_uint<64> bm25p_key(float score, int slot) {
#pragma HLS inline
    ap_uint<32> bits = tapa::bit_cast<ap_uint<32>>(score);
    ap_uint<32> ord = bits[31] ? ap_uint<32>(~bits) : ap_uint<32>(bits | ap_uint<32>(0x80000000u));
    return (ap_uint<64>(ord) << 32) | ap_uint<64>(ap_uint<32>(~ap_uint<32>(slot)));
}

// Sorted (descending) insertion into keys[BM25P_TOP_K]: all slots compare in
// parallel and the ones below the insertion point shift down; one key per cycle.
inline void bm25p_insert(ap_uint<64> keys[BM25P_TOP_K], ap_uint<64> key) {
#pragma HLS inline
    bool gt[BM25P_TOP_K];
#pragma HLS array_partition variable=gt complete
    for (int s = 0; s < BM25P_TOP_K; ++s) {
#pragma HLS unroll
        gt[s] = key > keys[s];
    }
    for (int s = BM25P_TOP_K - 1; s >= 0; --s) {
#pragma HLS unroll
        if (gt[s]) keys[s] = (s == 0 || !gt[s - 1]) ? key : keys[s - 1];
    }
}

// One instance per channel: the channel's top-k over its 16 scores per
// super-batch (16 insertions, fewer cycles than scoring the super-batch takes),
// keyed by local slot 16 * sb + lane.
void bm25p_local_topk(const int L, tapa::istream<tapa::vec_t<float, 16>>& score_in, tapa::ostream<ap_uint<64>>& cand_out) {
    ap_uint<64> keys[BM25P_TOP_K];
#pragma HLS array_partition variable=keys complete
    for (int s = 0; s < BM25P_TOP_K; ++s) {
#pragma HLS unroll
        keys[s] = 0;
    }
    const int n = L / BM25P_SB * 16;
    tapa::vec_t<float, 16> line;
    for (int i = 0; i < n; ++i) {
#pragma HLS pipeline II=1
        if ((i & 15) == 0) line = score_in.read();
        bm25p_insert(keys, bm25p_key(line[i & 15], i));
    }
    for (int s = 0; s < BM25P_TOP_K; ++s) {
#pragma HLS pipeline II=1
        cand_out.write(keys[s]);
    }
}

// Global top-k over the channels' candidates: local slot l of channel c is
// document slot (l / 16) * BM25P_SB + 16 c + l % 16. Ids best first, -1 if empty.
void bm25p_merge_topk(tapa::istreams<ap_uint<64>, BM25P_CHANNELS>& cand_in,
                      tapa::ostream<tapa::vec_t<int, 16>>& topk_id_fifo) {
    ap_uint<64> keys[BM25P_TOP_K];
#pragma HLS array_partition variable=keys complete
    for (int s = 0; s < BM25P_TOP_K; ++s) {
#pragma HLS unroll
        keys[s] = 0;
    }
    for (int c = 0; c < BM25P_CHANNELS; ++c) {
        for (int s = 0; s < BM25P_TOP_K; ++s) {
#pragma HLS pipeline II=1
            const ap_uint<64> local = cand_in[c].read();
            const int l = int(ap_uint<32>(~ap_uint<32>(local(31, 0))));
            const int slot = (l >> 4) * BM25P_SB + c * 16 + (l & 15);
            const ap_uint<64> key = (ap_uint<64>(local(63, 32)) << 32) | ap_uint<64>(ap_uint<32>(~ap_uint<32>(slot)));
            if (local != 0) bm25p_insert(keys, key);
        }
    }
    for (int r = 0; r < (BM25P_TOP_K >> 4); ++r) {
#pragma HLS pipeline II=1
        tapa::vec_t<int, 16> ids;
        for (int j = 0; j < 16; ++j) {
#pragma HLS unroll
            const ap_uint<64> k = keys[r * 16 + j];
            ids[j] = k == 0 ? -1 : int(ap_uint<32>(~ap_uint<32>(k(31, 0))));
        }
        topk_id_fifo.write(ids);
    }
}

void bm25p_write_id(
    const int NUM_QUERY,
    tapa::async_mmap<tapa::vec_t<int, 16>>& topk_id_mem,
    tapa::istream<tapa::vec_t<int, 16>>& topk_id_fifo
) {
  const int total_writes = NUM_QUERY * (BM25P_TOP_K >> 4);
  for(int i_req = 0, i_resp = 0; i_resp < total_writes;){
      #pragma HLS pipeline II=1 style=stp
      if((i_req < total_writes) & !topk_id_fifo.empty() & !topk_id_mem.write_addr.full() & !topk_id_mem.write_data.full()){
          topk_id_mem.write_addr.try_write(i_req);
          tapa::vec_t<int, 16> tmp; topk_id_fifo.try_read(tmp);
          topk_id_mem.write_data.try_write(tmp);
          ++i_req;
      }
      bool success = false;
      auto resp = topk_id_mem.write_resp.read(success);
      if(success){
          i_resp += unsigned(resp)+1;
      }
  }
}


void bm25_pre_top(const int L, const int L_doc_total, tapa::mmap<ap_uint<512>> query_bitmap_mem,
                  tapa::mmap<int> inst_mem, tapa::mmaps<tapa::vec_t<ap_uint<32>, 16>, BM25P_CHANNELS> doc_mem,
                  tapa::mmap<tapa::vec_t<int, 16>> topk_id_mem) {
    tapa::streams<ap_uint<512>, BM25P_CHANNELS + 1> query_fifo("query_fifo");
    tapa::streams<int, BM25P_CHANNELS + 1> inst_fifo("inst_fifo");
    tapa::streams<tapa::vec_t<ap_uint<32>, 16>, BM25P_CHANNELS> doc_fifo("doc_fifo");
    tapa::streams<tapa::vec_t<float, 16>, BM25P_CHANNELS, 4> score_fifo("score_fifo");
    tapa::streams<ap_uint<64>, BM25P_CHANNELS, BM25P_TOP_K> cand_fifo("cand_fifo");
    tapa::stream<tapa::vec_t<int, 16>> topk_id_fifo("topk_id_fifo");

    tapa::task()
        .invoke<tapa::join>(bm25p_read_query, query_bitmap_mem, query_fifo)
        .invoke<tapa::join>(bm25p_read_inst, L, inst_mem, inst_fifo)
        .invoke<tapa::join, BM25P_CHANNELS>(bm25p_read_doc, L_doc_total, doc_mem, doc_fifo)
        .invoke<tapa::join, BM25P_CHANNELS>(bm25p_core, L, query_fifo, query_fifo, inst_fifo, inst_fifo, doc_fifo, score_fifo)
        .invoke<tapa::detach>(bm25p_drain_bitmap, query_fifo)
        .invoke<tapa::detach>(bm25p_drain_int, inst_fifo)
        .invoke<tapa::join, BM25P_CHANNELS>(bm25p_local_topk, L, score_fifo, cand_fifo)
        .invoke<tapa::join>(bm25p_merge_topk, cand_fifo, topk_id_fifo)
        .invoke<tapa::join>(bm25p_write_id, 1, topk_id_mem, topk_id_fifo);
}

#endif  // __INDEXER_BM25_PRE_H__
