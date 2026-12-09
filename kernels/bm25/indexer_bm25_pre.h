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
// bitmap and per-document accumulation (4 interleaved partial sums hide the
// floating-point adder latency, as in the manual kernel).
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
        float acc[4][16];
#pragma HLS array_partition variable=acc complete dim=0
        for (int i = 0; i < 4; i++) {
#pragma HLS unroll
            for (int j = 0; j < 16; j++) {
#pragma HLS unroll
                acc[i][j] = 0.0f;
            }
        }
        accumulate:
        for (int i = 0; i < L_doc; i++) {
#pragma HLS pipeline II=1
#pragma HLS dependence variable=acc inter distance=4 true
            auto line = doc_fifo.read();
            for (int j = 0; j < 16; j++) {
#pragma HLS unroll
                ap_uint<32> entry = line[j];
                ap_uint<16> token = entry(15, 0);
                ap_uint<64> word = query_bitmap[j][token >> 6];
                float partial = bm25p_half_to_float(entry(31, 16));
                acc[i % 4][j] += word[ap_uint<6>(token(5, 0))] ? partial : 0.0f;
            }
        }
        tapa::vec_t<float, 16> scores;
        for (int j = 0; j < 16; j++) {
#pragma HLS unroll
            scores[j] = (acc[0][j] + acc[1][j]) + (acc[2][j] + acc[3][j]);
        }
        score_fifo.write(scores);
    }
}

void bm25p_merge(tapa::istreams<tapa::vec_t<float, 16>, BM25P_CHANNELS>& score_in,
                 tapa::ostream<tapa::vec_t<float, 16>>& score_out) {
    for (;;) {
        for (int i = 0; i < BM25P_CHANNELS; i++) {
#pragma HLS pipeline II=1
            score_out.write(score_in[i].read());
        }
    }
}

// Top-k network and id write-back from the manual kernel (indexer_bm25.h).
void bm25p_topk(
    const int L,
    const int NUM_QUERY,
    tapa::istream<tapa::vec_t<float, 16>>& score_id_fifo,
    tapa::ostream<tapa::vec_t<int, 16>>& topk_id_fifo
) {
  for(int q = 0; q < NUM_QUERY; q++){
    ap_uint<64> topk_node[BM25P_TOP_K];
    #pragma HLS array_partition variable=topk_node complete
    int min_idx = 0;
    float min_score = 1e15f;
    for(int r = 0; r < (BM25P_TOP_K >> 4); r++){
        #pragma HLS pipeline II=1
        #pragma HLS dependence variable=min_score inter true
        #pragma HLS dependence variable=min_idx inter true
        auto score_id_pack = score_id_fifo.read();
        for(int i = 0; i < 16; i++){
            #pragma HLS unroll
            int idx = r*16 + i;
            ap_uint<64> score_id = ap_uint<64>((ap_uint<32>(idx), tapa::bit_cast<ap_uint<32>>(score_id_pack[i])));
            topk_node[r*16+i] = score_id;
        }
        // find min in 16 values
        // binary reduction
        float min_score_r[8];
        int min_idx_r[8];
        #pragma HLS array_partition variable=min_score_r complete
        #pragma HLS array_partition variable=min_idx_r complete
        for(int i = 0; i < 8; i++){
            #pragma HLS unroll
            if(score_id_pack[i*2] < score_id_pack[i*2+1]) {
                min_score_r[i] = score_id_pack[i*2];
                min_idx_r[i] = i*2;
            } else {
                min_score_r[i] = score_id_pack[i*2+1];
                min_idx_r[i] = i*2+1;
            }  
        }
        float min_score_r_2[4];
        int min_idx_r_2[4];
        #pragma HLS array_partition variable=min_score_r_2 complete
        #pragma HLS array_partition variable=min_idx_r_2 complete
        for(int i = 0; i < 4; i++){
            #pragma HLS unroll
            if(min_score_r[i*2] < min_score_r[i*2+1]) {
                min_score_r_2[i] = min_score_r[i*2];
                min_idx_r_2[i] = min_idx_r[i*2];
            } else {
                min_score_r_2[i] = min_score_r[i*2+1];
                min_idx_r_2[i] = min_idx_r[i*2+1];
            }
        }

        float min_score_r_3[2];
        int min_idx_r_3[2];
        #pragma HLS array_partition variable=min_score_r_3 complete
        #pragma HLS array_partition variable=min_idx_r_3 complete
        for(int i = 0; i < 2; i++){
            #pragma HLS unroll
            if(min_score_r_2[i*2] < min_score_r_2[i*2+1]) {
                min_score_r_3[i] = min_score_r_2[i*2];
                min_idx_r_3[i] = min_idx_r_2[i*2];
            } else {
                min_score_r_3[i] = min_score_r_2[i*2+1];
                min_idx_r_3[i] = min_idx_r_2[i*2+1];
            } 
        }

        float current_min_score = 0.0f;
        int current_min_idx = 0;
        if(min_score_r_3[0] < min_score_r_3[1]) {
            current_min_score = min_score_r_3[0];
            current_min_idx = min_idx_r_3[0];
        } else {
            current_min_score = min_score_r_3[1];
            current_min_idx = min_idx_r_3[1];
        }

        if(min_score > current_min_score) {
            min_score = current_min_score;
            min_idx = r*16 + current_min_idx;
        }
    }

    const int remain_len = (L >> 4) - (BM25P_TOP_K >> 4);
    
    for(int r = 0; r < remain_len; r++){
        auto score_id_pack = score_id_fifo.read();
        bool fast_check = false;
        for(int i = 0; i < 16; i++) {
            #pragma HLS unroll
            fast_check |= (score_id_pack[i] > min_score);
        }

        if(fast_check) {
            for(int i = 0; i < 16; i++){
                #pragma HLS pipeline off

                if(score_id_pack[i] > min_score) {
                    topk_node[min_idx] = ap_uint<64>((ap_uint<32>(r*16 + i + BM25P_TOP_K), tapa::bit_cast<ap_uint<32>>(score_id_pack[i])));
                    // binary reduction parallel min search
                    float min_score_b[64];
                    #pragma HLS array_partition variable=min_score_b complete
                    for(int i = 0; i < 64; i++){
                        #pragma HLS unroll
                        min_score_b[i] = tapa::bit_cast<float>(ap_uint<32>(topk_node[i](31, 0)));
                    }

                    float min_score_r[32];
                    int min_idx_r[32];
                    #pragma HLS array_partition variable=min_score_r complete
                    #pragma HLS array_partition variable=min_idx_r complete
                    for(int i = 0; i < 32; i++){
                        #pragma HLS unroll
                        if(min_score_b[i*2] < min_score_b[i*2+1]) {
                            min_score_r[i] = min_score_b[i*2];
                            min_idx_r[i] = i*2;
                        } else {
                            min_score_r[i] = min_score_b[i*2+1];
                            min_idx_r[i] = i*2+1;
                        }
                    }

                    float min_score_r_2[16];
                    int min_idx_r_2[16];
                    #pragma HLS array_partition variable=min_score_r_2 complete
                    #pragma HLS array_partition variable=min_idx_r_2 complete
                    for(int i = 0; i < 16; i++){
                        #pragma HLS unroll
                        if(min_score_r[i*2] < min_score_r[i*2+1]) {
                            min_score_r_2[i] = min_score_r[i*2];
                            min_idx_r_2[i] = min_idx_r[i*2];
                        } else {
                            min_score_r_2[i] = min_score_r[i*2+1];
                            min_idx_r_2[i] = min_idx_r[i*2+1];
                        }
                    }

                    float min_score_r_3[8];
                    int min_idx_r_3[8];
                    #pragma HLS array_partition variable=min_score_r_3 complete
                    #pragma HLS array_partition variable=min_idx_r_3 complete
                    for(int i = 0; i < 8; i++){
                        #pragma HLS unroll
                        if(min_score_r_2[i*2] < min_score_r_2[i*2+1]) {
                            min_score_r_3[i] = min_score_r_2[i*2];
                            min_idx_r_3[i] = min_idx_r_2[i*2];
                        } else {
                            min_score_r_3[i] = min_score_r_2[i*2+1];
                            min_idx_r_3[i] = min_idx_r_2[i*2+1];
                        }
                    }

                    float min_score_r_4[4];
                    int min_idx_r_4[4];
                    #pragma HLS array_partition variable=min_score_r_4 complete
                    #pragma HLS array_partition variable=min_idx_r_4 complete
                    for(int i = 0; i < 4; i++){
                        #pragma HLS unroll
                        if(min_score_r_3[i*2] < min_score_r_3[i*2+1]) {
                            min_score_r_4[i] = min_score_r_3[i*2];
                            min_idx_r_4[i] = min_idx_r_3[i*2];
                        } else {
                            min_score_r_4[i] = min_score_r_3[i*2+1];
                            min_idx_r_4[i] = min_idx_r_3[i*2+1];
                        }
                    }

                    float min_score_r_5[2];
                    int min_idx_r_5[2];
                    #pragma HLS array_partition variable=min_score_r_5 complete
                    #pragma HLS array_partition variable=min_idx_r_5 complete
                    for(int i = 0; i < 2; i++){
                        #pragma HLS unroll
                        if(min_score_r_4[i*2] < min_score_r_4[i*2+1]) {
                            min_score_r_5[i] = min_score_r_4[i*2];
                            min_idx_r_5[i] = min_idx_r_4[i*2];
                        } else {
                            min_score_r_5[i] = min_score_r_4[i*2+1];
                            min_idx_r_5[i] = min_idx_r_4[i*2+1];
                        }
                    }

                    if(min_score_r_5[0] < min_score_r_5[1]) {
                        min_score = min_score_r_5[0];
                        min_idx = min_idx_r_5[0];
                    } else {
                        min_score = min_score_r_5[1];
                        min_idx = min_idx_r_5[1];
                    }
                }
            }
        }
    }

    //write out topk ids
    for(int i = 0; i < (BM25P_TOP_K >> 4); i++){
        #pragma HLS pipeline II=1
        tapa::vec_t<int, 16> topk_id_pack;
        for(int j = 0; j < 16; j++){
            #pragma HLS unroll
            topk_id_pack[j] = ap_int<32>(topk_node[i*16+j](63, 32)).to_int();
        }
        topk_id_fifo.write(topk_id_pack);
    }
  } // end query loop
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
    tapa::stream<tapa::vec_t<float, 16>> score_merged("score_merged");
    tapa::stream<tapa::vec_t<int, 16>> topk_id_fifo("topk_id_fifo");

    tapa::task()
        .invoke<tapa::join>(bm25p_read_query, query_bitmap_mem, query_fifo)
        .invoke<tapa::join>(bm25p_read_inst, L, inst_mem, inst_fifo)
        .invoke<tapa::join, BM25P_CHANNELS>(bm25p_read_doc, L_doc_total, doc_mem, doc_fifo)
        .invoke<tapa::join, BM25P_CHANNELS>(bm25p_core, L, query_fifo, query_fifo, inst_fifo, inst_fifo, doc_fifo, score_fifo)
        .invoke<tapa::detach>(bm25p_drain_bitmap, query_fifo)
        .invoke<tapa::detach>(bm25p_drain_int, inst_fifo)
        .invoke<tapa::detach>(bm25p_merge, score_fifo, score_merged)
        .invoke<tapa::join>(bm25p_topk, L, 1, score_merged, topk_id_fifo)
        .invoke<tapa::join>(bm25p_write_id, 1, topk_id_mem, topk_id_fifo);
}

#endif  // __INDEXER_BM25_PRE_H__
