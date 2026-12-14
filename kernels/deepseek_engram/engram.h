#ifndef __ENGRAM_H__
#define __ENGRAM_H__

#include <tapa.h>
#include <ap_int.h>
#include <hls_math.h>
#include <vector>
#include <iostream>
#include <cmath>
#include <cstdint>
#include <limits>

// ============================================================================
// Constants
// ============================================================================
constexpr int BATCH_SIZE = 1;
constexpr int VOCAB_SIZE = 129280;
constexpr int ENGRAM_VOCAB_SIZE = VOCAB_SIZE * 5;
constexpr int primes_vocab_size[2][8] = {
    {646403, 646411, 646421, 646423, 646433, 646453, 646519, 646523},
    {646537, 646543, 646549, 646571, 646573, 646577, 646609, 646619}
};
constexpr int MAX_SEQ_LEN = 1024;
constexpr int NUM_GROUP = 4;           // hc_mult
constexpr int NUM_HEAD = 8;            // n_head_per_ngram
constexpr int MAX_NGRAM_SIZE = 3;      // 2-gram and 3-gram
constexpr int NUM_NGRAM = MAX_NGRAM_SIZE - 1; // 2 (bigram + trigram)
constexpr int TOTAL_HEADS = NUM_NGRAM * NUM_HEAD; // 16
constexpr int EMBED_DIM = 512 / NUM_HEAD;  // 64 per head
constexpr int EMBED_DIM_DIV_16 = EMBED_DIM / 16; // 4
constexpr int ENGRAM_HIDDEN = NUM_NGRAM * 512;    // 1024 (flat embedding)
constexpr int HIDDEN_DIM = 1024;       // backbone hidden_size

// KV projection constants
// Key: NUM_GROUP separate projections [ENGRAM_HIDDEN -> HIDDEN_DIM] each
// Value: 1 shared projection [ENGRAM_HIDDEN -> HIDDEN_DIM]
// Treat as a single large matrix: (NUM_GROUP + 1) * HIDDEN_DIM rows x ENGRAM_HIDDEN cols
constexpr int KV_PROJ_ROWS = (NUM_GROUP + 1) * HIDDEN_DIM; // 5120
constexpr int KV_PROJ_COLS = ENGRAM_HIDDEN;                  // 1024
constexpr int KV_PROJ_COLS_DIV_16 = KV_PROJ_COLS / 16;       // 64
constexpr int KV_PROJ_ROWS_DIV_16 = KV_PROJ_ROWS / 16;       // 320
constexpr int HIDDEN_DIM_DIV_16 = HIDDEN_DIM / 16;            // 64

// KV weight reading channels: 8 channels, each covers 2 embedding heads
// Weight slice per channel: [KV_PROJ_ROWS x (2*EMBED_DIM)] = [5120 x 128]
constexpr int KV_WEIGHT_CHANNELS = TOTAL_HEADS / 2;                              // 8
constexpr int KV_WEIGHT_COLS_PER_CHANNEL = EMBED_DIM * 2;                        // 128
constexpr int KV_WEIGHT_COLS_PER_CHANNEL_DIV_16 = KV_WEIGHT_COLS_PER_CHANNEL / 16; // 8
constexpr int KV_WEIGHT_VECS_PER_CHANNEL = KV_PROJ_ROWS * KV_WEIGHT_COLS_PER_CHANNEL_DIV_16; // 40960
constexpr int KV_WEIGHT_URAM_WORDS = KV_WEIGHT_VECS_PER_CHANNEL * 4;  // 163840

using vec16i_t = tapa::vec_t<int, 16>;
using vec16s_t = tapa::vec_t<ap_int<16>, 16>;
// Streams that cross dies (weights from the HBM readers, embeddings from the table readers)
// carry a quarter HBM word: 64 bits instead of 256 (the weights move once, the embeddings
// 8 words per TOK_PAR tokens; the 256-bit streams crowded the SLR crossings, congestion 7)
using vec4s_t = tapa::vec_t<ap_int<16>, 4>;
// Accumulator: 16×16 multiply = 32 bits, sum of 128 products = +7 bits (39),
// sum across 8 channels = +3 bits (42). Use ap_int<42> for full precision.
using vec16acc_t = tapa::vec_t<ap_int<42>, 16>;
// Tokens sharing each URAM weight read in kv_projection (HeteroLLM iteration 1: 4, was 2).
constexpr int TOK_PAR = 4;
// Packed accumulator: TOK_PAR tokens x 16 rows per chain transfer
using vec32acc_t = tapa::vec_t<ap_int<42>, 16 * TOK_PAR>;
// Reduction chain element: one row group (4 rows x TOK_PAR tokens, index tok * 4 + row),
// sent as the group completes (every 4 cycles): 672 bits instead of a 2688-bit row block.
using chain_t = tapa::vec_t<ap_int<42>, 4 * TOK_PAR>;
// Weight vectors per channel and HBM port: even vectors on port a, odd on port b.
constexpr int KV_WEIGHT_VECS_PER_PORT = KV_WEIGHT_VECS_PER_CHANNEL / 2;
// Table port h holds the table of head h (rows from 0) and of head h + 8 (rows from
// EMBED_HI_ROW_BASE, past the largest 2-gram modulus): 8 table ports, 29 ports in all
// (the U55C HBM subsystem takes at most 32).
constexpr int EMBED_HI_ROW_BASE = 646656;
static_assert(EMBED_HI_ROW_BASE >= 646523, "hi tables must start past every lo table");

// kv_projection's weight cache (40 URAMs) without a read crossbar. A token pass takes
// KV_STEPS steps t = 4 * row group + column pair; at step t, lane L = 8 * r + j (r: row in
// the group, j: 64-bit word of the column pair) reads one word. Lane L's words are in its
// own bank (KV_LANE_WORDS), except at the steps with t % 5 == L % 4: those KV_SHARED_PART
// words are in shared bank L / 4 at (L % 4) * KV_SHARED_PART + t / 5, which the bank's other
// three lanes do not read at that step. Each lane selects from two banks; the cyclic
// 40-bank cache it replaces had a 10:1 mux of every bank to 8 lanes (congestion level 7).
constexpr int KV_STEPS = KV_PROJ_ROWS_DIV_16 * 16;   // 5120
constexpr int KV_LANES = 32;
constexpr int KV_LANE_WORDS = KV_STEPS / 5 * 4;      // 4096: one URAM
constexpr int KV_SHARED = KV_LANES / 4;              // 8
constexpr int KV_SHARED_PART = KV_STEPS / 5;         // 1024 (4 lanes per shared URAM)
static_assert(KV_STEPS % 5 == 0 && KV_LANES * KV_LANE_WORDS + KV_SHARED * 4 * KV_SHARED_PART == KV_WEIGHT_URAM_WORDS,
              "every weight word has one place");

/// Lane bank address of step (t / 5, t % 5 = m) for a lane with L % 4 = k (m != k).
inline int kv_lane_addr(int q5, int m, int k) { return q5 * 4 + m - (m > k ? 1 : 0); }

// ============================================================================
// Read compressed token IDs from external memory
// ============================================================================
void read_token_ids(
    const int L,
    tapa::async_mmap<int>& token_id_mem,
    tapa::ostream<int>& token_id_fifo
) {
    for (int i_req = 0, i_resp = 0; i_resp < L;) {
        #pragma HLS pipeline II=1
        if ((i_req < L) & !token_id_mem.read_addr.full()) {
            token_id_mem.read_addr.try_write(i_req);
            ++i_req;
        }
        if (!token_id_mem.read_data.empty()) {
            int tmp;
            token_id_mem.read_data.try_read(tmp);
            token_id_fifo.write(tmp);
            ++i_resp;
        }
    }
}

// ============================================================================
// N-gram hash computation for 2-gram and 3-gram
//
// For each position t in [0, L):
//   shift_0 = token[t],  shift_1 = token[t-1] (or pad_id), shift_2 = token[t-2] (or pad_id)
//
//   For n=2 (bigram):
//     mix = (shift_0 * mult_0) XOR (shift_1 * mult_1)
//     For each head j in [0,8): hash = mix % vocab_sizes_2gram[j]
//
//   For n=3 (trigram):
//     mix = (shift_0 * mult_0) XOR (shift_1 * mult_1) XOR (shift_2 * mult_2)
//     For each head j in [0,8): hash = mix % vocab_sizes_3gram[j]
//
// Output: 16 hash IDs per token position (8 bigram + 8 trigram), packed into vec16i_t
// ============================================================================
void ngram_hash(
    const int L,
    const int pad_id,
    const ap_int<64> mult_0,
    const ap_int<64> mult_1,
    const ap_int<64> mult_2,
    tapa::istream<int>& token_id_fifo,
    tapa::ostream<vec16i_t>& ngram_id_fifo
) {
    ap_int<64> shift_0 = pad_id;
    ap_int<64> shift_1 = pad_id;
    ap_int<64> shift_2 = pad_id;

    for (int t = 0; t < L; t++) {
        #pragma HLS pipeline II=1
        const int token_val = token_id_fifo.read();
        shift_2 = shift_1;
        shift_1 = shift_0;
        shift_0 = token_val;

        // Use ap_uint<40>: token_id (≤17 bits) × multiplier (≤20 bits) ≤ 37 bits, fits in 40 bits
        // Unsigned since token values are non-negative; no correction needed
        ap_uint<40> mix_2gram = (ap_uint<40>)((shift_0 * mult_0) ^ (shift_1 * mult_1));
        ap_uint<40> mix_3gram = (ap_uint<40>)(mix_2gram ^ (shift_2 * mult_2));

        vec16i_t ngram_id_out;

        for (int j = 0; j < NUM_HEAD; j++) {
            #pragma HLS unroll
            ngram_id_out[j] = (int)(mix_2gram % (ap_uint<40>)primes_vocab_size[0][j]);
        }
        for (int j = 0; j < NUM_HEAD; j++) {
            #pragma HLS unroll
            ngram_id_out[j + NUM_HEAD] = (int)(mix_3gram % (ap_uint<40>)primes_vocab_size[1][j]);
        }
        ngram_id_fifo.write(ngram_id_out);
    }
}

// ============================================================================
// Dispatch 16 hash IDs per token to per-head FIFOs.
// Split into lo (heads 0..7) and hi (heads 8..15), each of size KV_WEIGHT_CHANNELS.
// This lets each KV projection channel h read from lo[h] and hi[h].
// ============================================================================
void dispatch_hash_ids(
    const int L,
    tapa::istream<vec16i_t>& ngram_id_fifo,
    tapa::ostreams<int, KV_WEIGHT_CHANNELS>& lo_head_id_fifos,
    tapa::ostreams<int, KV_WEIGHT_CHANNELS>& hi_head_id_fifos
) {
    for (int t = 0; t < L; t++) {
        #pragma HLS pipeline II=1
        vec16i_t ngram_ids = ngram_id_fifo.read();
        for (int h = 0; h < KV_WEIGHT_CHANNELS; h++) {
            #pragma HLS unroll
            lo_head_id_fifos[h].write(ngram_ids[h]);                                          // head h
            hi_head_id_fifos[h].write(ngram_ids[h + KV_WEIGHT_CHANNELS] + EMBED_HI_ROW_BASE); // head h+8
        }
    }
}

// ============================================================================
// Embedding rows of heads h and h + 8 from table port h: per token 4 lines of the
// lo row, then 4 of the hi row. Requests run ahead across tokens (one flat
// request/response loop), so the gather is pipelined rather than one HBM round
// trip per token.
// ============================================================================
void read_head_embed(
    const int L,
    tapa::istream<int>& lo_id_fifo,
    tapa::istream<int>& hi_id_fifo,
    tapa::async_mmap<vec16s_t>& embed_mem,
    tapa::ostream<vec4s_t>& lo_embed_fifo,
    tapa::ostream<vec4s_t>& hi_embed_fifo
) {
    // Requests run ahead; each 256-bit response leaves as four 64-bit quarters.
    const int total = L * 2 * EMBED_DIM_DIV_16;
    int row = 0;
    vec16s_t cur;
    int left = 0, i_resp = 0;  // quarters of cur still to send; responses taken
    bool cur_lo = true;
    for (int i_req = 0, sent = 0; sent < total * 4;) {
        #pragma HLS pipeline II=1
        if ((i_req < total) & !embed_mem.read_addr.full()) {
            const int j = i_req & (2 * EMBED_DIM_DIV_16 - 1);
            bool have = true;
            if (j == 0) have = lo_id_fifo.try_read(row);
            else if (j == EMBED_DIM_DIV_16) have = hi_id_fifo.try_read(row);
            if (have) {
                embed_mem.read_addr.try_write(row * EMBED_DIM_DIV_16 + (j & (EMBED_DIM_DIV_16 - 1)));
                ++i_req;
            }
        }
        if (left == 0) {
            if (!embed_mem.read_data.empty()) {
                embed_mem.read_data.try_read(cur);
                cur_lo = (i_resp & (2 * EMBED_DIM_DIV_16 - 1)) < EMBED_DIM_DIV_16;
                ++i_resp;
                left = 4;
            }
        } else {
            vec4s_t q;
            const int k0 = (4 - left) * 4;
            for (int k = 0; k < 4; k++) {
                #pragma HLS unroll
                q[k] = cur[k0 + k];
            }
            if (cur_lo) lo_embed_fifo.write(q);
            else hi_embed_fifo.write(q);
            --left;
            ++sent;
        }
    }
}

// ============================================================================
// Read KV projection weights for one channel from HBM (8 channels total)
//
// Streams the entire weight slice ONCE (not L times). The downstream
// kv_projection task caches the data into URAM and reuses it across all
// L tokens.
//
// Per-channel layout:
//   Each row: KV_WEIGHT_COLS_PER_CHANNEL_DIV_16 (8) vec_t<ap_int<16>,16>
//   Total: KV_WEIGHT_VECS_PER_CHANNEL = 5120 * 8 = 40960 vectors
// ============================================================================
void read_kv_proj_weights(
    const int load_w,
    tapa::async_mmap<vec16s_t>& kv_weight_mem,
    tapa::ostream<vec4s_t>& kv_proj_weight_fifo
) {
    if (!load_w) return;  // the weights are still in kv_projection's URAM from an earlier call
    vec16s_t cur;
    int left = 0;  // quarters of cur still to send
    for (int i_req = 0, sent = 0; sent < KV_WEIGHT_VECS_PER_PORT * 4;) {
        #pragma HLS pipeline II=1
        if ((i_req < KV_WEIGHT_VECS_PER_PORT) &
            !kv_weight_mem.read_addr.full()) {
            kv_weight_mem.read_addr.try_write(i_req);
            ++i_req;
        }
        if (left == 0) {
            if (!kv_weight_mem.read_data.empty()) {
                kv_weight_mem.read_data.try_read(cur);
                left = 4;
            }
        } else {
            vec4s_t q;
            const int k0 = (4 - left) * 4;
            for (int k = 0; k < 4; k++) {
                #pragma HLS unroll
                q[k] = cur[k0 + k];
            }
            kv_proj_weight_fifo.write(q);
            --left;
            ++sent;
        }
    }
}

// ============================================================================
// Seed the reduction chain with zero partial sums
//
// Writes KV_PROJ_ROWS_DIV_16 (320) zero vectors per token for L tokens.
// This feeds into the first kv_projection channel's prev_partial_fifo.
// ============================================================================
void seed_chain_zero(
    const int L,
    tapa::ostream<chain_t>& chain_out
) {
    chain_t zero;
    for (int k = 0; k < 4 * TOK_PAR; k++) {
        #pragma HLS unroll
        zero[k] = 0;
    }
    // One element per row group per TOK_PAR-token batch
    const int n = L / TOK_PAR * KV_PROJ_ROWS_DIV_16 * 4;
    for (int i = 0; i < n; i++) {
        #pragma HLS pipeline II=1
        chain_out.write(zero);
    }
}

// ============================================================================
// Per-channel KV projection with URAM weight caching and reduction chain
//
// Each step reads 4 rows x 8 words (32 lanes, see KV_STEPS) of one column pair and
// multiplies them with TOK_PAR tokens' embeddings: 512 MACs per cycle; the 4 column pairs
// of a row group are reduced and added to the chain as the group completes.
// load_w = 0: the weights are still in the URAMs from an earlier call (on the board,
// with the same bitstream loaded); the call skips the 20480-cycle weight load.
// ============================================================================
void kv_projection(
    const int L,
    const int load_w,
    tapa::istream<vec4s_t>& kv_proj_weight_fifo,
    tapa::istream<vec4s_t>& kv_proj_weight_fifo_b,
    tapa::istream<vec4s_t>& embed_fifo_lo,
    tapa::istream<vec4s_t>& embed_fifo_hi,
    tapa::istream<chain_t>& prev_partial_fifo,
    tapa::ostream<chain_t>& next_partial_fifo
) {
    // 64-bit words (4 int16); one URAM per bank
    ap_uint<64> lane_w[KV_LANES][KV_LANE_WORDS];
    #pragma HLS array_partition variable=lane_w complete dim=1
    #pragma HLS bind_storage variable=lane_w type=RAM_1P impl=URAM
    ap_uint<64> shared_w[KV_SHARED][4 * KV_SHARED_PART];
    #pragma HLS array_partition variable=shared_w complete dim=1
    #pragma HLS bind_storage variable=shared_w type=RAM_1P impl=URAM

    // -- Phase 1: load the weights, two vectors (8 words of one row and column pair) per
    // cycle: even vector 2i from port a, odd 2i+1 from port b. i = row * 4 + c.
    if (load_w) {
    load_w_loop: for (int i = 0; i < KV_WEIGHT_VECS_PER_PORT; i++) {
        #pragma HLS pipeline II=4
        #pragma HLS dependence variable=lane_w inter false
        #pragma HLS dependence variable=shared_w inter false
        // a vector arrives as four 64-bit quarters per port: one word (4 int16) each
        ap_uint<64> word[8];
        #pragma HLS array_partition variable=word complete
        for (int j = 0; j < 4; j++) {
            const vec4s_t qa = kv_proj_weight_fifo.read();
            const vec4s_t qb = kv_proj_weight_fifo_b.read();
            for (int k = 0; k < 4; k++) {
                #pragma HLS unroll
                word[j](k * 16 + 15, k * 16) = (ap_uint<16>)qa[k];
                word[4 + j](k * 16 + 15, k * 16) = (ap_uint<16>)qb[k];
            }
        }
        const int r = (i >> 2) & 3;                    // row in its group
        const int t = ((i >> 4) << 2) | (i & 3);       // step: row group * 4 + column pair
        const int q5 = t / 5, m = t - q5 * 5;
        for (int rr = 0; rr < 4; rr++) {
            #pragma HLS unroll
            if (rr == r) {
                for (int j = 0; j < 8; j++) {
                    #pragma HLS unroll
                    if (m != (j & 3)) lane_w[rr * 8 + j][kv_lane_addr(q5, m, j & 3)] = word[j];
                }
                if (m < 4) {  // lane rr * 8 + h * 4 + m's word goes to its shared bank
                    for (int h = 0; h < 2; h++) {
                        #pragma HLS unroll
                        shared_w[rr * 2 + h][m * KV_SHARED_PART + q5] = word[h * 4 + m];
                    }
                }
            }
        }
    }
    }

    // -- Embedding buffer for TOK_PAR tokens --
    ap_int<16> embed_buf[TOK_PAR][KV_WEIGHT_COLS_PER_CHANNEL];
    #pragma HLS array_partition variable=embed_buf complete dim=0

    ap_int<39> result[4 * TOK_PAR];  // this row group's sums, tok * 4 + row
    #pragma HLS array_partition variable=result complete

    // partial[tok][row][col_partial]: TOK_PAR tokens, 4 rows, 32 column partials
    ap_int<35> partial[TOK_PAR][4][32];
    #pragma HLS array_partition variable=partial complete dim=0

    // -- Phase 2: TOK_PAR tokens per traversal of the weights --
    loop_t: for (int t = 0; t < L; t += TOK_PAR) {
        #pragma HLS loop_tripcount min=1 max=256

        for (int tok = 0; tok < TOK_PAR; tok++) {
            for (int i = 0; i < EMBED_DIM / 4; i++) {
                #pragma HLS pipeline II=1
                vec4s_t v = embed_fifo_lo.read();
                for (int k = 0; k < 4; k++) {
                    #pragma HLS unroll
                    embed_buf[tok][i * 4 + k] = v[k];
                }
            }
            for (int i = 0; i < EMBED_DIM / 4; i++) {
                #pragma HLS pipeline II=1
                vec4s_t v = embed_fifo_hi.read();
                for (int k = 0; k < 4; k++) {
                    #pragma HLS unroll
                    embed_buf[tok][EMBED_DIM + i * 4 + k] = v[k];
                }
            }
        }

        // One pipelined loop over the steps i = (row block rb, row group g, column pair c);
        // m = i % 5 and q5 = i / 5 address the weight banks.
        int m = 0, q5 = 0;
        loop_rgc: for (int i = 0; i < KV_STEPS; i++) {
            #pragma HLS pipeline II=1
            #pragma HLS dependence variable=lane_w inter false
            #pragma HLS dependence variable=shared_w inter false
            const int c = i & 3;
            ap_uint<64> sh[KV_SHARED];
            #pragma HLS array_partition variable=sh complete
            for (int e = 0; e < KV_SHARED; e++) {
                #pragma HLS unroll
                sh[e] = shared_w[e][(m & 3) * KV_SHARED_PART + q5];  // m == 4: no lane takes it
            }
            ap_uint<64> wl[KV_LANES];
            #pragma HLS array_partition variable=wl complete
            for (int l = 0; l < KV_LANES; l++) {
                #pragma HLS unroll
                const ap_uint<64> own = lane_w[l][kv_lane_addr(q5, m, l & 3)];
                wl[l] = m == (l & 3) ? sh[l >> 2] : own;
            }

            for (int j = 0; j < 8; j++) {
                #pragma HLS unroll
                ap_uint<64> word0 = wl[j];
                ap_uint<64> word1 = wl[8 + j];
                ap_uint<64> word2 = wl[16 + j];
                ap_uint<64> word3 = wl[24 + j];
                for (int k = 0; k < 4; k++) {
                    #pragma HLS unroll
                    ap_int<16> w0 = (ap_int<16>)word0(k * 16 + 15, k * 16);
                    ap_int<16> w1 = (ap_int<16>)word1(k * 16 + 15, k * 16);
                    ap_int<16> w2 = (ap_int<16>)word2(k * 16 + 15, k * 16);
                    ap_int<16> w3 = (ap_int<16>)word3(k * 16 + 15, k * 16);
                    const int emb_idx = c * 32 + j * 4 + k;
                    for (int tok = 0; tok < TOK_PAR; tok++) {
                        #pragma HLS unroll
                        const ap_int<16> e = embed_buf[tok][emb_idx];
                        partial[tok][0][j * 4 + k] = (c == 0 ? ap_int<35>(0) : partial[tok][0][j * 4 + k]) + w0 * e;
                        partial[tok][1][j * 4 + k] = (c == 0 ? ap_int<35>(0) : partial[tok][1][j * 4 + k]) + w1 * e;
                        partial[tok][2][j * 4 + k] = (c == 0 ? ap_int<35>(0) : partial[tok][2][j * 4 + k]) + w2 * e;
                        partial[tok][3][j * 4 + k] = (c == 0 ? ap_int<35>(0) : partial[tok][3][j * 4 + k]) + w3 * e;
                    }
                }
            }
            if (m == 4) {
                m = 0;
                ++q5;
            } else {
                ++m;
            }

            if (c == 3) {
                // Binary reduction for every token, all 4 rows of the group
                for (int tok = 0; tok < TOK_PAR; tok++) {
                    #pragma HLS unroll
                    for (int row = 0; row < 4; row++) {
                        #pragma HLS unroll
                        ap_int<36> s1[16];
                        #pragma HLS array_partition variable=s1 complete
                        for (int k = 0; k < 16; k++) {
                            #pragma HLS unroll
                            s1[k] = partial[tok][row][k] + partial[tok][row][k + 16];
                        }
                        ap_int<37> s2[8];
                        #pragma HLS array_partition variable=s2 complete
                        for (int k = 0; k < 8; k++) {
                            #pragma HLS unroll
                            s2[k] = s1[k] + s1[k + 8];
                        }
                        ap_int<38> s3[4];
                        #pragma HLS array_partition variable=s3 complete
                        for (int k = 0; k < 4; k++) {
                            #pragma HLS unroll
                            s3[k] = s2[k] + s2[k + 4];
                        }
                        ap_int<39> s4[2];
                        #pragma HLS array_partition variable=s4 complete
                        for (int k = 0; k < 2; k++) {
                            #pragma HLS unroll
                            s4[k] = s3[k] + s3[k + 2];
                        }
                        result[tok * 4 + row] = (ap_int<39>)(s4[0] + s4[1]);
                    }
                }
                // Chain reduction for this row group: one 4-row x TOK_PAR element
                chain_t prev = prev_partial_fifo.read();
                chain_t out;
                for (int k = 0; k < 4 * TOK_PAR; k++) {
                    #pragma HLS unroll
                    out[k] = (ap_int<42>)result[k] + prev[k];
                }
                next_partial_fifo.write(out);
            }
        }
    }
}

// ============================================================================
// Convert ap_int<42> accumulator vectors to float before write-out.
// Separate task so the sitofp pipeline does not create II>1 in write_kv_output.
// ============================================================================
void acc_to_float(
    const int L,
    tapa::istream<chain_t>& acc_in,
    tapa::ostreams<tapa::vec_t<float, 16>, TOK_PAR>& float_out
) {
    // Row groups g = 0..3 of each row block fill rows 4g..4g+3 of every token's
    // line; the block's TOK_PAR lines go out after group 3.
    tapa::vec_t<float, 16> lines[TOK_PAR];
    #pragma HLS array_partition variable=lines complete dim=0
    const int total = L / TOK_PAR * KV_PROJ_ROWS_DIV_16 * 4;
    int g = 0;
    for (int i = 0; i < total; i++) {
        #pragma HLS pipeline II=1
        #pragma HLS loop_tripcount min=1280 max=327680
        const chain_t acc = acc_in.read();
        for (int tok = 0; tok < TOK_PAR; tok++) {
            #pragma HLS unroll
            for (int row = 0; row < 4; row++) {
                #pragma HLS unroll
                lines[tok][g * 4 + row] = (float)acc[tok * 4 + row];
            }
        }
        if (g == 3) {
            for (int tok = 0; tok < TOK_PAR; tok++) {
                #pragma HLS unroll
                float_out[tok].write(lines[tok]);
            }
        }
        g = (g + 1) & 3;
    }
}

// ============================================================================
// Write the K/V projections row-major ([n_out, 5120] floats, token t at line
// t * 320): one port, the real tokens only, so the output buffer is the
// stage's result as is (on the board a P2P buffer the GPU reads directly).
// Tokens arrive TOK_PAR at a time, one line of each per row block.
// ============================================================================
void write_kv_rows(
    const int L,
    const int n_out,
    tapa::istreams<tapa::vec_t<float, 16>, TOK_PAR>& kv_in,
    tapa::async_mmap<tapa::vec_t<float, 16>>& output_mem
) {
    const int total = L * KV_PROJ_ROWS_DIV_16;
    const int expected = n_out * KV_PROJ_ROWS_DIV_16;
    int i = 0, tok = 0, rb = 0, base = 0, acked = 0;
    while (i < total || acked < expected) {
        #pragma HLS pipeline II=1
        if (i < total) {
            const bool wr = base + tok < n_out;
            bool have = false;
            for (int k = 0; k < TOK_PAR; k++) {
                #pragma HLS unroll
                if (k == tok) have = !kv_in[k].empty();
            }
            if (have & (!wr | (!output_mem.write_addr.full() & !output_mem.write_data.full()))) {
                tapa::vec_t<float, 16> line;
                for (int k = 0; k < TOK_PAR; k++) {
                    #pragma HLS unroll
                    if (k == tok) kv_in[k].try_read(line);
                }
                if (wr) {
                    output_mem.write_addr.try_write((base + tok) * KV_PROJ_ROWS_DIV_16 + rb);
                    output_mem.write_data.try_write(line);
                }
                ++i;
                if (tok == TOK_PAR - 1) {
                    tok = 0;
                    if (rb == KV_PROJ_ROWS_DIV_16 - 1) {
                        rb = 0;
                        base += TOK_PAR;
                    } else {
                        ++rb;
                    }
                } else {
                    ++tok;
                }
            }
        }
        bool success = false;
        auto resp = output_mem.write_resp.read(success);
        if (success) acked += (unsigned)(resp) + 1;
    }
}

// ============================================================================
// Top-level FPGA kernel: engram_fpga_top
//
// Pipeline:
//   token IDs -> n-gram hash -> dispatch (lo/hi split) ->
//     8 lo embed lookups  +  8 hi embed lookups
//     8 KV weight channel reads
//   -> seed zeros -> 8 kv_projection channels (systolic reduction chain)
//   -> write final KV output
//
// The KV weight matrix [5120 x 1024] is split column-wise across 8 channels.
// Channel h covers columns [h*128, (h+1)*128), pairing embedding heads 2h & 2h+1.
// Reduction chain: zeros -> proj[0] -> proj[1] -> ... -> proj[7] -> output
//
// Memory layout:
//   token_id_mem:          L ints
//   embed_mem_lo[0..7]:    embedding tables for heads 0..7
//   embed_mem_hi[0..7]:    embedding tables for heads 8..15
//   kv_weight_mem[0..7]:   KV weight slices [5120 x 128] per channel
//   kv_weight_mem_b[0..7]: odd weight vectors (kv_weight_mem: even)
//   output_mem: n_out * KV_PROJ_ROWS_DIV_16 vec_t<float,16>, row-major (token t at line t * 320)
// ============================================================================
void engram_fpga_top(
    const int L,
    const int n_out,
    const int pad_id,
    const ap_int<64> mult_0,
    const ap_int<64> mult_1,
    const ap_int<64> mult_2,
    const int load_w,  // 0: the projection weights are still on chip from an earlier call
    tapa::mmap<int> token_id_mem,
    tapa::mmaps<vec16s_t, KV_WEIGHT_CHANNELS> embed_mem,
    tapa::mmaps<vec16s_t, KV_WEIGHT_CHANNELS> kv_weight_mem,
    tapa::mmaps<vec16s_t, KV_WEIGHT_CHANNELS> kv_weight_mem_b,
    tapa::mmap<tapa::vec_t<float, 16>> output_mem
) {
    // ── Hash pipeline streams ──
    tapa::stream<int>      token_id_fifo("token_id_fifo");
    tapa::stream<vec16i_t> ngram_id_fifo("ngram_id_fifo");

    // ── Per-channel head ID dispatch (lo = heads 0..7, hi = heads 8..15) ──
    tapa::streams<int, KV_WEIGHT_CHANNELS> lo_head_id_fifos("lo_head_id_fifos");
    tapa::streams<int, KV_WEIGHT_CHANNELS> hi_head_id_fifos("hi_head_id_fifos");

    // ── Per-channel embedding streams (int16) ──
    tapa::streams<vec4s_t, KV_WEIGHT_CHANNELS>
        head_embed_lo("head_embed_lo");
    tapa::streams<vec4s_t, KV_WEIGHT_CHANNELS>
        head_embed_hi("head_embed_hi");

    // ── Per-channel KV weight streams (int16, streamed once for URAM caching) ──
    tapa::streams<vec4s_t, KV_WEIGHT_CHANNELS>
        kv_weight_fifos("kv_weight_fifos");
    tapa::streams<vec4s_t, KV_WEIGHT_CHANNELS>
        kv_weight_fifos_b("kv_weight_fifos_b");

    // ── Reduction chain: KV_WEIGHT_CHANNELS + 1 links (int42 accumulator) ──
    // kv_chain[0]                  ← seed_chain_zero (zeros)
    // kv_chain[h+1]                ← kv_projection instance h
    // kv_chain[KV_WEIGHT_CHANNELS] → acc_to_float → write_kv_output
    tapa::streams<chain_t, KV_WEIGHT_CHANNELS + 1>
        kv_chain("kv_chain");

    // ── Float streams: acc_to_float→[2]→write_kv_output (2 channels) ──
    tapa::streams<tapa::vec_t<float, 16>, TOK_PAR> kv_float_tok("kv_float_tok");
    tapa::task()
        // Stage 1: Read token IDs
        .invoke<tapa::join>(
            read_token_ids, L, token_id_mem, token_id_fifo
        )
        // Stage 2: Compute n-gram hashes
        .invoke<tapa::join>(
            ngram_hash, L, pad_id, mult_0, mult_1, mult_2,
            token_id_fifo, ngram_id_fifo
        )
        // Stage 3: Dispatch — lo (heads 0..7) and hi (heads 8..15)
        .invoke<tapa::join>(
            dispatch_hash_ids, L, ngram_id_fifo,
            lo_head_id_fifos, hi_head_id_fifos
        )
        // Stage 4: 8 embedding gathers, heads h and h + 8 from table port h
        .invoke<tapa::join, KV_WEIGHT_CHANNELS>(
            read_head_embed, L,
            lo_head_id_fifos, hi_head_id_fifos, embed_mem, head_embed_lo, head_embed_hi
        )
        // Stage 5: 8 KV weight channel reads (streamed once; cached in URAM by kv_projection)
        .invoke<tapa::join, KV_WEIGHT_CHANNELS>(
            read_kv_proj_weights, load_w, kv_weight_mem, kv_weight_fifos
        )
        .invoke<tapa::join, KV_WEIGHT_CHANNELS>(
            read_kv_proj_weights, load_w, kv_weight_mem_b, kv_weight_fifos_b
        )
        // Stage 6: Seed the reduction chain with zeros
        .invoke<tapa::join>(
            seed_chain_zero, L, kv_chain
        )
        // Stage 7: 8 kv_projection channels — systolic reduction chain
        // Instance h reads: kv_weight_fifos[h], head_embed_lo[h], head_embed_hi[h], kv_chain[h]
        // Instance h writes: kv_chain[h+1]
        .invoke<tapa::join, KV_WEIGHT_CHANNELS>(
            kv_projection, L, load_w,
            kv_weight_fifos, kv_weight_fifos_b, head_embed_lo, head_embed_hi,
            kv_chain, kv_chain
        )
        // Stage 8a: Convert ap_int<42> accumulator chain to float (TOK_PAR token streams)
        .invoke<tapa::join>(
            acc_to_float, L, kv_chain, kv_float_tok
        )
        // Stage 9: Write final KV output to HBM (TOK_PAR channels: token t -> t % TOK_PAR)
        .invoke<tapa::join>(
            write_kv_rows, L, n_out, kv_float_tok, output_mem
        );
}

#endif // __ENGRAM_H__
