#ifndef __INDEXER_HL8_H__
#define __INDEXER_HL8_H__
// HeteroLLM DSA lightning indexer, int8 variant (precision=int8 in library/dsa.h), with an exact
// top-K, on the U55C:
//   k8_t = k16_t >> s_t, q8_h = q16_h >> sq_h   (power-of-two scale per vector, set on the host,
//                                                 which also packs the query's head pairs)
//   acc_t = sum_h W_h * max(q8_h . k8_t, 0)       (exact int64; W_h = round(w_h 2^(sq_h + F)))
//   score_t = ldexp(float(acc_t), s_t)            (the definition's ldexp(., s_t - F): same order)
//   ids = top-K of score, ties to the lower token id, in token order
//
// Keys: channel c holds tokens t = D8_KCH i + c (L_pad = L rounded up to a multiple of D8_KCH,
// padding keys are scored and never selected), 2 lines of 64 int8 each; the shifts s_t (one
// byte per token, token order, 64 per line) go straight to the score stage.
// Each channel has 4 head groups of 16 heads. Per cycle a group multiplies 32 key dims by its
// 16 heads with 256 DSPs: each DSP computes two heads' products, the query values of a head
// pair packed D8_PACK bits apart against one int8 key element, and the two sums are separated
// every 8 dims (|sum| < 2^17 below the packing offset). One key per 4 cycles per channel; the
// 4 channels together 1 key per cycle (6 did not route without RapidStream). Scores leave two per cycle into a 32-lane radix top-K
// (4 passes of 8-bit digit histograms, the first built as the scores arrive, then a selection pass).
#include <tapa.h>
#include <ap_int.h>
#include <cstdint>

constexpr int D8_HEADS = 64;
constexpr int D8_DIM = 128;
constexpr int D8_TOP_K = 2048;
#ifndef D8_KCH_N
#define D8_KCH_N 4  // -DD8_KCH_N=2: half the MAC engines, for a higher clock (kernel and host alike)
#endif
constexpr int D8_KCH = D8_KCH_N;                      // key channels (HBM ports)
constexpr int D8_LANES = 64;                         // int8 per 512-bit line
constexpr int D8_KEY_LINES = D8_DIM / D8_LANES;      // 2 lines per key
constexpr int D8_HG = 4;                             // head groups per channel
constexpr int D8_GH = D8_HEADS / D8_HG;              // 16 heads per group
constexpr int D8_DPC = 32;                           // key dims per cycle
constexpr int D8_STEPS = D8_DIM / D8_DPC;            // 4 cycles per key per group
constexpr int D8_PACK = 19;                          // bit offset of a head pair's even head
constexpr int D8_MAX_L = 1 << 19;                    // 512K scores on chip
constexpr int D8_SLANES = 32;                        // scores per cycle in the top-k passes
constexpr int D8_QLINES = D8_GH / 2 * D8_DIM / 16;   // packed query lines per head group (64)

using d8_line = tapa::vec_t<ap_int<8>, D8_LANES>;    // keys
using d8_qline = tapa::vec_t<ap_int<32>, 16>;        // packed query: (q[2p][d] << D8_PACK) + q[2p+1][d]
using d8_wline = tapa::vec_t<ap_int<32>, 16>;        // fixed-point head weights, one group per line
using d8_sline = tapa::vec_t<ap_uint<8>, D8_LANES>;  // key shifts, token order
using d8_dots = tapa::vec_t<ap_int<24>, D8_GH>;      // a key's int8 dot products with a group's heads
using d8_pair = tapa::vec_t<float, 2>;               // two scores, token order
using d8_ids = tapa::vec_t<int, 16>;
static_assert(D8_STEPS % 2 == 0 && D8_DPC * 2 == D8_LANES, "a key line feeds two steps");

inline ap_uint<32> d8_key(float s) {  // order-preserving unsigned key of a float
#pragma HLS inline
    const ap_uint<32> b = tapa::bit_cast<ap_uint<32>>(s);
    return b[31] ? ap_uint<32>(~b) : ap_uint<32>(b | ap_uint<32>(0x80000000u));
}

template <typename T>
void d8_read(const int n, tapa::async_mmap<T>& mem, tapa::ostream<T>& out) {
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

template <typename T, int N>
void d8_read_bcast(const int n, tapa::async_mmap<T>& mem, tapa::ostreams<T, N>& out) {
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
            for (int c = 0; c < N; ++c) {
#pragma HLS unroll
                out[c].write(tmp);
            }
            ++i_resp;
        }
    }
}

// The packed query (head groups in order, D8_QLINES lines each: pair p's dims 16 k .. 16 k + 15 in
// line 8 p + k) and head weights (D8_HG lines) to every channel.
void d8_read_q(tapa::async_mmap<d8_qline>& q_mem, tapa::ostreams<d8_qline, D8_KCH>& q_out) {
    d8_read_bcast<d8_qline, D8_KCH>(D8_HG * D8_QLINES, q_mem, q_out);
}
void d8_read_w(tapa::async_mmap<d8_wline>& w_mem, tapa::ostreams<d8_wline, D8_KCH>& w_out) {
    d8_read_bcast<d8_wline, D8_KCH>(D8_HG, w_mem, w_out);
}
void d8_read_keys(const int L_pad, tapa::async_mmap<d8_line>& key_mem, tapa::ostream<d8_line>& out) {
    d8_read<d8_line>(L_pad / D8_KCH * D8_KEY_LINES, key_mem, out);
}
void d8_read_shift(const int L_pad, tapa::async_mmap<d8_sline>& s_mem, tapa::ostream<d8_sline>& out) {
    d8_read<d8_sline>((L_pad + D8_LANES - 1) / D8_LANES, s_mem, out);
}

// ---- one key channel: its keys against all heads, as 4 head groups.

void d8_qw_fan(tapa::istream<d8_qline>& q_in, tapa::istream<d8_wline>& w_in, tapa::ostreams<d8_qline, D8_HG>& q_out,
               tapa::ostreams<d8_wline, D8_HG>& w_out) {
    for (int i = 0; i < D8_HG * D8_QLINES; ++i) {
#pragma HLS pipeline II=1
        const d8_qline l = q_in.read();
        const int g = i / D8_QLINES;
        for (int k = 0; k < D8_HG; ++k) {
#pragma HLS unroll
            if (k == g) q_out[k].write(l);
        }
    }
    for (int g = 0; g < D8_HG; ++g) {
#pragma HLS pipeline II=1
        const d8_wline l = w_in.read();
        for (int k = 0; k < D8_HG; ++k) {
#pragma HLS unroll
            if (k == g) w_out[k].write(l);
        }
    }
}

void d8_key_fan(const int L_pad, tapa::istream<d8_line>& in, tapa::ostreams<d8_line, D8_HG>& out) {
    for (int i = 0; i < L_pad / D8_KCH * D8_KEY_LINES; ++i) {
#pragma HLS pipeline II=1
        const d8_line l = in.read();
        for (int g = 0; g < D8_HG; ++g) {
#pragma HLS unroll
            out[g].write(l);
        }
    }
}

// One per head group: exact int8 dot products of its 16 heads with each key, 512 MACs per
// cycle on 256 DSPs (two heads per DSP), D8_STEPS cycles per key.
void d8_mac(const int L_pad, tapa::istream<d8_qline>& q_in, tapa::istream<d8_line>& key_in,
            tapa::ostream<d8_dots>& dots_out) {
#pragma HLS expression_balance off
#ifdef D8_QRING
    // -DD8_QRING: head pair p's packed query ((q[2p] << D8_PACK) + q[2p + 1], packed by the host)
    // rotates through a register ring per multiplier: entry 0 holds the current step's operand and
    // the ring turns once per step. The query shifts in during the main loop's first D8_QLINES
    // iterations (one pipeline, so each ring register has one owner: a separate load loop made
    // HLS duplicate the 2048 rings at the loop boundary, congestion level 7).
    ap_int<27> qr[D8_GH / 2][D8_DPC][D8_STEPS];
#pragma HLS array_partition variable=qr complete dim=0
#else
    ap_int<27> qp[D8_GH / 2][D8_DIM];  // head pair p: (q[2p] << D8_PACK) + q[2p + 1], packed by the host
#pragma HLS array_partition variable=qp complete dim=1
#pragma HLS array_partition variable=qp cyclic factor=32 dim=2
#pragma HLS bind_storage variable=qp type=ram_1p impl=lutram
    // Line 8 p + k holds pair p's dims 16 k + l in lane l: bank (d % 32) is always written from
    // lane d % 16 (only write enables are decoded).
    for (int i = 0; i < D8_QLINES; ++i) {
#pragma HLS pipeline II=1
        const d8_qline l = q_in.read();
        const int p = i / 8, k = i % 8;
        for (int j = 0; j < 16; ++j) {
#pragma HLS unroll
            qp[p][k * 16 + j] = ap_int<27>(l[j]);
        }
    }
#endif
    const int n_keys = L_pad / D8_KCH;
    d8_dots dot;
    ap_int<8> upper[D8_DPC];  // a key line's upper half, for the step after it arrives
#pragma HLS array_partition variable=upper complete
    // The multipliers take the key elements selected in the previous iteration, from registers:
    // the even/odd step select fanned out to every DSP's B input and capped the clock at 105 MHz.
    ap_int<8> kvr[D8_DPC];
#pragma HLS array_partition variable=kvr complete
    int stepr = 0;
#ifdef D8_QRING
    for (int i = -D8_QLINES; i <= n_keys * D8_STEPS; ++i) {
#pragma HLS pipeline II=1
        if (i < 0) {
            // Line 8 p + 2 s + h holds pair p's dims 32 s + 16 h + l in lane l: it shifts into the
            // rings of positions 16 h + l, so entry s of ring (p, pos) ends up with dim 32 s + pos.
            const d8_qline l = q_in.read();
            const int li = i + D8_QLINES, lp = li / 8, lh = li % 2;
            for (int pp = 0; pp < D8_GH / 2; ++pp) {
#pragma HLS unroll
                for (int pos = 0; pos < D8_DPC; ++pos) {
#pragma HLS unroll
                    if (pp == lp && pos / 16 == lh) {
                        for (int e = 0; e + 1 < D8_STEPS; ++e) qr[pp][pos][e] = qr[pp][pos][e + 1];
                        qr[pp][pos][D8_STEPS - 1] = ap_int<27>(l[pos % 16]);
                    }
                }
            }
        } else {
#else
    for (int i = 0; i <= n_keys * D8_STEPS; ++i) {
#pragma HLS pipeline II=1
#endif
        if (i > 0) {
#ifndef D8_QRING
            const int d0 = stepr * D8_DPC;
#endif
            for (int p = 0; p < D8_GH / 2; ++p) {
#pragma HLS unroll
                ap_int<24> even_sum = 0, odd_sum = 0;
                for (int g = 0; g < D8_DPC / 8; ++g) {
#pragma HLS unroll
                    // 8 packed products, accumulated as a chain of DSP multiply-adds (cascade, no
                    // fabric adders): odd head's sum in bits [18:0], even head's above.
                    ap_int<38> s = 0;
                    for (int j = 0; j < 8; ++j) {
#pragma HLS unroll
#ifdef D8_QRING
                        s = s + qr[p][g * 8 + j][0] * kvr[g * 8 + j];
#else
                        const int d = d0 + g * 8 + j;
                        s = s + qp[p][d] * kvr[g * 8 + j];
#endif
                    }
                    const ap_int<D8_PACK> odd = s(D8_PACK - 1, 0);  // sign-extended low field
                    const ap_int<38> ev = (s - ap_int<38>(odd)) >> D8_PACK;
                    even_sum += ap_int<24>(ev);
                    odd_sum += ap_int<24>(odd);
                }
                dot[2 * p] = (stepr == 0 ? ap_int<24>(0) : dot[2 * p]) + even_sum;
                dot[2 * p + 1] = (stepr == 0 ? ap_int<24>(0) : dot[2 * p + 1]) + odd_sum;
            }
            if (stepr == D8_STEPS - 1) dots_out.write(dot);
#ifdef D8_QRING
            for (int p = 0; p < D8_GH / 2; ++p) {  // the next step's operands
#pragma HLS unroll
                for (int pos = 0; pos < D8_DPC; ++pos) {
#pragma HLS unroll
                    const ap_int<27> t = qr[p][pos][0];
                    for (int e = 0; e + 1 < D8_STEPS; ++e) qr[p][pos][e] = qr[p][pos][e + 1];
                    qr[p][pos][D8_STEPS - 1] = t;
                }
            }
#endif
        }
        if (i < n_keys * D8_STEPS) {
            // This step's 32 key elements: the lower half of a new line, or the latched upper half
            // (selecting between two halves of one line compiled into a 512-bit shifter per lane).
            const int step = i % D8_STEPS;
            if (step % 2 == 0) {
                const d8_line line = key_in.read();
                for (int j = 0; j < D8_DPC; ++j) {
#pragma HLS unroll
                    kvr[j] = line[j];
                    upper[j] = line[D8_DPC + j];
                }
            } else {
                for (int j = 0; j < D8_DPC; ++j) {
#pragma HLS unroll
                    kvr[j] = upper[j];
                }
            }
            stepr = step;
        }
#ifdef D8_QRING
        }
#endif
    }
}

// One per head group, chained: sum_out = sum_in + sum_h W_h max(dot_h, 0) over the group's
// 16 heads (exact int64), one key every D8_STEPS cycles (shared multipliers).
void d8_hsum(const int L_pad, tapa::istream<d8_wline>& w_in, tapa::istream<d8_dots>& dots_in,
             tapa::istream<ap_int<64>>& sum_in, tapa::ostream<ap_int<64>>& sum_out) {
    ap_int<32> W[D8_GH];
#pragma HLS array_partition variable=W complete
    const d8_wline wl = w_in.read();
    for (int h = 0; h < D8_GH; ++h) {
#pragma HLS unroll
        W[h] = wl[h];
    }
    for (int n = 0; n < L_pad / D8_KCH; ++n) {
#pragma HLS pipeline II=D8_STEPS
        const d8_dots d = dots_in.read();
        ap_int<64> total = sum_in.read();
        for (int h = 0; h < D8_GH; ++h) {
#pragma HLS unroll
            const ap_int<24> v = d[h] > 0 ? d[h] : ap_int<24>(0);
            total += ap_int<64>(W[h]) * v;
        }
        sum_out.write(total);
    }
}

void d8_seed(const int L_pad, tapa::ostream<ap_int<64>>& out) {
    for (int n = 0; n < L_pad / D8_KCH; ++n) {
#pragma HLS pipeline II=1
        out.write(0);
    }
}

void d8_forward(const int L_pad, tapa::istream<ap_int<64>>& in, tapa::ostream<ap_int<64>>& out) {
    for (int n = 0; n < L_pad / D8_KCH; ++n) {
#pragma HLS pipeline II=1
        out.write(in.read());
    }
}

void d8_channel(const int L_pad, tapa::istream<d8_qline>& q_in, tapa::istream<d8_wline>& w_in,
                tapa::istream<d8_line>& key_in, tapa::ostream<ap_int<64>>& acc_out) {
    tapa::streams<d8_qline, D8_HG> q_g("q_g");
    tapa::streams<d8_wline, D8_HG> w_g("w_g");
    tapa::streams<d8_line, D8_HG, 8> key_g("key_g");
    tapa::streams<d8_dots, D8_HG, 2> dots_g("dots_g");
    tapa::streams<ap_int<64>, D8_HG + 1, 8> chain("chain");
    tapa::task()
        .invoke<tapa::join>(d8_qw_fan, q_in, w_in, q_g, w_g)
        .invoke<tapa::join>(d8_key_fan, L_pad, key_in, key_g)
        .invoke<tapa::join, D8_HG>(d8_mac, L_pad, q_g, key_g, dots_g)
        .invoke<tapa::join>(d8_seed, L_pad, chain)
        .invoke<tapa::join, D8_HG>(d8_hsum, L_pad, w_g, dots_g, chain, chain)
        .invoke<tapa::join>(d8_forward, L_pad, chain, acc_out);
}

// float(acc) * 2^s: the exponent field moves by s (acc != 0; |acc| < 2^58, no overflow).
inline float d8_scale(ap_int<64> acc, ap_uint<8> s) {
#pragma HLS inline
    const float f = static_cast<float>(acc.to_int64());
    if (acc == 0) return f;
    ap_uint<32> b = tapa::bit_cast<ap_uint<32>>(f);
    b(30, 23) = b(30, 23) + s;
    return tapa::bit_cast<float>(b);
}

// Scores in token order, two per cycle: tokens 2i and 2i + 1 come from channels 2i % 6 and
// 2i % 6 + 1.
void d8_score(const int L_pad, tapa::istreams<ap_int<64>, D8_KCH>& acc_in, tapa::istream<d8_sline>& shift_in,
              tapa::ostream<d8_pair>& out) {
    d8_sline sl;
    int c0 = 0;
    for (int i = 0; i < L_pad / 2; ++i) {
#pragma HLS pipeline II=1
        const int t = 2 * i;
        if (t % D8_LANES == 0) sl = shift_in.read();
        ap_int<64> a0 = 0, a1 = 0;
        for (int c = 0; c < D8_KCH; c += 2) {
#pragma HLS unroll
            if (c == c0) {
                a0 = acc_in[c].read();
                a1 = acc_in[c + 1].read();
            }
        }
        d8_pair o;
        o[0] = d8_scale(a0, sl[t % D8_LANES]);
        o[1] = d8_scale(a1, sl[(t + 1) % D8_LANES]);
        out.write(o);
        c0 = c0 == D8_KCH - 2 ? 0 : c0 + 2;
    }
}

static_assert(D8_SLANES == 32 && D8_KCH % 2 == 0, "lane masks are 32 bits; scores arrive in pairs");
using d8_lanes = ap_uint<D8_SLANES>;
using d8_count = ap_uint<6>;
inline d8_count d8_popcount(d8_lanes m) {
#pragma HLS inline
    d8_count c = 0;
    for (int j = 0; j < D8_SLANES; ++j) {
#pragma HLS unroll
        c += m[j];
    }
    return c;
}

// Histogram of digit `shift` over the stored keys whose higher digits equal `prefix`.
void d8_hist(const int L, const int lines, const int shift, const ap_uint<32> prefix,
             ap_uint<32> keys[D8_MAX_L / D8_SLANES][D8_SLANES], ap_uint<21> hist[4][D8_SLANES][256]) {
#pragma HLS inline off
    for (int b = 0; b < 256; ++b) {
#pragma HLS pipeline II=1
        for (int c = 0; c < 4; ++c)
            for (int j = 0; j < D8_SLANES; ++j) {
#pragma HLS unroll
                hist[c][j][b] = 0;
            }
    }
    for (int i = 0; i < lines; ++i) {
#pragma HLS pipeline II=1
#pragma HLS dependence variable=hist inter false
        for (int j = 0; j < D8_SLANES; ++j) {
#pragma HLS unroll
            const ap_uint<32> k = keys[i][j];
            const bool live = i * D8_SLANES + j < L && (k >> (shift + 8)) == prefix;
            if (live) hist[i % 4][j][k(shift + 7, shift)]++;
        }
    }
}

void d8_topk(const int L, const int L_pad, tapa::istream<d8_pair>& score_in, tapa::ostream<d8_ids>& ids_out) {
    static ap_uint<32> keys[D8_MAX_L / D8_SLANES][D8_SLANES];
#pragma HLS array_partition variable=keys complete dim=2
#pragma HLS bind_storage variable=keys type=ram_2p impl=uram
    const int lines = (L + D8_SLANES - 1) / D8_SLANES;
    ap_uint<21> hist[4][D8_SLANES][256];
#pragma HLS array_partition variable=hist complete dim=1
#pragma HLS array_partition variable=hist complete dim=2
    for (int b = 0; b < 256; ++b) {
#pragma HLS pipeline II=1
        for (int c = 0; c < 4; ++c)
            for (int j = 0; j < D8_SLANES; ++j) {
#pragma HLS unroll
                hist[c][j][b] = 0;
            }
    }
    // Store the keys, two per cycle (distinct lanes), and build the top digit's histogram as
    // they arrive; copy (c, j) is updated once every 2 x 4 cycles.
    for (int i = 0; i < L_pad / 2; ++i) {
#pragma HLS pipeline II=1
#pragma HLS dependence variable=hist inter false
#pragma HLS dependence variable=keys inter false
        const d8_pair p = score_in.read();
        for (int e = 0; e < 2; ++e) {
#pragma HLS unroll
            const int t = 2 * i + e;
            const ap_uint<32> k = d8_key(p[e]);
            if (t < lines * D8_SLANES) keys[t / D8_SLANES][t % D8_SLANES] = t < L ? k : ap_uint<32>(0);
            if (t < L) hist[(t / D8_SLANES) % 4][t % D8_SLANES][k(31, 24)]++;
        }
    }
    ap_uint<32> prefix = 0;
    int need = D8_TOP_K < L ? D8_TOP_K : L;
    for (int pass = 0; pass < 4; ++pass) {
        const int shift = 24 - 8 * pass;
        if (pass > 0) d8_hist(L, lines, shift, prefix, keys, hist);
        int above = 0;
        ap_uint<8> digit = 0;
        bool found = false;
        for (int b = 255; b >= 0; --b) {
#pragma HLS pipeline II=1
            int count = 0;
            for (int c = 0; c < 4; ++c)
                for (int j = 0; j < D8_SLANES; ++j) {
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
    // prefix = the K-th largest key; `need` keys equal to it are taken, lowest ids first.
    int ids_buf[D8_SLANES][D8_TOP_K / D8_SLANES];
#pragma HLS array_partition variable=ids_buf complete dim=1
    int n_out = 0;
    int remaining = need;
    for (int i = 0; i < lines; ++i) {
#pragma HLS pipeline II=1
#pragma HLS dependence variable=ids_buf inter false
        d8_lanes gt = 0, eq = 0;
        for (int j = 0; j < D8_SLANES; ++j) {
#pragma HLS unroll
            const ap_uint<32> k = keys[i][j];
            const bool valid = i * D8_SLANES + j < L;
            gt[j] = valid && k > prefix;
            eq[j] = valid && k == prefix;
        }
        const d8_count rem = remaining > D8_SLANES ? d8_count(D8_SLANES) : d8_count(remaining);
        d8_lanes take = 0;
        for (int j = 0; j < D8_SLANES; ++j) {
#pragma HLS unroll
            const d8_count eq_before = d8_popcount(eq & ((d8_lanes(1) << j) - 1));
            take[j] = gt[j] || (eq[j] && eq_before < rem);
        }
        const d8_count n_eq = d8_popcount(eq);
        remaining -= n_eq < rem ? int(n_eq) : int(rem);
#ifdef D8_TOPK_COMPACT
        const d8_count cnt = d8_popcount(take);
        // Taken ids go to consecutive positions n_out, n_out + 1, ..., one static write per bank
        // (bank = position mod D8_SLANES). Compaction: taken lane j moves down by the number of
        // untaken lanes before it, one bit of that shift per stage, low bit first (two lanes never
        // meet, order is kept); then a barrel rotation by n_out lines the compacted ids up with the
        // banks. 10 stages of 2:1 muxes; matching every lane's rank against every bank (32 x 32
        // comparators and 32-bit muxes) took 92K LUTs.
        int cid[D8_SLANES];
        bool cv[D8_SLANES];
        d8_count skip[D8_SLANES];
#pragma HLS array_partition variable=cid complete
#pragma HLS array_partition variable=cv complete
#pragma HLS array_partition variable=skip complete
        for (int j = 0; j < D8_SLANES; ++j) {
#pragma HLS unroll
            cid[j] = i * D8_SLANES + j;
            cv[j] = take[j];
            skip[j] = d8_count(j) - d8_popcount(take & ((d8_lanes(1) << j) - 1));
        }
        for (int st = 0; st < 5; ++st) {
#pragma HLS unroll
            int nid[D8_SLANES];
            bool nv[D8_SLANES];
            d8_count nsk[D8_SLANES];
#pragma HLS array_partition variable=nid complete
#pragma HLS array_partition variable=nv complete
#pragma HLS array_partition variable=nsk complete
            for (int j = 0; j < D8_SLANES; ++j) {
#pragma HLS unroll
                const int src = j + (1 << st);
                const bool in = src < D8_SLANES && cv[src] && skip[src][st];
                nid[j] = in ? cid[src] : cid[j];
                nsk[j] = in ? skip[src] : skip[j];
                nv[j] = in || (cv[j] && !skip[j][st]);
            }
            for (int j = 0; j < D8_SLANES; ++j) {
#pragma HLS unroll
                cid[j] = nid[j];
                cv[j] = nv[j];
                skip[j] = nsk[j];
            }
        }
        const ap_uint<5> rot = ap_uint<5>(n_out);  // compacted id k goes to bank (n_out + k) mod 32
        for (int st = 0; st < 5; ++st) {
#pragma HLS unroll
            int nid[D8_SLANES];
            bool nv[D8_SLANES];
#pragma HLS array_partition variable=nid complete
#pragma HLS array_partition variable=nv complete
            for (int b = 0; b < D8_SLANES; ++b) {
#pragma HLS unroll
                const int from = (b - (1 << st)) & (D8_SLANES - 1);
                nid[b] = rot[st] ? cid[from] : cid[b];
                nv[b] = rot[st] ? cv[from] : cv[b];
            }
            for (int b = 0; b < D8_SLANES; ++b) {
#pragma HLS unroll
                cid[b] = nid[b];
                cv[b] = nv[b];
            }
        }
        for (int b = 0; b < D8_SLANES; ++b) {
#pragma HLS unroll
            const ap_uint<5> o = ap_uint<5>(b - n_out);
            const int pos = n_out + o;
            if (cv[b] && pos < D8_TOP_K) ids_buf[b][pos / D8_SLANES] = cid[b];
        }
#else
        d8_count rank[D8_SLANES];
#pragma HLS array_partition variable=rank complete
        for (int j = 0; j < D8_SLANES; ++j) {
#pragma HLS unroll
            rank[j] = d8_popcount(take & ((d8_lanes(1) << j) - 1));
        }
        const d8_count cnt = d8_popcount(take);
        // Taken ids go to consecutive positions, distinct banks: bank b receives the taken lane
        // of rank (b - n_out) mod D8_SLANES, one static write per bank.
        for (int b = 0; b < D8_SLANES; ++b) {
#pragma HLS unroll
            const ap_uint<5> o = ap_uint<5>(b - n_out);
            const int pos = n_out + o;
            bool hit = false;
            int id = 0;
            for (int j = 0; j < D8_SLANES; ++j) {
#pragma HLS unroll
                if (take[j] && rank[j] == o) {
                    hit = true;
                    id = i * D8_SLANES + j;
                }
            }
            if (hit && pos < D8_TOP_K) ids_buf[b][pos / D8_SLANES] = id;
        }
#endif
        n_out += cnt;
    }
    for (int r = 0; r < D8_TOP_K / 16; ++r) {
#pragma HLS pipeline II=1
        d8_ids out;
        for (int j = 0; j < 16; ++j) {
#pragma HLS unroll
            const int pos = r * 16 + j;
            out[j] = pos < n_out ? ids_buf[(r % (D8_SLANES / 16)) * 16 + j][r / (D8_SLANES / 16)] : -1;
        }
        ids_out.write(out);
    }
}

void d8_write_ids(tapa::async_mmap<d8_ids>& id_mem, tapa::istream<d8_ids>& ids_in) {
    for (int i_req = 0, i_resp = 0; i_resp < D8_TOP_K / 16;) {
#pragma HLS pipeline II=1 style=stp
        if ((i_req < D8_TOP_K / 16) & !ids_in.empty() & !id_mem.write_addr.full() & !id_mem.write_data.full()) {
            id_mem.write_addr.try_write(i_req);
            d8_ids v;
            ids_in.try_read(v);
            id_mem.write_data.try_write(v);
            ++i_req;
        }
        bool ok = false;
        auto resp = id_mem.write_resp.read(ok);
        if (ok) i_resp += unsigned(resp) + 1;
    }
}

void dsa8_indexer_top(const int L, const int L_pad, tapa::mmap<d8_qline> q_mem, tapa::mmap<d8_wline> w_mem,
                      tapa::mmap<d8_sline> shift_mem, tapa::mmaps<d8_line, D8_KCH> key_mem,
                      tapa::mmap<d8_ids> topk_id_mem) {
    tapa::streams<d8_qline, D8_KCH> q_fifo("q_fifo");
    tapa::streams<d8_wline, D8_KCH> w_fifo("w_fifo");
    tapa::streams<d8_line, D8_KCH, 16> key_fifo("key_fifo");
    tapa::stream<d8_sline, 4> shift_fifo("shift_fifo");
    tapa::streams<ap_int<64>, D8_KCH, 32> acc_fifo("acc_fifo");
    tapa::stream<d8_pair, 64> score_fifo("score_fifo");
    tapa::stream<d8_ids> ids_fifo("ids_fifo");
    tapa::task()
        .invoke<tapa::join>(d8_read_q, q_mem, q_fifo)
        .invoke<tapa::join>(d8_read_w, w_mem, w_fifo)
        .invoke<tapa::join>(d8_read_shift, L_pad, shift_mem, shift_fifo)
        .invoke<tapa::join, D8_KCH>(d8_read_keys, L_pad, key_mem, key_fifo)
        .invoke<tapa::join, D8_KCH>(d8_channel, L_pad, q_fifo, w_fifo, key_fifo, acc_fifo)
        .invoke<tapa::join>(d8_score, L_pad, acc_fifo, shift_fifo, score_fifo)
        .invoke<tapa::join>(d8_topk, L, L_pad, score_fifo, ids_fifo)
        .invoke<tapa::join>(d8_write_ids, topk_id_mem, ids_fifo);
}

#endif  // __INDEXER_HL8_H__
