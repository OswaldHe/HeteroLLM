#ifndef __MOE_GFFN_H__
#define __MOE_GFFN_H__
// Grouped MoE expert FFNs on the U55C (HeteroLLM): the FPGA share of an expert-split ApplyMem.
// Each pass reads one expert's weights once and runs them for up to GF_P tokens that selected it
// (library/moe.cpp ExpertFFN::run_ref_kernel, per (token, expert) pair, its float operations in order):
//   a1 = x . W1[r], a3 = x . W3[r]  (int16, exact)   f1 = a1 * dq0 * xs + dq1, f3 = a3 * dq2 * xs + dq3
//   h[r] = f1 * sigmoid(f1) * f3;  is = max|h| / 32767 (1 if 0);  q = rint(h / is) clamped to int16
//   a2 = q . W2[r] (exact);  y[r] += rw * (a2 * dq4 * is + dq5)
//
// Weights: GF_L lanes, one HBM port each. Lane l holds, per expert slot, W1 / W3 rows l, l + 16, ...
//          (row by row: the W1 row, then the W3 row, 224 lines each), then W2 rows l, l + 16, ...
//          (64 lines each): GF_LANE_LINES lines per expert, every line read once per pass.
// Tokens:  x [N, 7168] int16 (224 lines a token) is passed down the chain of lanes once per pass,
//          then the pass's requantized intermediates (64 lines a token), on one operand chain.
// Work:    one line per pass: expert slot, token count, GF_P tokens two to a word (bits 0..14 the
//          token, bit 15 its first-pass flag: the token's first FPGA expert in this call, y is
//          written, not accumulated), GF_P route weights.
// Output:  y [N, 7168] float (448 lines a token), read (y_rd_mem) and written (y_wr_mem) in place:
//          the host binds both to one buffer; a pass reads y only after the previous pass's writes
//          are acknowledged.
#include <tapa.h>
#include <ap_int.h>
#include <hls_math.h>
#include <cstdint>
#include <cmath>

// The model's sizes; GF_HIDDEN / GF_INTER override them (multiples of 512) for a small RTL co-simulation.
#ifndef GF_HIDDEN
#define GF_HIDDEN 7168
#endif
#ifndef GF_INTER
#define GF_INTER 2048
#endif
#ifndef GF_TOKENS
#define GF_TOKENS 8
#endif
constexpr int GF_H = GF_HIDDEN;
constexpr int GF_HV = GF_H / 32;  // 224 int16 lines a token / W1, W3 row
constexpr int GF_I = GF_INTER;
constexpr int GF_IV = GF_I / 32;  // 64 int16 lines an intermediate vector / W2 row
constexpr int GF_YV = GF_H / 16;  // 448 float lines a token's output
constexpr int GF_L = 16;          // lanes (weight ports)
constexpr int GF_R1 = GF_I / GF_L;  // 128 W1 (and W3) rows a lane
constexpr int GF_R2 = GF_H / GF_L;  // 448 W2 rows a lane
constexpr int GF_P = GF_TOKENS;     // tokens a pass
constexpr int GF_N1 = GF_R1 * 2 * GF_HV;  // 57344 W1 / W3 lines a lane and pass
constexpr int GF_N2 = GF_R2 * GF_IV;      // 28672 W2 lines
constexpr int GF_LANE_LINES = GF_N1 + GF_N2;  // 86016 lines a lane and expert
constexpr int GF_MAX_N = 4096;

using gf_line = tapa::vec_t<ap_int<16>, 32>;
using gf_fline = tapa::vec_t<float, 16>;
using gf_wline = tapa::vec_t<int, 16>;  // work line
using gf_acc = tapa::vec_t<ap_int<48>, GF_P>;
using gf_pf = tapa::vec_t<float, GF_P>;

// work line fields: token t and its first-pass flag in half t % 2 of word GF_W_TOK + t / 2
#define GF_PACKED_TOKENS 1
constexpr int GF_W_SLOT = 0, GF_W_NT = 1, GF_W_TOK = 2, GF_W_RW = GF_W_TOK + GF_P / 2;
static_assert(GF_P % 2 == 0 && GF_W_RW + GF_P <= 16, "a pass's tokens fit one work line");
inline int gf_tok(const gf_wline& w, int t) { return (w[GF_W_TOK + t / 2] >> (16 * (t & 1))) & 0x7fff; }
inline bool gf_first(const gf_wline& w, int t) { return (w[GF_W_TOK + t / 2] >> (16 * (t & 1) + 15)) & 1; }

inline float gf_sigmoid(float x) { return 1.0f / (1.0f + std::exp(-x)); }

// The work list, to every task that needs it.
void gf_dispatch(const int n_pass, tapa::async_mmap<gf_wline>& work_mem, tapa::ostream<gf_wline>& wk_x,
                 tapa::ostreams<int, GF_L>& wk_lane, tapa::ostream<gf_wline>& wk_yr, tapa::ostream<gf_wline>& wk_yw) {
    for (int i_req = 0, i_resp = 0; i_resp < n_pass;) {
#pragma HLS pipeline II = 1
        if ((i_req < n_pass) & !work_mem.read_addr.full()) {
            work_mem.read_addr.try_write(i_req);
            ++i_req;
        }
        if (!work_mem.read_data.empty()) {
            gf_wline w;
            work_mem.read_data.try_read(w);
            wk_x.write(w);
            for (int l = 0; l < GF_L; ++l) {
#pragma HLS unroll
                wk_lane[l].write(w[GF_W_SLOT]);
            }
            wk_yr.write(w);
            wk_yw.write(w);
            ++i_resp;
        }
    }
}

// The pass's GF_P token rows (zeros past its token count), down the lane chain.
void gf_read_x(const int n_pass, tapa::istream<gf_wline>& wk, tapa::async_mmap<gf_line>& x_mem,
               tapa::ostream<gf_line>& out) {
    for (int pass = 0; pass < n_pass; ++pass) {
        const gf_wline w = wk.read();
        const int nt = w[GF_W_NT];
        const int n = nt * GF_HV;
        int tok[GF_P];
#pragma HLS array_partition variable = tok complete
        for (int t = 0; t < GF_P; ++t) {
#pragma HLS unroll
            tok[t] = gf_tok(w, t);
        }
        for (int i_req = 0, i_resp = 0, p = 0, v = 0; i_resp < n;) {
#pragma HLS pipeline II = 1
            if ((i_req < n) & !x_mem.read_addr.full()) {
                x_mem.read_addr.try_write(tok[p] * GF_HV + v);
                ++i_req;
                if (v == GF_HV - 1) {
                    v = 0;
                    ++p;
                } else {
                    ++v;
                }
            }
            if (!x_mem.read_data.empty()) {
                gf_line l;
                x_mem.read_data.try_read(l);
                out.write(l);
                ++i_resp;
            }
        }
        for (int i = n; i < GF_P * GF_HV; ++i) {
#pragma HLS pipeline II = 1
            gf_line z;
            for (int k = 0; k < 32; ++k) {
#pragma HLS unroll
                z[k] = 0;
            }
            out.write(z);
        }
    }
}

// A lane's weight lines: one expert's GF_LANE_LINES per pass.
void gf_read_w(const int n_pass, tapa::istream<int>& slot_in, tapa::async_mmap<gf_line>& w_mem,
               tapa::ostream<gf_line>& out) {
    for (int pass = 0; pass < n_pass; ++pass) {
        const int base = slot_in.read() * GF_LANE_LINES;
        for (int i_req = 0, i_resp = 0; i_resp < GF_LANE_LINES;) {
#pragma HLS pipeline II = 1
            if ((i_req < GF_LANE_LINES) & !w_mem.read_addr.full()) {
                w_mem.read_addr.try_write(base + i_req);
                ++i_req;
            }
            if (!w_mem.read_data.empty()) {
                gf_line l;
                w_mem.read_data.try_read(l);
                out.write(l);
                ++i_resp;
            }
        }
    }
}

// A lane, per pass: keep the tokens, W1 / W3 row sums to the SwiGLU, keep the requantized
// intermediates, W2 row sums to the output. Tokens and intermediates arrive on one operand chain
// (one read site) and are passed on. One MAC array for both halves: every iteration multiplies a
// weight line with GF_P operand lines (tokens, then intermediates), each token's 32 products in
// one DSP chain. The operand lines are kept as 8 banks of 64 bits a token (one 512 x 72 block RAM
// each), not one 512-bit bank (32 RAMB18 in the 1K x 18 shape for 288 lines).
void gf_lane(const int n_pass, tapa::istream<gf_line>& op_in, tapa::ostream<gf_line>& op_fwd,
             tapa::istream<gf_line>& w_in, tapa::ostream<gf_acc>& s1_out, tapa::ostream<gf_acc>& s2_out) {
    // operands per token: x lines 0..223, then intermediate lines 224..287
    ap_uint<64> ob[GF_P][8][GF_HV + GF_IV];
#pragma HLS array_partition variable = ob complete dim = 1
#pragma HLS array_partition variable = ob complete dim = 2
#pragma HLS bind_storage variable = ob type = RAM_S2P impl = BRAM
    ap_int<48> acc[GF_P];
#pragma HLS array_partition variable = acc complete
    constexpr int RX = GF_P * GF_HV, RQ = GF_P * GF_IV;
    constexpr int E0 = RX, E1 = E0 + GF_N1, E2 = E1 + RQ, E3 = E2 + GF_N2;
    for (int pass = 0; pass < n_pass; ++pass) {
        ap_uint<4> p = 0;  // narrow counters: short compares ahead of the accumulators
        ap_uint<9> v = 0;
        // Operand lines move only when one is there and the next lane has room: the pipeline never
        // stalls on them. A stalled pipeline would hold the row sums still in flight, and the
        // intermediates (and, through the chain, the next pass's tokens) wait on those sums.
        for (int i = 0; i < E3;) {
#pragma HLS pipeline II = 1
#pragma HLS expression_balance off
#pragma HLS dependence variable = ob inter false
            const bool qreg = i >= E1;  // intermediates (else tokens), when an operand
            if ((i < E0) | (qreg & (i < E2))) {
                if (!op_in.empty() & !op_fwd.full()) {
                    const gf_line l = op_in.read();
                    op_fwd.write(l);
                    const ap_uint<9> a = qreg ? ap_uint<9>(GF_HV + v) : v;
                    for (int b = 0; b < 8; ++b) {
#pragma HLS unroll
                        ap_uint<64> u;
                        for (int k = 0; k < 4; ++k) {
#pragma HLS unroll
                            u.range(16 * k + 15, 16 * k) = l[4 * b + k];
                        }
                        ob[p][b][a] = u;
                    }
                    const ap_uint<9> len = qreg ? GF_IV : GF_HV;
                    if (v == len - 1) {
                        v = 0;
                        ++p;
                    } else {
                        ++v;
                    }
                    if ((i == E0 - 1) | (i == E2 - 1)) p = 0, v = 0;
                    ++i;
                }
            } else {  // a weight line: W1 / W3 rows (224 lines), then W2 rows (64 lines)
                const bool h2 = i >= E2;
                const ap_uint<9> len = h2 ? GF_IV : GF_HV;
                const ap_uint<9> col = h2 ? ap_uint<9>(GF_HV + v) : v;
                const gf_line w = w_in.read();
                for (int t = 0; t < GF_P; ++t) {
#pragma HLS unroll
                    gf_line o;
                    for (int b = 0; b < 8; ++b) {
#pragma HLS unroll
                        const ap_uint<64> u = ob[t][b][col];
                        for (int k = 0; k < 4; ++k) {
#pragma HLS unroll
                            o[4 * b + k] = u.range(16 * k + 15, 16 * k);
                        }
                    }
                    ap_int<38> s = 0;
                    for (int k = 0; k < 32; ++k) {
#pragma HLS unroll
                        s += o[k] * w[k];
                    }
                    acc[t] = (v == 0 ? ap_int<48>(0) : acc[t]) + s;
                }
                if (v == len - 1) {
                    gf_acc a;
                    for (int t = 0; t < GF_P; ++t) {
#pragma HLS unroll
                        a[t] = acc[t];
                    }
                    if (h2) s2_out.write(a);
                    else s1_out.write(a);
                    v = 0;
                } else {
                    ++v;
                }
                ++i;
            }
        }
    }
}

// The operand chain's head: per pass, the pass's token lines, then its intermediates (the order
// the lanes use them in).
void gf_op_head(const int n_pass, tapa::istream<gf_line>& x_in, tapa::istream<gf_line>& q_in,
                tapa::ostream<gf_line>& out) {
    for (int pass = 0; pass < n_pass; ++pass) {
        for (int i = 0; i < GF_P * GF_HV; ++i) {
#pragma HLS pipeline II = 1
            out.write(x_in.read());
        }
        for (int i = 0; i < GF_P * GF_IV; ++i) {
#pragma HLS pipeline II = 1
            out.write(q_in.read());
        }
    }
}

void gf_op_sink(const int n_pass, tapa::istream<gf_line>& in) {
    for (int i = 0; i < n_pass * GF_P * (GF_HV + GF_IV); ++i) {
#pragma HLS pipeline II = 1
        in.read();
    }
}

// The lanes' W1 / W3 row sums in row order: row 16 j + l is lane l's j-th W1 sums, then its W3 sums.
// One FSM state per read (no stream picked by a loop index).
void gf_s1_merge(const int n_pass, tapa::istreams<gf_acc, GF_L>& in, tapa::ostream<gf_acc>& out) {
    for (int i = 0; i < n_pass * GF_R1; ++i) {
        for (int l = 0; l < GF_L; ++l) {
#pragma HLS unroll
            out.write(in[l].read());
            out.write(in[l].read());
        }
    }
}

// SwiGLU of every W1 / W3 row pair, the per-token global int16 quantization of the intermediates
// (to the first lane), and the per-token scales (to the output). Rows arrive in order; each
// token's last 32 values shift through a register line that is stored whole (no bank picked by
// the row index).
void gf_swiglu(const int n_pass, const float xs, const float dq0, const float dq1, const float dq2, const float dq3,
               tapa::istream<gf_acc>& s1_in, tapa::ostream<gf_line>& q_out, tapa::ostream<gf_pf>& is_out) {
    float h[GF_P][GF_IV][32];
#pragma HLS array_partition variable = h complete dim = 1
#pragma HLS array_partition variable = h complete dim = 3
    float sh[GF_P][32];
#pragma HLS array_partition variable = sh complete dim = 0
    for (int pass = 0; pass < n_pass; ++pass) {
        float mx[GF_P];
#pragma HLS array_partition variable = mx complete
        for (int t = 0; t < GF_P; ++t) {
#pragma HLS unroll
            mx[t] = 0.0f;
        }
        for (int r = 0; r < GF_I; ++r) {
#pragma HLS pipeline II = 2 * GF_P  // a row every 2 GF_P cycles: the lanes make one every 28
            const gf_acc a1 = s1_in.read();
            const gf_acc a3 = s1_in.read();
            for (int t = 0; t < GF_P; ++t) {
#pragma HLS unroll
                const float f1 = static_cast<float>(a1[t]) * dq0 * xs + dq1;
                const float f3 = static_cast<float>(a3[t]) * dq2 * xs + dq3;
                const float v = f1 * gf_sigmoid(f1) * f3;
                for (int k = 0; k < 31; ++k) {
#pragma HLS unroll
                    sh[t][k] = sh[t][k + 1];
                }
                sh[t][31] = v;
                const float av = v < 0.0f ? -v : v;
                mx[t] = av > mx[t] ? av : mx[t];
            }
            if ((r & 31) == 31) {
                for (int t = 0; t < GF_P; ++t) {
#pragma HLS unroll
                    for (int k = 0; k < 32; ++k) {
#pragma HLS unroll
                        h[t][r >> 5][k] = sh[t][k];
                    }
                }
            }
        }
        gf_pf is;
        float inv[GF_P];
#pragma HLS array_partition variable = inv complete
        for (int t = 0; t < GF_P; ++t) {
#pragma HLS unroll
            is[t] = mx[t] > 0.0f ? mx[t] / 32767.0f : 1.0f;
            inv[t] = 1.0f / is[t];
        }
        is_out.write(is);
        for (int t = 0; t < GF_P; ++t) {
            for (int v = 0; v < GF_IV; ++v) {
#pragma HLS pipeline II = 4  // 8 conversions a cycle: 1024 cycles a pass, against ~87K for the weights
                gf_line q;
                for (int k = 0; k < 32; ++k) {
#pragma HLS unroll
                    const float r = std::rint(h[t][v][k] * inv[t]);
                    q[k] = r >= 32767.0f ? ap_int<16>(32767) : r <= -32768.0f ? ap_int<16>(-32768) : ap_int<16>(static_cast<int>(r));
                }
                q_out.write(q);
            }
        }
    }
}

// The pass's earlier outputs of its tokens (not for a token's first pass), once the previous
// pass's writes are acknowledged. At most GF_YD output lines ahead of the ones gf_y_write has
// finished (a credit each): the old lines never fill their stream, so the read channel of the
// HBM bank that gf_y_store writes to never waits on gf_y_write.
constexpr int GF_YD = 4;
void gf_y_read(const int n_pass, tapa::istream<gf_wline>& wk, tapa::istream<bool>& done_in,
               tapa::istream<bool>& credit_in, tapa::async_mmap<gf_fline>& y_rd_mem, tapa::ostream<gf_fline>& out) {
    for (int pass = 0; pass < n_pass; ++pass) {
        const gf_wline w = wk.read();
        if (pass > 0) done_in.read();
        int nr = 0, tok[GF_P];
        bool want_t[GF_P];
#pragma HLS array_partition variable = tok complete
#pragma HLS array_partition variable = want_t complete
        for (int t = 0; t < GF_P; ++t) {
#pragma HLS unroll
            want_t[t] = t < w[GF_W_NT] && !gf_first(w, t);
            tok[t] = gf_tok(w, t);
            nr += want_t[t] ? 1 : 0;
        }
        const int n = nr * GF_YV;
        // line j of every such token, j-major (the order the outputs are made in)
        for (int i_req = 0, i_resp = 0, j = 0, t = 0, got = 0; i_resp < n;) {
#pragma HLS pipeline II = 1
            const bool want = want_t[t];
            if ((i_req < n) & (j < GF_YD + got) & (!want | !y_rd_mem.read_addr.full())) {
                if (want) {
                    y_rd_mem.read_addr.try_write(tok[t] * GF_YV + j);
                    ++i_req;
                }
                if (t == GF_P - 1) {
                    t = 0;
                    ++j;
                } else {
                    ++t;
                }
            }
            bool c;
            if (credit_in.try_read(c)) ++got;
            if (!y_rd_mem.read_data.empty()) {
                gf_fline l;
                y_rd_mem.read_data.try_read(l);
                out.write(l);
                ++i_resp;
            }
        }
    }
}

// Output line j of each token: lane l's j-th W2 sums are rows 16 j + l. Per line, the lanes' sums
// once, then the pass's tokens' lines (with their earlier outputs, when not their first pass) to
// gf_y_store; a credit to gf_y_read per finished line.
void gf_y_write(const int n_pass, const float dq4, const float dq5, tapa::istream<gf_wline>& wk,
                tapa::istream<gf_pf>& is_in, tapa::istreams<gf_acc, GF_L>& s2_in, tapa::istream<gf_fline>& old_in,
                tapa::ostream<bool>& credit_out, tapa::ostream<int>& n_out, tapa::ostream<int>& addr_out,
                tapa::ostream<gf_fline>& data_out) {
    for (int pass = 0; pass < n_pass; ++pass) {
        const gf_wline w = wk.read();
        const gf_pf is = is_in.read();
        const int nt = w[GF_W_NT];
        n_out.write(nt * GF_YV);
        bool reads = false;  // gf_y_read reads this pass (and takes credits)
        float rw[GF_P];
        bool first[GF_P];
        int tok[GF_P];
#pragma HLS array_partition variable = rw complete
#pragma HLS array_partition variable = first complete
#pragma HLS array_partition variable = tok complete
        for (int t = 0; t < GF_P; ++t) {
#pragma HLS unroll
            rw[t] = tapa::bit_cast<float>(w[GF_W_RW + t]);
            first[t] = gf_first(w, t);
            tok[t] = gf_tok(w, t);
            reads |= t < nt && !first[t];
        }
        for (int j = 0; j < GF_YV; ++j) {
            gf_acc a[GF_L];
#pragma HLS array_partition variable = a complete
            for (int l = 0; l < GF_L; ++l) {
#pragma HLS unroll
                a[l] = s2_in[l].read();
            }
            for (int t = 0; t < GF_P; ++t) {
#pragma HLS pipeline II = 2  // 2 GF_P + the depth (~40) cycles a line: ~25K a pass, under the lanes' 29K
                if (t < nt) {
                    const bool acc_old = !first[t];
                    gf_fline old;
                    if (acc_old) old = old_in.read();  // requested already: gf_y_read is GF_YD lines ahead
                    gf_fline o;
                    for (int l = 0; l < GF_L; ++l) {
#pragma HLS unroll
                        const float c = rw[t] * (static_cast<float>(a[l][t]) * dq4 * is[t] + dq5);
                        o[l] = acc_old ? old[l] + c : c;
                    }
                    addr_out.write(tok[t] * GF_YV + j);
                    data_out.write(o);
                }
            }
            if (reads && j < GF_YV - GF_YD) credit_out.write(true);
        }
    }
}

// The output lines to HBM; once a pass's writes are acknowledged, gf_y_read may read the next pass's.
void gf_y_store(const int n_pass, tapa::istream<int>& n_in, tapa::istream<int>& addr_in,
                tapa::istream<gf_fline>& data_in, tapa::ostream<bool>& done_out, tapa::async_mmap<gf_fline>& y_wr_mem) {
    for (int pass = 0; pass < n_pass; ++pass) {
        const int n = n_in.read();
        for (int i_req = 0, i_resp = 0; i_resp < n;) {
#pragma HLS pipeline II = 1
            if ((i_req < n) & !addr_in.empty() & !data_in.empty() & !y_wr_mem.write_addr.full() &
                !y_wr_mem.write_data.full()) {
                y_wr_mem.write_addr.try_write(addr_in.read());
                y_wr_mem.write_data.try_write(data_in.read());
                ++i_req;
            }
            if (!y_wr_mem.write_resp.empty()) {
                bool ok = false;
                const uint8_t resp = y_wr_mem.write_resp.read(ok);
                if (ok) i_resp += static_cast<int>(resp) + 1;
            }
        }
        if (pass + 1 < n_pass) done_out.write(true);
    }
}

void moe_gffn_top(const int n_pass, const float xs, const float dq0, const float dq1, const float dq2,
                  const float dq3, const float dq4, const float dq5, tapa::mmap<gf_wline> work_mem,
                  tapa::mmap<gf_line> x_mem, tapa::mmaps<gf_line, GF_L> w_mem, tapa::mmap<gf_fline> y_rd_mem,
                  tapa::mmap<gf_fline> y_wr_mem) {
    tapa::stream<gf_wline, 4> wk_x("wk_x");
    tapa::streams<int, GF_L, 4> wk_lane("wk_lane");
    tapa::stream<gf_wline, 4> wk_yr("wk_yr");
    tapa::stream<gf_wline, 4> wk_yw("wk_yw");
    tapa::stream<gf_line, 16> x_head("x_head");
    tapa::stream<gf_line, 16> q_head("q_head");
    tapa::streams<gf_line, GF_L + 1, 16> op_chain("op_chain");
    tapa::streams<gf_line, GF_L, 64> w("w");
    tapa::streams<gf_acc, GF_L, 8> s1("s1");
    tapa::stream<gf_acc, 8> s1m("s1m");
    tapa::streams<gf_acc, GF_L, 8> s2("s2");
    tapa::stream<gf_pf, 4> is("is");
    tapa::stream<gf_fline, 64> old("old");
    tapa::stream<bool, 2> done("done");
    tapa::stream<bool, 16> credit("credit");
    tapa::stream<int, 4> yn("yn");
    tapa::stream<int, 32> yaddr("yaddr");
    tapa::stream<gf_fline, 32> ydata("ydata");
    tapa::task()
        .invoke<tapa::join>(gf_dispatch, n_pass, work_mem, wk_x, wk_lane, wk_yr, wk_yw)
        .invoke<tapa::join>(gf_read_x, n_pass, wk_x, x_mem, x_head)
        .invoke<tapa::join, GF_L>(gf_read_w, n_pass, wk_lane, w_mem, w)
        .invoke<tapa::join>(gf_swiglu, n_pass, xs, dq0, dq1, dq2, dq3, s1m, q_head, is)
        // gf_op_head before the lanes: it writes op_chain[0], lane l reads op_chain[l] and writes op_chain[l + 1]
        .invoke<tapa::join>(gf_op_head, n_pass, x_head, q_head, op_chain)
        .invoke<tapa::join, GF_L>(gf_lane, n_pass, op_chain, op_chain, w, s1, s2)
        .invoke<tapa::join>(gf_op_sink, n_pass, op_chain)
        .invoke<tapa::join>(gf_s1_merge, n_pass, s1, s1m)
        .invoke<tapa::join>(gf_y_read, n_pass, wk_yr, done, credit, y_rd_mem, old)
        .invoke<tapa::join>(gf_y_write, n_pass, dq4, dq5, wk_yw, is, s2, old, credit, yn, yaddr, ydata)
        .invoke<tapa::join>(gf_y_store, n_pass, yn, yaddr, ydata, done, y_wr_mem);
}

#endif  // __MOE_GFFN_H__
