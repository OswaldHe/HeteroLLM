#ifndef __MOE_ROUTER_H__
#define __MOE_ROUTER_H__
// MoE router + grouped top-k on the U55C (HeteroLLM): the fused ComputeRel +
// Retrieval of library/moe.h, with the GPU applying the expert FFNs:
//   s_e = sigmoid((x_q . g_e) * x_scale * w_scale + w_shift) + bias_e   over E = 256 int16 router keys g_e [H]
//   per group of 128 experts: top-4 by s (strict >: ties keep the lower id), group 0 then group 1;
//   weights s * route_scale / (sum of the 8 selected s)
//
// Keys:   MR_CH channels; channel c holds the router keys of experts [16c, 16c + 16) (224 lines
//         of 32 int16 each). Tokens are scored in tiles of MR_T: every scoring core keeps the
//         tile's tokens on chip and streams its 16 keys once per tile (MR_T x 32 MACs a line).
// Tokens: x [N, H] int16, 224 lines per token, passed down the chain of scoring cores.
// Output: one line per token: the 8 expert ids, then the 8 weights (float bits).
#include <tapa.h>
#include <ap_int.h>
#include <hls_math.h>
#include <cstdint>
#include <cmath>

constexpr int MR_H = 7168;
constexpr int MR_HV = MR_H / 32;       // 224 lines per token / router key
constexpr int MR_E = 256;
constexpr int MR_CH = 16;              // key channels = scoring cores
constexpr int MR_EPC = MR_E / MR_CH;   // 16 experts per core
constexpr int MR_T = 4;                // tokens per tile
constexpr int MR_G = 2;                // expert groups
constexpr int MR_EG = MR_E / MR_G;     // 128 experts per group
constexpr int MR_KG = 4;               // top-k per group
constexpr int MR_K = MR_G * MR_KG;     // 8 selected experts per token
constexpr int MR_MAX_N = 4096;

using mr_line = tapa::vec_t<ap_int<16>, 32>;
using mr_acc = tapa::vec_t<ap_int<48>, MR_T>;
using mr_fline = tapa::vec_t<float, 16>;
using mr_oline = tapa::vec_t<int, 16>;

inline int mr_tiles(int N) { return (N + MR_T - 1) / MR_T; }

inline float mr_sigmoid(float x) { return 1.0f / (1.0f + std::exp(-x)); }

void mr_read_x(const int N, tapa::async_mmap<mr_line>& x_mem, tapa::ostream<mr_line>& out) {
    const int n = N * MR_HV;
    for (int i_req = 0, i_resp = 0; i_resp < n;) {
#pragma HLS pipeline II = 1
        if ((i_req < n) & !x_mem.read_addr.full()) {
            x_mem.read_addr.try_write(i_req);
            ++i_req;
        }
        if (!x_mem.read_data.empty()) {
            mr_line tmp;
            x_mem.read_data.try_read(tmp);
            out.write(tmp);
            ++i_resp;
        }
    }
}

// The core's 16 router keys, once per tile.
void mr_read_keys(const int N, tapa::async_mmap<mr_line>& key_mem, tapa::ostream<mr_line>& out) {
    const int per = MR_EPC * MR_HV;
    const int n = mr_tiles(N) * per;
    for (int i_req = 0, i_resp = 0, addr = 0; i_resp < n;) {
#pragma HLS pipeline II = 1
        if ((i_req < n) & !key_mem.read_addr.full()) {
            key_mem.read_addr.try_write(addr);
            addr = addr == per - 1 ? 0 : addr + 1;
            ++i_req;
        }
        if (!key_mem.read_data.empty()) {
            mr_line tmp;
            key_mem.read_data.try_read(tmp);
            out.write(tmp);
            ++i_resp;
        }
    }
}

void mr_read_bias(tapa::async_mmap<mr_fline>& bias_mem, tapa::ostream<mr_fline>& out) {
    const int n = MR_E / 16;
    for (int i_req = 0, i_resp = 0; i_resp < n;) {
#pragma HLS pipeline II = 1
        if ((i_req < n) & !bias_mem.read_addr.full()) {
            bias_mem.read_addr.try_write(i_req);
            ++i_req;
        }
        if (!bias_mem.read_data.empty()) {
            mr_fline tmp;
            bias_mem.read_data.try_read(tmp);
            out.write(tmp);
            ++i_resp;
        }
    }
}

// Scoring core: per tile, keep the tile's tokens (and pass them on), then one dot
// product per (expert, token) over the core's 16 keys; the exact integer sums go out.
void mr_score(const int N, tapa::istream<mr_line>& x_in, tapa::ostream<mr_line>& x_fwd,
              tapa::istream<mr_line>& key_in, tapa::ostream<mr_acc>& acc_out) {
    // Two tokens per memory, one on each port of a true dual-port BRAM (half the BRAMs of one
    // 224-line memory per token: 512-bit lines leave most of a shallow BRAM unused).
    mr_line xb[MR_T / 2][2 * MR_HV];
#pragma HLS array_partition variable = xb complete dim = 1
#pragma HLS bind_storage variable = xb type = RAM_T2P impl = BRAM
    const int tiles = mr_tiles(N);
    for (int tile = 0; tile < tiles; ++tile) {
        const int left = N - tile * MR_T;
        const int nt = left < MR_T ? left : MR_T;
        for (int i = 0, t = 0, v = 0; i < nt * MR_HV; ++i) {
#pragma HLS pipeline II = 1
            const mr_line l = x_in.read();
            x_fwd.write(l);
            xb[t / 2][(t % 2) * MR_HV + v] = l;
            if (v == MR_HV - 1) {
                v = 0;
                ++t;
            } else {
                ++v;
            }
        }
        ap_int<48> acc[MR_T];
#pragma HLS array_partition variable = acc complete
        for (int i = 0, v = 0; i < MR_EPC * MR_HV; ++i) {
#pragma HLS pipeline II = 1
            const mr_line w = key_in.read();
            for (int t = 0; t < MR_T; ++t) {
#pragma HLS unroll
                const mr_line xv = xb[t / 2][(t % 2) * MR_HV + v];
                ap_int<38> p = 0;
                for (int k = 0; k < 32; ++k) {
#pragma HLS unroll
                    p += xv[k] * w[k];
                }
                acc[t] = (v == 0 ? ap_int<48>(0) : acc[t]) + p;
            }
            if (v == MR_HV - 1) {
                mr_acc a;
                for (int t = 0; t < MR_T; ++t) {
#pragma HLS unroll
                    a[t] = acc[t];
                }
                acc_out.write(a);
                v = 0;
            } else {
                ++v;
            }
        }
    }
}

void mr_x_sink(const int N, tapa::istream<mr_line>& in) {
    for (int i = 0; i < N * MR_HV; ++i) {
#pragma HLS pipeline II = 1
        in.read();
    }
}

// Router scores of a tile (the functional definition's float operations, in order),
// then per token the grouped top-k and the normalized weights.
void mr_topk(const int N, const float x_scale, const float w_scale, const float w_shift, const float route_scale,
             tapa::istream<mr_fline>& bias_in, tapa::istreams<mr_acc, MR_CH>& acc_in, tapa::ostream<mr_oline>& out) {
    float bias[MR_E];
#pragma HLS array_partition variable = bias cyclic factor = 16
    for (int i = 0; i < MR_E / 16; ++i) {
#pragma HLS pipeline II = 1
        const mr_fline l = bias_in.read();
        for (int j = 0; j < 16; ++j) {
#pragma HLS unroll
            bias[i * 16 + j] = l[j];
        }
    }
    float sc[MR_T][MR_E];
#pragma HLS array_partition variable = sc complete dim = 1
    const int tiles = mr_tiles(N);
    for (int tile = 0; tile < tiles; ++tile) {
        const int left = N - tile * MR_T;
        const int nt = left < MR_T ? left : MR_T;
        for (int c = 0; c < MR_CH; ++c) {
            for (int e = 0; e < MR_EPC; ++e) {
#pragma HLS pipeline II = 1
                const mr_acc a = acc_in[c].read();
                const int id = c * MR_EPC + e;
                for (int t = 0; t < MR_T; ++t) {
#pragma HLS unroll
                    sc[t][id] = mr_sigmoid(static_cast<float>(a[t]) * x_scale * w_scale + w_shift) + bias[id];
                }
            }
        }
        for (int t = 0; t < nt; ++t) {
            float tw[MR_K];
            int ti[MR_K];
#pragma HLS array_partition variable = tw complete
#pragma HLS array_partition variable = ti complete
            for (int g = 0; g < MR_G; ++g) {
                float gw[MR_KG];
                int gi[MR_KG];
#pragma HLS array_partition variable = gw complete
#pragma HLS array_partition variable = gi complete
                for (int i = 0; i < MR_KG; ++i) {
#pragma HLS unroll
                    gw[i] = -1e30f;
                    gi[i] = g * MR_EG;
                }
                // Insertion into the descending list: v goes before the first entry it exceeds.
                for (int e = 0; e < MR_EG; ++e) {
#pragma HLS pipeline II = 1
                    const float v = sc[t][g * MR_EG + e];
                    bool gt[MR_KG];
#pragma HLS array_partition variable = gt complete
                    for (int i = 0; i < MR_KG; ++i) {
#pragma HLS unroll
                        gt[i] = v > gw[i];
                    }
                    for (int i = MR_KG - 1; i >= 0; --i) {
#pragma HLS unroll
                        if (gt[i]) {
                            if (i > 0 && gt[i - 1]) {
                                gw[i] = gw[i - 1];
                                gi[i] = gi[i - 1];
                            } else {
                                gw[i] = v;
                                gi[i] = g * MR_EG + e;
                            }
                        }
                    }
                }
                for (int i = 0; i < MR_KG; ++i) {
#pragma HLS unroll
                    tw[g * MR_KG + i] = gw[i];
                    ti[g * MR_KG + i] = gi[i];
                }
            }
            float wsum = 0.0f;
            for (int i = 0; i < MR_KG; ++i) {
                for (int g = 0; g < MR_G; ++g) {
                    if (tw[g * MR_KG + i] > -1e29f) wsum += tw[g * MR_KG + i];
                }
            }
            const float sw = wsum > 1e-12f ? route_scale / wsum : 0.0f;
            mr_oline o;
            for (int i = 0; i < MR_K; ++i) {
#pragma HLS unroll
                o[i] = ti[i];
                o[MR_K + i] = tapa::bit_cast<int>(tw[i] * sw);
            }
            out.write(o);
        }
    }
}

void mr_write(const int N, tapa::istream<mr_oline>& in, tapa::async_mmap<mr_oline>& out_mem) {
    for (int i_req = 0, i_resp = 0; i_resp < N;) {
#pragma HLS pipeline II = 1
        if ((i_req < N) & !in.empty() & !out_mem.write_addr.full() & !out_mem.write_data.full()) {
            mr_oline o;
            in.try_read(o);
            out_mem.write_addr.try_write(i_req);
            out_mem.write_data.try_write(o);
            ++i_req;
        }
        if (!out_mem.write_resp.empty()) {
            bool ok = false;
            const uint8_t resp = out_mem.write_resp.read(ok);
            if (ok) i_resp += static_cast<int>(resp) + 1;
        }
    }
}

void moe_router_top(const int N, const float x_scale, const float w_scale, const float w_shift,
                    const float route_scale, tapa::mmap<mr_line> x_mem, tapa::mmaps<mr_line, MR_CH> key_mem,
                    tapa::mmap<mr_fline> bias_mem, tapa::mmap<mr_oline> out_mem) {
    tapa::streams<mr_line, MR_CH + 1, 16> x_chain("x_chain");
    tapa::streams<mr_line, MR_CH, 32> keys("keys");
    tapa::streams<mr_acc, MR_CH, MR_EPC> acc("acc");
    tapa::stream<mr_fline, 16> bias("bias");
    tapa::stream<mr_oline, 8> sel("sel");
    tapa::task()
        .invoke<tapa::join>(mr_read_x, N, x_mem, x_chain)
        .invoke<tapa::join, MR_CH>(mr_read_keys, N, key_mem, keys)
        .invoke<tapa::join>(mr_read_bias, bias_mem, bias)
        .invoke<tapa::join, MR_CH>(mr_score, N, x_chain, x_chain, keys, acc)
        .invoke<tapa::join>(mr_x_sink, N, x_chain)
        .invoke<tapa::join>(mr_topk, N, x_scale, w_scale, w_shift, route_scale, bias, acc, sel)
        .invoke<tapa::join>(mr_write, N, sel, out_mem);
}

#endif  // __MOE_ROUTER_H__
