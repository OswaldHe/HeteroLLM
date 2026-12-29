/**
 * @file moe_gffn_fpga.cpp
 * @brief Grouped expert FFNs on the U55C (kernels/moe/moe_gffn.h): the FPGA share of an
 *        expert-split ApplyMem. Compiled with TAPA=1.
 *
 * The resident experts' weights move to HBM once per bank version, in the kernel's lane layout
 * (lane l: W1 / W3 rows l, l + 16, ... then W2 rows l, l + 16, ..., per expert slot). Per call the
 * (token, slot, route weight) pairs become passes of up to GF_P tokens of one expert; each token's
 * output row is the sum of its pairs' contributions, in pass order.
 */
#include "kernel_includes.h"

namespace moe_gffn_kernel {
#include "moe_gffn.h"
}

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>
#include <optional>

#include "../moe.h"
#include "heterollm/runtime/devices.h"
#include "xrt_kernel.h"

namespace heterollm {
namespace lib {
namespace moe {

namespace kg = moe_gffn_kernel;
namespace {
constexpr int kWorkArg = 8;  // n_pass, xs, dq0..dq5, then work_mem
constexpr int kXArg = kWorkArg + 1;
constexpr int kWArg = kXArg + 1;  // the lanes
constexpr int kYRdArg = kWArg + kg::GF_L;
constexpr int kYWrArg = kYRdArg + 1;
constexpr size_t kLine = 64;  // bytes
constexpr size_t kLaneExpert = static_cast<size_t>(kg::GF_LANE_LINES) * 32;  // int16 a lane and expert
}  // namespace

FpgaGroupedFFN::~FpgaGroupedFFN() = default;

struct FpgaGroupedFFN::State {
    std::mutex mu;
    std::vector<std::vector<int16_t>> lanes;  // host copy of the lane layout (C simulation; the upload source)
    uint64_t version = ~0ull;
    size_t resident = 0;
    std::shared_ptr<fpga::XrtKernel> kx;
    std::vector<xrt::bo> w_bo;
    xrt::bo work_bo, x_bo, y_bo;
    size_t work_cap = 0, x_cap = 0, y_cap = 0;
    std::optional<fpga::XrtRun> run;
};

FpgaGroupedFFN::FpgaGroupedFFN() : st_(std::make_unique<State>()) {}

size_t FpgaGroupedFFN::tokens_per_pass() { return kg::GF_P; }

void FpgaGroupedFFN::run(const ExpertBank& b, const int16_t* xq, float xs, size_t N, const std::vector<Pair>& pairs,
                         float* y) {
    if (b.hidden() != static_cast<size_t>(kg::GF_H) || b.inter() != static_cast<size_t>(kg::GF_I))
        throw NotImplementedError("moe FPGA FFN: needs hidden 7168 and intermediate 2048");
    if (N > static_cast<size_t>(kg::GF_MAX_N)) throw NotImplementedError("moe FPGA FFN: at most 4096 tokens per call");
    State& s = *st_;
    std::lock_guard<std::mutex> g(s.mu);
    const size_t R = b.resident(), H = b.hidden(), I = b.inter();
    const std::string& bit = tapa_df::bitstream();
    const bool xrt_run = fpga::is_xclbin(bit);
    // Weights: the lane layout, once per bank version.
    if (b.version() != s.version || R != s.resident) {
        // host copies from wherever the bank lives (once per version)
        const std::vector<int16_t> v1 = b.field_to_vector<int16_t>(0), v3 = b.field_to_vector<int16_t>(1),
                                   v2 = b.field_to_vector<int16_t>(2);
        const int16_t *w1 = v1.data(), *w3 = v3.data(), *w2 = v2.data();
        s.lanes.assign(kg::GF_L, std::vector<int16_t>(R * kLaneExpert));
        for (int l = 0; l < kg::GF_L; ++l) {
            for (size_t e = 0; e < R; ++e) {
                int16_t* d = s.lanes[l].data() + e * kLaneExpert;
                for (int j = 0; j < kg::GF_R1; ++j) {
                    const size_t r = static_cast<size_t>(l + kg::GF_L * j);
                    std::memcpy(d, w1 + (e * I + r) * H, H * 2);
                    std::memcpy(d + H, w3 + (e * I + r) * H, H * 2);
                    d += 2 * H;
                }
                for (int j = 0; j < kg::GF_R2; ++j) {
                    const size_t r = static_cast<size_t>(l + kg::GF_L * j);
                    std::memcpy(d, w2 + (e * H + r) * I, I * 2);
                    d += I;
                }
            }
        }
        s.version = b.version();
        s.resident = R;
        s.kx.reset();  // the XRT buffers too
    }
    // Passes: each expert's tokens in groups of GF_P, in pair order; a token's first pass writes its row.
    std::map<int32_t, std::vector<std::pair<int32_t, float>>> by;
    for (const Pair& p : pairs) by[p.slot].push_back({p.token, p.weight});
    std::vector<kg::gf_wline> work;
    std::vector<char> seen(N, 0);
    for (const auto& [slot, toks] : by) {
        for (size_t i0 = 0; i0 < toks.size(); i0 += kg::GF_P) {
            kg::gf_wline w;
            for (int k = 0; k < 16; ++k) w[k] = 0;
            const size_t nt = std::min<size_t>(kg::GF_P, toks.size() - i0);
            w[kg::GF_W_SLOT] = slot;
            w[kg::GF_W_NT] = static_cast<int>(nt);
            for (size_t t = 0; t < nt; ++t) {
                const int32_t tok = toks[i0 + t].first;
#ifdef GF_PACKED_TOKENS  // token t and its first-pass flag: half t % 2 of word GF_W_TOK + t / 2
                const uint32_t half = static_cast<uint32_t>(tok) | (seen[tok] ? 0u : 0x8000u);
                w[kg::GF_W_TOK + t / 2] = static_cast<int>(static_cast<uint32_t>(w[kg::GF_W_TOK + t / 2]) |
                                                           (half << (16 * (t & 1))));
#else
                w[kg::GF_W_TOK + t] = tok;
                w[kg::GF_W_FIRST + t] = seen[tok] ? 0 : 1;
#endif
                seen[tok] = 1;
                float rw = toks[i0 + t].second;
                int bits;
                std::memcpy(&bits, &rw, 4);
                w[kg::GF_W_RW + t] = bits;
            }
            work.push_back(w);
        }
    }
    for (size_t t = 0; t < N; ++t)
        if (!seen[t]) std::fill(y + t * H, y + (t + 1) * H, 0.0f);
    if (work.empty()) return;
    const std::vector<float> dqv = b.field_to_vector<float>(6);
    const float* dq = dqv.data();
    const int n_pass = static_cast<int>(work.size());
    if (xrt_run) {
        auto kx = fpga::XrtKernel::get(bit, "moe_gffn_top");
        if (kx != s.kx) {
            s.kx = kx;
            s.w_bo.clear();
            for (int l = 0; l < kg::GF_L; ++l) {
                s.w_bo.push_back(kx->buffer(kWArg + l, s.lanes[l].size() * 2));
                fpga::XrtKernel::upload(s.w_bo.back(), s.lanes[l].data(), s.lanes[l].size() * 2);
            }
            s.run.emplace(kx);
            for (int l = 0; l < kg::GF_L; ++l) s.run->set_arg(kWArg + l, s.w_bo[l]);
            s.work_cap = s.x_cap = s.y_cap = 0;
        }
        if (work.size() > s.work_cap) {
            s.work_cap = work.size();
            s.work_bo = kx->buffer(kWorkArg, s.work_cap * kLine);
            s.run->set_arg(kWorkArg, s.work_bo);
        }
        if (N > s.x_cap) {
            s.x_cap = N;
            s.x_bo = kx->buffer(kXArg, N * H * 2);
            s.run->set_arg(kXArg, s.x_bo);
        }
        if (N > s.y_cap) {  // read and written in place: both ports on one buffer
            s.y_cap = N;
            s.y_bo = kx->buffer(kYWrArg, N * H * 4);
            s.run->set_arg(kYRdArg, s.y_bo);
            s.run->set_arg(kYWrArg, s.y_bo);
        }
        using clk = std::chrono::steady_clock;
        const auto t0 = clk::now();
        fpga::XrtKernel::upload(s.work_bo, work.data(), work.size() * kLine);
        fpga::XrtKernel::upload(s.x_bo, xq, N * H * 2);
        const auto t1 = clk::now();
        s.run->set_arg(0, n_pass);
        s.run->set_arg(1, xs);
        for (int k = 0; k < 6; ++k) s.run->set_arg(2 + k, dq[k]);
        s.run->start();
        s.run->wait();
        const auto t2 = clk::now();
        // the rows of the tokens with pairs (the others were zeroed above)
        for (size_t t = 0; t < N;) {
            if (!seen[t]) {
                ++t;
                continue;
            }
            size_t e = t;
            while (e < N && seen[e]) ++e;
            fpga::XrtKernel::download(s.y_bo, y + t * H, (e - t) * H * 4, t * H * 4);
            t = e;
        }
        static const bool verbose = std::getenv("HETEROLLM_MOE_SPLIT_VERBOSE") != nullptr;
        if (verbose) {
            using us = std::chrono::duration<double, std::micro>;
            std::fprintf(stderr, "moe fpga: %zu tokens %d passes: upload %.0f kernel %.0f download %.0f us\n", N, n_pass,
                         us(t1 - t0).count(), us(t2 - t1).count(), us(clk::now() - t2).count());
        }
        return;
    }
    // C simulation (or RTL co-simulation of an .xo)
    std::vector<kg::gf_fline> ybuf(N * kg::GF_YV);
    std::array<kg::gf_line*, kg::GF_L> wp;
    std::array<uint64_t, kg::GF_L> wn;
    for (int l = 0; l < kg::GF_L; ++l) {
        wp[l] = reinterpret_cast<kg::gf_line*>(s.lanes[l].data());
        wn[l] = s.lanes[l].size() / 32;
    }
    fpga::timed_invoke(kg::moe_gffn_top, bit, n_pass, xs, dq[0], dq[1], dq[2], dq[3], dq[4], dq[5],
                       tapa::read_only_mmap<kg::gf_wline>(work.data(), work.size()),
                       tapa::read_only_mmap<kg::gf_line>(reinterpret_cast<kg::gf_line*>(const_cast<int16_t*>(xq)),
                                                         N * kg::GF_HV),
                       tapa::read_only_mmaps<kg::gf_line, kg::GF_L>(wp, wn),
                       tapa::read_only_mmap<kg::gf_fline>(ybuf.data(), ybuf.size()),
                       tapa::write_only_mmap<kg::gf_fline>(ybuf.data(), ybuf.size()));
    for (size_t t = 0; t < N; ++t)
        if (seen[t]) std::memcpy(y + t * H, ybuf.data() + t * kg::GF_YV, H * 4);
}

}  // namespace moe
}  // namespace lib
}  // namespace heterollm
