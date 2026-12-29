/**
 * @file moe_fpga.cpp
 * @brief MoE on the U55C: kernels/moe/moe_kernel.cpp (router, top-4 per half,
 *        4 expert FFN lanes) as one fused ComputeRel+Retrieval+ApplyMem stage
 *        on DF. Compiled with TAPA=1.
 *
 * One kernel call serves the experts of one half (local_expert_base 0 or 128);
 * the wrapper runs every half that holds resident experts and sums the
 * outputs, which is the 2-FPGA deployment on one board. Each lane reads its
 * own copy of the weights, split into even and odd rows; non-resident local
 * experts are zero, which contributes nothing when the dequantization shifts
 * are zero (required). In csim the weight arrays are allocated zeroed and
 * lazily (calloc), so only resident experts take memory; on the board each
 * weight port is one 512 MB HBM bank, which bounds the highest resident local
 * expert id (about 34 experts per half).
 */
#include "kernel_includes.h"

namespace moe_kernel {
#include "moe_kernel.cpp"
}

#include <array>
#include <cstdlib>
#include <cstring>
#include <memory>

#include "../moe.h"
#include "heterollm/runtime/devices.h"
#include "xrt_kernel.h"

namespace heterollm {
namespace lib {
namespace moe {
namespace {

namespace k = moe_kernel;
using Vec = k::int16_vec_t;
using FVec = k::fp32_vec_t;
constexpr int kLanes = k::N_PARALLEL_SLOTS;

/// Zeroed weight arrays of the local experts of one half, in the kernel's layout.
struct HalfWeights {
    static constexpr int kMats = 6;  // W1 even, W1 odd, W3 even, W3 odd, W2 even, W2 odd
    std::array<Vec*, kMats> mat{};
    std::array<size_t, kMats> vecs{};
    int n_local = 0;
    std::vector<xrt::bo> bo;  // XRT: kMats x kLanes, matrix-major
    HalfWeights() = default;
    HalfWeights(const HalfWeights&) = delete;
    HalfWeights& operator=(const HalfWeights&) = delete;
    ~HalfWeights() {
        for (auto* p : mat) std::free(p);
    }
};

class FpgaMoE : public RouteAndApply {
public:
    FpgaMoE(std::shared_ptr<RouterScoring> score, std::shared_ptr<GroupedTopK> topk, std::shared_ptr<ExpertFFN> ffn)
        : RouteAndApply(std::make_shared<RouteTopK>(score, topk, "compute_rel+retrieval"), ffn,
                        "compute_rel+retrieval+apply_mem") {
        if (topk->k() == static_cast<size_t>(k::TOP_K) && topk->groups() == 2 && topk->route_scale() == k::ROUTE_SCALE)
            declare_native({Location::DF});
    }

protected:
    void run_df_kernel(const RouterTable& r, const TokenBatch& x, const ExpertBank& b, MoEOutput& y) override {
        check(r, x, b);
        const size_t N = x.tokens();
        if (b.version() != version_) {
            build(b);
            version_ = b.version();
        }
        y.resize({N, static_cast<size_t>(k::HIDDEN)});
        float* out = y.data(here());
        std::fill(out, out + N * k::HIDDEN, 0.0f);
        if (N == 0) return;
        std::vector<float> bias_dq(k::N_EXPERTS_TOTAL + k::DEQUANT_PARAMS_PER_SLOT);
        std::copy(r.field_data<float>(1, here()), r.field_data<float>(1, here()) + k::N_EXPERTS_TOTAL, bias_dq.begin());
        std::copy(b.field_data<float>(6, here()), b.field_data<float>(6, here()) + 6, bias_dq.begin() + k::N_EXPERTS_TOTAL);
        const float xs = x.field_data<float>(2, here())[0];
        const float ws = r.field_data<float>(2, here())[0], wshift = r.field_data<float>(2, here())[1];
        auto* xq = reinterpret_cast<Vec*>(const_cast<int16_t*>(x.field_data<int16_t>(1, here())));
        auto* gate = reinterpret_cast<Vec*>(const_cast<int16_t*>(r.data(here())));
        std::vector<FVec> yv(N * k::HIDDEN_VECS_FP);
        const std::string& bit = tapa_df::bitstream();
        for (int h = 0; h < 2; ++h) {
            HalfWeights& w = half_[h];
            if (w.n_local == 0) continue;  // no resident expert in this half
            const int base = h * k::LOCAL_EXPERTS;
            if (fpga::is_xclbin(bit)) {
                run_xrt(bit, w, static_cast<int>(N), base, xs, ws, wshift, x, r, bias_dq, yv);
            } else {
                std::array<std::array<Vec*, kLanes>, HalfWeights::kMats> p;
                std::array<std::array<uint64_t, kLanes>, HalfWeights::kMats> n;
                for (int m = 0; m < HalfWeights::kMats; ++m)
                    for (int l = 0; l < kLanes; ++l) {  // the lanes only read: they share one copy in csim
                        p[m][l] = w.mat[m];
                        n[m][l] = w.vecs[m];
                    }
                fpga::timed_invoke(k::moe_fpga_top, bit, static_cast<int>(N), base, xs, ws, wshift,
                             tapa::read_only_mmap<Vec>(xq, N * k::HIDDEN_VECS),
                             tapa::read_only_mmap<Vec>(gate, static_cast<uint64_t>(k::W_GATE_VECS)),
                             tapa::read_only_mmap<float>(bias_dq), tapa::read_only_mmaps<Vec, kLanes>(p[0], n[0]),
                             tapa::read_only_mmaps<Vec, kLanes>(p[1], n[1]), tapa::read_only_mmaps<Vec, kLanes>(p[2], n[2]),
                             tapa::read_only_mmaps<Vec, kLanes>(p[3], n[3]), tapa::read_only_mmaps<Vec, kLanes>(p[4], n[4]),
                             tapa::read_only_mmaps<Vec, kLanes>(p[5], n[5]), tapa::write_only_mmap<FVec>(yv));
            }
            for (size_t i = 0; i < N * k::HIDDEN; ++i) out[i] += yv[i / 16][i % 16];
        }
    }

private:
    void check(const RouterTable& r, const TokenBatch& x, const ExpertBank& b) const {
        if (b.hidden() != static_cast<size_t>(k::HIDDEN) || b.inter() != static_cast<size_t>(k::MOE_INTER) ||
            b.experts() != static_cast<size_t>(k::N_EXPERTS_TOTAL) || r.dim(1) != static_cast<size_t>(k::HIDDEN))
            throw NotImplementedError("moe FPGA kernel: needs hidden 7168, inter 2048, 256 experts");
        const float* dq = b.field_data<float>(6, here());
        if (dq[1] != 0.0f || dq[3] != 0.0f || dq[5] != 0.0f || r.field_data<float>(2, here())[1] != 0.0f)
            throw NotImplementedError("moe FPGA kernel: non-resident experts are zero weights, so shifts must be 0");
        if (x.tokens() > 4096) throw NotImplementedError("moe FPGA kernel: at most 4096 tokens per call");
    }

    /// Even/odd-row split of every resident expert into the arrays of its half.
    void build(const ExpertBank& b) {
        const int32_t* ids = b.field_data<int32_t>(3, here());
        const int16_t* src[3] = {b.data(here()), b.field_data<int16_t>(1, here()), b.field_data<int16_t>(2, here())};
        const size_t half_vecs[3] = {k::W1_HALF_VECS, k::W3_HALF_VECS, k::W2_HALF_VECS};
        const int rows[3] = {k::MOE_INTER, k::MOE_INTER, k::HIDDEN}, cols[3] = {k::HIDDEN, k::HIDDEN, k::MOE_INTER};
        for (auto& w : half_) {
            for (auto*& p : w.mat) std::free(p), p = nullptr;
            w.n_local = 0;
            w.bo.clear();
        }
        for (size_t r = 0; r < b.resident(); ++r)
            half_[ids[r] / k::LOCAL_EXPERTS].n_local =
                std::max(half_[ids[r] / k::LOCAL_EXPERTS].n_local, ids[r] % k::LOCAL_EXPERTS + 1);
        for (auto& w : half_) {
            if (w.n_local == 0) continue;
            for (int m = 0; m < HalfWeights::kMats; ++m) {
                // csim: room for all 128 local experts (an unexpected route reads zeros, not past the array).
                w.vecs[m] = half_vecs[m / 2] * k::LOCAL_EXPERTS;
                w.mat[m] = static_cast<Vec*>(std::calloc(w.vecs[m], sizeof(Vec)));
                if (!w.mat[m]) throw Error("moe FPGA wrapper: out of memory for the weight arrays");
            }
        }
        for (size_t r = 0; r < b.resident(); ++r) {
            HalfWeights& w = half_[ids[r] / k::LOCAL_EXPERTS];
            const size_t rel = static_cast<size_t>(ids[r] % k::LOCAL_EXPERTS);
            for (int m = 0; m < 3; ++m) {
                const int16_t* e = src[m] + r * static_cast<size_t>(rows[m]) * cols[m];
                for (int rh = 0; rh < rows[m] / 2; ++rh)
                    for (int parity = 0; parity < 2; ++parity)
                        std::memcpy(w.mat[2 * m + parity] + rel * half_vecs[m] + static_cast<size_t>(rh) * cols[m] / 32,
                                    e + static_cast<size_t>(2 * rh + parity) * cols[m], cols[m] * sizeof(int16_t));
            }
        }
    }

    void run_xrt(const std::string& bit, HalfWeights& w, int N, int base, float xs, float ws, float wshift,
                 const TokenBatch& x, const RouterTable& r, const std::vector<float>& bias_dq, std::vector<FVec>& yv) {
        auto kx = fpga::XrtKernel::get(bit, "moe_fpga_top");
        fpga::XrtPhases ph("moe");
        if (w.bo.empty()) {  // resident experts stay in HBM until the bank changes
            for (int m = 0; m < HalfWeights::kMats; ++m) {
                const size_t bytes = w.vecs[m] / k::LOCAL_EXPERTS * w.n_local * sizeof(Vec);
                for (int l = 0; l < kLanes; ++l) {
                    w.bo.push_back(kx->buffer(8 + m * kLanes + l, bytes));
                    fpga::XrtKernel::upload(w.bo.back(), w.mat[m], bytes);
                }
            }
        }
        ph.mark("weights");
        auto xb = kx->buffer(5, static_cast<size_t>(N) * k::HIDDEN * 2);
        fpga::XrtKernel::upload(xb, x.field_data<int16_t>(1, here()), static_cast<size_t>(N) * k::HIDDEN * 2);
        if (!gate_bo_ || gate_version_ != r.version()) {
            gate_bo_ = std::make_unique<xrt::bo>(kx->buffer(6, static_cast<size_t>(k::W_GATE_VECS) * sizeof(Vec)));
            fpga::XrtKernel::upload(*gate_bo_, r.data(here()), static_cast<size_t>(k::W_GATE_VECS) * sizeof(Vec));
            gate_version_ = r.version();
        }
        auto bd = kx->buffer(7, bias_dq.size() * sizeof(float));
        fpga::XrtKernel::upload(bd, bias_dq.data(), bias_dq.size() * sizeof(float));
        auto yb = kx->buffer(32, yv.size() * sizeof(FVec));
        ph.mark("setup");
        fpga::XrtRun run(kx);
        run.set_arg(0, N);
        run.set_arg(1, base);
        run.set_arg(2, xs);
        run.set_arg(3, ws);
        run.set_arg(4, wshift);
        run.set_arg(5, xb);
        run.set_arg(6, *gate_bo_);
        run.set_arg(7, bd);
        for (int i = 0; i < HalfWeights::kMats * kLanes; ++i) run.set_arg(8 + i, w.bo[i]);
        run.set_arg(32, yb);
        run.start();
        run.wait();
        ph.mark("run");
        fpga::XrtKernel::download(yb, yv.data(), yv.size() * sizeof(FVec));
        ph.mark("y");
    }

    HalfWeights half_[2];
    uint64_t version_ = ~0ull, gate_version_ = ~0ull;
    std::unique_ptr<xrt::bo> gate_bo_;
};

}  // namespace

std::shared_ptr<RouteAndApply> make_fpga_moe(std::shared_ptr<RouterScoring> score, std::shared_ptr<GroupedTopK> topk,
                                             std::shared_ptr<ExpertFFN> ffn) {
    return std::make_shared<FpgaMoE>(std::move(score), std::move(topk), std::move(ffn));
}

}  // namespace moe
}  // namespace lib
}  // namespace heterollm
