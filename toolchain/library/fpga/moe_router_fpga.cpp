/**
 * @file moe_router_fpga.cpp
 * @brief MoE router + grouped top-k on the U55C (kernels/moe/moe_router.h) as the
 *        fused ComputeRel+Retrieval DF stage; the GPU applies the expert FFNs.
 *        Compiled with TAPA=1.
 *
 * The router keys and biases move to HBM once per router-table version (key
 * channel c: the keys of experts [16c, 16c + 16), a contiguous slice of the
 * table); per call the int16 tokens go in and one line per token (8 expert
 * ids, 8 weights) comes back.
 */
#include "kernel_includes.h"

namespace moe_router_kernel {
#include "moe_router.h"
}

#include <array>
#include <cstring>

#include "../moe.h"
#include "heterollm/runtime/devices.h"
#include "xrt_kernel.h"

namespace heterollm {
namespace lib {
namespace moe {
namespace {

namespace kr = moe_router_kernel;
constexpr int kXArg = 5;                        // N, x_scale, w_scale, w_shift, route_scale, then x_mem
constexpr int kKeyArg = kXArg + 1;              // the key channels
constexpr int kBiasArg = kKeyArg + kr::MR_CH;
constexpr int kOutArg = kBiasArg + 1;
constexpr size_t kKeysPerCh = static_cast<size_t>(kr::MR_EPC) * kr::MR_H;  // int16 per key channel

class FpgaRouter : public RouteTopK {
public:
    FpgaRouter(std::shared_ptr<RouterScoring> score, std::shared_ptr<GroupedTopK> topk)
        : RouteTopK(score, topk, "compute_rel+retrieval"), topk_(topk) {
        if (topk->k() == static_cast<size_t>(kr::MR_K) && topk->groups() == static_cast<size_t>(kr::MR_G))
            declare_native({Location::DF});
    }

protected:
    void run_df_kernel(const RouterTable& r, const TokenBatch& x, ExpertSel& sel) override {
        const size_t N = x.tokens();
        if (r.dim(0) != static_cast<size_t>(kr::MR_E) || r.dim(1) != static_cast<size_t>(kr::MR_H))
            throw NotImplementedError("moe FPGA router: needs 256 experts of hidden 7168");
        if (N > static_cast<size_t>(kr::MR_MAX_N)) throw NotImplementedError("moe FPGA router: at most 4096 tokens per call");
        sel.resize({N, static_cast<size_t>(kr::MR_K)});
        sel.resize_field<float>(1, {N, static_cast<size_t>(kr::MR_K)});
        if (N == 0) return;
        fpga::XrtPhases ph("moe_router");
        const float xs = x.field_data<float>(2, here())[0];
        const float ws = r.field_data<float>(2, here())[0], wshift = r.field_data<float>(2, here())[1];
        const float rs = topk_->route_scale();
        const int16_t* keys = r.data(here());
        const float* bias = r.field_data<float>(1, here());
        const int16_t* xq = x.field_data<int16_t>(1, here());
        out_.resize(N);
        const std::string& bit = tapa_df::bitstream();
        if (fpga::is_xclbin(bit)) {
            auto kx = fpga::XrtKernel::get(bit, "moe_router_top");
            if (kx != kx_ || r.version() != version_) {  // keys and biases: once per table version
                kx_ = kx;
                key_bo_.clear();
                for (int c = 0; c < kr::MR_CH; ++c) {
                    key_bo_.push_back(kx->buffer(kKeyArg + c, kKeysPerCh * sizeof(int16_t)));
                    fpga::XrtKernel::upload(key_bo_.back(), keys + c * kKeysPerCh, kKeysPerCh * sizeof(int16_t));
                }
                bias_bo_ = kx->buffer(kBiasArg, kr::MR_E * sizeof(float));
                fpga::XrtKernel::upload(bias_bo_, bias, kr::MR_E * sizeof(float));
                run_ = fpga::XrtRun(kx);
                for (int c = 0; c < kr::MR_CH; ++c) run_.set_arg(kKeyArg + c, key_bo_[c]);
                run_.set_arg(kBiasArg, bias_bo_);
                cap_ = 0;
                version_ = r.version();
            }
            if (N > cap_) {  // token and output buffers grow with the largest call
                x_bo_ = kx->buffer(kXArg, N * kr::MR_H * sizeof(int16_t));
                out_bo_ = kx->buffer(kOutArg, N * sizeof(kr::mr_oline));
                run_.set_arg(kXArg, x_bo_);
                run_.set_arg(kOutArg, out_bo_);
                cap_ = N;
            }
            ph.mark("setup");
            fpga::XrtKernel::upload(x_bo_, xq, N * kr::MR_H * sizeof(int16_t));
            ph.mark("x");
            run_.set_arg(0, static_cast<int>(N));
            run_.set_arg(1, xs);
            run_.set_arg(2, ws);
            run_.set_arg(3, wshift);
            run_.set_arg(4, rs);
            run_.start();
            run_.wait();
            ph.mark("run");
            fpga::XrtKernel::download(out_bo_, out_.data(), N * sizeof(kr::mr_oline));
            ph.mark("sel");
        } else {
            std::array<kr::mr_line*, kr::MR_CH> kp;
            std::array<uint64_t, kr::MR_CH> kn;
            for (int c = 0; c < kr::MR_CH; ++c) {
                kp[c] = reinterpret_cast<kr::mr_line*>(const_cast<int16_t*>(keys + c * kKeysPerCh));
                kn[c] = static_cast<uint64_t>(kr::MR_EPC) * kr::MR_HV;
            }
            fpga::timed_invoke(
                kr::moe_router_top, bit, static_cast<int>(N), xs, ws, wshift, rs,
                tapa::read_only_mmap<kr::mr_line>(reinterpret_cast<kr::mr_line*>(const_cast<int16_t*>(xq)),
                                                  N * kr::MR_HV),
                tapa::read_only_mmaps<kr::mr_line, kr::MR_CH>(kp, kn),
                tapa::read_only_mmap<kr::mr_fline>(reinterpret_cast<kr::mr_fline*>(const_cast<float*>(bias)),
                                                   kr::MR_E / 16),
                tapa::write_only_mmap<kr::mr_oline>(out_));
        }
        int32_t* ids = sel.data(here());
        float* w = sel.field_data<float>(1, here());
        for (size_t n = 0; n < N; ++n) {
            for (int i = 0; i < kr::MR_K; ++i) {
                ids[n * kr::MR_K + i] = out_[n][i];
                const int bits = out_[n][kr::MR_K + i];
                std::memcpy(&w[n * kr::MR_K + i], &bits, sizeof(float));
            }
        }
        ph.mark("out");
    }

private:
    std::shared_ptr<GroupedTopK> topk_;
    std::vector<kr::mr_oline> out_;
    std::shared_ptr<fpga::XrtKernel> kx_;
    uint64_t version_ = ~0ull;
    size_t cap_ = 0;
    std::vector<xrt::bo> key_bo_;
    xrt::bo bias_bo_, x_bo_, out_bo_;
    fpga::XrtRun run_;
};

}  // namespace

std::shared_ptr<RouteTopK> make_fpga_moe_router(std::shared_ptr<RouterScoring> score,
                                                std::shared_ptr<GroupedTopK> topk) {
    return std::make_shared<FpgaRouter>(std::move(score), std::move(topk));
}

}  // namespace moe
}  // namespace lib
}  // namespace heterollm
