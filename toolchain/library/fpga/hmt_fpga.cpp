/**
 * @file hmt_fpga.cpp
 * @brief HMT / Titans cross attention + soft recall on the U55C
 *        (kernels/hmt/hmt_recall.h) as a fused ComputeRel+Retrieval DF stage.
 *        Compiled with TAPA=1.
 *
 * Keys are split by dimension over 4 channels (32 dims each) and the memory
 * bank by column over 16 channels (256 columns each), once per data version;
 * per call only the query (128 floats) goes in and the recalled vector
 * (4096 floats) comes out.
 */
#include "kernel_includes.h"

namespace hmt_kernel {
#include "hmt_recall.h"
}

#include <array>

#include "../recurrent.h"
#include "heterollm/runtime/devices.h"
#include "xrt_kernel.h"
#include "xrt_p2p.h"

namespace heterollm {
namespace lib {
namespace hmt {
namespace {

namespace k = hmt_kernel;
using Line = k::hmt_line_t;

class FpgaRecall : public RecallFused {
public:
    FpgaRecall(std::shared_ptr<CrossAttention> a, std::shared_ptr<SoftRecall> r)
        : RecallFused(std::move(a), std::move(r), "compute_rel+retrieval") {
        declare_native({Location::DF});
    }

protected:
    void run_df_kernel(const MemoryKeys& keys, const SegmentQuery& q, const MemoryBank& m, RecalledMemory& r) override {
        const size_t N = keys.dim(0);
        if (keys.dim(1) != static_cast<size_t>(k::HMT_DK) || m.dim(1) != static_cast<size_t>(k::HMT_D_MODEL) ||
            m.dim(0) != N || q.numel() != static_cast<size_t>(k::HMT_DK))
            throw NotImplementedError("hmt FPGA kernel: needs d_key 128 and d_model 4096");
        if (N > static_cast<size_t>(k::HMT_MAX_N)) throw NotImplementedError("hmt FPGA kernel: at most 2^18 memories");
        if (keys.version() != key_version_ && keys.changed_from(key_version_) == DataBase::kUnchanged)
            key_version_ = keys.version();  // the same keys: packed and resident ones stay
        if (m.version() != mem_version_ && m.changed_from(mem_version_) == DataBase::kUnchanged) mem_version_ = m.version();
        if (keys.version() != key_version_) {
            pack(keys.data(here()), N, k::HMT_DK, k::HMT_KCH, key_ch_);
            key_version_ = keys.version();
            key_bo_.clear();
        }
        if (m.version() != mem_version_) {
            pack(m.data(here()), N, k::HMT_D_MODEL, k::HMT_MCH, mem_ch_);
            mem_version_ = m.version();
            mem_bo_.clear();
        }
        std::vector<Line> qv(k::HMT_DK / 16), out(k::HMT_D_MODEL / 16);
        const std::string& bit = tapa_df::bitstream();
        if (fpga::is_xclbin(bit)) {
            r.resize({static_cast<size_t>(k::HMT_D_MODEL)});
            auto* q_p2p = fpga::as_p2p(q.field(0).replicas[static_cast<size_t>(Location::DF)].get());
            auto* r_p2p = fpga::as_p2p(r.field(0).replicas[static_cast<size_t>(Location::DF)].get());
            if (q_p2p && r_p2p && run_xrt_zero_copy(bit, static_cast<int>(N), *q_p2p, *r_p2p)) return;
            std::memcpy(qv.data(), q.data(here()), k::HMT_DK * sizeof(float));
            run_xrt(bit, static_cast<int>(N), qv, out);
        } else {
            std::memcpy(qv.data(), q.data(here()), k::HMT_DK * sizeof(float));
            fpga::timed_invoke(k::hmt_recall_top, bit, static_cast<int>(N), tapa::read_only_mmap<Line>(qv),
                               tapa::read_only_mmaps<Line, k::HMT_KCH>(key_ch_), tapa::read_only_mmaps<Line, k::HMT_MCH>(mem_ch_),
                               tapa::write_only_mmap<Line>(out));
        }
        r.resize({static_cast<size_t>(k::HMT_D_MODEL)});
        std::memcpy(r.data(here()), out.data(), k::HMT_D_MODEL * sizeof(float));
    }

private:
    /// Channel c gets columns [c W / C, (c + 1) W / C) of every row of src [N, W].
    template <size_t C>
    static void pack(const float* src, size_t N, size_t W, size_t, std::array<std::vector<Line>, C>& ch) {
        const size_t w = W / C;
        for (size_t c = 0; c < C; ++c) {
            ch[c].assign(N * w / 16, Line{});
            auto* dst = reinterpret_cast<float*>(ch[c].data());
            for (size_t n = 0; n < N; ++n) std::memcpy(dst + n * w, src + n * W + c * w, w * sizeof(float));
        }
    }

    void upload_resident(fpga::XrtKernel& x) {
        if (key_bo_.empty())
            for (int c = 0; c < k::HMT_KCH; ++c) {
                key_bo_.push_back(x.buffer(2 + c, key_ch_[c].size() * sizeof(Line)));
                fpga::XrtKernel::upload(key_bo_.back(), key_ch_[c].data(), key_ch_[c].size() * sizeof(Line));
            }
        if (mem_bo_.empty())
            for (int c = 0; c < k::HMT_MCH; ++c) {
                mem_bo_.push_back(x.buffer(2 + k::HMT_KCH + c, mem_ch_[c].size() * sizeof(Line)));
                fpga::XrtKernel::upload(mem_bo_.back(), mem_ch_[c].data(), mem_ch_[c].size() * sizeof(Line));
            }
    }

    /// The query and the recalled vector stay in their P2P DF buffers: the GPU wrote the
    /// query there and reads the result from there; the kernel uses them in place.
    /// False if the bitstream's q/out ports cannot reach those buffers' bank.
    bool run_xrt_zero_copy(const std::string& bit, int N, fpga::XrtP2PBuffer& q, fpga::XrtP2PBuffer& r) {
        auto x = fpga::XrtKernel::get(bit, "hmt_recall_top");
        upload_resident(*x);
        try {
            xrt::run run(x->kernel());
            run.set_arg(0, N);
            run.set_arg(1, q.bo());
            for (int c = 0; c < k::HMT_KCH; ++c) run.set_arg(2 + c, key_bo_[c]);
            for (int c = 0; c < k::HMT_MCH; ++c) run.set_arg(2 + k::HMT_KCH + c, mem_bo_[c]);
            run.set_arg(2 + k::HMT_KCH + k::HMT_MCH, r.bo());
            run.start();
            run.wait();
            return true;
        } catch (const std::exception&) {
            return false;
        }
    }

    void run_xrt(const std::string& bit, int N, const std::vector<Line>& qv, std::vector<Line>& out) {
        auto x = fpga::XrtKernel::get(bit, "hmt_recall_top");
        upload_resident(*x);
        auto qb = x->buffer(1, qv.size() * sizeof(Line));
        fpga::XrtKernel::upload(qb, qv.data(), qv.size() * sizeof(Line));
        auto ob = x->buffer(2 + k::HMT_KCH + k::HMT_MCH, out.size() * sizeof(Line));
        xrt::run run(x->kernel());
        run.set_arg(0, N);
        run.set_arg(1, qb);
        for (int c = 0; c < k::HMT_KCH; ++c) run.set_arg(2 + c, key_bo_[c]);
        for (int c = 0; c < k::HMT_MCH; ++c) run.set_arg(2 + k::HMT_KCH + c, mem_bo_[c]);
        run.set_arg(2 + k::HMT_KCH + k::HMT_MCH, ob);
        run.start();
        run.wait();
        fpga::XrtKernel::download(ob, out.data(), out.size() * sizeof(Line));
    }

    std::array<std::vector<Line>, k::HMT_KCH> key_ch_;
    std::array<std::vector<Line>, k::HMT_MCH> mem_ch_;
    std::vector<xrt::bo> key_bo_, mem_bo_;
    uint64_t key_version_ = ~0ull, mem_version_ = ~0ull;
};

}  // namespace

std::shared_ptr<RecallFused> make_fpga_hmt(std::shared_ptr<CrossAttention> attn, std::shared_ptr<SoftRecall> recall) {
    return std::make_shared<FpgaRecall>(std::move(attn), std::move(recall));
}

}  // namespace hmt
}  // namespace lib
}  // namespace heterollm
