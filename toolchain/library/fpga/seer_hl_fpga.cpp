/**
 * @file seer_hl_fpga.cpp
 * @brief seer_topk / seer_threshold (variant=int) on the U55C with the
 *        HeteroLLM kernels (kernels/seerattention/seer_hl.h) as fused
 *        ComputeRel+Retrieval stages. Compiled with TAPA=1.
 *
 * Gate key n goes to channel n % 16 at local index n / 16 (4 lines of 32
 * int16), packed once per memory version and resident on the board; per call
 * only the 4-line query moves (a P2P DF buffer is passed to the kernel in
 * place). The kernels' results are exactly the functional definitions'
 * (integer scores; top-k ties to the lower id, threshold ids ascending).
 */
#include "kernel_includes.h"

namespace seer_hl_kernel {
#include "seer_hl.h"
}

#include <algorithm>

#include "../sparse_attention.h"
#include "heterollm/runtime/devices.h"
#include "xrt_kernel.h"
#include "xrt_p2p.h"

namespace heterollm {
namespace lib {
namespace seer {
namespace {

namespace k = seer_hl_kernel;

/// Resident gate keys in the kernels' channel layout, and the per-call query.
class SeerKeys {
public:
    /// Packs the keys when the memory version changed; true if it did.
    bool pack(const GateKeys16& g, Location here) {
        if (g.version() == version_) return false;
        if (g.changed_from(version_) == DataBase::kUnchanged) {  // a new version, same keys
            version_ = g.version();
            return false;
        }
        n_ = g.dim(0);
        kpc_ = std::max<size_t>(1, (n_ + k::SV_CH - 1) / k::SV_CH);
        const int16_t* src = g.data(here);
        for (int c = 0; c < k::SV_CH; ++c) raw_[c].assign(kpc_ * k::SV_DIM, 0);
        for (size_t n = 0; n < n_; ++n)
            std::copy(src + n * k::SV_DIM, src + (n + 1) * k::SV_DIM, raw_[n % k::SV_CH].begin() + (n / k::SV_CH) * k::SV_DIM);
        version_ = g.version();
        return true;
    }
    size_t n() const { return n_; }
    size_t kpc() const { return kpc_; }
    std::vector<int16_t>& channel(int c) { return raw_[c]; }
    std::vector<int16_t> (&channels())[k::SV_CH] { return raw_; }

    /// Board buffers of the key channels (kernel arguments first_arg ...), uploaded per version.
    void upload(fpga::XrtKernel& x, int first_arg) {
        bo_.clear();
        for (int c = 0; c < k::SV_CH; ++c) {
            bo_.push_back(x.buffer(first_arg + c, raw_[c].size() * 2));
            fpga::XrtKernel::upload(bo_.back(), raw_[c].data(), raw_[c].size() * 2);
        }
    }
    xrt::bo& bo(int c) { return bo_[static_cast<size_t>(c)]; }

private:
    size_t n_ = 0, kpc_ = 0;
    uint64_t version_ = ~0ull;
    std::vector<int16_t> raw_[k::SV_CH];
    std::vector<xrt::bo> bo_;
};

/// The query's DF replica if it is a P2P buffer (usable by the kernel in place).
fpga::XrtP2PBuffer* p2p_query(const SeerQuery& q) {
    return fpga::as_p2p(q.field(2).replicas[static_cast<size_t>(Location::DF)].get());
}

class FpgaSeerTopKHL : public IntScoreTopK {
public:
    FpgaSeerTopKHL(std::shared_ptr<GateIntScore> s, std::shared_ptr<IntTopK> r, size_t topk)
        : IntScoreTopK(std::move(s), std::move(r), "compute_rel+retrieval"), k_(topk) {
        if (topk <= static_cast<size_t>(k::SV_TOP_K)) declare_native({Location::DF});
    }

protected:
    void run_df_kernel(const GateKeys16& g, const SeerQuery& q, BlockIds& out) override {
        if (g.dim(1) != static_cast<size_t>(k::SV_DIM)) throw NotImplementedError("Seer kernels need d_gate 128");
        fpga::XrtPhases ph("seer");
        const bool repacked = keys_.pack(g, here());
        ph.mark("pack");
        const int16_t* qi = q.field_data<int16_t>(2, here());
        std::vector<int32_t> ids(k::SV_TOP_K);
        const std::string& bit = tapa_df::bitstream();
        const int n = static_cast<int>(keys_.n()), kpc = static_cast<int>(keys_.kpc());
        if (fpga::is_xclbin(bit)) {
            if (!x_ || repacked || !uploaded_) {
                x_ = fpga::XrtKernel::get(bit, "seer_topk_hl_top");
                keys_.upload(*x_, 3);
                q_ = x_->mapped_buffer(2, k::SV_DIM * 2);
                ids_ = x_->mapped_buffer(3 + k::SV_CH, k::SV_TOP_K * 4);
                run_ = fpga::XrtRun(x_);
                run_.set_arg(0, n);
                run_.set_arg(1, kpc);
                for (int c = 0; c < k::SV_CH; ++c) run_.set_arg(3 + c, keys_.bo(c));
                run_.set_arg(3 + k::SV_CH, ids_.bo);
                uploaded_ = true;
            }
            ph.mark("setup");
            if (auto* p = p2p_query(q)) {
                run_.set_arg(2, p->bo());  // the query the GPU wrote into FPGA HBM, in place
            } else {
                q_.write(qi, k::SV_DIM * 2);
                run_.set_arg(2, q_.bo);
            }
            ph.mark("query");
            run_.start();
            ph.mark("start");
            run_.wait();
            ph.mark("wait");
            ids_.read(ids.data(), k::SV_TOP_K * 4);
            ph.mark("ids");
        } else {
            std::vector<k::sv_line> qv(k::SV_LINES);
            for (int l = 0; l < k::SV_LINES; ++l)
                for (int j = 0; j < k::SV_LANES; ++j) qv[l][j] = qi[l * k::SV_LANES + j];
            fpga::timed_invoke(k::seer_topk_hl_top, bit, n, kpc, tapa::read_only_mmap<k::sv_line>(qv),
                               fpga::line_views<k::sv_line, k::SV_CH>(keys_.channels()), tapa::write_only_mmap<int>(ids));
        }
        size_t m = 0;  // ids best first, -1 past the keys
        while (m < ids.size() && ids[m] >= 0) ++m;
        const size_t kk = std::min(k_, m);
        out.resize({kk});
        std::copy(ids.begin(), ids.begin() + static_cast<long>(kk), out.data(here()));
        ph.mark("out");
    }

private:
    size_t k_;
    SeerKeys keys_;
    bool uploaded_ = false;
    std::shared_ptr<fpga::XrtKernel> x_;
    fpga::XrtKernel::Mapped q_, ids_;
    fpga::XrtRun run_;
};

class FpgaSeerThresholdHL : public IntScoreThreshold {
public:
    FpgaSeerThresholdHL(std::shared_ptr<GateIntScore> s, std::shared_ptr<IntThreshold> r, int t)
        : IntScoreThreshold(std::move(s), std::move(r), "compute_rel+retrieval"), t_(t) {
        declare_native({Location::DF});
    }

protected:
    void run_df_kernel(const GateKeys16& g, const SeerQuery& q, BlockIds& out) override {
        if (g.dim(1) != static_cast<size_t>(k::SV_DIM)) throw NotImplementedError("Seer kernels need d_gate 128");
        fpga::XrtPhases ph("seer");
        const bool repacked = keys_.pack(g, here());
        ph.mark("pack");
        const int16_t* qi = q.field_data<int16_t>(2, here());
        const int n = static_cast<int>(keys_.n()), kpc = static_cast<int>(keys_.kpc());
        std::vector<int32_t> ids(keys_.n() + 1, 0);  // [count, ids ascending]
        const std::string& bit = tapa_df::bitstream();
        if (fpga::is_xclbin(bit)) {
            if (!x_ || repacked || !uploaded_) {
                x_ = fpga::XrtKernel::get(bit, "seer_threshold_hl_top");
                keys_.upload(*x_, 4);
                q_ = x_->mapped_buffer(3, k::SV_DIM * 2);
                ids_ = x_->mapped_buffer(4 + k::SV_CH, ids.size() * 4);
                run_ = fpga::XrtRun(x_);
                run_.set_arg(0, n);
                run_.set_arg(1, kpc);
                run_.set_arg(2, static_cast<int64_t>(t_));
                for (int c = 0; c < k::SV_CH; ++c) run_.set_arg(4 + c, keys_.bo(c));
                run_.set_arg(4 + k::SV_CH, ids_.bo);
                uploaded_ = true;
            }
            ph.mark("setup");
            if (auto* p = p2p_query(q)) {
                run_.set_arg(3, p->bo());
            } else {
                q_.write(qi, k::SV_DIM * 2);
                run_.set_arg(3, q_.bo);
            }
            ph.mark("query");
            run_.start();
            ph.mark("start");
            run_.wait();
            ph.mark("wait");
            // the count and every possible id in one transfer: a small DMA costs its ~15 us latency
            // whatever its size (16 KB at 4096 blocks), a second one for the ids another 15 us
            ids_.read(ids.data(), (keys_.n() + 1) * 4);
            ph.mark("ids");
        } else {
            std::vector<k::sv_line> qv(k::SV_LINES);
            for (int l = 0; l < k::SV_LINES; ++l)
                for (int j = 0; j < k::SV_LANES; ++j) qv[l][j] = qi[l * k::SV_LANES + j];
            fpga::timed_invoke(k::seer_threshold_hl_top, bit, n, kpc, ap_int<64>(t_), tapa::read_only_mmap<k::sv_line>(qv),
                               fpga::line_views<k::sv_line, k::SV_CH>(keys_.channels()), tapa::write_only_mmap<int>(ids));
        }
        const size_t cnt = std::min<size_t>(static_cast<size_t>(std::max(ids[0], 0)), keys_.n());
        out.resize({cnt});
        std::copy(ids.begin() + 1, ids.begin() + 1 + static_cast<long>(cnt), out.data(here()));
        ph.mark("out");
    }

private:
    int t_;
    SeerKeys keys_;
    bool uploaded_ = false;
    std::shared_ptr<fpga::XrtKernel> x_;
    fpga::XrtKernel::Mapped q_, ids_;
    fpga::XrtRun run_;
};

}  // namespace

std::shared_ptr<IntScoreTopK> make_fpga_seer_topk_hl(std::shared_ptr<GateIntScore> s, std::shared_ptr<IntTopK> r, size_t k) {
    return std::make_shared<FpgaSeerTopKHL>(std::move(s), std::move(r), k);
}

std::shared_ptr<IntScoreThreshold> make_fpga_seer_threshold_hl(std::shared_ptr<GateIntScore> s,
                                                               std::shared_ptr<IntThreshold> r, int threshold) {
    return std::make_shared<FpgaSeerThresholdHL>(std::move(s), std::move(r), threshold);
}

}  // namespace seer
}  // namespace lib
}  // namespace heterollm
