/**
 * @file seer_topk_fpga.cpp
 * @brief seer_topk (variant=int) on the U55C: the manual-deployment
 *        token-budget kernel (kernels/seerattention/indexer_seer_token_budget.h)
 *        as a fused ComputeRel+Retrieval stage. Compiled with TAPA=1.
 *
 * The kernel scores its last 128-position block without masking positions
 * past the appended key. Keys are padded with sentinels up to 128 m - 16 per
 * channel so only the 15 positions after the appended key are never written
 * (zero in csim, stale on the board); hits there are dropped. Returned stream
 * ids r_k * 1024 + channel * 128 + i map to position 128 r_k + i of the channel.
 */
#include "kernel_includes.h"

namespace seer_topk_kernel {
#include "indexer_seer_token_budget.h"
}

#include <algorithm>
#include <climits>

#include "../sparse_attention.h"
#include "heterollm/runtime/devices.h"
#include "seer_layout.h"
#include "xrt_kernel.h"

namespace heterollm {
namespace lib {
namespace seer {
namespace {

namespace k = seer_topk_kernel;
using Line = tapa::vec_t<ap_uint<32>, 16>;

class FpgaSeerTopK : public IntScoreTopK {
public:
    FpgaSeerTopK(std::shared_ptr<GateIntScore> s, std::shared_ptr<IntTopK> r, size_t topk)
        : IntScoreTopK(std::move(s), std::move(r), "compute_rel+retrieval"), k_(topk) {
        if (topk <= static_cast<size_t>(k::TOP_K)) declare_native({Location::DF});
    }

protected:
    void run_df_kernel(const GateKeys16& g, const SeerQuery& q, BlockIds& out) override {
        const size_t N = g.dim(0), D = g.dim(1);
        if (D != static_cast<size_t>(layout::kDim)) throw NotImplementedError("Seer kernels need d_gate 128");
        const int16_t* qi = q.field_data<int16_t>(2, here());
        if (g.version() != version_ && g.changed_from(version_) == DataBase::kUnchanged) {  // same keys
            if (xrt_version_ == version_) xrt_version_ = g.version();
            version_ = g.version();
        }
        if (g.version() != version_) {
            const size_t need = (N + layout::kChannels - 1) / layout::kChannels;
            lpc_ = static_cast<int>((need + 16 + 127) / 128 * 128 - 16);
            if (lpc_ > k::MAX_LEN_PER_CNL) throw NotImplementedError("too many gate keys for the Seer kernel");
            layout::pack_keys(raw_, g.data(here()), N, lpc_);
            version_ = g.version();
        }
        layout::write_query(raw_, qi, N, lpc_);
        std::vector<int32_t> ids(k::TOP_K);
        const std::string& bit = tapa_df::bitstream();
        if (fpga::is_xclbin(bit)) {
            if (!x_ || xrt_version_ != version_) {  // keys resident per version
                x_ = fpga::XrtKernel::get(bit, "indexer_top");
                keys_.clear();
                for (int c = 0; c < layout::kChannels; ++c) {
                    keys_.push_back(x_->mapped_buffer(2 + c, raw_[c].size() * 4));
                    keys_.back().write(raw_[c].data(), raw_[c].size() * 4);
                }
                ids_ = x_->mapped_buffer(10, k::TOP_K * 4);
                run_ = xrt::run(x_->kernel());
                run_.set_arg(0, lpc_);
                run_.set_arg(1, 1);
                for (int c = 0; c < layout::kChannels; ++c) run_.set_arg(2 + c, keys_[c].bo);
                run_.set_arg(10, ids_.bo);
                xrt_version_ = version_;
            } else {  // per call only the query, the appended key and the padding keys change
                for (int c = 0; c < layout::kChannels; ++c) {
                    const int from = layout::dirty_from(c, N, lpc_);
                    keys_[c].write(&raw_[c][size_t(from) * 16], layout::tail_bytes(raw_[c], from), size_t(from) * 64);
                }
            }
            run_.start();
            run_.wait();
            ids_.read(ids.data(), k::TOP_K * 4);
        } else {
            std::vector<tapa::vec_t<int, 16>> topk(k::TOP_K / 16);
            fpga::timed_invoke(k::indexer_top, bit, lpc_, 1, fpga::line_views<Line, layout::kChannels>(raw_),
                         tapa::write_only_mmap<tapa::vec_t<int, 16>>(topk));
            for (int i = 0; i < k::TOP_K; ++i) ids[i] = topk[i / 16][i % 16];
        }
        const int16_t* kk = g.data(here());
        std::vector<std::pair<float, int32_t>> hits;
        for (int32_t id : ids) {
            const int c = (id % 1024) / 128, pos = (id / 1024) * 128 + id % 128;
            const size_t gidx = static_cast<size_t>(c) * lpc_ + pos;
            if (id < 0 || pos >= lpc_ || gidx >= N) continue;
            int64_t dot = 0;
            for (size_t d = 0; d < D; ++d) dot += qi[d] * kk[gidx * D + d];
            hits.push_back({static_cast<float>(dot), static_cast<int32_t>(gidx)});
        }
        std::sort(hits.begin(), hits.end(),
                  [](auto& a, auto& b) { return a.first > b.first || (a.first == b.first && a.second < b.second); });
        const size_t n = std::min(k_, hits.size());
        out.resize({n});
        for (size_t i = 0; i < n; ++i) out.data(here())[i] = hits[i].second;
    }

private:
    size_t k_;
    int lpc_ = 0;
    std::vector<uint32_t> raw_[layout::kChannels];
    uint64_t version_ = ~0ull, xrt_version_ = ~0ull;
    std::shared_ptr<fpga::XrtKernel> x_;
    std::vector<fpga::XrtKernel::Mapped> keys_;
    fpga::XrtKernel::Mapped ids_;
    xrt::run run_;
};

}  // namespace

std::shared_ptr<IntScoreTopK> make_fpga_seer_topk(std::shared_ptr<GateIntScore> s, std::shared_ptr<IntTopK> r, size_t k) {
    return std::make_shared<FpgaSeerTopK>(std::move(s), std::move(r), k);
}

}  // namespace seer
}  // namespace lib
}  // namespace heterollm
