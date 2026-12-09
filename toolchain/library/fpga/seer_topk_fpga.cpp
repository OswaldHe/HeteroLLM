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
            auto x = fpga::XrtKernel::get(bit, "indexer_top");
            std::vector<xrt::bo> in;
            for (int c = 0; c < layout::kChannels; ++c) {  // the kernel reloads all keys per call
                in.push_back(x->buffer(2 + c, raw_[c].size() * 4));
                fpga::XrtKernel::upload(in.back(), raw_[c].data(), raw_[c].size() * 4);
            }
            auto ids_bo = x->buffer(10, k::TOP_K * 4);
            auto run = x->kernel()(lpc_, 1, in[0], in[1], in[2], in[3], in[4], in[5], in[6], in[7], ids_bo);
            run.wait();
            fpga::XrtKernel::download(ids_bo, ids.data(), k::TOP_K * 4);
        } else {
            std::vector<std::vector<Line>> lines(layout::kChannels);
            for (int c = 0; c < layout::kChannels; ++c) {
                lines[c].resize(raw_[c].size() / 16);
                for (size_t i = 0; i < lines[c].size(); ++i)
                    for (int j = 0; j < 16; ++j) lines[c][i][j] = raw_[c][i * 16 + j];
            }
            std::vector<tapa::vec_t<int, 16>> topk(k::TOP_K / 16);
            fpga::timed_invoke(k::indexer_top, bit, lpc_, 1, tapa::read_only_mmaps<Line, layout::kChannels>(lines),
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
    uint64_t version_ = ~0ull;
};

}  // namespace

std::shared_ptr<IntScoreTopK> make_fpga_seer_topk(std::shared_ptr<GateIntScore> s, std::shared_ptr<IntTopK> r, size_t k) {
    return std::make_shared<FpgaSeerTopK>(std::move(s), std::move(r), k);
}

}  // namespace seer
}  // namespace lib
}  // namespace heterollm
