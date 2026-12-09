/**
 * @file lserve_fpga.cpp
 * @brief LServe page bound + top-k on the U55C (kernels/lserve/lserve_bound.h)
 *        as a fused ComputeRel+Retrieval stage. Compiled with TAPA=1.
 *
 * Page p lives in channel p % 8 at local index p / 8, as 8 lines of 32 int16
 * (min/max interleaved per 32-dimension chunk); the layout is packed once per
 * PageMinMax version. The kernel returns 64 page ids in no particular order;
 * the wrapper drops padding pages and re-ranks with the exact bounds.
 */
#include "kernel_includes.h"

namespace lserve_bound_kernel {
#include "lserve_bound.h"
}

#include <algorithm>

#include "../sparse_attention.h"
#include "heterollm/runtime/devices.h"
#include "xrt_kernel.h"

namespace heterollm {
namespace lib {
namespace lserve {
namespace {

using namespace lserve_bound_kernel;

class FpgaLServe : public BoundTopK {
public:
    FpgaLServe(std::shared_ptr<MinMaxScore> score, std::shared_ptr<PageTopK> topk, size_t k)
        : BoundTopK(std::move(score), std::move(topk), "compute_rel+retrieval"), k_(k) {
        if (k <= static_cast<size_t>(LB_TOP_K)) declare_native({Location::DF});
    }

protected:
    void run_df_kernel(const PageMinMax& idx, const AttnQuery& q, BlockIds& out) override {
        const size_t P = idx.dim(0), D = idx.dim(2);
        if (D != static_cast<size_t>(LB_DIM)) throw NotImplementedError("FPGA LServe kernel needs head_dim 128");
        if (idx.version() != packed_version_) pack_(idx);
        const int16_t* qi = q.field_data<int16_t>(1, here());
        std::vector<int32_t> ids(LB_TOP_K);
        const std::string& bit = tapa_df::bitstream();
        if (fpga::is_xclbin(bit)) {
            if (!xrt_ || xrt_version_ != packed_version_) {
                xrt_ = fpga::XrtKernel::get(bit, "lserve_bound_top");
                for (int c = 0; c < LB_CHANNELS; ++c) {
                    page_bo_[c] = xrt_->buffer(3 + c, raw_[c].size() * 2);
                    fpga::XrtKernel::upload(page_bo_[c], raw_[c].data(), raw_[c].size() * 2);
                }
                q_bo_ = xrt_->buffer(2, LB_DIM * 2);
                ids_bo_ = xrt_->buffer(3 + LB_CHANNELS, LB_TOP_K * 4);
                xrt_version_ = packed_version_;
            }
            fpga::XrtKernel::upload(q_bo_, qi, LB_DIM * 2);
            auto run = xrt_->kernel()(static_cast<int>(P), static_cast<int>(pages_per_ch_), q_bo_, page_bo_[0], page_bo_[1],
                                      page_bo_[2], page_bo_[3], page_bo_[4], page_bo_[5], page_bo_[6], page_bo_[7], ids_bo_);
            run.wait();
            fpga::XrtKernel::download(ids_bo_, ids.data(), LB_TOP_K * 4);
        } else {
            std::vector<lb_line> qv(LB_CHUNKS);
            for (int c = 0; c < LB_CHUNKS; ++c)
                for (int j = 0; j < LB_LANES; ++j) qv[c][j] = qi[c * LB_LANES + j];
            std::vector<std::vector<lb_line>> pages(LB_CHANNELS);
            for (int c = 0; c < LB_CHANNELS; ++c) {
                pages[c].resize(raw_[c].size() / LB_LANES);
                for (size_t i = 0; i < pages[c].size(); ++i)
                    for (int j = 0; j < LB_LANES; ++j) pages[c][i][j] = raw_[c][i * LB_LANES + j];
            }
            tapa::invoke(lserve_bound_top, bit, static_cast<int>(P), static_cast<int>(pages_per_ch_),
                         tapa::read_only_mmap<lb_line>(qv), tapa::read_only_mmaps<lb_line, LB_CHANNELS>(pages),
                         tapa::write_only_mmap<int>(ids));
        }
        // Canonical order: exact bounds, score descending, page id ascending.
        const int16_t* mm = idx.data(here());
        std::vector<std::pair<float, int32_t>> hits;
        for (int32_t p : ids) {
            if (p < 0 || static_cast<size_t>(p) >= P) continue;
            int64_t bound = 0;
            for (size_t d = 0; d < D; ++d)
                bound += std::max<int32_t>(qi[d] * mm[(p * 2) * D + d], qi[d] * mm[(p * 2 + 1) * D + d]);
            hits.push_back({static_cast<float>(bound), p});
        }
        std::sort(hits.begin(), hits.end(),
                  [](auto& a, auto& b) { return a.first > b.first || (a.first == b.first && a.second < b.second); });
        const size_t k = std::min(k_, hits.size());
        out.resize({k});
        for (size_t i = 0; i < k; ++i) out.data(here())[i] = hits[i].second;
    }

private:
    void pack_(const PageMinMax& idx) {
        const size_t P = idx.dim(0), D = idx.dim(2);
        pages_per_ch_ = (std::max<size_t>(P, LB_TOP_K) + LB_CHANNELS - 1) / LB_CHANNELS;
        const int16_t* mm = idx.data(here());
        for (auto& ch : raw_) ch.assign(pages_per_ch_ * LB_LINES_PER_PAGE * LB_LANES, 0);
        for (size_t p = 0; p < P; ++p) {
            int16_t* dst = &raw_[p % LB_CHANNELS][(p / LB_CHANNELS) * LB_LINES_PER_PAGE * LB_LANES];
            for (int c = 0; c < LB_CHUNKS; ++c)
                for (int j = 0; j < LB_LANES; ++j) {
                    dst[(2 * c) * LB_LANES + j] = mm[(p * 2) * D + c * LB_LANES + j];
                    dst[(2 * c + 1) * LB_LANES + j] = mm[(p * 2 + 1) * D + c * LB_LANES + j];
                }
        }
        packed_version_ = idx.version();
    }

    size_t k_, pages_per_ch_ = 0;
    std::vector<int16_t> raw_[LB_CHANNELS];
    uint64_t packed_version_ = ~0ull;
    std::shared_ptr<fpga::XrtKernel> xrt_;
    xrt::bo page_bo_[LB_CHANNELS], q_bo_, ids_bo_;
    uint64_t xrt_version_ = ~0ull;
};

}  // namespace

std::shared_ptr<BoundTopK> make_fpga_lserve(std::shared_ptr<MinMaxScore> score, std::shared_ptr<PageTopK> topk,
                                            size_t top_k) {
    return std::make_shared<FpgaLServe>(std::move(score), std::move(topk), top_k);
}

}  // namespace lserve
}  // namespace lib
}  // namespace heterollm
