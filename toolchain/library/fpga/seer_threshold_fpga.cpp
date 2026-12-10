/**
 * @file seer_threshold_fpga.cpp
 * @brief seer_threshold (variant=int) on the U55C: the manual-deployment
 *        threshold kernel (kernels/seerattention/indexer_seer_threshold.h)
 *        as a fused ComputeRel+Retrieval stage. Compiled with TAPA=1.
 *        Bits are per position, so the kernel's unmasked tail (positions past
 *        the appended key) is simply ignored.
 */
#include "kernel_includes.h"

namespace seer_threshold_kernel {
#include "indexer_seer_threshold.h"
}

#include "../sparse_attention.h"
#include "heterollm/runtime/devices.h"
#include "seer_layout.h"
#include "xrt_kernel.h"

namespace heterollm {
namespace lib {
namespace seer {
namespace {

namespace k = seer_threshold_kernel;
using Line = tapa::vec_t<ap_uint<32>, 16>;

class FpgaSeerThreshold : public IntScoreThreshold {
public:
    FpgaSeerThreshold(std::shared_ptr<GateIntScore> s, std::shared_ptr<IntThreshold> r, int t)
        : IntScoreThreshold(std::move(s), std::move(r), "compute_rel+retrieval"), t_(t) {
        declare_native({Location::DF});
    }

protected:
    void run_df_kernel(const GateKeys16& g, const SeerQuery& q, BlockIds& out) override {
        const size_t N = g.dim(0);
        if (g.dim(1) != static_cast<size_t>(layout::kDim)) throw NotImplementedError("Seer kernels need d_gate 128");
        if (g.version() != version_ && g.changed_from(version_) == DataBase::kUnchanged) {  // same keys
            if (xrt_version_ == version_) xrt_version_ = g.version();
            version_ = g.version();
        }
        if (g.version() != version_) {
            lpc_ = static_cast<int>((N + layout::kChannels * 16 - 1) / (layout::kChannels * 16) * 16);
            if (lpc_ > k::MAX_LEN_PER_CNL) throw NotImplementedError("too many gate keys for the Seer kernel");
            layout::pack_keys(raw_, g.data(here()), N, lpc_);
            version_ = g.version();
        }
        layout::write_query(raw_, q.field_data<int16_t>(2, here()), N, lpc_);
        const int words = (lpc_ + 128) >> 7;
        std::vector<std::vector<ap_uint<128>>> bits(layout::kChannels, std::vector<ap_uint<128>>(words, ap_uint<128>(0)));
        const std::string& bit = tapa_df::bitstream();
        if (fpga::is_xclbin(bit)) {
            if (!x_ || xrt_version_ != version_) {  // keys resident per version
                x_ = fpga::XrtKernel::get(bit, "indexer_top");
                keys_.clear();
                bits_.clear();
                run_ = xrt::run(x_->kernel());
                run_.set_arg(0, lpc_);
                run_.set_arg(1, 1);
                run_.set_arg(2, t_);
                for (int c = 0; c < layout::kChannels; ++c) {
                    keys_.push_back(x_->mapped_buffer(3 + c, raw_[c].size() * 4));
                    keys_.back().write(raw_[c].data(), raw_[c].size() * 4);
                    bits_.push_back(x_->mapped_buffer(11 + c, size_t(words) * 16));
                    run_.set_arg(3 + c, keys_[c].bo);
                    run_.set_arg(11 + c, bits_[c].bo);
                }
                xrt_version_ = version_;
            } else {  // per call only the query, the appended key and the padding keys change
                for (int c = 0; c < layout::kChannels; ++c) {
                    const int from = layout::dirty_from(c, N, lpc_);
                    keys_[c].write(&raw_[c][size_t(from) * 16], layout::tail_bytes(raw_[c], from), size_t(from) * 64);
                }
            }
            run_.start();
            run_.wait();
            std::vector<uint32_t> w(words * 4);
            for (int c = 0; c < layout::kChannels; ++c) {
                bits_[c].read(w.data(), words * 16);
                for (int i = 0; i < words; ++i)
                    for (int b = 0; b < 4; ++b) bits[c][i](b * 32 + 31, b * 32) = w[i * 4 + b];
            }
        } else {
            fpga::timed_invoke(k::indexer_top, bit, lpc_, 1, t_, fpga::line_views<Line, layout::kChannels>(raw_),
                         tapa::write_only_mmaps<ap_uint<128>, layout::kChannels>(bits));
        }
        std::vector<int32_t> sel;  // ascending: channels hold contiguous ranges
        for (int c = 0; c < layout::kChannels; ++c)
            for (int pos = 0; pos < lpc_; ++pos) {
                const size_t gidx = static_cast<size_t>(c) * lpc_ + pos;
                if (gidx < N && bits[c][pos >> 7][pos & 127]) sel.push_back(static_cast<int32_t>(gidx));
            }
        out.resize({sel.size()});
        std::copy(sel.begin(), sel.end(), out.data(here()));
    }

private:
    int t_, lpc_ = 0;
    std::vector<uint32_t> raw_[layout::kChannels];
    uint64_t version_ = ~0ull, xrt_version_ = ~0ull;
    std::shared_ptr<fpga::XrtKernel> x_;
    std::vector<fpga::XrtKernel::Mapped> keys_, bits_;
    xrt::run run_;
};

}  // namespace

std::shared_ptr<IntScoreThreshold> make_fpga_seer_threshold(std::shared_ptr<GateIntScore> s,
                                                            std::shared_ptr<IntThreshold> r, int threshold) {
    return std::make_shared<FpgaSeerThreshold>(std::move(s), std::move(r), threshold);
}

}  // namespace seer
}  // namespace lib
}  // namespace heterollm
