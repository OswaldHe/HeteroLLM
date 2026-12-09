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
            auto x = fpga::XrtKernel::get(bit, "indexer_top");
            std::vector<xrt::bo> in, outb;
            for (int c = 0; c < layout::kChannels; ++c) {  // the whole key set is re-sent: this kernel reloads it per call
                in.push_back(x->buffer(3 + c, raw_[c].size() * 4));
                fpga::XrtKernel::upload(in.back(), raw_[c].data(), raw_[c].size() * 4);
                outb.push_back(x->buffer(11 + c, words * 16));
            }
            auto run = x->kernel()(lpc_, 1, t_, in[0], in[1], in[2], in[3], in[4], in[5], in[6], in[7], outb[0], outb[1],
                                   outb[2], outb[3], outb[4], outb[5], outb[6], outb[7]);
            run.wait();
            std::vector<uint32_t> w(words * 4);
            for (int c = 0; c < layout::kChannels; ++c) {
                fpga::XrtKernel::download(outb[c], w.data(), words * 16);
                for (int i = 0; i < words; ++i)
                    for (int b = 0; b < 4; ++b) bits[c][i](b * 32 + 31, b * 32) = w[i * 4 + b];
            }
        } else {
            std::vector<std::vector<Line>> lines(layout::kChannels);
            for (int c = 0; c < layout::kChannels; ++c) {
                lines[c].resize(raw_[c].size() / 16);
                for (size_t i = 0; i < lines[c].size(); ++i)
                    for (int j = 0; j < 16; ++j) lines[c][i][j] = raw_[c][i * 16 + j];
            }
            fpga::timed_invoke(k::indexer_top, bit, lpc_, 1, t_, tapa::read_only_mmaps<Line, layout::kChannels>(lines),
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
    uint64_t version_ = ~0ull;
};

}  // namespace

std::shared_ptr<IntScoreThreshold> make_fpga_seer_threshold(std::shared_ptr<GateIntScore> s,
                                                            std::shared_ptr<IntThreshold> r, int threshold) {
    return std::make_shared<FpgaSeerThreshold>(std::move(s), std::move(r), threshold);
}

}  // namespace seer
}  // namespace lib
}  // namespace heterollm
