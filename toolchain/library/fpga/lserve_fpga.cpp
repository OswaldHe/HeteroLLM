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
namespace lserve_long_kernel {
#include "indexer_lserve_long.h"
}

#include <algorithm>
#include <climits>
#include <set>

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
        fpga::XrtPhases ph("lserve");
        if (idx.version() != packed_version_ && idx.changed_from(packed_version_) == DataBase::kUnchanged) {
            if (xrt_version_ == packed_version_) xrt_version_ = idx.version();  // resident pages still valid
            packed_version_ = idx.version();
        }
        if (idx.version() != packed_version_) pack_(idx);
        ph.mark("pack");
        const int16_t* qi = q.field_data<int16_t>(1, here());
        std::vector<int32_t> ids(LB_TOP_K);
        const std::string& bit = tapa_df::bitstream();
        if (fpga::is_xclbin(bit)) {
            if (!xrt_ || xrt_version_ != packed_version_) {  // pages resident per version
                xrt_ = fpga::XrtKernel::get(bit, "lserve_bound_top");
                for (int c = 0; c < LB_CHANNELS; ++c) {
                    page_bo_[c] = xrt_->buffer(3 + c, raw_[c].size() * 2);
                    fpga::XrtKernel::upload(page_bo_[c], raw_[c].data(), raw_[c].size() * 2);
                }
                q_ = xrt_->mapped_buffer(2, LB_DIM * 2);
                ids_ = xrt_->mapped_buffer(3 + LB_CHANNELS, LB_TOP_K * 4);
                run_ = fpga::XrtRun(xrt_);
                run_.set_arg(0, static_cast<int>(P));
                run_.set_arg(1, static_cast<int>(pages_per_ch_));
                run_.set_arg(2, q_.bo);
                for (int c = 0; c < LB_CHANNELS; ++c) run_.set_arg(3 + c, page_bo_[c]);
                run_.set_arg(3 + LB_CHANNELS, ids_.bo);
                xrt_version_ = packed_version_;
            }
            ph.mark("setup");
            q_.write(qi, LB_DIM * 2);
            ph.mark("query");
            run_.start();
            ph.mark("start");
            run_.wait();
            ph.mark("wait");
            ids_.read(ids.data(), LB_TOP_K * 4);
            ph.mark("ids");
        } else {
            std::vector<lb_line> qv(LB_CHUNKS);
            for (int c = 0; c < LB_CHUNKS; ++c)
                for (int j = 0; j < LB_LANES; ++j) qv[c][j] = qi[c * LB_LANES + j];
            static_assert(sizeof(lb_line) == LB_LANES * sizeof(int16_t), "lb_line must be packed int16");
            fpga::timed_invoke(lserve_bound_top, bit, static_cast<int>(P), static_cast<int>(pages_per_ch_),
                         tapa::read_only_mmap<lb_line>(qv), fpga::line_views<lb_line, LB_CHANNELS>(raw_),
                         tapa::write_only_mmap<int>(ids));
        }
        // The kernel's top-k is in canonical order (exact bound descending, page id
        // ascending; -1 past the real pages): the first k ids are the result.
        size_t n = 0;
        while (n < ids.size() && ids[n] >= 0 && static_cast<size_t>(ids[n]) < P) ++n;
        const size_t k = std::min(k_, n);
        out.resize({k});
        std::copy(ids.begin(), ids.begin() + static_cast<long>(k), out.data(here()));
        ph.mark("out");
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
    xrt::bo page_bo_[LB_CHANNELS];
    fpga::XrtKernel::Mapped q_, ids_;
    fpga::XrtRun run_;
    uint64_t xrt_version_ = ~0ull;
};

// ---------------------------------------------------------------------------
// variant=maxdot: the manual-deployment kernel (indexer_lserve_long.h).
// Keys are split contiguously over 5 active channels (3 more are dummies);
// per channel: 16-key blocks in BRAM, 8-key groups in URAM and off-chip, then
// (query, new key) and, for the off-chip tail, the tail again plus the new key,
// following kernels/lserve/indexer_lserve_long_tb.cpp with NUM_QUERY = 1.
// Padding keys and the kernel's appended decode key are set to a sentinel
// whose dot with the query is minimal, so they never enter the top-64.
// The kernel returns packed stream ids (channel, 8-key group) that map back to
// pages of 8 consecutive tokens.
// ---------------------------------------------------------------------------
namespace lk = lserve_long_kernel;
using LongLine = tapa::vec_t<ap_uint<32>, 16>;
constexpr int kLongChannels = 8, kActive = 5;

int long_logical(int lpc) {
    if (lpc < lk::MAX_LEN_PER_CNL_BRAM) return lpc;
    if (lpc < lk::MAX_LEN_PER_CNL) return lk::MAX_LEN_PER_CNL_BRAM + (lpc - lk::MAX_LEN_PER_CNL_BRAM) * 4;
    return lk::MAX_LEN_PER_CNL_BRAM + (lk::MAX_LEN_PER_CNL - lk::MAX_LEN_PER_CNL_BRAM) * 4 + (lpc - lk::MAX_LEN_PER_CNL) * 16;
}

/// Local position of the first key of the 8-key group a stream id refers to.
int long_local_pos(int id) {
    const int t = id / 16, half = id % 2, r_k = t / 8, pack_i = t % 8;
    if (r_k < (lk::MAX_LEN_PER_CNL_BRAM >> 7)) return r_k * 128 + pack_i * 16 + half * 8;
    if (r_k < lk::MAX_ONCHIP_LEN)
        return lk::MAX_LEN_PER_CNL_BRAM + (r_k - (lk::MAX_LEN_PER_CNL_BRAM >> 7)) * 32 + pack_i * 16 + half * 8;
    return lk::MAX_LEN_PER_CNL + (r_k - lk::MAX_ONCHIP_LEN) * 8;
}

class FpgaLServeMaxDot : public MaxDotTopK {
public:
    FpgaLServeMaxDot(std::shared_ptr<PageMaxDot> score, std::shared_ptr<PageTopK> topk, size_t k)
        : MaxDotTopK(std::move(score), std::move(topk), "compute_rel+retrieval"), k_(k) {
        if (k <= static_cast<size_t>(lk::TOP_K)) declare_native({Location::DF});
    }

protected:
    void run_df_kernel(const PageKeys& keys, const AttnQuery& q, BlockIds& out) override {
        const size_t L = keys.dim(0), D = keys.dim(1);
        if (D != static_cast<size_t>(lk::HEAD_DIM)) throw NotImplementedError("LServe-long kernel needs head_dim 128");
        const int16_t* qi = q.field_data<int16_t>(1, here());
        if (keys.version() != packed_version_ && keys.changed_from(packed_version_) == DataBase::kUnchanged) {
            if (xrt_version_ == packed_version_) xrt_version_ = keys.version();
            packed_version_ = keys.version();
        }
        if (keys.version() != packed_version_) pack_(keys);
        // Sentinel: minimal dot product with this query (padding keys and the appended key).
        std::vector<int16_t> sentinel(D);
        for (size_t d = 0; d < D; ++d) sentinel[d] = qi[d] > 0 ? -32767 : (qi[d] < 0 ? 32767 : 0);
        for (int ch = 0; ch < kActive; ++ch) {
            for (size_t t = L; t < static_cast<size_t>(lpc_ * kActive); ++t)  // padding keys
                if (t / lpc_ == static_cast<size_t>(ch)) write_key_(ch, static_cast<int>(t % lpc_), sentinel.data());
            int at = q_line_;
            write_standard_(ch, at, qi);
            write_standard_(ch, at, sentinel.data());
            if (lpc_ > lk::MAX_LEN_PER_CNL) write_repeat_(ch, tail_repeat_line_, sentinel.data());
        }
        std::vector<int32_t> ids(lk::TOP_K);
        const std::string& bit = tapa_df::bitstream();
        if (fpga::is_xclbin(bit)) {
            if (!xrt_ || xrt_version_ != packed_version_) {
                xrt_ = fpga::XrtKernel::get(bit, "indexer_top");
                for (int c = 0; c < kLongChannels; ++c) {
                    bo_[c] = xrt_->buffer(3 + c, raw_[c].size() * 4);
                    fpga::XrtKernel::upload(bo_[c], raw_[c].data(), raw_[c].size() * 4);
                }
                ids_bo_ = xrt_->buffer(3 + kLongChannels, lk::TOP_K * 4);
                xrt_version_ = packed_version_;
            } else {
                for (int c = 0; c < kActive; ++c)  // only the lines rewritten for this query
                    for (int line : dirty_[c]) fpga::XrtKernel::upload(bo_[c], line_(c, line), 64, size_t(line) * 64);
            }
            fpga::XrtRun run(xrt_);
            run.set_arg(0, lpc_);
            run.set_arg(1, long_logical(lpc_));
            run.set_arg(2, 1);
            for (int c = 0; c < kLongChannels; ++c) run.set_arg(3 + c, bo_[c]);
            run.set_arg(3 + kLongChannels, ids_bo_);
            run.start();
            run.wait();
            fpga::XrtKernel::download(ids_bo_, ids.data(), lk::TOP_K * 4);
        } else {
            std::vector<tapa::vec_t<int, 16>> topk(lk::TOP_K / 16);
            fpga::timed_invoke(lk::indexer_top, bit, lpc_, long_logical(lpc_), 1, fpga::line_views<LongLine, kLongChannels>(raw_),
                         tapa::write_only_mmap<tapa::vec_t<int, 16>>(topk));
            for (int i = 0; i < lk::TOP_K; ++i) ids[i] = topk[i / 16][i % 16];
        }
        for (auto& d : dirty_) d.clear();
        // Map stream ids to pages of 8 tokens, drop padding/appended keys, re-rank exactly.
        const int16_t* kk = keys.data(here());
        std::vector<std::pair<float, int32_t>> hits;
        for (int32_t id : ids) {
            const int channel = (id % 16) / 2, local = long_local_pos(id);
            if (channel >= kActive || local >= lpc_) continue;
            const size_t first = static_cast<size_t>(channel) * lpc_ + local;
            if (first >= L) continue;
            int64_t best = INT64_MIN;
            for (size_t t = first; t < std::min(L, first + PageMaxDot::kPage); ++t) {
                int64_t dot = 0;
                for (size_t d = 0; d < D; ++d) dot += qi[d] * kk[t * D + d];
                best = std::max(best, dot);
            }
            hits.push_back({static_cast<float>(best), static_cast<int32_t>(first / PageMaxDot::kPage)});
        }
        std::sort(hits.begin(), hits.end(),
                  [](auto& a, auto& b) { return a.first > b.first || (a.first == b.first && a.second < b.second); });
        const size_t k = std::min(k_, hits.size());
        out.resize({k});
        for (size_t i = 0; i < k; ++i) out.data(here())[i] = hits[i].second;
    }

private:
    static uint32_t pack2(int16_t lo, int16_t hi) {
        return static_cast<uint16_t>(lo) | (static_cast<uint32_t>(static_cast<uint16_t>(hi)) << 16);
    }
    uint32_t* line_(int ch, int line) {
        dirty_[ch].insert(line);
        return &raw_[ch][static_cast<size_t>(line) * 16];
    }

    /// 4 lines: dims (2w, 2w+1) at word w = 16 * line + lane.
    void write_standard_(int ch, int& line, const int16_t* v) {
        for (int g = 0; g < lk::HEAD_DIM_DIV_2; g += 16, ++line)
            for (int i = 0; i < 16; ++i) line_(ch, line)[i] = pack2(v[(g + i) * 2], v[(g + i) * 2 + 1]);
    }
    /// 32 lines of a group-8 vector repeated over the 8 lanes.
    void write_repeat_(int ch, int line, const int16_t* v) {
        for (int wp = 0; wp < lk::HEAD_DIM_DIV_4; ++wp, ++line)
            for (int lane = 0; lane < 8; ++lane) {
                line_(ch, line)[lane * 2] = pack2(v[wp * 4], v[wp * 4 + 1]);
                line_(ch, line)[lane * 2 + 1] = pack2(v[wp * 4 + 2], v[wp * 4 + 3]);
            }
    }
    /// Key at local position `pos` of channel `ch`, wherever the layout stores it.
    void write_key_(int ch, int pos, const int16_t* v) {
        if (pos < bram_len_) {  // 16-key blocks: line = block * 64 + word, lane = pos % 16
            for (int w = 0; w < lk::HEAD_DIM_DIV_2; ++w)
                line_(ch, (pos / 16) * lk::HEAD_DIM_DIV_2 + w)[pos % 16] = pack2(v[w * 2], v[w * 2 + 1]);
            return;
        }
        int base, rel;
        if (pos < bram_len_ + uram_len_) {
            base = bram_len_ * 4;
            rel = pos - bram_len_;
        } else {
            base = tail_line_;
            rel = pos - bram_len_ - uram_len_;
        }
        for (int wp = 0; wp < lk::HEAD_DIM_DIV_4; ++wp) {  // 8-key groups: line = group * 32 + wp, lanes 2*(pos%8)
            uint32_t* l = line_(ch, base + (rel / 8) * lk::HEAD_DIM_DIV_4 + wp);
            l[(rel % 8) * 2] = pack2(v[wp * 4], v[wp * 4 + 1]);
            l[(rel % 8) * 2 + 1] = pack2(v[wp * 4 + 2], v[wp * 4 + 3]);
        }
    }

    void pack_(const PageKeys& keys) {
        const size_t L = keys.dim(0), D = keys.dim(1);
        size_t total = (L + kActive * 128 - 1) / (kActive * 128) * (kActive * 128);
        if (total <= static_cast<size_t>(lk::TOP_K) * 16) total = (lk::TOP_K * 16 / (kActive * 128) + 1) * (kActive * 128);
        lpc_ = static_cast<int>(total / kActive);
        bram_len_ = std::min(lpc_, lk::MAX_LEN_PER_CNL_BRAM);
        uram_len_ = std::min(std::max(lpc_ - lk::MAX_LEN_PER_CNL_BRAM, 0), lk::MAX_LEN_PER_CNL_URAM);
        const int tail = std::max(lpc_ - lk::MAX_LEN_PER_CNL, 0);
        q_line_ = (bram_len_ + uram_len_) * 4;
        tail_line_ = q_line_ + 8;
        tail_repeat_line_ = tail_line_ + tail * 4;
        const int lines = tail ? tail_repeat_line_ + lk::HEAD_DIM_DIV_4 : q_line_ + 8;
        for (auto& c : raw_) c.assign(static_cast<size_t>(lines) * 16, 0u);
        const int16_t* k = keys.data(here());
        for (size_t t = 0; t < L; ++t) write_key_(static_cast<int>(t / lpc_), static_cast<int>(t % lpc_), k + t * D);
        packed_version_ = keys.version();
    }

    size_t k_;
    int lpc_ = 0, bram_len_ = 0, uram_len_ = 0, q_line_ = 0, tail_line_ = 0, tail_repeat_line_ = 0;
    std::vector<uint32_t> raw_[kLongChannels];
    std::set<int> dirty_[kLongChannels];
    uint64_t packed_version_ = ~0ull;
    std::shared_ptr<fpga::XrtKernel> xrt_;
    xrt::bo bo_[kLongChannels], ids_bo_;
    uint64_t xrt_version_ = ~0ull;
};

}  // namespace

std::shared_ptr<MaxDotTopK> make_fpga_lserve_maxdot(std::shared_ptr<PageMaxDot> score, std::shared_ptr<PageTopK> topk,
                                                    size_t top_k) {
    return std::make_shared<FpgaLServeMaxDot>(std::move(score), std::move(topk), top_k);
}

std::shared_ptr<BoundTopK> make_fpga_lserve8(std::shared_ptr<MinMaxScore> score, std::shared_ptr<PageTopK> topk,
                                             size_t top_k);

std::shared_ptr<BoundTopK> make_fpga_lserve(std::shared_ptr<MinMaxScore> score, std::shared_ptr<PageTopK> topk,
                                            size_t top_k) {
    if (score->int8()) return make_fpga_lserve8(std::move(score), std::move(topk), top_k);  // pages on chip
    return std::make_shared<FpgaLServe>(std::move(score), std::move(topk), top_k);
}

}  // namespace lserve
}  // namespace lib
}  // namespace heterollm
