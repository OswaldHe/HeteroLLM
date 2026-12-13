/**
 * @file dsa_hl_fpga.cpp
 * @brief DSA lightning indexer + top-k on the U55C for DeepSeek-V3.2 sizes
 *        (64 index heads; kernels/dsa_indexer/indexer_hl.h) as a fused
 *        ComputeRel+Retrieval DF stage. Compiled with TAPA=1.
 *
 * Keys: channel c holds the key rows of tokens 4 i + c (as stored: 4 lines
 * of 32 int16), packed once per key-index version and resident in HBM.
 * Query [64 x 128] int16, weights [64] and the top-K ids are the framework's
 * layouts: on the board, P2P DF buffers are passed to the kernel in place.
 * The ids come out in token order (the selected set is exactly the
 * functional definition's; attention does not depend on the order).
 */
#include "kernel_includes.h"

namespace dsa_hl_kernel {
#include "indexer_hl.h"
}

#include <array>

#include "../dsa.h"
#include "heterollm/runtime/devices.h"
#include "xrt_kernel.h"
#include "xrt_p2p.h"

namespace heterollm {
namespace lib {
namespace dsa {
namespace {

namespace k = dsa_hl_kernel;

class FpgaIndexerHL : public IndexerTopK {
public:
    FpgaIndexerHL(std::shared_ptr<LightningIndexer> rel, std::shared_ptr<TopK> topk)
        : IndexerTopK(std::move(rel), std::move(topk), "compute_rel+retrieval") {
        declare_native({Location::DF});
    }

protected:
    void run_df_kernel(const KeyIndex& idx, const Query& q, TopKIds& out) override {
        const size_t B = idx.dim(0), L = idx.dim(1);
        if (L > static_cast<size_t>(k::DSA_MAX_L)) throw NotImplementedError("FPGA indexer: at most 512K tokens");
        const size_t L_pad = (L + k::DSA_KCH - 1) / k::DSA_KCH * k::DSA_KCH;
        if (idx.version() != version_ && keys_.size() == B && idx.changed_from(version_) == DataBase::kUnchanged)
            version_ = idx.version();  // a new version with the same keys: packed and resident ones stay
        if (idx.version() != version_ || keys_.size() != B) pack_(idx, L_pad);
        out.resize({B, static_cast<size_t>(k::DSA_TOP_K)});
        const std::string& bit = tapa_df::bitstream();
        for (size_t b = 0; b < B; ++b) {
            const int16_t* qb = q.data(here()) + b * k::DSA_HEADS * k::DSA_DIM;
            const float* wb = q.field_data<float>(1, here()) + b * k::DSA_HEADS;
            int32_t* ids = out.data(here()) + b * k::DSA_TOP_K;
            if (fpga::is_xclbin(bit)) {
                run_xrt_(bit, b, L, L_pad, q, out);
                continue;
            }
            auto* ql = reinterpret_cast<k::dsa_line*>(const_cast<int16_t*>(qb));
            auto* wl = reinterpret_cast<k::dsa_wline*>(const_cast<float*>(wb));
            auto* il = reinterpret_cast<k::dsa_ids*>(ids);
            fpga::timed_invoke(k::dsa_indexer_top, bit, static_cast<int>(L), static_cast<int>(L_pad),
                               tapa::read_only_mmap<k::dsa_line>(ql, k::DSA_HEADS * k::DSA_KEY_LINES),
                               tapa::read_only_mmap<k::dsa_wline>(wl, k::DSA_HEADS / 16),
                               fpga::line_views<k::dsa_line, k::DSA_KCH>(keys_[b]),
                               tapa::write_only_mmap<k::dsa_ids>(il, k::DSA_TOP_K / 16));
        }
    }

private:
    /// Channel c of batch b: key rows of tokens 4 i + c, zero rows up to L_pad.
    void pack_(const KeyIndex& idx, size_t L_pad) {
        const size_t B = idx.dim(0), L = idx.dim(1), D = k::DSA_DIM;
        const int16_t* src = idx.data(here());
        keys_.assign(B, std::array<std::vector<int16_t>, k::DSA_KCH>{});
        for (size_t b = 0; b < B; ++b)
            for (int c = 0; c < k::DSA_KCH; ++c) {
                auto& ch = keys_[b][c];
                ch.assign(L_pad / k::DSA_KCH * D, 0);
                for (size_t t = c; t < L; t += k::DSA_KCH)
                    std::copy(src + (b * L + t) * D, src + (b * L + t + 1) * D, ch.begin() + (t / k::DSA_KCH) * D);
            }
        version_ = idx.version();
        bo_.clear();
        bo_.resize(B);
    }

    void run_xrt_(const std::string& bit, size_t b, size_t L, size_t L_pad, const Query& q, TopKIds& out) {
        fpga::XrtPhases ph("dsa");
        auto x = fpga::XrtKernel::get(bit, "dsa_indexer_top");
        auto& st = bo_[b];
        if (st.keys.empty())  // resident until the key index changes
            for (int c = 0; c < k::DSA_KCH; ++c) {
                st.keys.push_back(x->buffer(4 + c, keys_[b][c].size() * 2));
                fpga::XrtKernel::upload(st.keys.back(), keys_[b][c].data(), keys_[b][c].size() * 2);
            }
        ph.mark("setup");
        const size_t qb = k::DSA_HEADS * k::DSA_DIM * 2, wb = k::DSA_HEADS * 4, ib = k::DSA_TOP_K * 4;
        // B == 1 with P2P DF buffers: query, weights and ids are used in place.
        auto* q_p2p = fpga::as_p2p(q.field(0).replicas[static_cast<size_t>(Location::DF)].get());
        auto* w_p2p = fpga::as_p2p(q.field(1).replicas[static_cast<size_t>(Location::DF)].get());
        auto* i_p2p = fpga::as_p2p(out.field(0).replicas[static_cast<size_t>(Location::DF)].get());
        if (q.dim(0) == 1 && q_p2p && w_p2p && i_p2p) {
            try {
                launch_(x, L, L_pad, q_p2p->bo(), w_p2p->bo(), st.keys, i_p2p->bo());
                return;
            } catch (const std::exception&) {
            }
        }
        if (!st.q) {  // query and weights in one buffer (both ports reach every bank): one DMA per call
            st.qw = std::make_unique<xrt::bo>(x->buffer(2, qb + wb));
            st.q = std::make_unique<xrt::bo>(*st.qw, qb, 0);
            st.w = std::make_unique<xrt::bo>(*st.qw, wb, qb);
            st.ids = std::make_unique<xrt::bo>(x->buffer(4 + k::DSA_KCH, ib));
        }
        st.qw->write(q.data(here()) + b * k::DSA_HEADS * k::DSA_DIM, qb, 0);
        st.qw->write(q.field_data<float>(1, here()) + b * k::DSA_HEADS, wb, qb);
        fpga::dma_sync(*st.qw, XCL_BO_SYNC_BO_TO_DEVICE, qb + wb, 0);
        ph.mark("query");
        launch_(x, L, L_pad, *st.q, *st.w, st.keys, *st.ids);
        ph.mark("run");
        fpga::XrtKernel::download(*st.ids, out.data(here()) + b * k::DSA_TOP_K, ib);
        ph.mark("ids");
    }

    static void launch_(const std::shared_ptr<fpga::XrtKernel>& x, size_t L, size_t L_pad, xrt::bo& qb, xrt::bo& wb, std::vector<xrt::bo>& keys,
                        xrt::bo& ids) {
        fpga::XrtRun run(x);
        run.set_arg(0, static_cast<int>(L));
        run.set_arg(1, static_cast<int>(L_pad));
        run.set_arg(2, qb);
        run.set_arg(3, wb);
        for (int c = 0; c < k::DSA_KCH; ++c) run.set_arg(4 + c, keys[c]);
        run.set_arg(4 + k::DSA_KCH, ids);
        run.start();
        run.wait();
    }

    struct Bos {
        std::vector<xrt::bo> keys;
        std::unique_ptr<xrt::bo> qw, q, w, ids;  // q and w are sub-buffers of qw
    };
    std::vector<std::array<std::vector<int16_t>, k::DSA_KCH>> keys_;
    std::vector<Bos> bo_;
    uint64_t version_ = ~0ull;
};

}  // namespace

std::shared_ptr<IndexerTopK> make_fpga_indexer_hl(std::shared_ptr<LightningIndexer> rel, std::shared_ptr<TopK> topk) {
    return std::make_shared<FpgaIndexerHL>(std::move(rel), std::move(topk));
}

}  // namespace dsa
}  // namespace lib
}  // namespace heterollm
