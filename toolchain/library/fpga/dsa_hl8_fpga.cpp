/**
 * @file dsa_hl8_fpga.cpp
 * @brief DSA lightning indexer + top-k at precision=int8 for DeepSeek-V3.2 sizes
 *        (kernels/dsa_indexer/indexer_hl8.h) as a fused ComputeRel+Retrieval DF
 *        stage. Compiled with TAPA=1.
 *
 * Keys are quantized (dsa.h int8_shift / int8_quantize) and laid out once per
 * key-index version and stay resident in HBM: channel c holds tokens 6 i + c
 * (2 lines of 64 int8), the shifts follow in token order. Per call the query
 * heads are quantized and the head weights made fixed point (int8_weights);
 * query and weights move in one DMA. The ids come out in token order.
 */
#include "kernel_includes.h"

namespace dsa_hl8_kernel {
#include "indexer_hl8.h"
}

#include <array>
#include <cstdio>
#include <cstdlib>
#include <string>

#include "../dsa.h"
#include "heterollm/runtime/devices.h"
#include "xrt_kernel.h"

namespace heterollm {
namespace lib {
namespace dsa {
namespace {

namespace k = dsa_hl8_kernel;
constexpr size_t kH = k::D8_HEADS, kD = k::D8_DIM, kK = k::D8_TOP_K;

class FpgaIndexerHL8 : public IndexerTopK {
public:
    FpgaIndexerHL8(std::shared_ptr<LightningIndexer> rel, std::shared_ptr<TopK> topk)
        : IndexerTopK(std::move(rel), std::move(topk), "compute_rel+retrieval") {
        declare_native({Location::DF});
    }

protected:
    void run_df_kernel(const KeyIndex& idx, const Query& q, TopKIds& out) override {
        const size_t B = idx.dim(0), L = idx.dim(1);
        if (idx.dim(2) != kD || q.dim(1) != kH) throw NotImplementedError("FPGA int8 indexer: 64 heads of 128 dims");
        if (L > static_cast<size_t>(k::D8_MAX_L)) throw NotImplementedError("FPGA int8 indexer: at most 512K tokens");
        const size_t L_pad = (L + k::D8_KCH - 1) / k::D8_KCH * k::D8_KCH;
        fpga::XrtPhases ph("dsa8");
        if (idx.version() != version_ && keys_.size() == B && idx.changed_from(version_) == DataBase::kUnchanged)
            version_ = idx.version();  // a new version with the same keys: packed and resident ones stay
        if (idx.version() != version_ || keys_.size() != B) pack_(idx, L_pad);
        ph.mark("pack");
        out.resize({B, kK});
        const std::string& bit = tapa_df::bitstream();
        std::vector<int8_t> q8(kH * kD);
        std::vector<int32_t> qp(kH / 2 * kD);  // head pairs packed for the kernel's DSPs
        std::vector<int> sq(kH);
        std::vector<int32_t> W(kH);
        for (size_t b = 0; b < B; ++b) {
            const int16_t* qb = q.data(here()) + b * kH * kD;
            for (size_t h = 0; h < kH; ++h) {
                sq[h] = int8_shift(qb + h * kD, kD);
                int8_quantize(qb + h * kD, kD, sq[h], q8.data() + h * kD);
            }
            int8_weights(q.field_data<float>(1, here()) + b * kH, sq.data(), kH, W.data());
            // group g, pair p (heads 16 g + 2 p, +1), dim d -> word (g * 8 + p) * 128 + d
            for (size_t hp = 0; hp < kH / 2; ++hp)
                for (size_t d = 0; d < kD; ++d)
                    qp[hp * kD + d] = (static_cast<int32_t>(q8[(2 * hp) * kD + d]) << k::D8_PACK) +
                                      static_cast<int32_t>(q8[(2 * hp + 1) * kD + d]);
            int32_t* ids = out.data(here()) + b * kK;
            if (fpga::is_xclbin(bit)) {
                run_xrt_(bit, b, L, L_pad, qp, W, ids, ph);
                continue;
            }
            fpga::timed_invoke(k::dsa8_indexer_top, bit, static_cast<int>(L), static_cast<int>(L_pad),
                               tapa::read_only_mmap<k::d8_qline>(reinterpret_cast<k::d8_qline*>(qp.data()), qp.size() / 16),
                               tapa::read_only_mmap<k::d8_wline>(reinterpret_cast<k::d8_wline*>(W.data()), kH / 16),
                               tapa::read_only_mmap<k::d8_sline>(reinterpret_cast<k::d8_sline*>(shifts_[b].data()),
                                                                 shifts_[b].size() / 64),
                               fpga::line_views<k::d8_line, k::D8_KCH>(keys_[b]),
                               tapa::write_only_mmap<k::d8_ids>(reinterpret_cast<k::d8_ids*>(ids), kK / 16));
        }
    }

private:
    /// Channel c of batch b: tokens 6 i + c quantized to int8, zero rows up to L_pad; the shifts
    /// in token order (64 per line, zero past L).
    void pack_(const KeyIndex& idx, size_t L_pad) {
        const size_t B = idx.dim(0), L = idx.dim(1);
        const int16_t* src = idx.data(here());
        keys_.assign(B, std::array<std::vector<int8_t>, k::D8_KCH>{});
        shifts_.assign(B, std::vector<uint8_t>((L_pad + 63) / 64 * 64, 0));
        for (size_t b = 0; b < B; ++b) {
            for (int c = 0; c < k::D8_KCH; ++c) keys_[b][c].assign(L_pad / k::D8_KCH * kD, 0);
            for (size_t t = 0; t < L; ++t) {
                const int16_t* kt = src + (b * L + t) * kD;
                const int s = int8_shift(kt, kD);
                shifts_[b][t] = static_cast<uint8_t>(s);
                int8_quantize(kt, kD, s, keys_[b][t % k::D8_KCH].data() + (t / k::D8_KCH) * kD);
            }
        }
        version_ = idx.version();
        bo_.clear();
        bo_.resize(B);
    }

    void run_xrt_(const std::string& bit, size_t b, size_t L, size_t L_pad, const std::vector<int32_t>& qp,
                  const std::vector<int32_t>& W, int32_t* ids, fpga::XrtPhases& ph) {
        auto x = fpga::XrtKernel::get(bit, "dsa8_indexer_top");
        auto& st = bo_[b];
        constexpr size_t qb = kH / 2 * kD * 4, wb = kH * 4, ib = kK * 4;
        if (st.keys.empty()) {  // resident until the key index changes
            st.shift = std::make_unique<xrt::bo>(x->buffer(4, shifts_[b].size()));
            fpga::XrtKernel::upload(*st.shift, shifts_[b].data(), shifts_[b].size());
            for (int c = 0; c < k::D8_KCH; ++c) {
                st.keys.push_back(x->buffer(5 + c, keys_[b][c].size()));
                fpga::XrtKernel::upload(st.keys.back(), keys_[b][c].data(), keys_[b][c].size());
            }
            // query and weights as sub-buffers of one buffer: one DMA per call
            // query, weights and ids in HBM[0], which no streaming port uses (keys on HBM[1..4],
            // shifts on HBM[7]): in a key reader's bank the query reads stalled behind its backed-up
            // responses, and the kernel hung (MACs load the query before they take keys)
            st.qw = std::make_unique<xrt::bo>(x->buffer_in_bank("HBM[0]", qb + wb));
            st.q = std::make_unique<xrt::bo>(*st.qw, qb, 0);
            st.w = std::make_unique<xrt::bo>(*st.qw, wb, qb);
            st.ids = std::make_unique<xrt::bo>(x->buffer_in_bank("HBM[0]", ib));
            st.run = fpga::XrtRun(x);
            st.run.set_arg(2, *st.q);
            st.run.set_arg(3, *st.w);
            st.run.set_arg(4, *st.shift);
            for (int c = 0; c < k::D8_KCH; ++c) st.run.set_arg(5 + c, st.keys[c]);
            st.run.set_arg(5 + k::D8_KCH, *st.ids);
        }
        ph.mark("setup");
        if (const char* dump = std::getenv("HETEROLLM_XRT_DUMP")) {  // debugging: the run's inputs
            auto put = [&](const std::string& name, const void* data, size_t n) {
                if (FILE* f = std::fopen((std::string(dump) + "/" + name).c_str(), "wb")) {
                    std::fwrite(data, 1, n, f);
                    std::fclose(f);
                }
            };
            const int meta[3] = {static_cast<int>(L), static_cast<int>(L_pad), k::D8_KCH};
            put("meta.bin", meta, sizeof meta);
            put("q.bin", qp.data(), qb);
            put("w.bin", W.data(), wb);
            put("shift.bin", shifts_[b].data(), shifts_[b].size());
            for (int c = 0; c < k::D8_KCH; ++c) put("key" + std::to_string(c) + ".bin", keys_[b][c].data(), keys_[b][c].size());
        }
        st.qw->write(qp.data(), qb, 0);
        st.qw->write(W.data(), wb, qb);
        fpga::dma_sync(*st.qw, XCL_BO_SYNC_BO_TO_DEVICE, qb + wb, 0);
        ph.mark("query");
        st.run.set_arg(0, static_cast<int>(L));
        st.run.set_arg(1, static_cast<int>(L_pad));
        st.run.start();
        st.run.wait();
        ph.mark("run");
        fpga::XrtKernel::download(*st.ids, ids, ib);
        ph.mark("ids");
        if (const char* dump = std::getenv("HETEROLLM_XRT_DUMP")) {  // and the ids it returned
            if (FILE* f = std::fopen((std::string(dump) + "/ids.bin").c_str(), "wb")) {
                std::fwrite(ids, 1, ib, f);
                std::fclose(f);
            }
        }
    }

    struct Bos {
        std::vector<xrt::bo> keys;
        std::unique_ptr<xrt::bo> shift, qw, q, w, ids;  // q and w are sub-buffers of qw
        fpga::XrtRun run;
    };
    std::vector<std::array<std::vector<int8_t>, k::D8_KCH>> keys_;
    std::vector<std::vector<uint8_t>> shifts_;
    std::vector<Bos> bo_;
    uint64_t version_ = ~0ull;
};

}  // namespace

std::shared_ptr<IndexerTopK> make_fpga_indexer_hl8(std::shared_ptr<LightningIndexer> rel, std::shared_ptr<TopK> topk) {
    return std::make_shared<FpgaIndexerHL8>(std::move(rel), std::move(topk));
}

}  // namespace dsa
}  // namespace lib
}  // namespace heterollm
