/**
 * @file lserve8_fpga.cpp
 * @brief LServe page bound + top-k at precision=int8 on the U55C
 *        (kernels/lserve/lserve_bound8.h) as a fused ComputeRel+Retrieval DF
 *        stage. Compiled with TAPA=1.
 *
 * The kernel keeps the int8 pages resident on chip across calls; per call it
 * reloads the pages from a local index on (from HBM records this wrapper keeps
 * up to date) and the query arrives in scalar arguments (control registers, no
 * DMA). The on-chip pages belong to whichever memory version loaded them last
 * (process-wide: the kernel's state is global), so a call reloads everything
 * unless the resident version is this stage's previous one, and then only from
 * the first changed page. Under RTL co-simulation every call is a fresh
 * simulation and reloads everything.
 */
#include "kernel_includes.h"

namespace lserve_bound8_kernel {
#include "lserve_bound8.h"
}

#include <algorithm>
#include <array>

#include "../sparse_attention.h"
#include "heterollm/runtime/devices.h"
#include "xrt_kernel.h"

namespace heterollm {
namespace lib {
namespace lserve {
namespace {

namespace k8 = lserve_bound8_kernel;
constexpr size_t kD = k8::L8_DIM, kCh = k8::L8_CH, kRec = k8::L8_REC, kLanes = k8::L8_LANES;
constexpr int kPageArg = 3 + 16;  // n_pages, pages_per_ch, reload_from, q0..q15, then the page channels

/// What the kernel's on-chip pages hold: (owner stage, memory version, bitstream, kernel object).
struct Resident {
    const void* owner = nullptr;
    uint64_t version = ~0ull;
    std::string bitstream;
    const void* kernel = nullptr;
};
Resident& resident() {
    static Resident r;
    return r;
}

class FpgaLServe8 : public BoundTopK {
public:
    FpgaLServe8(std::shared_ptr<MinMaxScore> score, std::shared_ptr<PageTopK> topk, size_t k)
        : BoundTopK(std::move(score), std::move(topk), "compute_rel+retrieval"), k_(k) {
        if (k <= static_cast<size_t>(k8::L8_TOP_K)) declare_native({Location::DF});
    }

protected:
    void run_df_kernel(const PageMinMax& idx, const AttnQuery& q, BlockIds& out) override {
        const size_t P = idx.dim(0);
        if (idx.dim(2) != kD) throw NotImplementedError("FPGA LServe int8 kernel needs head_dim 128");
        if (P > kCh * k8::L8_MAX_PPC) throw NotImplementedError("FPGA LServe int8 kernel: at most 65536 pages");
        fpga::XrtPhases ph("lserve8");
        // Pages changed since the packed version (0: all); records repacked from there.
        size_t changed = 0;
        if (idx.version() == version_) changed = P;
        else if (version_ != ~0ull && P >= packed_pages_) changed = std::min<size_t>(idx.changed_from(version_), packed_pages_);
        if (changed >= P && P == packed_pages_) version_ = idx.version();  // the same pages
        else pack_(idx, changed);
        ph.mark("pack");
        // The query: int8 with its power-of-two scale, 8 lanes per scalar.
        const int16_t* qi = q.field_data<int16_t>(1, here());
        int8_t q8[kD];
        int8_quantize(qi, kD, int8_shift(qi, kD), q8);
        uint64_t qw[16];
        std::memcpy(qw, q8, sizeof(qw));
        std::vector<int32_t> ids(k8::L8_TOP_K);
        const std::string& bit = tapa_df::bitstream();
        const int ppc = static_cast<int>(ppc_);
        if (fpga::is_xclbin(bit)) {
            auto x = fpga::XrtKernel::get(bit, "lserve_bound8_top");
            const int reload = reload_from_(bit, x.get(), changed);
            if (!x_ || x_ != x || bo_ppc_ != ppc_) {
                x_ = x;
                bo_.clear();
                for (size_t c = 0; c < kCh; ++c) bo_.push_back(x->buffer(kPageArg + static_cast<int>(c), rec_[c].size()));
                ids_ = x->buffer(kPageArg + static_cast<int>(kCh), k8::L8_TOP_K * 4);
                run_ = fpga::XrtRun(x);
                for (size_t c = 0; c < kCh; ++c) run_.set_arg(kPageArg + static_cast<int>(c), bo_[c]);
                run_.set_arg(kPageArg + static_cast<int>(kCh), ids_);
                bo_ppc_ = ppc_;
                stale_ = 0;
            }
            // Records that changed since the last upload: only their channels move (the kernel may
            // reload more pages; their HBM records are still current).
            for (size_t c = 0; c < kCh && stale_ < packed_pages_; ++c) {
                const size_t from = stale_ <= c ? 0 : (stale_ - c + kCh - 1) / kCh;
                if (from < ppc_)
                    fpga::XrtKernel::upload(bo_[c], rec_[c].data() + from * kRec * kLanes, (ppc_ - from) * kRec * kLanes,
                                            from * kRec * kLanes);
            }
            stale_ = packed_pages_;
            ph.mark("setup");
            run_.set_arg(0, static_cast<int>(P));
            run_.set_arg(1, ppc);
            run_.set_arg(2, reload);
            for (int i = 0; i < 16; ++i) run_.set_arg(3 + i, static_cast<uint64_t>(qw[i]));
            ph.mark("query");
            run_.start();
            run_.wait();
            ph.mark("run");
            fpga::XrtKernel::download(ids_, ids.data(), k8::L8_TOP_K * 4);
            ph.mark("ids");
        } else {
            const int reload = fpga::is_xo(bit) ? 0 : reload_from_(bit, nullptr, changed);
            std::array<std::vector<int8_t>, kCh>& raw = rec_;
            fpga::timed_invoke(k8::lserve_bound8_top, bit, static_cast<int>(P), ppc, reload, ap_uint<64>(qw[0]),
                               ap_uint<64>(qw[1]), ap_uint<64>(qw[2]), ap_uint<64>(qw[3]), ap_uint<64>(qw[4]),
                               ap_uint<64>(qw[5]), ap_uint<64>(qw[6]), ap_uint<64>(qw[7]), ap_uint<64>(qw[8]),
                               ap_uint<64>(qw[9]), ap_uint<64>(qw[10]), ap_uint<64>(qw[11]), ap_uint<64>(qw[12]),
                               ap_uint<64>(qw[13]), ap_uint<64>(qw[14]), ap_uint<64>(qw[15]),
                               fpga::line_views<k8::l8_line, kCh>(raw), tapa::write_only_mmap<int>(ids));
        }
        // Ids best first (exact bound descending, page id ascending; -1 past the real pages).
        size_t n = 0;
        while (n < ids.size() && ids[n] >= 0 && static_cast<size_t>(ids[n]) < P) ++n;
        const size_t kk = std::min(k_, n);
        out.resize({kk});
        std::copy(ids.begin(), ids.begin() + static_cast<long>(kk), out.data(here()));
        ph.mark("out");
    }

private:
    /// First local page index the kernel must reload, and the resident state after this call.
    int reload_from_(const std::string& bit, const void* kernel, size_t changed_page) {
        Resident& r = resident();
        const bool mine = r.owner == this && r.bitstream == bit && r.kernel == kernel && r.version != ~0ull;
        int from = 0;
        if (mine) from = static_cast<int>(std::min(changed_page / kCh, ppc_));
        r = {this, version_, bit, kernel};
        return from;
    }

    /// Records of pages [changed, P) (channel c: local pages, L8_REC lines of 64 int8 each:
    /// min lo, min hi, max lo, max hi, shift in lane 0); all if the page count changed.
    void pack_(const PageMinMax& idx, size_t changed) {
        const size_t P = idx.dim(0);
        const size_t ppc = std::max<size_t>(1, (P + kCh - 1) / kCh);
        if (ppc != ppc_ || P < packed_pages_) changed = 0;
        if (changed == 0)
            for (auto& ch : rec_) ch.assign(ppc * kRec * kLanes, 0);
        else
            for (auto& ch : rec_) ch.resize(ppc * kRec * kLanes, 0);
        const int16_t* mm = idx.data(here());
        int8_t m8[2 * kD];
        for (size_t p = changed; p < P; ++p) {
            const int s = int8_shift(mm + p * 2 * kD, 2 * kD);
            int8_quantize(mm + p * 2 * kD, 2 * kD, s, m8);
            int8_t* r = rec_[p % kCh].data() + (p / kCh) * kRec * kLanes;
            std::copy(m8, m8 + 2 * kD, r);  // min (2 lines), max (2 lines)
            std::fill(r + 2 * kD, r + kRec * kLanes, 0);
            r[2 * kD] = static_cast<int8_t>(s);
        }
        stale_ = std::min(stale_, changed);
        ppc_ = ppc;
        packed_pages_ = P;
        version_ = idx.version();
    }

    size_t k_;
    std::array<std::vector<int8_t>, kCh> rec_;
    size_t ppc_ = 0, packed_pages_ = 0, bo_ppc_ = 0;
    uint64_t version_ = ~0ull;
    size_t stale_ = 0;  // first page whose HBM record is out of date
    std::shared_ptr<fpga::XrtKernel> x_;
    std::vector<xrt::bo> bo_;
    xrt::bo ids_;
    fpga::XrtRun run_;
};

}  // namespace

std::shared_ptr<BoundTopK> make_fpga_lserve8(std::shared_ptr<MinMaxScore> score, std::shared_ptr<PageTopK> topk,
                                             size_t top_k) {
    return std::make_shared<FpgaLServe8>(std::move(score), std::move(topk), top_k);
}

}  // namespace lserve
}  // namespace lib
}  // namespace heterollm
