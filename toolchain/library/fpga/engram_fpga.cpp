/**
 * @file engram_fpga.cpp
 * @brief Engram variant=deepseek on the U55C: kernels/deepseek_engram/engram.h
 *        (hash -> 16 head gathers -> int16 KV projection) as one fused
 *        ComputeRel+Retrieval stage on DF. Compiled with TAPA=1.
 *
 * The kernel fixes 16 heads x 64 int16 dims, the moduli of its hash heads and a
 * [5120 x 1024] projection. The int16 tables are passed to the kernel in place
 * (tapa::vec_t<ap_int<16>, 16> has the layout of int16_t[16]); the projection
 * is split into the kernel's 8 channels (head h and h + 8 per channel) once.
 * The kernel works on groups of TOK_PAR tokens: a window is padded at the end,
 * and the padding outputs are dropped (hashes only look backwards). On the board the
 * projection stays in the kernel's URAMs between calls of one stage (load_w = 0).
 */
#include "kernel_includes.h"

namespace engram_kernel {
#include "engram.h"
}

#include <array>
#include <cstdlib>
#include <string>

#include "../recurrent.h"
#include "heterollm/runtime/devices.h"
#include "xrt_kernel.h"
#include "xrt_p2p.h"

namespace heterollm {
namespace lib {
namespace engram {
namespace {

namespace k = engram_kernel;
constexpr int kCh = k::KV_WEIGHT_CHANNELS;
using Vec = k::vec16s_t;
using FVec = tapa::vec_t<float, 16>;

/// Whose projection weights the kernel's URAMs hold (owner stage, bitstream, kernel object):
/// they outlive a call while the bitstream stays loaded, so a call with the same owner skips
/// the weight load (HETEROLLM_ENGRAM_RESIDENT=0: every call loads them).
struct Resident {
    const void* owner = nullptr;
    std::string bitstream;
    const void* kernel = nullptr;
};
Resident& resident() {
    static Resident r;
    return r;
}

class FpgaEngram : public HashGatherProject {
public:
    FpgaEngram(std::shared_ptr<MultXorHash> hash, std::shared_ptr<GatherProject> proj)
        : HashGatherProject(hash, proj, "compute_rel+retrieval"), hash_(std::move(hash)), proj_(std::move(proj)) {
        if (proj_->rows() == static_cast<size_t>(k::KV_PROJ_ROWS) &&
            proj_->weights().size() == static_cast<size_t>(k::KV_PROJ_ROWS) * k::KV_PROJ_COLS)
            declare_native({Location::DF});
    }

protected:
    void run_df_kernel(const TableLayout& l, const TokenWindow& w, const EngramTable16& t, EngramKV& kv) override {
        check_layout(l, t);
        constexpr size_t P = k::TOK_PAR;
        const size_t S = w.numel(), Lp = (S + P - 1) / P * P;
        if (S == 0) {
            kv.resize({0, static_cast<size_t>(k::KV_PROJ_ROWS)});
            return;
        }
        if (weights_[0].empty()) split_weights();
        std::vector<int> tokens(Lp, 0);
        std::copy(w.data(here()), w.data(here()) + S, tokens.begin());
        // The kernel writes the K/V projections row-major ([S, 5120]): straight into kv.
        kv.resize({S, static_cast<size_t>(k::KV_PROJ_ROWS)});
        const size_t out_vecs = S * k::KV_PROJ_ROWS_DIV_16;
        const int64_t* lay = l.data(here());
        const std::string& bit = tapa_df::bitstream();
        if (fpga::is_xclbin(bit)) {
            run_xrt(bit, tokens, static_cast<int>(S), lay, t, kv);
        } else {
            if (cosim_version_ != t.version()) pack_tables(lay, t);
            std::array<Vec*, kCh> tp, wp, wq;
            std::array<uint64_t, kCh> tn, wn;
            for (int h = 0; h < kCh; ++h) {
                tp[h] = reinterpret_cast<Vec*>(emb_[h].data());
                tn[h] = emb_[h].size() / 16;
                wp[h] = reinterpret_cast<Vec*>(weights_[h].data());
                wq[h] = reinterpret_cast<Vec*>(weights_b_[h].data());
                wn[h] = k::KV_WEIGHT_VECS_PER_PORT;
            }
            static_assert(sizeof(FVec) == 16 * sizeof(float), "packed float lines");
            fpga::timed_invoke(k::engram_fpga_top, bit, static_cast<int>(Lp), static_cast<int>(S),
                               static_cast<int>(hash_->pad_id()), hash_->mult(0), hash_->mult(1), hash_->mult(2),
                               1, tapa::read_only_mmap<int>(tokens), tapa::read_only_mmaps<Vec, kCh>(tp, tn),
                               tapa::read_only_mmaps<Vec, kCh>(wp, wn), tapa::read_only_mmaps<Vec, kCh>(wq, wn),
                               tapa::write_only_mmap<FVec>(reinterpret_cast<FVec*>(kv.data(here())), out_vecs));
        }
    }

private:
    void check_layout(const TableLayout& l, const EngramTable16& t) const {
        if (l.dim(0) != static_cast<size_t>(k::TOTAL_HEADS) || t.dim(1) != static_cast<size_t>(k::EMBED_DIM))
            throw NotImplementedError("engram FPGA kernel: needs 16 hash heads of 64 dims");
        const int64_t* lay = l.data(here());
        for (int h = 0; h < k::TOTAL_HEADS; ++h)
            if (lay[h * 2 + 1] != k::primes_vocab_size[h / k::NUM_HEAD][h % k::NUM_HEAD])
                throw NotImplementedError("engram FPGA kernel: table sizes must be the kernel's hash moduli (rows_per_head = 0)");
    }

    /// Table port h (simulation): head h's rows, then head h + 8's from row EMBED_HI_ROW_BASE.
    void pack_tables(const int64_t* lay, const EngramTable16& t) {
        const int16_t* tab = t.data(here());
        for (int h = 0; h < kCh; ++h) {
            const size_t lo = static_cast<size_t>(lay[h * 2 + 1]), hi = static_cast<size_t>(lay[(h + kCh) * 2 + 1]);
            emb_[h].assign((static_cast<size_t>(k::EMBED_HI_ROW_BASE) + hi) * k::EMBED_DIM, 0);
            std::copy(tab + lay[h * 2] * k::EMBED_DIM, tab + (lay[h * 2] + lo) * k::EMBED_DIM, emb_[h].begin());
            std::copy(tab + lay[(h + kCh) * 2] * k::EMBED_DIM, tab + (lay[(h + kCh) * 2] + hi) * k::EMBED_DIM,
                      emb_[h].begin() + static_cast<size_t>(k::EMBED_HI_ROW_BASE) * k::EMBED_DIM);
        }
        cosim_version_ = t.version();
    }

    /// Channel h: [5120 x 128] = columns of head h, then of head h + 8, as 16-wide vectors;
    /// even vectors go to port a (weights_), odd ones to port b (weights_b_).
    void split_weights() {
        const auto& W = proj_->weights();
        std::vector<int16_t> full(static_cast<size_t>(k::KV_PROJ_ROWS) * k::KV_WEIGHT_COLS_PER_CHANNEL);
        for (int h = 0; h < kCh; ++h) {
            for (int r = 0; r < k::KV_PROJ_ROWS; ++r)
                for (int c = 0; c < k::KV_WEIGHT_COLS_PER_CHANNEL; ++c) {
                    const int head = c < k::EMBED_DIM ? h : h + kCh;
                    full[static_cast<size_t>(r) * k::KV_WEIGHT_COLS_PER_CHANNEL + c] =
                        W[static_cast<size_t>(r) * k::KV_PROJ_COLS + head * k::EMBED_DIM + c % k::EMBED_DIM];
                }
            weights_[h].resize(full.size() / 2);
            weights_b_[h].resize(full.size() / 2);
            for (size_t v = 0; v < full.size() / 16; ++v)
                std::copy(full.begin() + v * 16, full.begin() + v * 16 + 16,
                          (v % 2 ? weights_b_[h] : weights_[h]).begin() + (v / 2) * 16);
        }
    }

    void run_xrt(const std::string& bit, const std::vector<int>& tokens, int n_out, const int64_t* lay,
                 const EngramTable16& t, EngramKV& kv) {
        auto x = fpga::XrtKernel::get(bit, "engram_fpga_top");
        const int16_t* tab = t.data(here());
        constexpr int a_load = 6, a_tok = 7, a_tab = a_tok + 1, a_w = a_tab + kCh, a_out = a_w + 2 * kCh;
        if (weight_bo_.empty()) {
            for (int h = 0; h < kCh; ++h) weight_bo_.push_back(x->buffer(a_w + h, weights_[h].size() * 2));
            for (int h = 0; h < kCh; ++h) weight_bo_.push_back(x->buffer(a_w + kCh + h, weights_b_[h].size() * 2));
            for (int h = 0; h < kCh; ++h) fpga::XrtKernel::upload(weight_bo_[h], weights_[h].data(), weights_[h].size() * 2);
            for (int h = 0; h < kCh; ++h)
                fpga::XrtKernel::upload(weight_bo_[kCh + h], weights_b_[h].data(), weights_b_[h].size() * 2);
        }
        if (t.version() != version_) {  // the tables stay resident in HBM until they change
            tables_.clear();
            constexpr size_t row = static_cast<size_t>(k::EMBED_DIM) * 2;
            for (int h = 0; h < kCh; ++h) {  // port h: head h, then head h + 8 from EMBED_HI_ROW_BASE
                const size_t lo = static_cast<size_t>(lay[h * 2 + 1]), hi = static_cast<size_t>(lay[(h + kCh) * 2 + 1]);
                tables_.push_back(x->buffer(a_tab + h, (static_cast<size_t>(k::EMBED_HI_ROW_BASE) + hi) * row));
                fpga::XrtKernel::upload(tables_.back(), tab + lay[h * 2] * k::EMBED_DIM, lo * row);
                fpga::XrtKernel::upload(tables_.back(), tab + lay[(h + kCh) * 2] * k::EMBED_DIM, hi * row,
                                        static_cast<size_t>(k::EMBED_HI_ROW_BASE) * row);
            }
            version_ = t.version();
        }
        constexpr size_t P = k::TOK_PAR;
        constexpr size_t row = static_cast<size_t>(k::KV_PROJ_ROWS) * sizeof(float);
        const size_t S = static_cast<size_t>(n_out);
        auto* p2p = fpga::as_p2p(kv.field(0).replicas[static_cast<size_t>(Location::DF)].get());
        // Chunks: the kernel runs on windows of tokens, each but the first with the P tokens before
        // it as hash history (hashes look two tokens back; its first P outputs are dropped), and
        // chunk c's projections move to the host while chunk c + 1 runs. A P2P output (the GPU
        // reads FPGA HBM in place) is one window.
        const size_t C = p2p ? S : chunk_tokens(S);
        if (run_tokens_ != tokens.size() || run_out_ != n_out || run_version_ != version_ || run_chunk_ != C) {
            chunks_.clear();
            size_t tok_total = 0, out_total = 0;
            for (size_t c0 = 0; c0 < S; c0 += C) {
                Chunk c;
                c.first = c0;
                c.count = std::min(C, S - c0);
                c.win0 = c0 == 0 ? 0 : c0 - P;
                c.win = (c0 + c.count - c.win0 + P - 1) / P * P;
                c.tok_off = tok_total;
                tok_total += (c.win * sizeof(int) + 4095) / 4096 * 4096;  // sub-buffers on page boundaries
                c.out_off = out_total;
                out_total += ((c0 + c.count - c.win0) * row + 4095) / 4096 * 4096;
                chunks_.push_back(c);
            }
            tok_ = x->mapped_buffer(a_tok, tok_total);
            // a bank no other port uses (tables HBM[0..7], weights HBM[8..23], tokens HBM[24]):
            // the default, HBM[0], is table reader 0's bank
            out_ = x->buffer_in_bank("HBM[25]", std::max<size_t>(out_total, 64));
            tok_host_.assign(tok_total / sizeof(int), 0);
            for (Chunk& c : chunks_) {
                c.tok_bo = xrt::bo(tok_.bo, c.win * sizeof(int), c.tok_off);
                c.out_bo = xrt::bo(out_, (c.first + c.count - c.win0) * row, c.out_off);
            }
            run_ = fpga::XrtRun(x);
            run_.set_arg(2, static_cast<int>(hash_->pad_id()));
            for (int i = 0; i < 3; ++i) run_.set_arg(3 + i, hash_->mult(i));
            for (int h = 0; h < kCh; ++h) run_.set_arg(a_tab + h, tables_[h]);
            for (int h = 0; h < 2 * kCh; ++h) run_.set_arg(a_w + h, weight_bo_[h]);
            run_tokens_ = tokens.size();
            run_out_ = n_out;
            run_version_ = version_;
            run_chunk_ = C;
        }
        for (const Chunk& c : chunks_)
            std::copy(tokens.begin() + static_cast<long>(c.win0), tokens.begin() + static_cast<long>(c.win0 + c.win),
                      tok_host_.begin() + static_cast<long>(c.tok_off / sizeof(int)));
        tok_.write(tok_host_.data(), tok_host_.size() * sizeof(int));
        Resident& r = resident();
        static const bool keep = [] {
            const char* e = std::getenv("HETEROLLM_ENGRAM_RESIDENT");
            return !(e && std::string(e) == "0");
        }();
        const bool load = !(keep && r.owner == this && r.bitstream == bit && r.kernel == x.get());
        r = {};  // a run that fails leaves the URAMs undefined
        char* dst = reinterpret_cast<char*>(kv.data(here()));
        auto fetch = [&](const Chunk& c) {  // the chunk's valid rows into kv
            fpga::XrtKernel::download(out_, dst + c.first * row, c.count * row, c.out_off + (c.first - c.win0) * row);
        };
        for (size_t i = 0; i < chunks_.size(); ++i) {
            const Chunk& c = chunks_[i];
            run_.set_arg(0, static_cast<int>(c.win));
            run_.set_arg(1, static_cast<int>(c.first + c.count - c.win0));
            run_.set_arg(a_load, load && i == 0 ? 1 : 0);
            run_.set_arg(a_tok, c.tok_bo);
            // The output port reaches every bank: kv's P2P DF buffer (which the GPU reads
            // peer to peer) takes the projections in place; otherwise a resident buffer.
            run_.set_arg(a_out, p2p ? p2p->bo() : c.out_bo);
            run_.start();
            if (i > 0 && !p2p) fetch(chunks_[i - 1]);  // overlaps the run of chunk i
            run_.wait();
        }
        r = {this, bit, x.get()};
        if (!p2p) fetch(chunks_.back());
    }

    /// Tokens per kernel window (a multiple of TOK_PAR): HETEROLLM_ENGRAM_CHUNK, or one window
    /// up to 64 tokens and about 8 from there (each extra window costs a launch and TOK_PAR
    /// tokens of history; each hides a window's 20 KB per token of output transfer).
    static size_t chunk_tokens(size_t S) {
        constexpr size_t P = k::TOK_PAR;
        static const long env = [] {
            const char* e = std::getenv("HETEROLLM_ENGRAM_CHUNK");
            return e ? std::atol(e) : -1L;
        }();
        size_t c = env > 0 ? static_cast<size_t>(env) : env == 0 || S < 64 ? S : std::max<size_t>(32, (S + 7) / 8);
        c = std::max(P, (c + P - 1) / P * P);
        return std::min(c, (S + P - 1) / P * P);
    }

    struct Chunk {
        size_t first = 0, count = 0, win0 = 0, win = 0, tok_off = 0, out_off = 0;
        xrt::bo tok_bo, out_bo;
    };

    std::shared_ptr<MultXorHash> hash_;
    std::shared_ptr<GatherProject> proj_;
    std::vector<int16_t> weights_[kCh], weights_b_[kCh], emb_[kCh];
    std::vector<xrt::bo> tables_, weight_bo_;
    xrt::bo out_;
    fpga::XrtKernel::Mapped tok_;
    fpga::XrtRun run_;
    std::vector<Chunk> chunks_;
    std::vector<int> tok_host_;
    size_t run_chunk_ = 0;
    size_t run_tokens_ = 0;
    int run_out_ = -1;
    uint64_t version_ = ~0ull, run_version_ = ~0ull, cosim_version_ = ~0ull;
};

}  // namespace

std::shared_ptr<HashGatherProject> make_fpga_engram(std::shared_ptr<MultXorHash> hash, std::shared_ptr<GatherProject> proj) {
    return std::make_shared<FpgaEngram>(std::move(hash), std::move(proj));
}

}  // namespace engram
}  // namespace lib
}  // namespace heterollm
