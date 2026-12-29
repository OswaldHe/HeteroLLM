/**
 * @file moe.h
 * @brief Mixture-of-experts layer as a memory processing pipeline (mode=index),
 *        with the semantics of the manual-deployment U55C kernel
 *        (kernels/moe, DeepSeek-V3.2 routed experts):
 *
 *   PrepareMem : router keys of every expert -> int16 router table (global scale)
 *   ComputeRel : router score s_e = sigmoid(dequant(x_q . g_e)) + bias_e
 *   Retrieval  : per expert group, top-(k / groups) experts by s; weights
 *                s * route_scale / sum of all selected s          (mode=index)
 *   ApplyMem   : y = sum over selected resident experts of
 *                w * dequant(W2 q(silu(dequant(W1 x_q)) * dequant(W3 x_q)))
 *                with q() a per-(token, expert) dynamic int16 quantization (mode=index)
 *
 * The expert bank holds the FFN weights of its resident experts only; a
 * selected expert that is not resident contributes nothing (it is computed by
 * another device, e.g. the other FPGA of the 2-FPGA deployment).
 */
#ifndef HETEROLLM_LIBRARY_MOE_H_
#define HETEROLLM_LIBRARY_MOE_H_

#include <map>
#include <memory>
#include <mutex>

#include "common.h"
#include "heterollm/runtime/stream.h"

namespace heterollm {
namespace lib {
namespace moe {

/// W1 [R, I, H] int16; fields: W3 [R, I, H] int16, W2 [R, H, I] int16, expert_ids [R]
/// (global ids of the resident experts), gate [E, H] router keys, bias [E],
/// dequant [6] = (scale, shift) of W1, W3, W2.
class ExpertBank : public Memory<int16_t> {
public:
    ExpertBank() {
        add_typed_field<int16_t>("w3");
        add_typed_field<int16_t>("w2");
        add_typed_field<int32_t>("expert_ids");
        add_typed_field<float>("gate");
        add_typed_field<float>("bias");
        add_typed_field<float>("dequant");
    }
    std::string type_name() const override { return "ExpertBank"; }
    size_t resident() const { return dim(0); }
    size_t experts() const { return field(4).shape.at(0); }
    size_t hidden() const { return field(4).shape.at(1); }
    size_t inter() const { return dim(1); }
};
/// int16 router keys [E, H]; fields: bias [E], (scale, shift) [2].
class RouterTable : public MemoryIndex<int16_t> {
public:
    RouterTable() {
        add_typed_field<float>("bias");
        add_typed_field<float>("scale");
    }
    std::string type_name() const override { return "RouterTable"; }
};
/// Hidden states x [N, H]; fields: x_index int16 [N, H] and its global scale [1]
/// (quantized by the prologue).
class TokenBatch : public InputQuery<float> {
public:
    TokenBatch() {
        add_typed_field<int16_t>("x_index");
        add_typed_field<float>("x_scale");
    }
    std::string type_name() const override { return "TokenBatch"; }
    size_t tokens() const { return dim(0); }
};
class RouterScore : public Score<float> {
public:
    std::string type_name() const override { return "RouterScore"; }
};
/// Selected expert ids [N, k]; field 1 routing weights [N, k].
class ExpertSel : public RetIndex<int32_t> {
public:
    ExpertSel() { add_typed_field<float>("weights"); }
    std::string type_name() const override { return "ExpertSel"; }
};
class MoEOutput : public Output<float> {
public:
    std::string type_name() const override { return "MoEOutput"; }
};

/// Global symmetric int16 quantization: scale = max|v| / 32767, q = lrint(v / scale).
int16_t quantize_global(float v, float inv_scale);

class RouterQuantizer : public PrepareMem<ExpertBank, RouterTable> {
public:
    RouterQuantizer() { HETEROLLM_NATIVE_DENSE(); }

protected:
    void run_ref_kernel(const ExpertBank& b, RouterTable& r) override;
#ifdef HETEROLLM_WITH_HIP
    void run_dense_kernel(const ExpertBank& b, RouterTable& r) override;
#endif
};

class RouterScoring : public ComputeRel<RouterTable, TokenBatch, RouterScore> {
public:
    RouterScoring() {
        HETEROLLM_NATIVE_DENSE();
        declare_input_fields<TokenBatch>((1u << 1) | (1u << 2));  // int16 hidden states and their scale
    }

protected:
    void run_ref_kernel(const RouterTable& r, const TokenBatch& x, RouterScore& s) override;
#ifdef HETEROLLM_WITH_HIP
    void run_dense_kernel(const RouterTable& r, const TokenBatch& x, RouterScore& s) override;
#endif
};

/// Insertion top-(k / groups) per contiguous expert group (strict >: ties keep
/// the lower id), concatenated group by group; weights normalized over all k.
class GroupedTopK : public Retrieval<RouterScore, NoData, ExpertSel, NoData, RetMode::INDEX> {
public:
    GroupedTopK(size_t k, size_t groups, float route_scale) : k_(k), groups_(groups), route_scale_(route_scale) {
        if (groups == 0 || k % groups != 0) throw TypeError("moe: top_k must be a multiple of groups");
        HETEROLLM_NATIVE_DENSE();
    }
    size_t k() const { return k_; }
    size_t groups() const { return groups_; }
    float route_scale() const { return route_scale_; }

protected:
    void run_ref_kernel(const RouterScore& s, ExpertSel& sel) override;
#ifdef HETEROLLM_WITH_HIP
    void run_dense_kernel(const RouterScore& s, ExpertSel& sel) override;
#endif

private:
    size_t k_, groups_;
    float route_scale_;
};

class FpgaGroupedFFN;

/// grouped = true (ffn="grouped"): the dense kernel reads each resident expert's weights once per
/// call for all the call's tokens that selected it (pairs grouped by expert, up to 16 per pass)
/// instead of once per (token, expert) pair; the outputs are bitwise the same.
class ExpertFFN : public ApplyMem<ExpertBank, ExpertSel, NoData, TokenBatch, MoEOutput, RetMode::INDEX> {
public:
    explicit ExpertFFN(bool grouped = false) : grouped_(grouped) { HETEROLLM_NATIVE_DENSE(); }
    bool grouped() const { return grouped_; }
    /// ffn="split" (with grouped): per call, the experts whose tokens the U55C finishes sooner run
    /// there (FpgaGroupedFFN, concurrently, on only those tokens' rows), the others in the GPU's
    /// grouped kernel; the FPGA's rows are added to the GPU's. Cost models (us),
    /// HETEROLLM_MOE_SPLIT_*: GPU, a call's fixed time plus each chunk's (up to 16 tokens of one
    /// expert) by its size class 1 / 2 / 4 / 8 / 16 (GPU_CHUNK_US, "c0,a1,a2,a4,a8,a16"); FPGA,
    /// FIXED_US a call, PASS_US per pass of up to GF_P tokens of one expert, TOKEN_US per token
    /// moved. Each side's model is scaled by its measured / predicted time, averaged over the
    /// calls (a call more than 3x off is left out; ADAPT=0: off). A split must beat the GPU alone
    /// by the host's own time around it (HOST_US + HOST_TOKEN_US a token).
    void set_fpga(std::shared_ptr<FpgaGroupedFFN> f) { fpga_ = std::move(f); }
    /// Pairs the last split call gave the FPGA, and all its pairs.
    std::pair<size_t, size_t> last_split() const { return last_split_; }

protected:
    void run_ref_kernel(const ExpertBank& b, const ExpertSel& sel, const TokenBatch& x, MoEOutput& y) override;
#ifdef HETEROLLM_WITH_HIP
    void run_dense_kernel(const ExpertBank& b, const ExpertSel& sel, const TokenBatch& x, MoEOutput& y) override;
    void run_grouped_(const ExpertBank& b, const ExpertSel& sel, const TokenBatch& x, MoEOutput& y);
    void run_pairs_(const ExpertBank& b, const ExpertSel& sel, const TokenBatch& x, MoEOutput& y);
    void run_split_(const ExpertBank& b, const ExpertSel& sel, const TokenBatch& x, MoEOutput& y);
#endif

private:
    bool grouped_;
    std::shared_ptr<FpgaGroupedFFN> fpga_;
    std::vector<char> skip_slot_;  ///< resident slots the grouped kernel leaves out (run on the FPGA)
    std::pair<size_t, size_t> last_split_{0, 0};
    std::vector<int32_t> slot_host_;  ///< global expert id -> resident slot (-1), per bank version
    uint64_t slot_version_ = ~0ull;
    std::vector<int16_t> fx_;  ///< the FPGA's token rows (split)
    std::vector<float> fy_;    ///< and its output rows
    double kf_ = 1.0, kg_ = 1.0;  ///< measured / predicted, FPGA and GPU sides (split)
};

using RouteTopK = Fused<RouterScoring, GroupedTopK>;
using RouteAndApply = Fused<RouteTopK, ExpertFFN>;

#ifdef HETEROLLM_WITH_TAPA
/// Router + top-k + expert FFNs on the U55C (kernels/moe/moe_kernel.cpp).
std::shared_ptr<RouteAndApply> make_fpga_moe(std::shared_ptr<RouterScoring> score, std::shared_ptr<GroupedTopK> topk,
                                             std::shared_ptr<ExpertFFN> ffn);
/// Router + grouped top-k on the U55C (kernels/moe/moe_router.h); the expert FFNs stay on the GPU.
std::shared_ptr<RouteTopK> make_fpga_moe_router(std::shared_ptr<RouterScoring> score,
                                                std::shared_ptr<GroupedTopK> topk);

/// Expert FFNs of chosen (token, expert) pairs on the U55C (kernels/moe/moe_gffn.h), each expert's
/// weights read once per GF_P of its tokens: the FPGA share of an expert-split FFN. The bank's
/// resident experts move to FPGA HBM once per bank version.
class FpgaGroupedFFN {
public:
    struct Pair {
        int32_t token;  ///< row of x / y
        int32_t slot;   ///< resident slot of the expert
        float weight;   ///< route weight
    };
    FpgaGroupedFFN();
    ~FpgaGroupedFFN();
    /// y [N, H] row t: the sum of token t's pairs' weighted expert outputs (zeros without pairs);
    /// xq [N, H] int16 hidden states with scale xs. Runs the bitstream of the DF unit (tapa_df),
    /// C simulation without one.
    void run(const ExpertBank& b, const int16_t* xq, float xs, size_t N, const std::vector<Pair>& pairs, float* y);
    /// Tokens of one expert a weight pass serves.
    static size_t tokens_per_pass();

private:
    struct State;
    std::unique_ptr<State> st_;
};
#endif

/// Token-stream execution of the layer (runtime/stream.h). The queries are the rows of a
/// token batch on the host (decode tokens of independent requests, arriving over time). The
/// router + grouped top-k run on the DF unit (router_df: a RouteTopK stage placed on DF) or
/// on the dense unit (router_dense), the expert FFNs (ffn) on the dense unit. The table must
/// be resident on the units of the routers given, the bank on the dense unit; outputs stay
/// on the dense unit until outputs().
class TokenStream {
public:
    TokenStream(const TokenBatch& tokens, RouterTable& table, ExpertBank& bank, std::shared_ptr<BaseStage> router_df,
                std::shared_ptr<BaseStage> router_dense, std::shared_ptr<BaseStage> ffn);
    /// The FFN stage of DF-routed queries (default: ffn), e.g. ExpertFFN(grouped = true).
    void set_back_ffn(std::shared_ptr<BaseStage> ffn);
    /// The FFN stage of dense-routed queries (default: ffn).
    void set_dense_ffn(std::shared_ptr<BaseStage> ffn);
    runtime::StreamOps ops();
    /// Forget the results of the previous run.
    void clear();
    /// Output rows [N, H] of the queries that ran (zeros for the others).
    std::vector<float> outputs() const;
    /// Selected experts [N, k] and their weights of the queries that ran (-1 / 0 for the others).
    std::vector<int32_t> expert_ids() const;
    std::vector<float> expert_weights() const;

private:
    struct Done {
        std::vector<size_t> q;
        std::shared_ptr<ExpertSel> sel;
        std::shared_ptr<MoEOutput> out;
    };
    /// Token rows q on l, in a token batch reused across calls of the same size there (no
    /// per-call allocation); release_ hands it back.
    std::shared_ptr<TokenBatch> rows_(const std::vector<size_t>& q, Location l);
    void release_(std::shared_ptr<TokenBatch> x, Location l);
    void front_df_(const std::vector<size_t>& q);
    void back_(const std::vector<size_t>& q);
    void dense_(const std::vector<size_t>& q);
    std::vector<int> keys_(size_t q) const;  ///< resident experts query q selected (DF-routed)

    size_t N_, H_, k_ = 0;
    std::vector<int16_t> x_;  ///< [N, H] int16 hidden states
    float x_scale_;
    RouterTable& table_;
    ExpertBank& bank_;
    std::shared_ptr<BaseStage> router_df_, router_dense_, ffn_, back_ffn_;
    std::vector<char> resident_;      ///< global expert id -> resident
    std::vector<int32_t> ids_;        ///< [N, k] DF routing results
    std::vector<float> w_;            ///< [N, k]
    std::mutex mu_;
    std::vector<Done> done_;
    std::map<std::pair<int, size_t>, std::vector<std::shared_ptr<TokenBatch>>> pool_;  ///< (location, tokens)
};

void register_pipeline();

}  // namespace moe
}  // namespace lib
}  // namespace heterollm

#endif  // HETEROLLM_LIBRARY_MOE_H_
