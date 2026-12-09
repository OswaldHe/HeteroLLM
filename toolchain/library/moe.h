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

#include "common.h"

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
    RouterScoring() { HETEROLLM_NATIVE_DENSE(); }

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

class ExpertFFN : public ApplyMem<ExpertBank, ExpertSel, NoData, TokenBatch, MoEOutput, RetMode::INDEX> {
public:
    ExpertFFN() { HETEROLLM_NATIVE_DENSE(); }

protected:
    void run_ref_kernel(const ExpertBank& b, const ExpertSel& sel, const TokenBatch& x, MoEOutput& y) override;
#ifdef HETEROLLM_WITH_HIP
    /// Tokens grouped by expert, rocBLAS fp32 GEMMs on cached fp32 copies of the
    /// resident weights (exact int16 values; sums within float rounding of the definition).
    void run_dense_kernel(const ExpertBank& b, const ExpertSel& sel, const TokenBatch& x, MoEOutput& y) override;

private:
    std::shared_ptr<DeviceBuffer> w13_, w2_;  ///< [R, 2I, H] (W1 rows, then W3 rows), [R, H, I]
    std::vector<int32_t> slot_;               ///< resident slot of every expert id (-1: not resident)
    uint64_t version_ = ~0ull;
#endif
};

using RouteTopK = Fused<RouterScoring, GroupedTopK>;
using RouteAndApply = Fused<RouteTopK, ExpertFFN>;

#ifdef HETEROLLM_WITH_TAPA
/// Router + top-k + expert FFNs on the U55C (kernels/moe/moe_kernel.cpp).
std::shared_ptr<RouteAndApply> make_fpga_moe(std::shared_ptr<RouterScoring> score, std::shared_ptr<GroupedTopK> topk,
                                             std::shared_ptr<ExpertFFN> ffn);
#endif

void register_pipeline();

}  // namespace moe
}  // namespace lib
}  // namespace heterollm

#endif  // HETEROLLM_LIBRARY_MOE_H_
