/**
 * @file rag.h
 * @brief BM25 retrieval-augmented generation as a Memory Processing Pipeline.
 *
 *   PrepareMem : forward index with precomputed partial BM25 (TF-IDF) scores
 *   ComputeRel : score every document against the query terms
 *   Retrieval  : top-k document ids (mode=index)
 *   ApplyMem   : augmented prompt = retrieved documents ++ query tokens
 * DRAGIN, FLARE and FS-RAG reuse this pipeline and differ only in when the
 * serving loop triggers forward(); 2-stage RAG adds a reranker in ApplyMem.
 */
#ifndef HETEROLLM_LIBRARY_RAG_H_
#define HETEROLLM_LIBRARY_RAG_H_

#include "common.h"

namespace heterollm {
namespace lib {
namespace rag {

/// Tokenized corpus: tokens [T] and field 1 doc_offsets [N+1].
class Corpus : public Memory<int32_t> {
public:
    Corpus() { add_typed_field<int64_t>("doc_offsets"); }
    std::string type_name() const override { return "Corpus"; }
    size_t num_docs() const { return field(1).numel() ? field(1).numel() - 1 : 0; }
    void check_format() const override {
        if (field(1).numel() == 0) throw FormatError("Corpus needs doc_offsets");
    }
};

/// BM25 scoring variants.
///  precomputed (HeteroLLM): partial = idf(t) * (k1+1) f / (f + k1 (1 - b + b dl/avgdl)) with
///      Lucene idf = ln(1 + (N - df + 0.5)/(df + 0.5)), rounded to fp16, every posting kept.
///  manual (the manual-deployment FPGA kernel, kernels/bm25/indexer_bm25.h): idf = ln((N64 - df + 0.5)
///      / (df + 0.5)) with N64 = N rounded up to 64, tf weight (k1+1) f / (f + k1) (no length
///      normalization), f capped at 255, and only postings whose token id is congruent to the
///      document id modulo 16 (and < 65536) are scored. This is not BM25; it reproduces the
///      kernel's semantics for baseline comparisons.
struct BM25Config {
    std::string variant = "precomputed";
    float k1 = 1.2f, b = 0.75f;
    size_t top_k = 5;
    int32_t sep = 0;
    static BM25Config from(const runtime::Params& p);
    bool manual() const { return variant == "manual"; }
};

/// Forward index: partial score per kept posting [nnz]; fields: terms [nnz], doc_ptr [N+1],
/// counts (u8) [nnz], df (i32) [65536] (manual variant).
class BM25Index : public MemoryIndex<float> {
public:
    BM25Index() {
        add_typed_field<int32_t>("terms");
        add_typed_field<int64_t>("doc_ptr");
        add_typed_field<uint8_t>("counts");
        add_typed_field<int32_t>("df");
    }
    std::string type_name() const override { return "BM25Index"; }
    size_t num_docs() const { return field(2).numel() ? field(2).numel() - 1 : 0; }
};

class QueryTokens : public InputQuery<int32_t> {
public:
    std::string type_name() const override { return "QueryTokens"; }
};
class DocScore : public Score<float> {
public:
    std::string type_name() const override { return "DocScore"; }
};
class DocIds : public RetIndex<int32_t> {
public:
    std::string type_name() const override { return "DocIds"; }
};
class Prompt : public Output<int32_t> {
public:
    std::string type_name() const override { return "Prompt"; }
};

class BM25IndexBuilder : public PrepareMem<Corpus, BM25Index> {
public:
    explicit BM25IndexBuilder(const BM25Config& c) : cfg_(c) { HETEROLLM_NATIVE_DENSE(); }

protected:
    void run_ref_kernel(const Corpus& c, BM25Index& idx) override;
#ifdef HETEROLLM_WITH_HIP
    /// Segmented sort + run-length encoding + scans on the GPU; only the idf of
    /// each distinct term (one log per term) is evaluated on the host, so the
    /// index is bit-identical to the functional definition.
    void run_dense_kernel(const Corpus& c, BM25Index& idx) override;
#endif

private:
    BM25Config cfg_;
};

/// score(d) = sum over d's kept postings (t, s) with t in the query's distinct terms: s,
/// accumulated in 4 interleaved partial sums like the FPGA kernels (bit-identical scores).
class BM25Score : public ComputeRel<BM25Index, QueryTokens, DocScore> {
public:
    BM25Score() { HETEROLLM_NATIVE_DENSE(); }

protected:
    void run_ref_kernel(const BM25Index& idx, const QueryTokens& q, DocScore& s) override;
#ifdef HETEROLLM_WITH_HIP
    void run_dense_kernel(const BM25Index& idx, const QueryTokens& q, DocScore& s) override;
#endif
};

using DocTopK = TopKRetrieval<DocScore, DocIds>;
using ScoreTopK = Fused<BM25Score, DocTopK>;

class PromptBuilder : public ApplyMem<Corpus, DocIds, NoData, QueryTokens, Prompt, RetMode::INDEX> {
public:
    explicit PromptBuilder(int32_t sep) : sep_(sep) { HETEROLLM_NATIVE_DENSE(); }

protected:
    void run_ref_kernel(const Corpus& c, const DocIds& ids, const QueryTokens& q, Prompt& out) override;
#ifdef HETEROLLM_WITH_HIP
    void run_dense_kernel(const Corpus& c, const DocIds& ids, const QueryTokens& q, Prompt& out) override;
#endif

private:
    int32_t sep_;
};

/// Cross-encoder reranker of 2-stage RAG: one transformer layer (single-head
/// attention + ReLU FFN, residuals) over x = embed[tokens] + pos for
/// tokens = [query; sep; document] truncated to max_len, mean pooling, score = pooled . ws.
struct RerankWeights {
    size_t vocab = 0, d = 0, max_len = 0;
    std::vector<float> embed, pos, wqkv, wo, w1, w2, ws;  ///< [V,d] [L,d] [d,3d] [d,d] [d,4d] [4d,d] [d]
    static RerankWeights from(const runtime::Params& p);
    size_t floats() const;
};

/// Score of one (query, document) pair under the functional definition.
float ref_rerank_score(const RerankWeights& w, const int32_t* q, size_t nq, const int32_t* doc, size_t nd, int32_t sep);

/// ApplyMem of 2-stage RAG: rerank the retrieved candidates, keep the best `keep`
/// (descending score, ties by retrieval rank), and build the prompt from them.
class RerankPromptBuilder : public ApplyMem<Corpus, DocIds, NoData, QueryTokens, Prompt, RetMode::INDEX> {
public:
    RerankPromptBuilder(RerankWeights w, size_t keep, int32_t sep) : w_(std::move(w)), keep_(keep), sep_(sep) {
        HETEROLLM_NATIVE_DENSE();
    }

protected:
    void run_ref_kernel(const Corpus& c, const DocIds& ids, const QueryTokens& q, Prompt& out) override;
#ifdef HETEROLLM_WITH_HIP
    void run_dense_kernel(const Corpus& c, const DocIds& ids, const QueryTokens& q, Prompt& out) override;
#endif

private:
    RerankWeights w_;
    size_t keep_;
    int32_t sep_;
    std::shared_ptr<DeviceBuffer> dev_;  ///< reranker weights on the dense unit
};

/// Distinct query terms as a 65536-bit bitmap (terms >= 65536 are kept in `overflow`).
struct QueryTermSet {
    std::vector<uint64_t> bits = std::vector<uint64_t>(65536 / 64, 0);
    std::vector<int32_t> overflow;
    explicit QueryTermSet(const int32_t* q, size_t n);
    bool contains(int32_t t) const {
        if (t >= 0 && t < 65536) return (bits[t >> 6] >> (t & 63)) & 1u;
        return std::find(overflow.begin(), overflow.end(), t) != overflow.end();
    }
};

#ifdef HETEROLLM_WITH_TAPA
/// Fused BM25 scoring + top-k on the U55C: the precomputed-TF-IDF kernel
/// (kernels/bm25/indexer_bm25_pre.h) or the manual kernel (indexer_bm25.h).
std::shared_ptr<ScoreTopK> make_fpga_bm25(std::shared_ptr<BM25Score> score, std::shared_ptr<DocTopK> topk,
                                          const BM25Config& c);
#endif

void register_pipeline();

}  // namespace rag
}  // namespace lib
}  // namespace heterollm

#endif  // HETEROLLM_LIBRARY_RAG_H_
