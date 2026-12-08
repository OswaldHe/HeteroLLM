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

/// Forward index: partial BM25 score per (doc, term) [nnz], field 1 terms [nnz], field 2 doc_ptr [N+1].
class BM25Index : public MemoryIndex<float> {
public:
    BM25Index() {
        add_typed_field<int32_t>("terms");
        add_typed_field<int64_t>("doc_ptr");
    }
    std::string type_name() const override { return "BM25Index"; }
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
    BM25IndexBuilder(float k1, float b) : k1_(k1), b_(b) {}

protected:
    void run_ref_kernel(const Corpus& c, BM25Index& idx) override;

private:
    float k1_, b_;
};

class BM25Score : public ComputeRel<BM25Index, QueryTokens, DocScore> {
protected:
    void run_ref_kernel(const BM25Index& idx, const QueryTokens& q, DocScore& s) override;
};

class PromptBuilder : public ApplyMem<Corpus, DocIds, NoData, QueryTokens, Prompt, RetMode::INDEX> {
public:
    explicit PromptBuilder(int32_t sep) : sep_(sep) {}

protected:
    void run_ref_kernel(const Corpus& c, const DocIds& ids, const QueryTokens& q, Prompt& out) override;

private:
    int32_t sep_;
};

void register_pipeline();

}  // namespace rag
}  // namespace lib
}  // namespace heterollm

#endif  // HETEROLLM_LIBRARY_RAG_H_
