/**
 * @file registry.cpp
 * @brief Registers the kernel library's pipeline instances (hl.load names).
 */
#include <mutex>

#include "dsa.h"
#include "moe.h"
#include "rag.h"
#include "recurrent.h"
#include "sparse_attention.h"

namespace heterollm {
namespace runtime {

void register_library() {
    static std::once_flag once;
    std::call_once(once, [] {
        lib::dsa::register_pipeline();
        lib::lserve::register_pipeline();
        lib::seer::register_pipelines();
        lib::rag::register_pipeline();
        lib::hmt::register_pipeline();
        lib::engram::register_pipeline();
        lib::moe::register_pipeline();
    });
}

}  // namespace runtime
}  // namespace heterollm
