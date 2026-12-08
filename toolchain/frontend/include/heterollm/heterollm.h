/**
 * @file heterollm.h
 * @brief Umbrella header of the HeteroLLM development interface (C++).
 *
 *   Pipeline stages : PrepareMem, ComputeRel, Retrieval, ApplyMem, BaseStage,
 *                     CustomStage, Fused, compose_pipe
 *   Data types      : Memory, MemoryIndex, InputQuery, Score, RetIndex,
 *                     RetMemory, Output (+ user-derived types)
 *   Data movement   : DataBase::move(src, dst), DataBase::copy(src, dst)
 *   Device location : Location {HOST, DENSE, DF}, BaseStage::set_device(dev)
 *   Perf counters   : perf::Session / perf::Scope, HL_PERF_* annotations
 */
#ifndef HETEROLLM_HETEROLLM_H_
#define HETEROLLM_HETEROLLM_H_

#include "data.h"
#include "device.h"
#include "errors.h"
#include "fused.h"
#include "location.h"
#include "perf.h"
#include "pipeline.h"
#include "stage.h"

#endif  // HETEROLLM_HETEROLLM_H_
