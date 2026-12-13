/**
 * @file kernel_includes.h
 * @brief Headers the TAPA kernel sources use, included at global scope so that
 *        a kernel source can be wrapped in its own namespace
 *        (`namespace k { #include "kernel.h" }`) without re-including them.
 *        Several kernels define `indexer_top`, `write_id`, ... and share the
 *        include guard __INDEXER_V_H__, so every kernel lives in its own
 *        namespace and translation unit.
 */
#ifndef HETEROLLM_LIBRARY_FPGA_KERNEL_INCLUDES_H_
#define HETEROLLM_LIBRARY_FPGA_KERNEL_INCLUDES_H_

#include <ap_fixed.h>
#include <ap_int.h>
#include <hls_math.h>
#include <hls_stream.h>
#include <hls_vector.h>
#include <tapa.h>

#include <cmath>
#include <cstdint>
#include <iostream>
#include <limits>
#include <vector>

#endif  // HETEROLLM_LIBRARY_FPGA_KERNEL_INCLUDES_H_
