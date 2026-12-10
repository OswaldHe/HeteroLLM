#ifndef __HMT_RECALL_H__
#define __HMT_RECALL_H__
// HMT / Titans memory-as-context recall on the U55C (HeteroLLM), the fused
// ComputeRel + Retrieval of library/recurrent.h (hmt):
//   s_n = (q . k_n) / sqrt(DK)          over N memory keys k_n [DK]
//   p   = softmax(s)                    (two passes over on-chip scores)
//   r   = sum_n p_n M_n                 over the memory bank M [N, D_MODEL]
//
// Keys:   KCH channels; channel c holds dims [32c, 32c + 32) of every key
//         (2 lines per key), so one key is scored every 2 cycles.
// Memory: MCH channels; channel c holds columns [c Dc, (c + 1) Dc) of every
//         row (Dc = D_MODEL / MCH = 256: 16 lines per row), streamed once.
// Output: r [D_MODEL] (D_MODEL / 16 lines).
#include <tapa.h>
#include <ap_int.h>
#include <hls_math.h>
#include <cstdint>
#include <cmath>

constexpr int HMT_DK = 128;
constexpr int HMT_D_MODEL = 4096;
constexpr int HMT_KCH = 4;
constexpr int HMT_MCH = 16;
constexpr int HMT_DC = HMT_D_MODEL / HMT_MCH;           // 256 columns per memory channel
constexpr int HMT_ROW_LINES = HMT_DC / 16;               // 16 lines per row per channel
constexpr int HMT_KEY_LINES = HMT_DK / 16 / HMT_KCH;     // 2 lines per key per channel
constexpr int HMT_MAX_N = 1 << 18;                       // scores kept on chip (1 MB URAM: one floorplan slot)
constexpr int HMT_SUM_LANES = 8;                         // interleaved partial sums (fadd latency)

using hmt_line_t = tapa::vec_t<float, 16>;

void hmt_read_q(tapa::async_mmap<hmt_line_t>& q_mem, tapa::ostreams<hmt_line_t, HMT_KCH>& q_out) {
    for (int i_req = 0, i_resp = 0; i_resp < HMT_DK / 16;) {
#pragma HLS pipeline II = 1
        if ((i_req < HMT_DK / 16) & !q_mem.read_addr.full()) {
            q_mem.read_addr.try_write(i_req);
            ++i_req;
        }
        if (!q_mem.read_data.empty()) {
            hmt_line_t tmp;
            q_mem.read_data.try_read(tmp);
            q_out[i_resp / HMT_KEY_LINES].write(tmp);
            ++i_resp;
        }
    }
}

void hmt_read_keys(const int N, tapa::async_mmap<hmt_line_t>& key_mem, tapa::ostream<hmt_line_t>& out) {
    const int n_lines = N * HMT_KEY_LINES;
    for (int i_req = 0, i_resp = 0; i_resp < n_lines;) {
#pragma HLS pipeline II = 1
        if ((i_req < n_lines) & !key_mem.read_addr.full()) {
            key_mem.read_addr.try_write(i_req);
            ++i_req;
        }
        if (!key_mem.read_data.empty()) {
            hmt_line_t tmp;
            key_mem.read_data.try_read(tmp);
            out.write(tmp);
            ++i_resp;
        }
    }
}

void hmt_read_mem(const int N, tapa::async_mmap<hmt_line_t>& mem, tapa::ostream<hmt_line_t>& out) {
    const int n_lines = N * HMT_ROW_LINES;
    for (int i_req = 0, i_resp = 0; i_resp < n_lines;) {
#pragma HLS pipeline II = 1
        if ((i_req < n_lines) & !mem.read_addr.full()) {
            mem.read_addr.try_write(i_req);
            ++i_req;
        }
        if (!mem.read_data.empty()) {
            hmt_line_t tmp;
            mem.read_data.try_read(tmp);
            out.write(tmp);
            ++i_resp;
        }
    }
}

// Partial dot product of the channel's 32 key dims with the query slice, one key every 2 cycles.
void hmt_key_dot(const int N, tapa::istream<hmt_line_t>& q_in, tapa::istream<hmt_line_t>& key_in,
                 tapa::ostream<float>& part) {
    hmt_line_t q[HMT_KEY_LINES];
#pragma HLS array_partition variable = q complete dim = 0
    for (int i = 0; i < HMT_KEY_LINES; ++i) q[i] = q_in.read();
    for (int n = 0; n < N; ++n) {
#pragma HLS pipeline II = 2
        float prod[HMT_KEY_LINES * 16];
#pragma HLS array_partition variable = prod complete
        for (int i = 0; i < HMT_KEY_LINES; ++i) {
            hmt_line_t k = key_in.read();
            for (int j = 0; j < 16; ++j) {
#pragma HLS unroll
                prod[i * 16 + j] = q[i][j] * k[j];
            }
        }
        for (int w = HMT_KEY_LINES * 16 / 2; w > 0; w /= 2) {  // balanced tree
#pragma HLS unroll
            for (int j = 0; j < w; ++j) {
#pragma HLS unroll
                prod[j] = prod[j] + prod[j + w];
            }
        }
        part.write(prod[0]);
    }
}

// Scores on chip, max, exp and sum (interleaved partial sums), then the
// unnormalized weights broadcast to every memory channel and the sum to the output.
void hmt_softmax(const int N, tapa::istreams<float, HMT_KCH>& part, tapa::ostreams<float, HMT_MCH>& e_out,
                 tapa::ostream<float>& sum_out) {
    static float score[HMT_MAX_N];
#pragma HLS bind_storage variable = score type = ram_2p impl = uram
    const float scale = 1.0f / std::sqrt(static_cast<float>(HMT_DK));
    float mx = -INFINITY;
    for (int n = 0; n < N; ++n) {
#pragma HLS pipeline II = 2
        float s = 0.0f;
        float p[HMT_KCH];
#pragma HLS array_partition variable = p complete
        for (int c = 0; c < HMT_KCH; ++c) p[c] = part[c].read();
        s = ((p[0] + p[1]) + (p[2] + p[3])) * scale;
        score[n] = s;
        mx = s > mx ? s : mx;
    }
    float sums[HMT_SUM_LANES];
#pragma HLS array_partition variable = sums complete
    for (int i = 0; i < HMT_SUM_LANES; ++i) sums[i] = 0.0f;
    for (int n = 0; n < N; ++n) {
#pragma HLS pipeline II = 1
#pragma HLS dependence variable = sums inter false
        const float e = std::exp(score[n] - mx);
        sums[n % HMT_SUM_LANES] += e;
        for (int c = 0; c < HMT_MCH; ++c) {
#pragma HLS unroll
            e_out[c].write(e);
        }
    }
    float total = 0.0f;
    for (int i = 0; i < HMT_SUM_LANES; ++i) total += sums[i];
    sum_out.write(total);
}

// acc[col] += e_n M[n, col] over the channel's 256 columns; each accumulator
// is updated once every HMT_ROW_LINES (16) cycles, beyond the fadd latency.
void hmt_accum(const int N, tapa::istream<float>& e_in, tapa::istream<hmt_line_t>& mem_in,
               tapa::ostream<hmt_line_t>& out) {
    float acc[HMT_ROW_LINES][16];
#pragma HLS array_partition variable = acc complete dim = 2
    for (int j = 0; j < HMT_ROW_LINES; ++j)
        for (int k = 0; k < 16; ++k) {
#pragma HLS unroll
            acc[j][k] = 0.0f;
        }
    float e = 0.0f;
    const int iters = N * HMT_ROW_LINES;
    for (int i = 0; i < iters; ++i) {
#pragma HLS pipeline II = 1
#pragma HLS dependence variable = acc inter false
        const int j = i % HMT_ROW_LINES;
        if (j == 0) e = e_in.read();
        const hmt_line_t m = mem_in.read();
        for (int k = 0; k < 16; ++k) {
#pragma HLS unroll
            acc[j][k] += e * m[k];
        }
    }
    for (int j = 0; j < HMT_ROW_LINES; ++j) {
#pragma HLS pipeline II = 1
        hmt_line_t line;
        for (int k = 0; k < 16; ++k) {
#pragma HLS unroll
            line[k] = acc[j][k];
        }
        out.write(line);
    }
}

void hmt_write(tapa::istreams<hmt_line_t, HMT_MCH>& acc_in, tapa::istream<float>& sum_in, tapa::mmap<hmt_line_t> out_mem) {
    const float inv = 1.0f / sum_in.read();
    for (int c = 0; c < HMT_MCH; ++c) {
        for (int j = 0; j < HMT_ROW_LINES; ++j) {
#pragma HLS pipeline II = 1
            hmt_line_t line = acc_in[c].read();
            for (int k = 0; k < 16; ++k) {
#pragma HLS unroll
                line[k] = line[k] * inv;
            }
            out_mem[c * HMT_ROW_LINES + j] = line;
        }
    }
}

void hmt_recall_top(const int N, tapa::mmap<hmt_line_t> q_mem, tapa::mmaps<hmt_line_t, HMT_KCH> key_mem,
                    tapa::mmaps<hmt_line_t, HMT_MCH> mem_mem, tapa::mmap<hmt_line_t> out_mem) {
    tapa::streams<hmt_line_t, HMT_KCH> q_fifo("q_fifo");
    tapa::streams<hmt_line_t, HMT_KCH> key_fifo("key_fifo");
    tapa::streams<float, HMT_KCH> part_fifo("part_fifo");
    tapa::streams<float, HMT_MCH, 64> e_fifo("e_fifo");
    tapa::stream<float> sum_fifo("sum_fifo");
    tapa::streams<hmt_line_t, HMT_MCH, 64> mem_fifo("mem_fifo");
    tapa::streams<hmt_line_t, HMT_MCH> acc_fifo("acc_fifo");
    tapa::task()
        .invoke<tapa::join>(hmt_read_q, q_mem, q_fifo)
        .invoke<tapa::join, HMT_KCH>(hmt_read_keys, N, key_mem, key_fifo)
        .invoke<tapa::join, HMT_KCH>(hmt_key_dot, N, q_fifo, key_fifo, part_fifo)
        .invoke<tapa::join>(hmt_softmax, N, part_fifo, e_fifo, sum_fifo)
        .invoke<tapa::join, HMT_MCH>(hmt_read_mem, N, mem_mem, mem_fifo)
        .invoke<tapa::join, HMT_MCH>(hmt_accum, N, e_fifo, mem_fifo, acc_fifo)
        .invoke<tapa::join>(hmt_write, acc_fifo, sum_fifo, out_mem);
}

#endif  // __HMT_RECALL_H__
