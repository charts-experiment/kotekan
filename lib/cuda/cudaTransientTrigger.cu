#include "cudaTransientTrigger.hpp"
#include "cudaUtils.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cuda_runtime.h>
#include <map>
#include <mutex>
#include <utility>

namespace kotekan {

namespace {

struct TransientMetricsScratch {
    double* buf = nullptr; // 5 * n_freq doubles: s1_0, s2_0, s1_1, cr, ci
    std::size_t cap_freq = 0;
};

double* get_metrics_scratch(cudaStream_t stream, std::size_t n_freq) {
    static std::mutex s_mu;
    static std::map<std::pair<int, cudaStream_t>, TransientMetricsScratch> s_pool;
    int dev = 0;
    cudaGetDevice(&dev);

    std::lock_guard<std::mutex> lk(s_mu);
    auto& e = s_pool[{dev, stream}];
    if (e.buf == nullptr || e.cap_freq < n_freq) {
        if (e.buf != nullptr) {
            cudaStreamSynchronize(stream);
            cudaFree(e.buf);
            e.buf = nullptr;
            e.cap_freq = 0;
        }
        CHECK_CUDA_ERROR_NON_OO(cudaMalloc(&e.buf, 5U * n_freq * sizeof(double)));
        e.cap_freq = n_freq;
    }
    return e.buf;
}

// Coalesced 2D reduction across frequency (blockDim.x = 32) and time (blockDim.y = 8, gridDim.y).
// Adjacent lanes access adjacent frequencies at the same time sample (336x smaller stride).
__global__ void __launch_bounds__(256, 4)
transient_detection_metrics_accum_kernel(
    const float2* __restrict__ d_voltages,
    double* __restrict__ d_accum,
    std::size_t n_time,
    std::size_t n_freq,
    std::size_t num_beams,
    std::size_t max_beams_stride,
    const std::uint8_t* __restrict__ d_rfi_mask,
    std::size_t chunk_size,
    std::size_t n_chunks) {

    const unsigned int lane = threadIdx.x; // 0..31 -> frequency offset
    const unsigned int ty = threadIdx.y;   // 0..7  -> time offset
    const std::size_t f = static_cast<std::size_t>(blockIdx.x) * 32U + lane;
    const bool valid_f = (f < n_freq);
    const bool use_mask = (d_rfi_mask != nullptr && n_chunks > 0 && chunk_size > 0);
    const bool has_b1 = (num_beams >= 2);

    const std::size_t t_blocks = static_cast<std::size_t>(gridDim.y);
    const std::size_t t_begin = (n_time * static_cast<std::size_t>(blockIdx.y)) / t_blocks;
    const std::size_t t_end = (n_time * (static_cast<std::size_t>(blockIdx.y) + 1U)) / t_blocks;

    double acc_s1_0 = 0.0;
    double acc_s2_0 = 0.0;
    double acc_s1_1 = 0.0;
    double acc_cr = 0.0;
    double acc_ci = 0.0;

    if (valid_f && t_begin < t_end) {
        const std::size_t t_stride = n_freq * max_beams_stride;
        const std::size_t f_off = f * max_beams_stride;

        if (!use_mask) {
            for (std::size_t t = t_begin + ty; t < t_end; ) {
                float c_s1_0 = 0.0f;
                float c_s2_0 = 0.0f;
                float c_s1_1 = 0.0f;
                float c_cr = 0.0f;
                float c_ci = 0.0f;
                for (int k = 0; k < 32 && t < t_end; ++k, t += 8U) {
                    const std::size_t idx = t * t_stride + f_off;
                    const float2 y0 = __ldg(&d_voltages[idx]);
                    const float p0 = fmaf(y0.x, y0.x, y0.y * y0.y);
                    c_s1_0 += p0;
                    c_s2_0 = fmaf(p0, p0, c_s2_0);

                    if (has_b1) {
                        const float2 y1 = __ldg(&d_voltages[idx + 1U]);
                        c_s1_1 = fmaf(y1.x, y1.x, fmaf(y1.y, y1.y, c_s1_1));
                        c_cr = fmaf(y0.x, y1.x, fmaf(y0.y, y1.y, c_cr));
                        c_ci = fmaf(y0.y, y1.x, fmaf(-y0.x, y1.y, c_ci));
                    }
                }
                acc_s1_0 += static_cast<double>(c_s1_0);
                acc_s2_0 += static_cast<double>(c_s2_0);
                if (has_b1) {
                    acc_s1_1 += static_cast<double>(c_s1_1);
                    acc_cr += static_cast<double>(c_cr);
                    acc_ci += static_cast<double>(c_ci);
                }
            }
        } else {
            // Skip entire RFI-flagged chunks without per-sample mask reads
            const std::size_t c_begin = t_begin / chunk_size;
            const std::size_t c_end = (t_end + chunk_size - 1U) / chunk_size;
            for (std::size_t c = c_begin; c < c_end; ++c) {
                if (c < n_chunks && __ldg(&d_rfi_mask[c * n_freq + f]) != 0U) {
                    continue;
                }
                const std::size_t ct0 = (c * chunk_size > t_begin) ? (c * chunk_size) : t_begin;
                const std::size_t ct1 =
                    ((c + 1U) * chunk_size < t_end) ? ((c + 1U) * chunk_size) : t_end;
                for (std::size_t t = ct0 + ty; t < ct1; ) {
                    float c_s1_0 = 0.0f;
                    float c_s2_0 = 0.0f;
                    float c_s1_1 = 0.0f;
                    float c_cr = 0.0f;
                    float c_ci = 0.0f;
                    for (int k = 0; k < 32 && t < ct1; ++k, t += 8U) {
                        const std::size_t idx = t * t_stride + f_off;
                        const float2 y0 = __ldg(&d_voltages[idx]);
                        const float p0 = fmaf(y0.x, y0.x, y0.y * y0.y);
                        c_s1_0 += p0;
                        c_s2_0 = fmaf(p0, p0, c_s2_0);

                        if (has_b1) {
                            const float2 y1 = __ldg(&d_voltages[idx + 1U]);
                            c_s1_1 = fmaf(y1.x, y1.x, fmaf(y1.y, y1.y, c_s1_1));
                            c_cr = fmaf(y0.x, y1.x, fmaf(y0.y, y1.y, c_cr));
                            c_ci = fmaf(y0.y, y1.x, fmaf(-y0.x, y1.y, c_ci));
                        }
                    }
                    acc_s1_0 += static_cast<double>(c_s1_0);
                    acc_s2_0 += static_cast<double>(c_s2_0);
                    if (has_b1) {
                        acc_s1_1 += static_cast<double>(c_s1_1);
                        acc_cr += static_cast<double>(c_cr);
                        acc_ci += static_cast<double>(c_ci);
                    }
                }
            }
        }
    }

    __shared__ double s_red[8][32];
    auto reduce_and_add = [&](double val, std::size_t slot) {
        s_red[ty][lane] = val;
        __syncthreads();
        if (ty == 0U && valid_f) {
            double sum = s_red[0][lane];
            #pragma unroll
            for (int r = 1; r < 8; ++r) {
                sum += s_red[r][lane];
            }
            if (sum != 0.0) {
                atomicAdd(&d_accum[slot * n_freq + f], sum);
            }
        }
        __syncthreads();
    };

    reduce_and_add(acc_s1_0, 0U);
    reduce_and_add(acc_s2_0, 1U);
    if (has_b1) {
        reduce_and_add(acc_s1_1, 2U);
        reduce_and_add(acc_cr, 3U);
        reduce_and_add(acc_ci, 4U);
    }
}

__global__ void transient_detection_metrics_finalize_kernel(
    const double* __restrict__ d_accum,
    float2* __restrict__ d_metrics,
    std::size_t n_time,
    std::size_t n_freq,
    std::size_t num_beams,
    const std::uint8_t* __restrict__ d_rfi_mask,
    std::size_t chunk_size,
    std::size_t n_chunks) {

    const std::size_t f = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (f >= n_freq) {
        return;
    }

    const bool use_mask = (d_rfi_mask != nullptr && n_chunks > 0 && chunk_size > 0);
    std::size_t valid_samples = n_time;
    if (use_mask) {
        valid_samples = 0;
        for (std::size_t c = 0; c < n_chunks; ++c) {
            if (d_rfi_mask[c * n_freq + f] == 0U) {
                const std::size_t cs = c * chunk_size;
                const std::size_t ce = (cs + chunk_size < n_time) ? (cs + chunk_size) : n_time;
                valid_samples += (ce > cs) ? (ce - cs) : 0;
            }
        }
    }

    const double s1_0 = d_accum[0U * n_freq + f];
    const double s2_0 = d_accum[1U * n_freq + f];
    const double M = static_cast<double>(valid_samples);
    constexpr double EPS = 1.0e-12;

    double sk = 1.0;
    double r01 = 0.0;
    if (valid_samples >= 32 && s1_0 > EPS) {
        const double factor = (M + 1.0) / (M - 1.0);
        sk = factor * ((M * s2_0) / (s1_0 * s1_0 + EPS) - 1.0);

        if (num_beams >= 2) {
            const double s1_1 = d_accum[2U * n_freq + f];
            const double cr = d_accum[3U * n_freq + f];
            const double ci = d_accum[4U * n_freq + f];
            if (s1_1 > EPS) {
                const double cross_mag = sqrt(cr * cr + ci * ci);
                const double denom = sqrt(s1_0 * s1_1) + EPS;
                r01 = cross_mag / denom;
                if (r01 > 1.0)
                    r01 = 1.0;
            }
        }
    }

    d_metrics[f] = make_float2(static_cast<float>(sk), static_cast<float>(r01));
}

} // namespace

void launch_transient_detection_metrics(
    const float2* d_voltages,
    float2* d_metrics,
    std::size_t n_time,
    std::size_t n_freq,
    std::size_t num_beams,
    std::size_t max_beams_stride,
    cudaStream_t stream,
    const std::uint8_t* d_rfi_mask,
    std::size_t chunk_size) {

    if (n_freq == 0 || n_time == 0 || d_voltages == nullptr || d_metrics == nullptr) {
        return;
    }

    const std::size_t n_chunks = (chunk_size > 0) ? ((n_time + chunk_size - 1) / chunk_size) : 0;
    double* d_accum = get_metrics_scratch(stream, n_freq);
    CHECK_CUDA_ERROR_NON_OO(cudaMemsetAsync(d_accum, 0, 5U * n_freq * sizeof(double), stream));

    const unsigned int f_blocks = static_cast<unsigned int>((n_freq + 31U) / 32U);
    const unsigned int t_blocks =
        static_cast<unsigned int>(std::max<std::size_t>(1, std::min<std::size_t>(32, (n_time + 255) / 256)));
    transient_detection_metrics_accum_kernel<<<dim3(f_blocks, t_blocks), dim3(32, 8), 0, stream>>>(
        d_voltages, d_accum, n_time, n_freq, num_beams, max_beams_stride, d_rfi_mask, chunk_size,
        n_chunks);

    const unsigned int fin_blocks = static_cast<unsigned int>((n_freq + 255U) / 256U);
    transient_detection_metrics_finalize_kernel<<<fin_blocks, 256U, 0, stream>>>(
        d_accum, d_metrics, n_time, n_freq, num_beams, d_rfi_mask, chunk_size, n_chunks);
}

namespace {

constexpr std::size_t kMaxCoincidenceBeams = 64;
constexpr std::size_t kMaxCoincidenceChunks = 256;

struct SubframeAccumScratch {
    double* sum_p = nullptr;
    unsigned int* cnt = nullptr;
    std::size_t cap_elems = 0;
};

SubframeAccumScratch get_subframe_accum_scratch(cudaStream_t stream, std::size_t elems) {
    static std::mutex s_mu;
    static std::map<std::pair<int, cudaStream_t>, SubframeAccumScratch> s_pool;
    int dev = 0;
    cudaGetDevice(&dev);

    std::lock_guard<std::mutex> lk(s_mu);
    auto& e = s_pool[{dev, stream}];
    if (e.sum_p == nullptr || e.cap_elems < elems) {
        if (e.sum_p != nullptr) {
            cudaStreamSynchronize(stream);
            cudaFree(e.sum_p);
            cudaFree(e.cnt);
            e.sum_p = nullptr;
            e.cnt = nullptr;
            e.cap_elems = 0;
        }
        CHECK_CUDA_ERROR_NON_OO(cudaMalloc(&e.sum_p, elems * sizeof(double)));
        CHECK_CUDA_ERROR_NON_OO(cudaMalloc(&e.cnt, elems * sizeof(unsigned int)));
        e.cap_elems = elems;
    }
    return e;
}

// Single-pass coalesced chunk power kernel across ALL active beams simultaneously,
// split across gridDim.y slices per chunk to saturate all SMs with FP32 inner accumulation
// flushed to FP64 every 64 samples (avoids 1/64 FP64 throttle while preserving accuracy).
__global__ void __launch_bounds__(256, 4)
transient_subframe_chunk_power_allbeams_kernel(
    const float2* __restrict__ d_voltages,
    double* __restrict__ d_chunk_sum_p,
    unsigned int* __restrict__ d_chunk_cnt,
    float* __restrict__ d_chunk_power_direct,
    std::size_t n_time,
    std::size_t n_freq,
    std::size_t active_beams,
    std::size_t max_beams_stride,
    std::size_t chunk_samples,
    std::size_t n_chunks,
    const std::uint8_t* __restrict__ d_rfi_mask,
    std::size_t rfi_chunk_size,
    std::size_t n_rfi_chunks) {

    const std::size_t c = blockIdx.x;
    if (c >= n_chunks) {
        return;
    }

    __shared__ double s_beam_p[kMaxCoincidenceBeams];
    __shared__ unsigned int s_beam_c[kMaxCoincidenceBeams];

    const unsigned int tid = threadIdx.x;
    if (tid < active_beams) {
        s_beam_p[tid] = 0.0;
        s_beam_c[tid] = 0U;
    }
    __syncthreads();

    const std::size_t c_t0 = c * chunk_samples;
    const std::size_t c_t1 = (c_t0 + chunk_samples < n_time) ? (c_t0 + chunk_samples) : n_time;
    const std::size_t c_len = (c_t1 > c_t0) ? (c_t1 - c_t0) : 0U;
    const std::size_t splits = static_cast<std::size_t>(gridDim.y);
    const std::size_t sy = static_cast<std::size_t>(blockIdx.y);
    const std::size_t t0 = c_t0 + (c_len * sy) / splits;
    const std::size_t t1 = c_t0 + (c_len * (sy + 1U)) / splits;
    const std::size_t total_tf = (t1 > t0) ? ((t1 - t0) * n_freq) : 0U;
    const bool use_mask = (d_rfi_mask != nullptr && rfi_chunk_size > 0 && n_rfi_chunks > 0);
    const std::size_t S = max_beams_stride;
    const std::size_t base_off = t0 * n_freq * S;

    if (S <= 64U && total_tf > 0U) {
        const unsigned int tf_per_step = 256U / static_cast<unsigned int>(S);
        const unsigned int active_threads = tf_per_step * static_cast<unsigned int>(S);
        if (tid < active_threads) {
            const unsigned int my_b = tid % static_cast<unsigned int>(S);
            const std::size_t my_tf0 = tid / static_cast<unsigned int>(S);
            if (my_b < active_beams) {
                double my_p = 0.0;
                unsigned int my_c = 0U;
                const float2* ptr = d_voltages + base_off + tid;
                const std::size_t ptr_step = static_cast<std::size_t>(active_threads);
                if (!use_mask) {
                    for (std::size_t tf = my_tf0; tf < total_tf; ) {
                        float blk_p = 0.0f;
                        unsigned int blk_c = 0U;
                        for (int k = 0; k < 64 && tf < total_tf; ++k, tf += tf_per_step) {
                            const float2 v = __ldg(ptr);
                            ptr += ptr_step;
                            blk_p = fmaf(v.x, v.x, fmaf(v.y, v.y, blk_p));
                            ++blk_c;
                        }
                        my_p += static_cast<double>(blk_p);
                        my_c += blk_c;
                    }
                } else {
                    for (std::size_t tf = my_tf0; tf < total_tf; ) {
                        float blk_p = 0.0f;
                        unsigned int blk_c = 0U;
                        for (int k = 0; k < 64 && tf < total_tf; ++k, tf += tf_per_step) {
                            const std::size_t dt = tf / n_freq;
                            const std::size_t f = tf - dt * n_freq;
                            const std::size_t rc = (t0 + dt) / rfi_chunk_size;
                            if (rc < n_rfi_chunks && __ldg(&d_rfi_mask[rc * n_freq + f]) != 0U) {
                                ptr += ptr_step;
                                continue;
                            }
                            const float2 v = __ldg(ptr);
                            ptr += ptr_step;
                            blk_p = fmaf(v.x, v.x, fmaf(v.y, v.y, blk_p));
                            ++blk_c;
                        }
                        my_p += static_cast<double>(blk_p);
                        my_c += blk_c;
                    }
                }
                if (my_c > 0U) {
                    atomicAdd(&s_beam_p[my_b], my_p);
                    atomicAdd(&s_beam_c[my_b], my_c);
                }
            }
        }
    } else if (total_tf > 0U) {
        for (std::size_t tf = tid; tf < total_tf; tf += blockDim.x) {
            if (use_mask) {
                const std::size_t dt = tf / n_freq;
                const std::size_t f = tf - dt * n_freq;
                const std::size_t rc = (t0 + dt) / rfi_chunk_size;
                if (rc < n_rfi_chunks && __ldg(&d_rfi_mask[rc * n_freq + f]) != 0U) {
                    continue;
                }
            }
            const float2* row = d_voltages + base_off + tf * S;
            for (std::size_t b = 0; b < active_beams; ++b) {
                const float2 v = __ldg(&row[b]);
                const double p = static_cast<double>(v.x) * static_cast<double>(v.x)
                                 + static_cast<double>(v.y) * static_cast<double>(v.y);
                atomicAdd(&s_beam_p[b], p);
                atomicAdd(&s_beam_c[b], 1U);
            }
        }
    }
    __syncthreads();

    if (tid < active_beams) {
        const std::size_t out_idx = c * active_beams + tid;
        if (splits == 1U) {
            const unsigned int cnt = s_beam_c[tid];
            d_chunk_power_direct[out_idx] =
                (cnt > 0U) ? static_cast<float>(s_beam_p[tid] / static_cast<double>(cnt)) : -1.0f;
        } else if (s_beam_c[tid] > 0U) {
            atomicAdd(&d_chunk_sum_p[out_idx], s_beam_p[tid]);
            atomicAdd(&d_chunk_cnt[out_idx], s_beam_c[tid]);
        }
    }
}

__global__ void transient_subframe_chunk_power_finalize_kernel(
    const double* __restrict__ d_chunk_sum_p,
    const unsigned int* __restrict__ d_chunk_cnt,
    float* __restrict__ d_chunk_power,
    std::size_t total_elems) {
    const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total_elems) {
        return;
    }
    const unsigned int cnt = d_chunk_cnt[idx];
    d_chunk_power[idx] =
        (cnt > 0U) ? static_cast<float>(d_chunk_sum_p[idx] / static_cast<double>(cnt)) : -1.0f;
}

// Warp-parallel exact bitonic median for 1 <= n <= 256 in shared memory (zero stack spills).
__device__ __forceinline__ float warp_bitonic_median_256(float* s_buf, int n, unsigned int lane) {
    if (n <= 0) {
        return 0.0f;
    }
    const float inf_val = __int_as_float(0x7F800000);
    int N = 32;
    if (n > 128)
        N = 256;
    else if (n > 64)
        N = 128;
    else if (n > 32)
        N = 64;

    for (int i = static_cast<int>(lane) + n; i < N; i += 32) {
        s_buf[i] = inf_val;
    }
    __syncwarp();

    const int half_n = N >> 1;
    for (int k = 2; k <= N; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            const int lo_mask = j - 1;
            for (int p = static_cast<int>(lane); p < half_n; p += 32) {
                const int idx = ((p & ~lo_mask) << 1) | (p & lo_mask);
                const int ixj = idx | j;
                const float a = s_buf[idx];
                const float b = s_buf[ixj];
                const bool asc = ((idx & k) == 0);
                if (asc ? (a > b) : (a < b)) {
                    s_buf[idx] = b;
                    s_buf[ixj] = a;
                }
            }
            __syncwarp();
        }
    }

    const int mid = n >> 1;
    if ((n & 1) != 0) {
        return s_buf[mid];
    }
    return 0.5f * (s_buf[mid - 1] + s_buf[mid]);
}

// Parallel 128-thread (4-warp) shared-memory coincidence reduction (zero stack spills).
__global__ void __launch_bounds__(128, 4)
transient_subframe_coincidence_reduce_kernel(
    const float* __restrict__ d_chunk_power,
    TransientSubframeMetrics* __restrict__ d_out,
    std::size_t n_chunks,
    std::size_t active_beams) {

    __shared__ float s_med[kMaxCoincidenceBeams];
    __shared__ float s_sig[kMaxCoincidenceBeams];
    __shared__ float s_sort[4][kMaxCoincidenceChunks];
    __shared__ float s_c_conf[kMaxCoincidenceChunks];
    __shared__ float s_c_ratio[kMaxCoincidenceChunks];
    __shared__ std::uint32_t s_c_beam[kMaxCoincidenceChunks];
    __shared__ std::uint8_t s_c_valid[kMaxCoincidenceChunks];

    const unsigned int tid = threadIdx.x;
    const unsigned int warp = tid >> 5; // 0..3
    const unsigned int lane = tid & 31U;

    if (n_chunks == 0 || active_beams == 0) {
        if (tid == 0) {
            *d_out = TransientSubframeMetrics{};
        }
        return;
    }

    const int n_c =
        static_cast<int>((n_chunks < kMaxCoincidenceChunks) ? n_chunks : kMaxCoincidenceChunks);
    const int n_b =
        static_cast<int>((active_beams < kMaxCoincidenceBeams) ? active_beams : kMaxCoincidenceBeams);

    // Phase 1: 4 warps compute per-beam median & MAD in parallel (zero local memory).
    float* w_buf = s_sort[warp];
    for (int b = static_cast<int>(warp); b < n_b; b += 4) {
        int vc = 0;
        for (int c_base = 0; c_base < n_c; c_base += 32) {
            const int c = c_base + static_cast<int>(lane);
            const float p = (c < n_c) ? d_chunk_power[c * n_b + b] : -1.0f;
            const bool ok = (c < n_c) && (p >= 0.0f);
            const unsigned int mask = __ballot_sync(0xFFFFFFFFu, ok);
            if (ok) {
                const int pos = vc + __popc(mask & ((1U << lane) - 1U));
                w_buf[pos] = p;
            }
            vc += __popc(mask);
        }
        __syncwarp();

        if (vc == 0) {
            if (lane == 0U) {
                s_med[b] = 0.0f;
                s_sig[b] = 1.0e-6f;
            }
            continue;
        }

        const float m = warp_bitonic_median_256(w_buf, vc, lane);
        for (int i = static_cast<int>(lane); i < vc; i += 32) {
            w_buf[i] = fabsf(w_buf[i] - m);
        }
        __syncwarp();
        const float mad = warp_bitonic_median_256(w_buf, vc, lane);
        if (lane == 0U) {
            s_med[b] = m;
            const float floor_sig = fmaxf(1.0e-6f * fmaxf(m, 1.0f), 1.0e-6f);
            s_sig[b] = (mad > 0.0f) ? fmaxf(1.4826f * mad, floor_sig) : floor_sig;
        }
    }
    __syncthreads();

    // Phase 2: Evaluate all n_c chunks in parallel across 128 threads.
    for (int c = static_cast<int>(tid); c < n_c; c += 128) {
        bool chunk_valid = false;
        float e_peak = -1.0f;
        float snr_peak = 0.0f;
        int peak_b = 0;

        for (int b = 0; b < n_b; ++b) {
            const float p = d_chunk_power[c * n_b + b];
            if (p < 0.0f) {
                continue;
            }
            chunk_valid = true;
            const float ex = fmaxf(0.0f, p - s_med[b]);
            if (ex > e_peak) {
                e_peak = ex;
                snr_peak = ex / s_sig[b];
                peak_b = b;
            }
        }

        if (!chunk_valid) {
            s_c_valid[c] = 0U;
            s_c_conf[c] = -1.0f;
            s_c_ratio[c] = 1.0f;
            s_c_beam[c] = 0U;
            continue;
        }

        float e_side = 0.0f;
        if (n_b >= 2) {
            for (int b = 0; b < n_b; ++b) {
                if (b == peak_b) {
                    continue;
                }
                const float p = d_chunk_power[c * n_b + b];
                if (p >= 0.0f) {
                    const float ex = fmaxf(0.0f, p - s_med[b]);
                    if (ex > e_side) {
                        e_side = ex;
                    }
                }
            }
        }

        const float ratio = (e_peak > 1.0e-12f && n_b >= 2)
                                ? fminf(1.0f, fmaxf(0.0f, e_side / e_peak))
                                : ((n_b >= 2) ? 1.0f : 0.0f);
        const float conf = snr_peak * fmaxf(0.0f, 1.0f - ratio);
        s_c_valid[c] = 1U;
        s_c_conf[c] = conf;
        s_c_ratio[c] = ratio;
        s_c_beam[c] = static_cast<std::uint32_t>(peak_b);
    }
    __syncthreads();

    // Phase 3: Thread 0 deterministically selects max confidence (exact tie-break order).
    if (tid == 0) {
        TransientSubframeMetrics res;
        float best_conf = -1.0f;
        float best_ratio = 1.0f;
        std::uint32_t best_beam = 0U;
        std::uint32_t best_chunk = 0U;
        double ratio_sum = 0.0;
        std::uint32_t valid_chunks = 0U;

        for (int c = 0; c < n_c; ++c) {
            if (s_c_valid[c] == 0U) {
                continue;
            }
            ++valid_chunks;
            const float ratio = s_c_ratio[c];
            const float conf = s_c_conf[c];
            ratio_sum += static_cast<double>(ratio);
            if (conf > best_conf) {
                best_conf = conf;
                best_ratio = ratio;
                best_beam = s_c_beam[c];
                best_chunk = static_cast<std::uint32_t>(c);
            }
        }

        res.valid_chunks = valid_chunks;
        if (valid_chunks > 0U) {
            res.max_sidelobe_confidence = fmaxf(0.0f, best_conf);
            res.min_sidelobe_ratio = best_ratio;
            res.mean_sidelobe_ratio =
                static_cast<float>(ratio_sum / static_cast<double>(valid_chunks));
            res.peak_beam_id = best_beam;
            res.peak_chunk_id = best_chunk;
        }
        *d_out = res;
    }
}

} // namespace

void launch_transient_subframe_coincidence(
    const float2* d_voltages, TransientSubframeMetrics* d_out, std::size_t n_time,
    std::size_t n_freq, std::size_t num_beams, std::size_t max_beams_stride,
    std::size_t chunk_samples, cudaStream_t stream, const std::uint8_t* d_rfi_mask,
    std::size_t rfi_chunk_size, float* d_scratch_chunk_power) {

    if (d_out == nullptr) {
        return;
    }
    if (d_voltages == nullptr || n_time == 0 || n_freq == 0 || num_beams == 0) {
        CHECK_CUDA_ERROR_NON_OO(cudaMemsetAsync(d_out, 0, sizeof(TransientSubframeMetrics), stream));
        return;
    }

    // Widen effective chunk size when n_time / chunk_samples > kMaxCoincidenceChunks
    // so the entire frame is inspected instead of silently dropping trailing samples.
    std::size_t chunk_sz = (chunk_samples > 0) ? chunk_samples : 256;
    std::size_t raw_chunks = (n_time + chunk_sz - 1) / chunk_sz;
    if (raw_chunks > kMaxCoincidenceChunks) {
        chunk_sz = (n_time + kMaxCoincidenceChunks - 1) / kMaxCoincidenceChunks;
        raw_chunks = (n_time + chunk_sz - 1) / chunk_sz;
    }
    const std::size_t n_chunks = raw_chunks;
    const std::size_t active_beams =
        (num_beams < kMaxCoincidenceBeams) ? num_beams : kMaxCoincidenceBeams;
    const std::size_t n_rfi_chunks =
        (rfi_chunk_size > 0) ? ((n_time + rfi_chunk_size - 1) / rfi_chunk_size) : 0;

    float* scratch_ptr = d_scratch_chunk_power;
    bool owned_scratch = false;
    if (scratch_ptr == nullptr) {
        CHECK_CUDA_ERROR_NON_OO(
            cudaMallocAsync(&scratch_ptr, n_chunks * active_beams * sizeof(float), stream));
        owned_scratch = true;
    }

    const std::size_t total_cb = n_chunks * active_beams;
    const unsigned int splits =
        static_cast<unsigned int>(std::max<std::size_t>(1, std::min<std::size_t>(
            16, std::min<std::size_t>((512 + n_chunks - 1) / n_chunks,
                                      std::max<std::size_t>(1, chunk_sz / 16)))));

    if (splits == 1U) {
        transient_subframe_chunk_power_allbeams_kernel<<<dim3(static_cast<unsigned int>(n_chunks), 1U),
                                                         256U, 0, stream>>>(
            d_voltages, nullptr, nullptr, scratch_ptr, n_time, n_freq, active_beams,
            (max_beams_stride >= active_beams) ? max_beams_stride : active_beams, chunk_sz,
            n_chunks, d_rfi_mask, rfi_chunk_size, n_rfi_chunks);
    } else {
        const SubframeAccumScratch acc = get_subframe_accum_scratch(stream, total_cb);
        CHECK_CUDA_ERROR_NON_OO(cudaMemsetAsync(acc.sum_p, 0, total_cb * sizeof(double), stream));
        CHECK_CUDA_ERROR_NON_OO(
            cudaMemsetAsync(acc.cnt, 0, total_cb * sizeof(unsigned int), stream));
        transient_subframe_chunk_power_allbeams_kernel<<<
            dim3(static_cast<unsigned int>(n_chunks), splits), 256U, 0, stream>>>(
            d_voltages, acc.sum_p, acc.cnt, nullptr, n_time, n_freq, active_beams,
            (max_beams_stride >= active_beams) ? max_beams_stride : active_beams, chunk_sz,
            n_chunks, d_rfi_mask, rfi_chunk_size, n_rfi_chunks);
        const unsigned int fin_blk = static_cast<unsigned int>((total_cb + 255U) / 256U);
        transient_subframe_chunk_power_finalize_kernel<<<fin_blk, 256U, 0, stream>>>(
            acc.sum_p, acc.cnt, scratch_ptr, total_cb);
    }

    transient_subframe_coincidence_reduce_kernel<<<1, 128, 0, stream>>>(
        scratch_ptr, d_out, n_chunks, active_beams);

    if (owned_scratch) {
        CHECK_CUDA_ERROR_NON_OO(cudaFreeAsync(scratch_ptr, stream));
    }
    CHECK_CUDA_ERROR_NON_OO(cudaGetLastError());
}

} // namespace kotekan
