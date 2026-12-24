#include "cudaRfiMitigation.hpp"
#include "cudaUtils.hpp"

#include <algorithm>
#include <cmath>
#include <cuda_runtime.h>
#include <device_launch_parameters.h>
#include <map>
#include <mutex>
#include <utility>

namespace kotekan {

namespace {

template <DirectInputFormat INPUT_FMT>
__device__ __forceinline__ void decode_int4x2_rfi_fmt(std::uint32_t byte_val, int& re, int& im) {
    if constexpr (INPUT_FMT == DirectInputFormat::INT4X2_SWAPPED_WITHOFFSET) {
#if defined(__CUDA_ARCH__)
        asm("bfe.u32 %0, %1, 4, 4;" : "=r"(re) : "r"(byte_val));
        asm("bfe.u32 %0, %1, 0, 4;" : "=r"(im) : "r"(byte_val));
        re -= 8;
        im -= 8;
#else
        re = static_cast<int>((byte_val >> 4) & 0x0Fu) - 8;
        im = static_cast<int>(byte_val & 0x0Fu) - 8;
#endif
    } else if constexpr (INPUT_FMT == DirectInputFormat::INT4X2_SWAPPED) {
#if defined(__CUDA_ARCH__)
        asm("bfe.s32 %0, %1, 4, 4;" : "=r"(re) : "r"(byte_val));
        asm("bfe.s32 %0, %1, 0, 4;" : "=r"(im) : "r"(byte_val));
#else
        re = (static_cast<int>(byte_val) << 24) >> 28;
        im = (static_cast<int>(byte_val) << 28) >> 28;
#endif
    } else {
#if defined(__CUDA_ARCH__)
        asm("bfe.s32 %0, %1, 0, 4;" : "=r"(re) : "r"(byte_val));
        asm("bfe.s32 %0, %1, 4, 4;" : "=r"(im) : "r"(byte_val));
#else
        re = (static_cast<int>(byte_val) << 28) >> 28;
        im = (static_cast<int>(byte_val) << 24) >> 28;
#endif
    }
}

template <DirectInputFormat INPUT_FMT>
__device__ __forceinline__ std::uint8_t pack_int4x2_rfi_fmt(int re, int im) {
    re = max(-7, min(7, re));
    im = max(-7, min(7, im));
    if constexpr (INPUT_FMT == DirectInputFormat::INT4X2_SWAPPED_WITHOFFSET) {
        const std::uint32_t ru = static_cast<std::uint32_t>(re + 8) & 0x0Fu;
        const std::uint32_t iu = static_cast<std::uint32_t>(im + 8) & 0x0Fu;
        return static_cast<std::uint8_t>((ru << 4) | iu);
    } else if constexpr (INPUT_FMT == DirectInputFormat::INT4X2_SWAPPED) {
        const std::uint32_t ru = static_cast<std::uint32_t>(re) & 0x0Fu;
        const std::uint32_t iu = static_cast<std::uint32_t>(im) & 0x0Fu;
        return static_cast<std::uint8_t>((ru << 4) | iu);
    } else {
        const std::uint32_t ru = static_cast<std::uint32_t>(re) & 0x0Fu;
        const std::uint32_t iu = static_cast<std::uint32_t>(im) & 0x0Fu;
        return static_cast<std::uint8_t>((iu << 4) | ru);
    }
}

__device__ __forceinline__ unsigned int warp_sum_u32(unsigned int v) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    return __reduce_add_sync(0xFFFFFFFFu, v);
#else
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_xor_sync(0xFFFFFFFFu, v, offset);
    }
    return v;
#endif
}

__device__ __forceinline__ unsigned int warp_or_u32(unsigned int v) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    return __reduce_or_sync(0xFFFFFFFFu, v);
#else
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v |= __shfl_xor_sync(0xFFFFFFFFu, v, offset);
    }
    return v;
#endif
}

// Warp-parallel exact bitonic median for 1 <= n <= 128 in shared memory (zero stack spills).
// All 32 lanes of the warp must call this function uniformly with the same n and s_buf.
__device__ __forceinline__ float warp_bitonic_median(float* s_buf, int n, unsigned int lane) {
    if (n <= 0) {
        return 0.0f;
    }
    const float inf_val = __int_as_float(0x7F800000);
    if (n <= 32) {
        float v = (static_cast<int>(lane) < n) ? s_buf[lane] : inf_val;
        #pragma unroll
        for (int k = 2; k <= 32; k <<= 1) {
            #pragma unroll
            for (int j = k >> 1; j > 0; j >>= 1) {
                const float other = __shfl_xor_sync(0xFFFFFFFFu, v, j);
                const bool asc = ((lane & static_cast<unsigned int>(k)) == 0U);
                const bool lo = ((lane & static_cast<unsigned int>(j)) == 0U);
                const bool take = lo ? (asc ? (v > other) : (v < other))
                                     : (asc ? (v < other) : (v > other));
                if (take) {
                    v = other;
                }
            }
        }
        const int mid = n >> 1;
        const float hi = __shfl_sync(0xFFFFFFFFu, v, mid);
        if (n & 1) {
            return hi;
        }
        const float lo_v = __shfl_sync(0xFFFFFFFFu, v, mid - 1);
        return 0.5f * (lo_v + hi);
    }

    const int N = (n <= 64) ? 64 : 128;
    for (int i = static_cast<int>(lane) + n; i < N; i += 32) {
        s_buf[i] = inf_val;
    }
    __syncwarp();

    const int half_n = N >> 1; // 32 or 64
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
    if (n & 1) {
        return s_buf[mid];
    }
    return 0.5f * (s_buf[mid - 1] + s_buf[mid]);
}

// ============================================================================
// Pass 1: Coalesced Per-(Chunk, Freq) Scale-Invariant SK, Power, Saturation,
//         and Exact Integer Array Autocorrelation Moments (Ravi 2026)
// ============================================================================

template <DirectInputFormat INPUT_FMT>
__global__ void __launch_bounds__(256, 4) inspect_rfi_chunks_64_kernel(
    const std::uint8_t* __restrict__ raw_bytes, const int* __restrict__ active_antennas,
    int num_active_antennas, float* __restrict__ d_chunk_power, float* __restrict__ d_chunk_sk,
    float* __restrict__ d_chunk_sat_fraction, float* __restrict__ d_chunk_arr_s1,
    float* __restrict__ d_chunk_arr_s2, float* __restrict__ d_chunk_neff, std::size_t n_time,
    std::size_t n_freq, std::size_t chunk_size, std::size_t sample_stride) {

    // block(32, 8): 8 warps across time; 32 lanes each process 2 adjacent elements (64 total)
    const std::size_t f = blockIdx.x;
    const std::size_t c = blockIdx.y;
    if (f >= n_freq)
        return;

    const std::size_t t_start = c * chunk_size;
    if (t_start >= n_time)
        return;
    const std::size_t t_end = (t_start + chunk_size < n_time) ? (t_start + chunk_size) : n_time;
    const std::size_t eff_m = (t_end - t_start + sample_stride - 1) / sample_stride;

    const unsigned int lane = threadIdx.x; // 0..31 -> elements 2*lane, 2*lane+1
    const unsigned int warp = threadIdx.y; // 0..7
    const unsigned int tid = warp * 32U + lane;

    __shared__ std::uint8_t s_active[64];
    __shared__ unsigned int s_p1[8][64];
    __shared__ unsigned long long s_p2[8][64];
    __shared__ unsigned int s_sat[8][64];
    __shared__ unsigned long long s_arr_s1[8];
    __shared__ unsigned long long s_arr_s2[8];
    __shared__ float s_ant_p[64];
    __shared__ float s_ant_sk[64];
    __shared__ float s_ant_sat[64];

    if (tid < 64U) {
        s_active[tid] = 0U;
    }
    __syncthreads();

    for (int i = static_cast<int>(tid); i < num_active_antennas; i += 256) {
        const int e = active_antennas[i];
        if (e >= 0 && e < 64) {
            s_active[e] = 1U;
        }
    }
    __syncthreads();

    const std::uint8_t act0 = s_active[2U * lane];
    const std::uint8_t act1 = s_active[2U * lane + 1U];

    unsigned int lp1_0 = 0U, lp1_1 = 0U;
    unsigned long long lp2_0 = 0ULL, lp2_1 = 0ULL;
    unsigned int lsat_0 = 0U, lsat_1 = 0U;
    unsigned long long warp_arr_s1 = 0ULL;
    unsigned long long warp_arr_s2 = 0ULL;

    const std::size_t t_stride = n_freq * 64ULL;
    const std::size_t step_bytes = 8ULL * sample_stride * t_stride;
    const std::size_t t0 = t_start + static_cast<std::size_t>(warp) * sample_stride;
    const std::size_t n_iters =
        (t0 < t_end) ? ((t_end - t0 + 8ULL * sample_stride - 1ULL) / (8ULL * sample_stride)) : 0ULL;

    const std::uint8_t* ptr = raw_bytes + t0 * t_stride + f * 64ULL;

    // Accumulate p^2 in 32-bit registers in chunks of <= 131072 iterations (max p^2 = 16384;
    // 131072 * 16384 = 2^31 < UINT32_MAX), flushing to 64-bit between chunks.
    std::size_t rem = n_iters;
    while (rem > 0) {
        const std::size_t blk_iters = (rem < 131072U) ? rem : 131072U;
        unsigned int c_p2_0 = 0U;
        unsigned int c_p2_1 = 0U;

        auto process_pair = [&](std::uint16_t pair) {
            unsigned int p_sample = 0U;
            if (act0 != 0U) {
                int re0, im0;
                decode_int4x2_rfi_fmt<INPUT_FMT>(pair & 0xFFu, re0, im0);
                const unsigned int p0 = static_cast<unsigned int>(re0 * re0 + im0 * im0);
                lp1_0 += p0;
                c_p2_0 += p0 * p0;
                lsat_0 += static_cast<unsigned int>((re0 <= -7) | (re0 >= 7) | (im0 <= -7) | (im0 >= 7));
                p_sample += p0;
            }
            if (act1 != 0U) {
                int re1, im1;
                decode_int4x2_rfi_fmt<INPUT_FMT>((pair >> 8) & 0xFFu, re1, im1);
                const unsigned int p1 = static_cast<unsigned int>(re1 * re1 + im1 * im1);
                lp1_1 += p1;
                c_p2_1 += p1 * p1;
                lsat_1 += static_cast<unsigned int>((re1 <= -7) | (re1 >= 7) | (im1 <= -7) | (im1 >= 7));
                p_sample += p1;
            }
            const unsigned int p_arr_t = warp_sum_u32(p_sample);
            if (lane == 0U) {
                const unsigned long long pa = static_cast<unsigned long long>(p_arr_t);
                warp_arr_s1 += pa;
                warp_arr_s2 += pa * pa;
            }
        };

        std::size_t k = 0;
        for (; k + 2 <= blk_iters; k += 2) {
            const std::uint16_t pair0 =
                __ldg(reinterpret_cast<const std::uint16_t*>(ptr) + lane);
            const std::uint16_t pair1 =
                __ldg(reinterpret_cast<const std::uint16_t*>(ptr + step_bytes) + lane);
            ptr += step_bytes * 2;
            process_pair(pair0);
            process_pair(pair1);
        }
        if (k < blk_iters) {
            const std::uint16_t pair0 =
                __ldg(reinterpret_cast<const std::uint16_t*>(ptr) + lane);
            ptr += step_bytes;
            process_pair(pair0);
        }

        lp2_0 += static_cast<unsigned long long>(c_p2_0);
        lp2_1 += static_cast<unsigned long long>(c_p2_1);
        rem -= blk_iters;
    }

    s_p1[warp][2U * lane] = lp1_0;
    s_p1[warp][2U * lane + 1U] = lp1_1;
    s_p2[warp][2U * lane] = lp2_0;
    s_p2[warp][2U * lane + 1U] = lp2_1;
    s_sat[warp][2U * lane] = lsat_0;
    s_sat[warp][2U * lane + 1U] = lsat_1;
    if (lane == 0U) {
        s_arr_s1[warp] = warp_arr_s1;
        s_arr_s2[warp] = warp_arr_s2;
    }
    __syncthreads();

    // Parallel per-element reduction across the 8 warps (threads 0..63)
    if (tid < 64U) {
        if (s_active[tid] != 0U) {
            unsigned long long sum_p1 = 0ULL;
            unsigned long long sum_p2 = 0ULL;
            unsigned int sum_sat = 0U;
            #pragma unroll
            for (int w = 0; w < 8; ++w) {
                sum_p1 += s_p1[w][tid];
                sum_p2 += s_p2[w][tid];
                sum_sat += s_sat[w][tid];
            }
            const float m_f = static_cast<float>(eff_m);
            const float mean_p = (m_f > 0.0f) ? (static_cast<float>(sum_p1) / m_f) : 0.0f;
            float sk_a = 1.0f;
            if (eff_m >= 2 && sum_p1 > 0ULL) {
                const double s1_d = static_cast<double>(sum_p1);
                const double s2_d = static_cast<double>(sum_p2);
                const double m_d = static_cast<double>(eff_m);
                sk_a = static_cast<float>(((m_d + 1.0) / (m_d - 1.0))
                                          * ((m_d * s2_d) / (s1_d * s1_d) - 1.0));
            }
            s_ant_p[tid] = mean_p;
            s_ant_sk[tid] = sk_a;
            s_ant_sat[tid] = (eff_m > 0) ? (static_cast<float>(sum_sat) / m_f) : 0.0f;
        } else {
            s_ant_p[tid] = 0.0f;
            s_ant_sk[tid] = 0.0f;
            s_ant_sat[tid] = 0.0f;
        }
    }
    __syncthreads();

    // Warp 0 finishes antenna & array-moment reduction in parallel
    if (warp == 0U) {
        float p0 = s_ant_p[lane];
        float p1 = s_ant_p[lane + 32U];
        float sk0 = (p0 > 0.0f) ? s_ant_sk[lane] : 0.0f;
        float sk1 = (p1 > 0.0f) ? s_ant_sk[lane + 32U] : 0.0f;
        float sat0 = (p0 > 0.0f) ? s_ant_sat[lane] : 0.0f;
        float sat1 = (p1 > 0.0f) ? s_ant_sat[lane + 32U] : 0.0f;
        int cnt = ((p0 > 0.0f) ? 1 : 0) + ((p1 > 0.0f) ? 1 : 0);

        float p_sum = p0 + p1;
        float p_sq_sum = p0 * p0 + p1 * p1;
        float sk_sum = sk0 + sk1;
        float sat_sum = sat0 + sat1;

        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            p_sum += __shfl_down_sync(0xFFFFFFFFu, p_sum, offset);
            p_sq_sum += __shfl_down_sync(0xFFFFFFFFu, p_sq_sum, offset);
            sk_sum += __shfl_down_sync(0xFFFFFFFFu, sk_sum, offset);
            sat_sum += __shfl_down_sync(0xFFFFFFFFu, sat_sum, offset);
            cnt += __shfl_down_sync(0xFFFFFFFFu, cnt, offset);
        }

        if (lane == 0U) {
            const std::size_t out_idx = c * n_freq + f;
            if (cnt > 0) {
                const float inv_ants = 1.0f / static_cast<float>(cnt);
                d_chunk_power[out_idx] = p_sum * inv_ants;
                d_chunk_sk[out_idx] = sk_sum * inv_ants;
                if (d_chunk_sat_fraction != nullptr) {
                    d_chunk_sat_fraction[out_idx] = sat_sum * inv_ants;
                }
            } else {
                d_chunk_power[out_idx] = 0.0f;
                d_chunk_sk[out_idx] = 1.0f;
                if (d_chunk_sat_fraction != nullptr) {
                    d_chunk_sat_fraction[out_idx] = 0.0f;
                }
            }

            if (d_chunk_arr_s1 != nullptr || d_chunk_arr_s2 != nullptr || d_chunk_neff != nullptr) {
                unsigned long long tot_s1 = 0ULL;
                unsigned long long tot_s2 = 0ULL;
                #pragma unroll
                for (int w = 0; w < 8; ++w) {
                    tot_s1 += s_arr_s1[w];
                    tot_s2 += s_arr_s2[w];
                }
                const float neff = (p_sq_sum > 0.0f) ? ((p_sum * p_sum) / p_sq_sum) : 1.0f;
                if (d_chunk_arr_s1 != nullptr)
                    d_chunk_arr_s1[out_idx] = static_cast<float>(tot_s1);
                if (d_chunk_arr_s2 != nullptr)
                    d_chunk_arr_s2[out_idx] = static_cast<float>(tot_s2);
                if (d_chunk_neff != nullptr)
                    d_chunk_neff[out_idx] = neff;
            }
        }
    }
}

template <int BLOCK_ANT, int BLOCK_TIME, DirectInputFormat INPUT_FMT>
__global__ void __launch_bounds__(256, 4) inspect_rfi_chunks_generic_kernel(
    const std::uint8_t* __restrict__ raw_bytes, const int* __restrict__ active_antennas,
    int num_active_antennas, float* __restrict__ d_chunk_power, float* __restrict__ d_chunk_sk,
    float* __restrict__ d_chunk_sat_fraction, float* __restrict__ d_chunk_arr_s1,
    float* __restrict__ d_chunk_arr_s2, float* __restrict__ d_chunk_neff, std::size_t n_time,
    std::size_t n_freq, std::size_t n_elem, std::size_t chunk_size, std::size_t sample_stride) {

    const std::size_t f = blockIdx.x;
    const std::size_t c = blockIdx.y;
    if (f >= n_freq)
        return;

    const std::size_t t_start = c * chunk_size;
    if (t_start >= n_time)
        return;
    const std::size_t t_end = (t_start + chunk_size < n_time) ? (t_start + chunk_size) : n_time;
    const std::size_t eff_m = (t_end - t_start + sample_stride - 1) / sample_stride;

    __shared__ float s_ant_power[BLOCK_ANT];
    __shared__ float s_ant_sk[BLOCK_ANT];
    __shared__ float s_ant_sat[BLOCK_ANT];
    __shared__ unsigned int s_p1[BLOCK_TIME][BLOCK_ANT];
    __shared__ unsigned long long s_p2[BLOCK_TIME][BLOCK_ANT];
    __shared__ unsigned int s_sat[BLOCK_TIME][BLOCK_ANT];

    const unsigned int ax = threadIdx.x;
    const unsigned int ty = threadIdx.y;

    float total_power_sum = 0.0f;
    float total_power_sq_sum = 0.0f;
    float total_sk_sum = 0.0f;
    float total_sat_sum = 0.0f;
    int valid_ant_count = 0;

    for (int a_base = 0; a_base < num_active_antennas; a_base += BLOCK_ANT) {
        const int a_idx = a_base + static_cast<int>(ax);
        const int raw_elem = (a_idx < num_active_antennas) ? active_antennas[a_idx] : -1;

        unsigned int local_p1 = 0U;
        unsigned long long local_p2 = 0ULL;
        unsigned int local_sat = 0U;

        if (raw_elem >= 0 && static_cast<std::size_t>(raw_elem) < n_elem) {
            for (std::size_t t = t_start + ty * sample_stride; t < t_end;
                 t += BLOCK_TIME * sample_stride) {
                const std::size_t byte_idx =
                    (t * n_freq + f) * n_elem + static_cast<std::size_t>(raw_elem);
                const std::uint32_t byte_val = __ldg(&raw_bytes[byte_idx]);
                int re, im;
                decode_int4x2_rfi_fmt<INPUT_FMT>(byte_val, re, im);
                const unsigned int p = static_cast<unsigned int>(re * re + im * im);
                local_p1 += p;
                local_p2 += static_cast<unsigned long long>(p) * static_cast<unsigned long long>(p);

                if (re <= -7 || re >= 7 || im <= -7 || im >= 7) {
                    local_sat++;
                }
            }
        }

        s_p1[ty][ax] = local_p1;
        s_p2[ty][ax] = local_p2;
        s_sat[ty][ax] = local_sat;
        __syncthreads();

        if (ty == 0 && a_idx < num_active_antennas) {
            unsigned long long sum_p1 = 0ULL;
            unsigned long long sum_p2 = 0ULL;
            unsigned int sum_sat = 0U;
            #pragma unroll
            for (int r = 0; r < BLOCK_TIME; ++r) {
                sum_p1 += s_p1[r][ax];
                sum_p2 += s_p2[r][ax];
                sum_sat += s_sat[r][ax];
            }

            const float m_f = static_cast<float>(eff_m);
            const float mean_p = (m_f > 0.0f) ? (static_cast<float>(sum_p1) / m_f) : 0.0f;
            float sk_a = 1.0f;
            if (eff_m >= 2 && sum_p1 > 0ULL) {
                const double s1_d = static_cast<double>(sum_p1);
                const double s2_d = static_cast<double>(sum_p2);
                const double m_d = static_cast<double>(eff_m);
                sk_a = static_cast<float>(((m_d + 1.0) / (m_d - 1.0))
                                          * ((m_d * s2_d) / (s1_d * s1_d) - 1.0));
            }
            s_ant_power[ax] = mean_p;
            s_ant_sk[ax] = sk_a;
            s_ant_sat[ax] = (eff_m > 0) ? (static_cast<float>(sum_sat) / m_f) : 0.0f;
        }
        __syncthreads();

        if (ty == 0 && ax == 0) {
            const int tile_ants = (num_active_antennas - a_base < BLOCK_ANT)
                                      ? (num_active_antennas - a_base)
                                      : BLOCK_ANT;
            for (int k = 0; k < tile_ants; ++k) {
                const float pk = s_ant_power[k];
                if (pk > 0.0f) {
                    total_power_sum += pk;
                    total_power_sq_sum += pk * pk;
                    total_sk_sum += s_ant_sk[k];
                    total_sat_sum += s_ant_sat[k];
                    valid_ant_count++;
                }
            }
        }
        __syncthreads();
    }

    if (ty == 0 && ax == 0) {
        const std::size_t out_idx = c * n_freq + f;
        if (valid_ant_count > 0) {
            const float inv_ants = 1.0f / static_cast<float>(valid_ant_count);
            d_chunk_power[out_idx] = total_power_sum * inv_ants;
            d_chunk_sk[out_idx] = total_sk_sum * inv_ants;
            if (d_chunk_sat_fraction != nullptr) {
                d_chunk_sat_fraction[out_idx] = total_sat_sum * inv_ants;
            }
            if (d_chunk_neff != nullptr) {
                d_chunk_neff[out_idx] =
                    (total_power_sq_sum > 0.0f)
                        ? ((total_power_sum * total_power_sum) / total_power_sq_sum)
                        : 1.0f;
            }
        } else {
            d_chunk_power[out_idx] = 0.0f;
            d_chunk_sk[out_idx] = 1.0f;
            if (d_chunk_sat_fraction != nullptr) {
                d_chunk_sat_fraction[out_idx] = 0.0f;
            }
            if (d_chunk_neff != nullptr) {
                d_chunk_neff[out_idx] = 1.0f;
            }
        }
        if (d_chunk_arr_s1 != nullptr)
            d_chunk_arr_s1[out_idx] = 0.0f;
        if (d_chunk_arr_s2 != nullptr)
            d_chunk_arr_s2[out_idx] = 0.0f;
    }
}

// ============================================================================
// Pass 2: Multi-Block Warp-Per-Channel RFI Flag Evaluation (Zero Stack Spills,
//         Race-Free Shoulder/Persistence Ordering, Exact Partial-Chunk SK)
// ============================================================================

constexpr int MAX_STACK_CHUNKS = 128;
constexpr int MAX_FREQ_WINDOW = 65;
constexpr int EVAL_WARPS_PER_BLOCK = 4;

constexpr std::uint8_t CHAN_FLAG_EDGE = 1U << 0;
constexpr std::uint8_t CHAN_FLAG_EXEMPT = 1U << 1;
constexpr std::uint8_t CHAN_FLAG_SPATIAL = 1U << 2;
constexpr std::uint8_t CHAN_FLAG_NOTCHED = 1U << 3;

struct RfiEvalScratchView {
    float* chan_med;
    float* chan_mad;
    float* chan_med_sk;
    float* chan_mad_sk;
    float* chan_local_med;
    float* chan_local_mad;
    float* chan_ema_norm;
    float* chan_ref_med;
    float* chan_burst_sigma;
    float* chan_freq_z;
    std::uint32_t* chan_ext_bits;
    std::uint8_t* chan_flags;
    float* chunk_band_pwr;
    unsigned int* chunk_occ;
    std::uint8_t* chunk_array_burst;
    unsigned int* active_freq_count;
    int* any_array_burst;
    std::uint8_t* shoulder_mask;
};

struct RfiEvalScratchAlloc {
    void* base = nullptr;
    std::size_t cap_bytes = 0;
    std::size_t cap_freq = 0;
    std::size_t cap_cells = 0;
};

std::size_t align_up_256(std::size_t n) {
    return (n + 255U) & ~static_cast<std::size_t>(255U);
}

RfiEvalScratchView get_eval_scratch(cudaStream_t stream, std::size_t n_freq, std::size_t n_chunks) {
    static std::mutex s_mu;
    static std::map<std::pair<int, cudaStream_t>, RfiEvalScratchAlloc> s_pool;

    int dev = 0;
    cudaGetDevice(&dev);

    const std::size_t nc = std::min<std::size_t>(n_chunks, MAX_STACK_CHUNKS);
    const std::size_t cells = n_chunks * n_freq;

    const std::size_t off_chan_med = 0;
    const std::size_t f_bytes = align_up_256(n_freq * sizeof(float));
    const std::size_t u32_f_bytes = align_up_256(n_freq * sizeof(std::uint32_t));
    const std::size_t u8_f_bytes = align_up_256(n_freq * sizeof(std::uint8_t));
    const std::size_t c_f_bytes = align_up_256(nc * sizeof(float));
    const std::size_t c_u32_bytes = align_up_256(nc * sizeof(unsigned int));
    const std::size_t c_u8_bytes = align_up_256(nc * sizeof(std::uint8_t));
    const std::size_t cell_bytes = align_up_256(cells * sizeof(std::uint8_t));

    const std::size_t total_bytes =
        10U * f_bytes + u32_f_bytes + u8_f_bytes + c_f_bytes + c_u32_bytes + c_u8_bytes + 512U
        + cell_bytes;

    void* ptr = nullptr;
    {
        std::lock_guard<std::mutex> lk(s_mu);
        auto& entry = s_pool[{dev, stream}];
        if (entry.base == nullptr || entry.cap_bytes < total_bytes) {
            if (entry.base != nullptr) {
                cudaStreamSynchronize(stream);
                cudaFree(entry.base);
                entry.base = nullptr;
                entry.cap_bytes = 0;
            }
            CHECK_CUDA_ERROR_NON_OO(cudaMalloc(&entry.base, total_bytes));
            entry.cap_bytes = total_bytes;
            entry.cap_freq = n_freq;
            entry.cap_cells = cells;
        }
        ptr = entry.base;
    }

    auto* base = static_cast<std::uint8_t*>(ptr);
    std::size_t off = off_chan_med;
    RfiEvalScratchView v{};
    auto take_f = [&]() {
        auto* p = reinterpret_cast<float*>(base + off);
        off += f_bytes;
        return p;
    };
    v.chan_med = take_f();
    v.chan_mad = take_f();
    v.chan_med_sk = take_f();
    v.chan_mad_sk = take_f();
    v.chan_local_med = take_f();
    v.chan_local_mad = take_f();
    v.chan_ema_norm = take_f();
    v.chan_ref_med = take_f();
    v.chan_burst_sigma = take_f();
    v.chan_freq_z = take_f();

    v.chan_ext_bits = reinterpret_cast<std::uint32_t*>(base + off);
    off += u32_f_bytes;
    v.chan_flags = reinterpret_cast<std::uint8_t*>(base + off);
    off += u8_f_bytes;

    v.chunk_band_pwr = reinterpret_cast<float*>(base + off);
    off += c_f_bytes;
    v.chunk_occ = reinterpret_cast<unsigned int*>(base + off);
    off += c_u32_bytes;
    v.chunk_array_burst = reinterpret_cast<std::uint8_t*>(base + off);
    off += c_u8_bytes;

    v.active_freq_count = reinterpret_cast<unsigned int*>(base + off);
    off += 256U;
    v.any_array_burst = reinterpret_cast<int*>(base + off);
    off += 256U;
    v.shoulder_mask = reinterpret_cast<std::uint8_t*>(base + off);
    return v;
}

__device__ __forceinline__ float prewhite_power(float p_val, const float* __restrict__ gains,
                                                int idx) {
    if (gains != nullptr) {
        const float g = gains[idx];
        if (g > 0.0f) {
            return p_val / (g * g);
        }
    }
    return p_val;
}

__device__ __forceinline__ std::size_t chunk_eff_samples(int c, std::size_t n_time,
                                                         std::size_t chunk_size,
                                                         std::size_t eff_samples_per_chunk,
                                                         std::size_t approx_stride) {
    const std::size_t t_start = static_cast<std::size_t>(c) * chunk_size;
    if (t_start >= n_time) {
        return 0U;
    }
    const std::size_t t_end = (t_start + chunk_size < n_time) ? (t_start + chunk_size) : n_time;
    const std::size_t span = t_end - t_start;
    if (span == chunk_size) {
        return eff_samples_per_chunk;
    }
    return (span + approx_stride - 1U) / approx_stride;
}

// Pass 2A: Per-channel temporal median & MAD of power and SK (1 warp per frequency channel)
__global__ void __launch_bounds__(128, 8) rfi_phase_a_kernel(
    const float* __restrict__ d_chunk_power, const float* __restrict__ d_chunk_sk,
    const std::uint8_t* __restrict__ d_static_notch,
    const std::uint8_t* __restrict__ d_spatial_managed,
    const std::uint8_t* __restrict__ d_exempt_channels, RfiEvalScratchView sc,
    std::size_t n_freq, int nc, int edge_channels_to_ignore) {

    __shared__ float s_sort[EVAL_WARPS_PER_BLOCK][MAX_STACK_CHUNKS];

    const unsigned int warp = threadIdx.x >> 5;
    const unsigned int lane = threadIdx.x & 31U;

    // Block 0 zeroes per-chunk accumulators before Phase B begins.
    if (blockIdx.x == 0) {
        for (int c = static_cast<int>(threadIdx.x); c < nc; c += static_cast<int>(blockDim.x)) {
            sc.chunk_band_pwr[c] = 0.0f;
            sc.chunk_occ[c] = 0U;
            sc.chunk_array_burst[c] = 0U;
        }
        if (threadIdx.x == 0) {
            *sc.active_freq_count = 0U;
            *sc.any_array_burst = 0;
        }
    }

    const int f = static_cast<int>(blockIdx.x) * EVAL_WARPS_PER_BLOCK + static_cast<int>(warp);
    if (f >= static_cast<int>(n_freq)) {
        return;
    }

    float* s_buf = s_sort[warp];
    float p_reg[4];
    float sk_reg[4];

    for (int i = 0; i < 4; ++i) {
        const int c = i * 32 + static_cast<int>(lane);
        if (c < nc) {
            const std::size_t idx = static_cast<std::size_t>(c) * n_freq + f;
            const float pv = d_chunk_power[idx];
            const float sv = d_chunk_sk[idx];
            p_reg[i] = pv;
            sk_reg[i] = sv;
            s_buf[c] = pv;
        }
    }
    __syncwarp();
    const float med_p = warp_bitonic_median(s_buf, nc, lane);

    for (int i = 0; i < 4; ++i) {
        const int c = i * 32 + static_cast<int>(lane);
        if (c < nc) {
            s_buf[c] = fabsf(p_reg[i] - med_p);
        }
    }
    __syncwarp();
    const float mad_p = 1.4826f * warp_bitonic_median(s_buf, nc, lane);

    for (int i = 0; i < 4; ++i) {
        const int c = i * 32 + static_cast<int>(lane);
        if (c < nc) {
            s_buf[c] = sk_reg[i];
        }
    }
    __syncwarp();
    const float med_sk = warp_bitonic_median(s_buf, nc, lane);

    for (int i = 0; i < 4; ++i) {
        const int c = i * 32 + static_cast<int>(lane);
        if (c < nc) {
            s_buf[c] = fabsf(sk_reg[i] - med_sk);
        }
    }
    __syncwarp();
    const float mad_sk = 1.4826f * warp_bitonic_median(s_buf, nc, lane);

    if (lane == 0U) {
        sc.chan_med[f] = med_p;
        sc.chan_mad[f] = mad_p;
        sc.chan_med_sk[f] = med_sk;
        sc.chan_mad_sk[f] = mad_sk;

        const int n_f = static_cast<int>(n_freq);
        const bool is_edge = (f < edge_channels_to_ignore) || (f >= n_f - edge_channels_to_ignore);
        const bool is_exempt = (d_exempt_channels != nullptr && d_exempt_channels[f] != 0);
        const bool is_spatial = (d_spatial_managed != nullptr && d_spatial_managed[f] != 0);
        const bool is_notched =
            (!is_spatial) && (d_static_notch != nullptr && d_static_notch[f] != 0);

        std::uint8_t flags = 0U;
        if (is_edge)
            flags |= CHAN_FLAG_EDGE;
        if (is_exempt)
            flags |= CHAN_FLAG_EXEMPT;
        if (is_spatial)
            flags |= CHAN_FLAG_SPATIAL;
        if (is_notched)
            flags |= CHAN_FLAG_NOTCHED;
        sc.chan_flags[f] = flags;
        sc.chan_ext_bits[f] = is_spatial ? RFI_EXT_SPATIAL_MANAGED : 0U;
    }
}

// Pass 2B: Passband MAD, SK, Multi-Depth Array SK, Temporal Burst, Saturation & SIR
__global__ void __launch_bounds__(128, 6) rfi_phase_b_kernel(
    const float* __restrict__ d_chunk_power, const float* __restrict__ d_chunk_sk,
    const float* __restrict__ d_chunk_sat_fraction, const float* __restrict__ d_chunk_arr_s1,
    const float* __restrict__ d_chunk_arr_s2, const float* __restrict__ d_chunk_neff,
    const float* __restrict__ d_channel_gains, std::uint8_t* __restrict__ d_chunk_rfi_mask,
    RfiEvalScratchView sc, std::size_t n_time, std::size_t chunk_size, std::size_t n_chunks,
    std::size_t n_freq, int nc, std::size_t eff_samples_per_chunk, std::size_t approx_stride,
    float sk_sigma_unit, bool enable_sk, float sk_sigma_thresh, bool enable_multidepth_sk,
    float multidepth_rho0, bool enable_burst, float burst_sigma_thresh, bool enable_freq_mad,
    int freq_win_half, float mad_sigma_thresh, bool enable_saturation_check,
    float sat_fraction_thresh, bool enable_morphology_sir, bool enable_persistent_ema,
    bool enable_ema_freq_prewhite, RfiPersistentState state) {

    __shared__ float s_sort[EVAL_WARPS_PER_BLOCK][MAX_STACK_CHUNKS];
    __shared__ float s_orig[EVAL_WARPS_PER_BLOCK][MAX_FREQ_WINDOW];
    __shared__ float s_aux[EVAL_WARPS_PER_BLOCK][MAX_FREQ_WINDOW];
    __shared__ float s_ema[EVAL_WARPS_PER_BLOCK][MAX_FREQ_WINDOW];
    __shared__ std::uint8_t s_sir_mask[EVAL_WARPS_PER_BLOCK][MAX_STACK_CHUNKS];

    const unsigned int warp = threadIdx.x >> 5;
    const unsigned int lane = threadIdx.x & 31U;
    const int n_f = static_cast<int>(n_freq);
    const int f = static_cast<int>(blockIdx.x) * EVAL_WARPS_PER_BLOCK + static_cast<int>(warp);
    if (f >= n_f) {
        return;
    }

    float* s_buf = s_sort[warp];
    float* p_orig = s_orig[warp];
    float* sk_win = s_aux[warp];
    float* pw_ema = s_ema[warp];

    const std::uint8_t flags = sc.chan_flags[f];
    const bool is_edge = (flags & CHAN_FLAG_EDGE) != 0U;
    const bool is_exempt = (flags & CHAN_FLAG_EXEMPT) != 0U;
    const bool is_spatial = (flags & CHAN_FLAG_SPATIAL) != 0U;
    const bool is_static_notch = (flags & CHAN_FLAG_NOTCHED) != 0U;
    const float chan_med_p = sc.chan_med[f];
    const float chan_mad_p = sc.chan_mad[f];
    const float chan_mad_sk = sc.chan_mad_sk[f];

    float freq_z = 0.0f;
    bool is_freq_mad_outlier = false;
    float local_sk_center = 1.0f;
    float local_med = 0.0f;
    float local_mad = 0.0f;
    float ema_norm_f = 1.0f;

    if (n_f >= 5 && !is_edge) {
        int half_w = freq_win_half;
        if (2 * half_w + 1 > MAX_FREQ_WINDOW)
            half_w = (MAX_FREQ_WINDOW - 1) / 2;
        const int target_n = min(2 * half_w + 1, MAX_FREQ_WINDOW);
        const bool try_ema_prewhite =
            enable_ema_freq_prewhite && enable_persistent_ema && (state.d_ema_power != nullptr);

        int count = 0;
        int ema_valid_count = 0;
        if (lane == 0U) {
            bool skip_special = true;
            for (int pass = 0; pass < 2; ++pass) {
                count = 0;
                ema_valid_count = 0;
                for (int d = 0; count < target_n && (f - d >= 0 || f + d < n_f); ++d) {
                    const int offsets[2] = {-d, d};
                    const int n_off = (d == 0) ? 1 : 2;
                    for (int k = 0; k < n_off && count < target_n; ++k) {
                        const int idx = f + offsets[k];
                        if (idx < 0 || idx >= n_f)
                            continue;
                        const std::uint8_t fl_i = sc.chan_flags[idx];
                        if (skip_special
                            && ((fl_i & (CHAN_FLAG_NOTCHED | CHAN_FLAG_SPATIAL)) != 0U))
                            continue;
                        const float pw = prewhite_power(sc.chan_med[idx], d_channel_gains, idx);
                        p_orig[count] = pw;
                        sk_win[count] = sc.chan_med_sk[idx];
                        float pwe = 0.0f;
                        if (try_ema_prewhite) {
                            const float raw_ema = state.d_ema_power[idx];
                            if (raw_ema > 0.0f) {
                                pwe = prewhite_power(raw_ema, d_channel_gains, idx);
                                if (pwe > 0.0f) {
                                    s_buf[ema_valid_count++] = pwe;
                                }
                            }
                        }
                        pw_ema[count] = pwe;
                        count++;
                    }
                }
                if (count >= 3)
                    break;
                skip_special = false;
            }
        }
        count = __shfl_sync(0xFFFFFFFFu, count, 0);
        ema_valid_count = __shfl_sync(0xFFFFFFFFu, ema_valid_count, 0);
        __syncwarp();

        if (try_ema_prewhite && ema_valid_count >= 3) {
            const float ema_ref_med = warp_bitonic_median(s_buf, ema_valid_count, lane);
            if (ema_ref_med > 0.0f) {
                for (int i = static_cast<int>(lane); i < count; i += 32) {
                    const float norm_i = (pw_ema[i] > 0.0f) ? pw_ema[i] : ema_ref_med;
                    p_orig[i] /= norm_i;
                }
                __syncwarp();
                const float raw_ema_f = state.d_ema_power[f];
                const float pw_ema_f =
                    (raw_ema_f > 0.0f) ? prewhite_power(raw_ema_f, d_channel_gains, f) : 0.0f;
                ema_norm_f = (pw_ema_f > 0.0f) ? pw_ema_f : ema_ref_med;
            }
        }

        for (int i = static_cast<int>(lane); i < count; i += 32) {
            s_buf[i] = p_orig[i];
        }
        __syncwarp();
        const float prelim_med = warp_bitonic_median(s_buf, count, lane);

        for (int i = static_cast<int>(lane); i < count; i += 32) {
            s_buf[i] = sk_win[i];
        }
        __syncwarp();
        const float raw_sk_med = warp_bitonic_median(s_buf, count, lane);
        if (raw_sk_med > 0.70f && raw_sk_med < 1.30f) {
            local_sk_center = raw_sk_med;
        }

        for (int i = static_cast<int>(lane); i < count; i += 32) {
            s_buf[i] = fabsf(p_orig[i] - prelim_med);
        }
        __syncwarp();
        const float prelim_mad = 1.4826f * warp_bitonic_median(s_buf, count, lane);

        const float mad_cutoff = 4.0f * fmaxf(prelim_mad, 0.05f * prelim_med);
        int inlier_count = 0;
        if (lane == 0U) {
            for (int i = 0; i < count; ++i) {
                if (fabsf(p_orig[i] - prelim_med) < mad_cutoff) {
                    const float pi = p_orig[i];
                    p_orig[inlier_count] = pi;
                    s_buf[inlier_count] = pi;
                    inlier_count++;
                }
            }
        }
        inlier_count = __shfl_sync(0xFFFFFFFFu, inlier_count, 0);
        __syncwarp();

        if (inlier_count >= 3) {
            local_med = warp_bitonic_median(s_buf, inlier_count, lane);
            for (int i = static_cast<int>(lane); i < inlier_count; i += 32) {
                s_buf[i] = fabsf(p_orig[i] - local_med);
            }
            __syncwarp();
            local_mad = 1.4826f * warp_bitonic_median(s_buf, inlier_count, lane);
        } else {
            local_med = prelim_med;
            local_mad = prelim_mad;
        }

        const float eff_sigma = fmaxf(local_mad, 0.05f * fmaxf(local_med, 1.0e-3f));
        const float p_target = prewhite_power(chan_med_p, d_channel_gains, f) / ema_norm_f;
        freq_z = (p_target - local_med) / eff_sigma;
        if (enable_freq_mad && freq_z >= mad_sigma_thresh) {
            is_freq_mad_outlier = true;
        }
    }

    const float eff_sk_unit = fmaxf(sk_sigma_unit, fmaxf(chan_mad_sk, 0.025f));
    const float sk_half_width = sk_sigma_thresh * eff_sk_unit;
    const float sk_hi = local_sk_center + sk_half_width;
    const float sk_lo = fmaxf(0.05f, local_sk_center - sk_half_width);

    const float ema_p = (state.d_ema_power != nullptr) ? state.d_ema_power[f] : 0.0f;
    const float ema_mad = (state.d_ema_mad != nullptr) ? state.d_ema_mad[f] : 0.0f;
    const bool use_ema =
        enable_persistent_ema && (state.d_ema_power != nullptr) && !is_exempt && (ema_p > 0.0f);
    const float ref_med_p = use_ema ? fminf(chan_med_p, ema_p) : chan_med_p;
    const float ref_mad_p = (use_ema && ema_mad > 0.0f) ? fminf(chan_mad_p, ema_mad) : chan_mad_p;
    const float burst_eff_sigma = fmaxf(ref_mad_p, 0.025f * fmaxf(ref_med_p, 1.0e-3f));

    const bool contribute_band = (!is_edge && !is_exempt && !is_static_notch && !is_spatial);
    if (lane == 0U) {
        sc.chan_ema_norm[f] = ema_norm_f;
        sc.chan_local_med[f] = local_med;
        sc.chan_local_mad[f] = local_mad;
        sc.chan_ref_med[f] = ref_med_p;
        sc.chan_burst_sigma[f] = burst_eff_sigma;
        sc.chan_freq_z[f] = freq_z;
        if (contribute_band) {
            atomicAdd(sc.active_freq_count, 1U);
        }
    }

    // Per-chunk primary flags across all 32 lanes in parallel
    for (std::size_t c = lane; c < n_chunks; c += 32U) {
        const std::size_t idx = c * n_freq + static_cast<std::size_t>(f);
        const float p = d_chunk_power[idx];
        const float sk = d_chunk_sk[idx];

        std::uint8_t mask_bits = RFI_CLEAN;
        if (is_static_notch) {
            mask_bits |= RFI_STATIC_NOTCH;
        }
        if (!is_spatial && is_freq_mad_outlier) {
            mask_bits |= RFI_FREQ_MAD;
        }
        if (enable_sk && p > 0.0f) {
            if (sk > sk_hi) {
                mask_bits |= RFI_SK_IMPULSIVE;
            } else if (!is_spatial && sk < sk_lo) {
                mask_bits |= RFI_SK_CW_TONE;
            }
        }
        if (enable_burst && n_chunks >= 4) {
            const float burst_z = (p - ref_med_p) / burst_eff_sigma;
            if (burst_z >= burst_sigma_thresh) {
                mask_bits |= RFI_TIME_BURST;
            }
        }
        if (enable_saturation_check && d_chunk_sat_fraction != nullptr) {
            const float sat_frac = d_chunk_sat_fraction[idx];
            if (sat_frac >= sat_fraction_thresh) {
                mask_bits |= RFI_SATURATION_CLIP;
            }
        }

        d_chunk_rfi_mask[idx] = is_exempt ? RFI_CLEAN : mask_bits;

        if (contribute_band && c < static_cast<std::size_t>(nc)) {
            atomicAdd(&sc.chunk_band_pwr[c], p);
            const float elev_z = (p - ref_med_p) / burst_eff_sigma;
            if (elev_z >= 2.5f) {
                atomicAdd(&sc.chunk_occ[c], 1U);
            }
        }
    }
    __syncwarp();

    // Ravi (2026) Multi-Depth Array Autocorrelation SK across D in {1, 4, 16, nc}
    const bool has_arr_moments =
        (d_chunk_arr_s1 != nullptr && d_chunk_arr_s2 != nullptr && d_chunk_neff != nullptr);
    if (!is_exempt && enable_multidepth_sk && has_arr_moments && eff_samples_per_chunk >= 4) {
        // Compute per-chunk array SK with exact per-chunk sample count (handles partial last chunk)
        float arr_sk_reg[4];
        std::uint8_t arr_valid_reg[4];
        for (int i = 0; i < 4; ++i) {
            const int c = i * 32 + static_cast<int>(lane);
            arr_valid_reg[i] = 0U;
            arr_sk_reg[i] = 0.0f;
            if (c < nc) {
                const std::size_t idx = static_cast<std::size_t>(c) * n_freq + f;
                const double s1_c = static_cast<double>(d_chunk_arr_s1[idx]);
                const double s2_c = static_cast<double>(d_chunk_arr_s2[idx]);
                const std::size_t m_c =
                    chunk_eff_samples(c, n_time, chunk_size, eff_samples_per_chunk, approx_stride);
                if (s1_c > 0.0 && m_c >= 2U) {
                    const double m1_d = static_cast<double>(m_c);
                    const double neff_c = fmax(1.0, static_cast<double>(d_chunk_neff[idx]));
                    const double sk1_c = ((m1_d * neff_c + 1.0) / (m1_d - 1.0))
                                         * ((m1_d * s2_c) / (s1_c * s1_c) - 1.0);
                    arr_sk_reg[i] = static_cast<float>(sk1_c);
                    arr_valid_reg[i] = 1U;
                }
            }
        }

        // Compact valid per-chunk array SK values into s_buf using warp ballot prefix sum
        int arr_sk_cnt = 0;
        for (int i = 0; i < 4; ++i) {
            const unsigned int vmask = __ballot_sync(0xFFFFFFFFu, arr_valid_reg[i] != 0U);
            if (arr_valid_reg[i] != 0U) {
                const int pos = arr_sk_cnt + __popc(vmask & ((1U << lane) - 1U));
                s_buf[pos] = arr_sk_reg[i];
            }
            arr_sk_cnt += __popc(vmask);
        }
        __syncwarp();

        float med_arr_sk = 1.0f;
        float mad_arr_sk = 0.025f;
        if (arr_sk_cnt >= 3) {
            med_arr_sk = warp_bitonic_median(s_buf, arr_sk_cnt, lane);
            int pos_base = 0;
            for (int i = 0; i < 4; ++i) {
                const unsigned int vmask = __ballot_sync(0xFFFFFFFFu, arr_valid_reg[i] != 0U);
                if (arr_valid_reg[i] != 0U) {
                    const int pos = pos_base + __popc(vmask & ((1U << lane) - 1U));
                    s_buf[pos] = fabsf(arr_sk_reg[i] - med_arr_sk);
                }
                pos_base += __popc(vmask);
            }
            __syncwarp();
            mad_arr_sk = 1.4826f * warp_bitonic_median(s_buf, arr_sk_cnt, lane);
        }

        const float hi_center = fmaxf(1.0f, med_arr_sk);
        const float scale_guard = fmaxf(1.0f, med_arr_sk);

        bool triggered_any = false;
        const int depths[4] = {1, 4, 16, nc};
        for (int d_i = 0; d_i < 4; ++d_i) {
            const int D = depths[d_i];
            if (D > nc)
                continue;
            if (d_i == 3 && (D == 1 || D == 4 || D == 16))
                continue;
            const int n_win = (nc + D - 1) / D;
            const float n_trials = fmaxf(1.0f, static_cast<float>(n_win * n_f));
            const float rho_eff =
                sqrtf(multidepth_rho0 * multidepth_rho0 + 2.0f * logf(n_trials));
            const float emp_arr_sig = mad_arr_sk / sqrtf(static_cast<float>(D));

            for (int w = static_cast<int>(lane); w < n_win; w += 32) {
                const int c_lo = w * D;
                const int c_hi = min(nc, c_lo + D);
                const int win_chunks = c_hi - c_lo;
                if (win_chunks <= 0)
                    continue;

                double s1 = 0.0;
                double s2 = 0.0;
                double neff_acc = 0.0;
                double m_d = 0.0;
                for (int c = c_lo; c < c_hi; ++c) {
                    const std::size_t idx = static_cast<std::size_t>(c) * n_freq + f;
                    s1 += static_cast<double>(d_chunk_arr_s1[idx]);
                    s2 += static_cast<double>(d_chunk_arr_s2[idx]);
                    neff_acc += static_cast<double>(d_chunk_neff[idx]);
                    m_d += static_cast<double>(chunk_eff_samples(
                        c, n_time, chunk_size, eff_samples_per_chunk, approx_stride));
                }
                if (s1 <= 0.0 || m_d < 4.0)
                    continue;

                const double neff = fmax(1.0, neff_acc / static_cast<double>(win_chunks));
                const double sk_d =
                    ((m_d * neff + 1.0) / (m_d - 1.0)) * ((m_d * s2) / (s1 * s1) - 1.0);
                const double var_d =
                    (2.0 * m_d * m_d * neff * (neff + 1.0))
                    / ((m_d - 1.0) * (m_d * neff + 2.0) * (m_d * neff + 3.0));
                const float sig_d =
                    fmaxf(scale_guard * sqrtf(static_cast<float>(var_d)),
                          fmaxf(emp_arr_sig, fmaxf(chan_mad_sk, 0.025f)));
                const float dev_hi = static_cast<float>(sk_d) - hi_center;
                const float dev_lo = static_cast<float>(sk_d) - 1.0f;

                if (dev_hi > rho_eff * sig_d) {
                    triggered_any = true;
                    for (int c = c_lo; c < c_hi; ++c) {
                        d_chunk_rfi_mask[static_cast<std::size_t>(c) * n_freq + f] |=
                            RFI_SK_IMPULSIVE;
                    }
                } else if (!is_spatial && dev_lo < -rho_eff * sig_d) {
                    triggered_any = true;
                    for (int c = c_lo; c < c_hi; ++c) {
                        d_chunk_rfi_mask[static_cast<std::size_t>(c) * n_freq + f] |=
                            RFI_SK_CW_TONE;
                    }
                }
            }
            __syncwarp();
        }
        if (__any_sync(0xFFFFFFFFu, triggered_any) && lane == 0U) {
            sc.chan_ext_bits[f] |= RFI_EXT_MULTIDEPTH_SK;
        }
    }

    // 1D Temporal SIR / Morphology Dilation (non-cascading, warp-parallel)
    if (!is_exempt && enable_morphology_sir && n_chunks >= 3) {
        constexpr std::uint8_t kSirTrig =
            RFI_TIME_BURST | RFI_SK_IMPULSIVE | RFI_SATURATION_CLIP;
        if (n_chunks <= MAX_STACK_CHUNKS) {
            std::uint8_t* sm = s_sir_mask[warp];
            for (std::size_t c = lane; c < n_chunks; c += 32U) {
                sm[c] = d_chunk_rfi_mask[c * n_freq + static_cast<std::size_t>(f)];
            }
            __syncwarp();
            for (std::size_t c = lane; c < n_chunks; c += 32U) {
                if (sm[c] != RFI_CLEAN)
                    continue;
                const bool nb_trig =
                    (c > 0 && ((sm[c - 1] & kSirTrig) != 0U))
                    || (c + 1 < n_chunks && ((sm[c + 1] & kSirTrig) != 0U));
                if (nb_trig) {
                    const std::size_t idx = c * n_freq + static_cast<std::size_t>(f);
                    const float z = (d_chunk_power[idx] - ref_med_p) / burst_eff_sigma;
                    if (z >= 0.5f * burst_sigma_thresh) {
                        d_chunk_rfi_mask[idx] |= RFI_MORPHOLOGY_SIR;
                    }
                }
            }
        } else if (lane == 0U) {
            for (std::size_t c = 0; c < n_chunks; ++c) {
                const std::size_t idx = c * n_freq + static_cast<std::size_t>(f);
                if ((d_chunk_rfi_mask[idx] & kSirTrig) != 0U) {
                    if (c > 0) {
                        const std::size_t p_idx = (c - 1) * n_freq + static_cast<std::size_t>(f);
                        if (d_chunk_rfi_mask[p_idx] == RFI_CLEAN
                            && ((d_chunk_power[p_idx] - ref_med_p) / burst_eff_sigma)
                                   >= 0.5f * burst_sigma_thresh) {
                            d_chunk_rfi_mask[p_idx] |= RFI_MORPHOLOGY_SIR;
                        }
                    }
                    if (c + 1 < n_chunks) {
                        const std::size_t n_idx = (c + 1) * n_freq + static_cast<std::size_t>(f);
                        if (d_chunk_rfi_mask[n_idx] == RFI_CLEAN
                            && ((d_chunk_power[n_idx] - ref_med_p) / burst_eff_sigma)
                                   >= 0.5f * burst_sigma_thresh) {
                            d_chunk_rfi_mask[n_idx] |= RFI_MORPHOLOGY_SIR;
                        }
                    }
                }
            }
        }
    }
}

// Pass 2B.5: FRB-Guarded Broadband Array-Burst Detector (~30 s EMA) + mask broadcast
__global__ void __launch_bounds__(256, 2) rfi_phase_b5_array_burst_kernel(
    std::uint8_t* __restrict__ d_chunk_rfi_mask, RfiEvalScratchView sc, std::size_t n_freq, int nc,
    float array_burst_sigma_thresh, float array_burst_min_occ, float array_burst_ema_alpha,
    RfiPersistentState state) {

    __shared__ float s_bp[MAX_STACK_CHUNKS];
    __shared__ float s_sort[MAX_STACK_CHUNKS];
    __shared__ std::uint8_t s_burst[MAX_STACK_CHUNKS];
    __shared__ int s_any;

    if (threadIdx.x == 0) {
        s_any = 0;
    }
    __syncthreads();

    const unsigned int active_fc = *sc.active_freq_count;
    if (active_fc < 8U) {
        return;
    }

    if (threadIdx.x < 32U) {
        const unsigned int lane = threadIdx.x;
        const float inv_af = 1.0f / static_cast<float>(active_fc);
        for (int c = static_cast<int>(lane); c < nc; c += 32) {
            const float bp = sc.chunk_band_pwr[c] * inv_af;
            s_bp[c] = bp;
            s_sort[c] = bp;
            s_burst[c] = 0U;
        }
        __syncwarp();

        const float frame_med_bp = warp_bitonic_median(s_sort, nc, lane);
        for (int c = static_cast<int>(lane); c < nc; c += 32) {
            s_sort[c] = fabsf(s_bp[c] - frame_med_bp);
        }
        __syncwarp();
        const float frame_mad_bp = 1.4826f * warp_bitonic_median(s_sort, nc, lane);

        float ref_bp_mean = frame_med_bp;
        float ref_bp_mad = frame_mad_bp;
        if (state.d_array_burst_ema_mean != nullptr && state.d_array_burst_ema_mad != nullptr) {
            const float ema_m = *state.d_array_burst_ema_mean;
            const float ema_d = *state.d_array_burst_ema_mad;
            if (ema_m > 0.0f) {
                ref_bp_mean = fminf(frame_med_bp, ema_m);
                ref_bp_mad = (ema_d > 0.0f) ? fminf(frame_mad_bp, ema_d) : frame_mad_bp;
            }
        }
        const float bp_sigma = fmaxf(ref_bp_mad, 0.03f * fmaxf(ref_bp_mean, 1.0e-3f));

        unsigned int local_bursts = 0U;
        for (int c = static_cast<int>(lane); c < nc; c += 32) {
            const float bp_z = (s_bp[c] - ref_bp_mean) / bp_sigma;
            const float occ_frac = static_cast<float>(sc.chunk_occ[c]) * inv_af;
            if (bp_z >= array_burst_sigma_thresh && occ_frac >= array_burst_min_occ) {
                s_burst[c] = 1U;
                local_bursts++;
            }
        }
        const unsigned int total_bursts = warp_sum_u32(local_bursts);
        if (lane == 0U) {
            if (total_bursts > 0U) {
                s_any = 1;
                *sc.any_array_burst = 1;
            } else if (state.d_array_burst_ema_mean != nullptr
                       && state.d_array_burst_ema_mad != nullptr && frame_med_bp > 0.0f) {
                const float a = fminf(fmaxf(array_burst_ema_alpha, 1.0e-5f), 1.0f);
                if (*state.d_array_burst_ema_mean <= 0.0f) {
                    *state.d_array_burst_ema_mean = frame_med_bp;
                    *state.d_array_burst_ema_mad = frame_mad_bp;
                } else {
                    *state.d_array_burst_ema_mean =
                        (1.0f - a) * (*state.d_array_burst_ema_mean) + a * frame_med_bp;
                    *state.d_array_burst_ema_mad =
                        (1.0f - a) * (*state.d_array_burst_ema_mad) + a * frame_mad_bp;
                }
            }
        }
    }
    __syncthreads();

    if (s_any != 0) {
        const int n_f = static_cast<int>(n_freq);
        for (int f = static_cast<int>(threadIdx.x); f < n_f; f += static_cast<int>(blockDim.x)) {
            if ((sc.chan_flags[f] & CHAN_FLAG_EXEMPT) != 0U)
                continue;
            bool touched = false;
            for (int c = 0; c < nc; ++c) {
                if (s_burst[c] != 0U) {
                    d_chunk_rfi_mask[static_cast<std::size_t>(c) * n_freq + f] |= RFI_TIME_BURST;
                    touched = true;
                }
            }
            if (touched) {
                sc.chan_ext_bits[f] |= RFI_EXT_ARRAY_BURST;
            }
        }
    }
}

// Pass 2C1: Race-free frequency-shoulder detection (reads d_chunk_rfi_mask read-only,
// writes sc.shoulder_mask so no concurrent read/write occurs on d_chunk_rfi_mask).
__global__ void __launch_bounds__(128, 8) rfi_phase_c1_shoulder_kernel(
    const float* __restrict__ d_chunk_power, const float* __restrict__ d_channel_gains,
    const std::uint8_t* __restrict__ d_chunk_rfi_mask, RfiEvalScratchView sc, std::size_t n_chunks,
    std::size_t n_freq, int freq_shoulder_half_width, float shoulder_sigma_thresh) {

    constexpr std::uint8_t kCoreRfiFlags = RFI_SK_IMPULSIVE | RFI_SK_CW_TONE | RFI_TIME_BURST
                                           | RFI_FREQ_MAD | RFI_STATIC_NOTCH | RFI_SATURATION_CLIP;
    constexpr std::uint8_t kBurstRfiFlags =
        RFI_SK_IMPULSIVE | RFI_TIME_BURST | RFI_SATURATION_CLIP;

    const unsigned int warp = threadIdx.x >> 5;
    const unsigned int lane = threadIdx.x & 31U;
    const int n_f = static_cast<int>(n_freq);
    const int f = static_cast<int>(blockIdx.x) * EVAL_WARPS_PER_BLOCK + static_cast<int>(warp);
    if (f >= n_f) {
        return;
    }

    const std::uint8_t flags = sc.chan_flags[f];
    const bool skip = ((flags & (CHAN_FLAG_EXEMPT | CHAN_FLAG_SPATIAL)) != 0U);
    if (skip) {
        for (std::size_t c = lane; c < n_chunks; c += 32U) {
            sc.shoulder_mask[c * n_freq + static_cast<std::size_t>(f)] = 0U;
        }
        return;
    }

    const float chan_med_p = sc.chan_med[f];
    const float local_med = sc.chan_local_med[f];
    const float local_mad = sc.chan_local_mad[f];
    const float ref_med_p = sc.chan_ref_med[f];
    const float burst_eff_sigma = sc.chan_burst_sigma[f];
    const float ema_norm_f = (sc.chan_ema_norm[f] > 0.0f) ? sc.chan_ema_norm[f] : 1.0f;
    const float shoulder_freq_sigma = fmaxf(local_mad, 0.04f * fmaxf(local_med, 1.0e-3f));
    const float p_med_corr = prewhite_power(chan_med_p, d_channel_gains, f) / ema_norm_f;
    const float chan_shoulder_freq_z =
        (local_med > 0.0f) ? ((p_med_corr - local_med) / shoulder_freq_sigma) : 0.0f;

    const int nb_lo = max(0, f - freq_shoulder_half_width);
    const int nb_hi = min(n_f - 1, f + freq_shoulder_half_width);

    for (std::size_t c = lane; c < n_chunks; c += 32U) {
        const std::size_t idx = c * n_freq + static_cast<std::size_t>(f);
        std::uint8_t hit = 0U;
        if (d_chunk_rfi_mask[idx] == RFI_CLEAN) {
            bool neighbor_core = false;
            bool neighbor_burst = false;
            for (int nb = nb_lo; nb <= nb_hi; ++nb) {
                if (nb == f)
                    continue;
                const std::uint8_t nb_mask =
                    d_chunk_rfi_mask[c * n_freq + static_cast<std::size_t>(nb)];
                if ((nb_mask & kCoreRfiFlags) != 0U) {
                    neighbor_core = true;
                }
                if ((nb_mask & kBurstRfiFlags) != 0U) {
                    neighbor_burst = true;
                }
            }
            if (neighbor_core) {
                const float p = d_chunk_power[idx];
                const float burst_z_chunk =
                    (burst_eff_sigma > 0.0f) ? ((p - ref_med_p) / burst_eff_sigma) : 0.0f;
                const float p_corr = prewhite_power(p, d_channel_gains, f) / ema_norm_f;
                const float chunk_shoulder_freq_z =
                    (local_med > 0.0f) ? ((p_corr - local_med) / shoulder_freq_sigma) : 0.0f;
                const bool spectral_shoulder =
                    (chan_shoulder_freq_z >= shoulder_sigma_thresh)
                    && (chunk_shoulder_freq_z >= 0.5f * shoulder_sigma_thresh);
                const bool burst_shoulder =
                    neighbor_burst && (burst_z_chunk >= shoulder_sigma_thresh);
                if (spectral_shoulder || burst_shoulder) {
                    hit = RFI_FREQ_SHOULDER;
                }
            }
        }
        sc.shoulder_mask[idx] = hit;
    }
}

// Pass 2C2: Apply shoulders, Persistence Lock, Valid Counts, EMA Update & Channel Stats
__global__ void __launch_bounds__(128, 8) rfi_phase_c2_finalize_kernel(
    const float* __restrict__ d_chunk_power, const float* __restrict__ d_chunk_sk,
    std::uint8_t* __restrict__ d_chunk_rfi_mask, RfiChannelStats* __restrict__ d_channel_stats,
    std::uint32_t* __restrict__ d_valid_sample_counts, RfiEvalScratchView sc, std::size_t n_time,
    std::size_t chunk_size, std::size_t n_chunks, std::size_t n_freq, int nc, bool apply_shoulder,
    bool enable_burst, float burst_sigma_thresh, bool enable_freq_mad, float mad_sigma_thresh,
    bool enable_persistent_ema, float ema_alpha, bool enable_persistence_lock,
    std::uint16_t persist_trigger_frames, std::uint16_t persist_hold_frames,
    float persist_trigger_frac, RfiPersistentState state) {

    __shared__ float s_sort[EVAL_WARPS_PER_BLOCK][MAX_STACK_CHUNKS];

    const unsigned int warp = threadIdx.x >> 5;
    const unsigned int lane = threadIdx.x & 31U;
    const int n_f = static_cast<int>(n_freq);
    const int f = static_cast<int>(blockIdx.x) * EVAL_WARPS_PER_BLOCK + static_cast<int>(warp);
    if (f >= n_f) {
        return;
    }

    const std::uint8_t flags = sc.chan_flags[f];
    const bool is_exempt = (flags & CHAN_FLAG_EXEMPT) != 0U;
    const bool is_spatial = (flags & CHAN_FLAG_SPATIAL) != 0U;
    const float chan_med_p = sc.chan_med[f];
    const float chan_mad_p = sc.chan_mad[f];
    const float local_med = sc.chan_local_med[f];
    const float ref_med_p = sc.chan_ref_med[f];
    const float burst_eff_sigma = sc.chan_burst_sigma[f];
    const float freq_z = sc.chan_freq_z[f];
    std::uint32_t ext_bits = sc.chan_ext_bits[f];

    // Step 1: Merge shoulder bits and compute pre-lock flagged counts in one warp-parallel sweep.
    unsigned int l_pre_flagged = 0U;
    unsigned int l_agg_reason = 0U;
    for (std::size_t c = lane; c < n_chunks; c += 32U) {
        const std::size_t idx = c * n_freq + static_cast<std::size_t>(f);
        std::uint8_t m = d_chunk_rfi_mask[idx];
        if (apply_shoulder) {
            const std::uint8_t sh = sc.shoulder_mask[idx];
            if (sh != 0U) {
                m |= sh;
                d_chunk_rfi_mask[idx] = m;
            }
        }
        if (m != RFI_CLEAN) {
            l_pre_flagged++;
            l_agg_reason |= static_cast<unsigned int>(m);
        }
    }

    // Step 2: Persistence lock hysteresis
    std::uint8_t hold_or_bits = 0U;
    if (!is_exempt && !is_spatial && enable_persistence_lock
        && state.d_persist_hit_count != nullptr && state.d_persist_hold_rem != nullptr
        && state.d_persist_reason != nullptr && n_chunks > 0) {
        const unsigned int pre_flagged = warp_sum_u32(l_pre_flagged);
        const unsigned int agg_reason = warp_or_u32(l_agg_reason);
        unsigned int h_bits = 0U;
        if (lane == 0U) {
            const float pre_frac = static_cast<float>(pre_flagged) / static_cast<float>(n_chunks);
            if (pre_frac >= persist_trigger_frac) {
                const std::uint16_t hits = state.d_persist_hit_count[f] + 1U;
                state.d_persist_hit_count[f] = hits;
                state.d_persist_reason[f] = static_cast<std::uint8_t>(agg_reason);
                if (hits >= persist_trigger_frames) {
                    state.d_persist_hold_rem[f] = persist_hold_frames;
                }
            } else {
                const std::uint16_t hold = state.d_persist_hold_rem[f];
                if (hold > 0U) {
                    h_bits = (state.d_persist_reason[f] != RFI_CLEAN)
                                 ? static_cast<unsigned int>(state.d_persist_reason[f])
                                 : static_cast<unsigned int>(RFI_FREQ_MAD);
                    state.d_persist_hold_rem[f] = hold - 1U;
                    ext_bits |= RFI_EXT_PERSISTENCE_LOCK;
                    if (hold == 1U) {
                        state.d_persist_hit_count[f] = 0U;
                    }
                } else {
                    state.d_persist_hit_count[f] = 0U;
                }
            }
        }
        hold_or_bits = static_cast<std::uint8_t>(__shfl_sync(0xFFFFFFFFu, h_bits, 0));
    }

    // Step 3: Apply persistence hold, compute valid sample counts and per-channel summary stats
    float l_sum_p = 0.0f;
    float l_sum_sk = 0.0f;
    float l_max_sk = -__int_as_float(0x7F800000);
    unsigned int l_flagged = 0U;
    unsigned int l_flag_bits = 0U;
    unsigned int l_valid_samples = 0U;

    for (std::size_t c = lane; c < n_chunks; c += 32U) {
        const std::size_t idx = c * n_freq + static_cast<std::size_t>(f);
        const float p = d_chunk_power[idx];
        const float sk = d_chunk_sk[idx];
        l_sum_p += p;
        l_sum_sk += sk;
        if (sk > l_max_sk) {
            l_max_sk = sk;
        }
        std::uint8_t mask_bits = d_chunk_rfi_mask[idx];
        if (hold_or_bits != 0U) {
            mask_bits |= hold_or_bits;
            d_chunk_rfi_mask[idx] = mask_bits;
        }
        if (mask_bits != RFI_CLEAN) {
            l_flagged++;
            l_flag_bits |= static_cast<unsigned int>(mask_bits);
        } else {
            const std::size_t c_start = c * chunk_size;
            const std::size_t c_end =
                (c_start + chunk_size < n_time) ? (c_start + chunk_size) : n_time;
            if (c_end > c_start) {
                l_valid_samples += static_cast<unsigned int>(c_end - c_start);
            }
            if (is_exempt || is_spatial) {
                if (enable_burst && n_chunks >= 4
                    && ((p - ref_med_p) / burst_eff_sigma) >= burst_sigma_thresh) {
                    l_flag_bits |= static_cast<unsigned int>(RFI_TIME_BURST);
                }
                if (enable_freq_mad && freq_z >= mad_sigma_thresh) {
                    l_flag_bits |= static_cast<unsigned int>(RFI_FREQ_MAD);
                }
            }
        }
    }

    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        l_sum_p += __shfl_down_sync(0xFFFFFFFFu, l_sum_p, offset);
        l_sum_sk += __shfl_down_sync(0xFFFFFFFFu, l_sum_sk, offset);
        const float other_max = __shfl_down_sync(0xFFFFFFFFu, l_max_sk, offset);
        if (other_max > l_max_sk) {
            l_max_sk = other_max;
        }
    }
    const unsigned int flagged_chunks = warp_sum_u32(l_flagged);
    const unsigned int valid_samples_f = warp_sum_u32(l_valid_samples);
    const unsigned int chan_flag_bits =
        __shfl_sync(0xFFFFFFFFu, ext_bits, 0) | warp_or_u32(l_flag_bits);

    if (lane == 0U && d_valid_sample_counts != nullptr) {
        d_valid_sample_counts[f] = valid_samples_f;
    }

    // Step 4: Persistent EMA update (warp-parallel median for partial-clean initialization)
    if (enable_persistent_ema && state.d_ema_power != nullptr && !is_exempt && chan_med_p > 0.0f) {
        const float ema_p = state.d_ema_power[f];
        const float ema_mad = (state.d_ema_mad != nullptr) ? state.d_ema_mad[f] : 0.0f;
        const float alpha = fminf(fmaxf(ema_alpha, 1.0e-4f), 1.0f);
        const bool is_neg_dropout = (local_med > 0.0f) && (freq_z <= -2.5f);
        constexpr std::uint32_t kNonBurstCoreMask =
            RFI_SK_IMPULSIVE | RFI_SK_CW_TONE | RFI_FREQ_MAD | RFI_STATIC_NOTCH
            | RFI_SATURATION_CLIP;
        const float steady_mad_cap =
            2.0f * fmaxf(ema_mad, 0.025f * fmaxf(chan_med_p, 1.0e-3f));
        const bool is_clean_passband_latch =
            (ema_p > 0.0f) && (local_med > 0.0f) && (flagged_chunks > 0U)
            && ((chan_flag_bits & kNonBurstCoreMask) == 0U) && (fabsf(freq_z) < 2.5f)
            && (chan_mad_p <= steady_mad_cap);
        const std::uint32_t unflagged_chunks =
            (n_chunks > flagged_chunks)
                ? (static_cast<std::uint32_t>(n_chunks) - flagged_chunks)
                : 0U;
        const bool allow_ema_init =
            (n_chunks > 0U) && (unflagged_chunks * 2U >= static_cast<std::uint32_t>(n_chunks))
            && !is_neg_dropout;
        const bool allow_ema_update =
            ((flagged_chunks == 0U) && !is_neg_dropout) || is_clean_passband_latch;

        if (ema_p <= 0.0f) {
            if (allow_ema_init) {
                if (flagged_chunks == 0U) {
                    if (lane == 0U) {
                        state.d_ema_power[f] = chan_med_p;
                        if (state.d_ema_mad != nullptr) {
                            state.d_ema_mad[f] = chan_mad_p;
                        }
                    }
                } else {
                    float* s_buf = s_sort[warp];
                    float clean_reg[4];
                    std::uint8_t clean_v[4];
                    int clean_cnt = 0;
                    for (int i = 0; i < 4; ++i) {
                        const int c = i * 32 + static_cast<int>(lane);
                        clean_v[i] = 0U;
                        clean_reg[i] = 0.0f;
                        if (c < nc) {
                            const std::size_t idx = static_cast<std::size_t>(c) * n_freq + f;
                            if (d_chunk_rfi_mask[idx] == RFI_CLEAN) {
                                clean_reg[i] = d_chunk_power[idx];
                                clean_v[i] = 1U;
                            }
                        }
                        const unsigned int vmask = __ballot_sync(0xFFFFFFFFu, clean_v[i] != 0U);
                        if (clean_v[i] != 0U) {
                            const int pos = clean_cnt + __popc(vmask & ((1U << lane) - 1U));
                            s_buf[pos] = clean_reg[i];
                        }
                        clean_cnt += __popc(vmask);
                    }
                    __syncwarp();
                    if (clean_cnt > 0) {
                        const float init_med = warp_bitonic_median(s_buf, clean_cnt, lane);
                        if (init_med > 0.0f) {
                            if (lane == 0U) {
                                state.d_ema_power[f] = init_med;
                            }
                            if (state.d_ema_mad != nullptr) {
                                int pos_base = 0;
                                for (int i = 0; i < 4; ++i) {
                                    const unsigned int vmask =
                                        __ballot_sync(0xFFFFFFFFu, clean_v[i] != 0U);
                                    if (clean_v[i] != 0U) {
                                        const int pos =
                                            pos_base + __popc(vmask & ((1U << lane) - 1U));
                                        s_buf[pos] = fabsf(clean_reg[i] - init_med);
                                    }
                                    pos_base += __popc(vmask);
                                }
                                __syncwarp();
                                const float init_mad =
                                    1.4826f * warp_bitonic_median(s_buf, clean_cnt, lane);
                                if (lane == 0U) {
                                    state.d_ema_mad[f] = init_mad;
                                }
                            }
                        }
                    }
                }
            }
        } else if (allow_ema_update && lane == 0U) {
            state.d_ema_power[f] = (1.0f - alpha) * ema_p + alpha * chan_med_p;
            if (state.d_ema_mad != nullptr) {
                state.d_ema_mad[f] = (1.0f - alpha) * ema_mad + alpha * chan_mad_p;
            }
        }
    }

    if (lane == 0U && d_channel_stats != nullptr) {
        const float inv_nc = (n_chunks > 0) ? (1.0f / static_cast<float>(n_chunks)) : 0.0f;
        RfiChannelStats st;
        st.mean_power = l_sum_p * inv_nc;
        st.mean_sk = l_sum_sk * inv_nc;
        st.max_sk = (n_chunks > 0) ? l_max_sk : 0.0f;
        st.freq_mad_z = freq_z;
        st.flagged_chunk_fraction = static_cast<float>(flagged_chunks) * inv_nc;
        st.flag_bits = chan_flag_bits;
        d_channel_stats[f] = st;
    }
}

// ============================================================================
// Pass 3: Vectorized Zero-Blanking or Independent Digital Noise Replacement
// ============================================================================

__device__ __forceinline__ std::uint32_t hash_u32(std::uint32_t x) {
    x ^= x >> 16;
    x *= 0x7feb352dU;
    x ^= x >> 15;
    x *= 0x846ca68bU;
    x ^= x >> 16;
    return x;
}

template <DirectInputFormat INPUT_FMT, bool NOISE_REPLACE>
__global__ void __launch_bounds__(256, 4) excise_rfi_chunks_kernel(
    std::uint8_t* __restrict__ raw_bytes, const std::uint8_t* __restrict__ d_chunk_rfi_mask,
    const float* __restrict__ d_ema_power, const float* __restrict__ d_chunk_power,
    std::size_t n_time, std::size_t n_freq, std::size_t n_elem, std::size_t chunk_size,
    std::uint8_t zero_byte, std::uint64_t frame_seed) {

    const std::size_t f = blockIdx.x;
    const std::size_t c = blockIdx.y;
    if (f >= n_freq)
        return;

    if (d_chunk_rfi_mask[c * n_freq + f] == 0)
        return;

    const std::size_t t_start = c * chunk_size;
    if (t_start >= n_time)
        return;
    const std::size_t t_end = (t_start + chunk_size < n_time) ? (t_start + chunk_size) : n_time;

    if constexpr (!NOISE_REPLACE) {
        if ((n_elem & 15ULL) == 0ULL) {
            const std::uint32_t z32 = static_cast<std::uint32_t>(zero_byte) * 0x01010101U;
            const uint4 z16 = make_uint4(z32, z32, z32, z32);
            const std::size_t vec_elems = n_elem >> 4;
            const unsigned int vx = threadIdx.x;
            const unsigned int ty = threadIdx.y;
            for (std::size_t t = t_start + ty; t < t_end; t += blockDim.y) {
                uint4* row_vec =
                    reinterpret_cast<uint4*>(raw_bytes + (t * n_freq + f) * n_elem);
                for (std::size_t v = vx; v < vec_elems; v += blockDim.x) {
                    row_vec[v] = z16;
                }
            }
            return;
        }
        const unsigned int ex = threadIdx.x;
        const unsigned int ty = threadIdx.y;
        for (std::size_t t = t_start + ty; t < t_end; t += blockDim.y) {
            const std::size_t row_offset = (t * n_freq + f) * n_elem;
            for (std::size_t e = ex; e < n_elem; e += blockDim.x) {
                raw_bytes[row_offset + e] = zero_byte;
            }
        }
        return;
    }

    // Buch et al. (2025) §2.1.5: independent per-antenna digital Gaussian noise replacement
    float ref_p = (d_ema_power != nullptr) ? d_ema_power[f] : 0.0f;
    if (ref_p <= 0.0f && d_chunk_power != nullptr) {
        ref_p = d_chunk_power[c * n_freq + f];
    }
    if (ref_p <= 0.0f) {
        ref_p = 2.88f; // Target q-RMS = 3.5 -> sigma_c = 1.20 -> P = 2 * 1.44
    }
    const float sigma_c = fminf(2.5f, sqrtf(0.5f * ref_p));
    const std::uint32_t seed_lo = static_cast<std::uint32_t>(frame_seed ^ (frame_seed >> 32));

    const unsigned int ex = threadIdx.x;
    const unsigned int ty = threadIdx.y;
    for (std::size_t t = t_start + ty; t < t_end; t += blockDim.y) {
        const std::size_t row_offset = (t * n_freq + f) * n_elem;
        for (std::size_t e = ex; e < n_elem; e += blockDim.x) {
            const std::uint32_t h_in =
                seed_lo ^ (static_cast<std::uint32_t>(t) * 747796405U)
                ^ (static_cast<std::uint32_t>(f) * 2891336453U)
                ^ (static_cast<std::uint32_t>(e) * 277803737U);
            const std::uint32_t r1 = hash_u32(h_in);
            const std::uint32_t r2 = hash_u32(r1 ^ 0x9e3779b9U);
            const float u1 = fmaxf(1.0e-6f, static_cast<float>(r1 & 0x00FFFFFFU) / 16777216.0f);
            const float u2 = static_cast<float>(r2 & 0x00FFFFFFU) / 16777216.0f;
            const float mag = sigma_c * sqrtf(-2.0f * logf(u1));
            float s, c_ang;
            __sincosf(6.2831853f * u2, &s, &c_ang);
            const int re = __float2int_rn(mag * c_ang);
            const int im = __float2int_rn(mag * s);
            raw_bytes[row_offset + e] = pack_int4x2_rfi_fmt<INPUT_FMT>(re, im);
        }
    }
}

} // anonymous namespace

// ============================================================================
// Host Launch Wrappers
// ============================================================================

void launch_inspect_rfi_chunks_v2(
    const int4x2_t* __restrict__ d_voltages, const int* __restrict__ d_active_antennas,
    int num_active_antennas, float* __restrict__ d_chunk_power, float* __restrict__ d_chunk_sk,
    float* __restrict__ d_chunk_sat_fraction, float* __restrict__ d_chunk_arr_s1,
    float* __restrict__ d_chunk_arr_s2, float* __restrict__ d_chunk_neff, std::size_t n_time,
    std::size_t n_freq, std::size_t n_elem, std::size_t chunk_size, std::size_t sample_stride,
    cudaStream_t stream, DirectInputFormat input_format) {
    if (d_voltages == nullptr || d_active_antennas == nullptr || num_active_antennas <= 0
        || n_time == 0 || n_freq == 0 || n_elem == 0 || chunk_size == 0) {
        return;
    }

    const std::size_t stride = std::max<std::size_t>(1, sample_stride);
    const std::size_t n_chunks = (n_time + chunk_size - 1) / chunk_size;
    const auto* raw_bytes = reinterpret_cast<const std::uint8_t*>(d_voltages);

    if (n_elem == 64) {
        dim3 block(32, 8);
        dim3 grid(static_cast<unsigned int>(n_freq), static_cast<unsigned int>(n_chunks));
        if (input_format == DirectInputFormat::INT4X2_SWAPPED_WITHOFFSET) {
            inspect_rfi_chunks_64_kernel<DirectInputFormat::INT4X2_SWAPPED_WITHOFFSET>
                <<<grid, block, 0, stream>>>(raw_bytes, d_active_antennas, num_active_antennas,
                                             d_chunk_power, d_chunk_sk, d_chunk_sat_fraction,
                                             d_chunk_arr_s1, d_chunk_arr_s2, d_chunk_neff, n_time,
                                             n_freq, chunk_size, stride);
        } else if (input_format == DirectInputFormat::INT4X2_SWAPPED) {
            inspect_rfi_chunks_64_kernel<DirectInputFormat::INT4X2_SWAPPED>
                <<<grid, block, 0, stream>>>(raw_bytes, d_active_antennas, num_active_antennas,
                                             d_chunk_power, d_chunk_sk, d_chunk_sat_fraction,
                                             d_chunk_arr_s1, d_chunk_arr_s2, d_chunk_neff, n_time,
                                             n_freq, chunk_size, stride);
        } else {
            inspect_rfi_chunks_64_kernel<DirectInputFormat::INT4X2><<<grid, block, 0, stream>>>(
                raw_bytes, d_active_antennas, num_active_antennas, d_chunk_power, d_chunk_sk,
                d_chunk_sat_fraction, d_chunk_arr_s1, d_chunk_arr_s2, d_chunk_neff, n_time, n_freq,
                chunk_size, stride);
        }
        return;
    }

    constexpr int BLOCK_ANT = 16;
    constexpr int BLOCK_TIME = 16;
    dim3 block(BLOCK_ANT, BLOCK_TIME);
    dim3 grid(static_cast<unsigned int>(n_freq), static_cast<unsigned int>(n_chunks));

    if (input_format == DirectInputFormat::INT4X2_SWAPPED_WITHOFFSET) {
        inspect_rfi_chunks_generic_kernel<BLOCK_ANT, BLOCK_TIME,
                                          DirectInputFormat::INT4X2_SWAPPED_WITHOFFSET>
            <<<grid, block, 0, stream>>>(raw_bytes, d_active_antennas, num_active_antennas,
                                         d_chunk_power, d_chunk_sk, d_chunk_sat_fraction,
                                         d_chunk_arr_s1, d_chunk_arr_s2, d_chunk_neff, n_time,
                                         n_freq, n_elem, chunk_size, stride);
    } else if (input_format == DirectInputFormat::INT4X2_SWAPPED) {
        inspect_rfi_chunks_generic_kernel<BLOCK_ANT, BLOCK_TIME, DirectInputFormat::INT4X2_SWAPPED>
            <<<grid, block, 0, stream>>>(raw_bytes, d_active_antennas, num_active_antennas,
                                         d_chunk_power, d_chunk_sk, d_chunk_sat_fraction,
                                         d_chunk_arr_s1, d_chunk_arr_s2, d_chunk_neff, n_time,
                                         n_freq, n_elem, chunk_size, stride);
    } else {
        inspect_rfi_chunks_generic_kernel<BLOCK_ANT, BLOCK_TIME, DirectInputFormat::INT4X2>
            <<<grid, block, 0, stream>>>(raw_bytes, d_active_antennas, num_active_antennas,
                                         d_chunk_power, d_chunk_sk, d_chunk_sat_fraction,
                                         d_chunk_arr_s1, d_chunk_arr_s2, d_chunk_neff, n_time,
                                         n_freq, n_elem, chunk_size, stride);
    }
}

void launch_evaluate_rfi_flags_v2(
    const float* __restrict__ d_chunk_power, const float* __restrict__ d_chunk_sk,
    const float* __restrict__ d_chunk_sat_fraction, const float* __restrict__ d_chunk_arr_s1,
    const float* __restrict__ d_chunk_arr_s2, const float* __restrict__ d_chunk_neff,
    const std::uint8_t* __restrict__ d_static_notch,
    const std::uint8_t* __restrict__ d_spatial_managed, const float* __restrict__ d_channel_gains,
    std::uint8_t* __restrict__ d_chunk_rfi_mask, RfiChannelStats* __restrict__ d_channel_stats,
    std::uint32_t* __restrict__ d_valid_sample_counts, std::size_t n_time, std::size_t chunk_size,
    std::size_t n_chunks, std::size_t n_freq, int num_active_antennas,
    std::size_t eff_samples_per_chunk, const RfiMitigationConfig& cfg, cudaStream_t stream,
    const std::uint8_t* __restrict__ d_exempt_channels, RfiPersistentState state) {
    if (d_chunk_power == nullptr || d_chunk_sk == nullptr || d_chunk_rfi_mask == nullptr
        || n_chunks == 0 || n_freq == 0) {
        return;
    }

    const float total_dof =
        static_cast<float>(std::max<std::size_t>(1, eff_samples_per_chunk)
                           * static_cast<std::size_t>(std::max(1, num_active_antennas)));
    const float sk_sigma_unit = 2.0f / std::sqrt(total_dof);
    const int nc = static_cast<int>(std::min<std::size_t>(n_chunks, MAX_STACK_CHUNKS));
    const std::size_t approx_stride =
        (eff_samples_per_chunk > 0)
            ? std::max<std::size_t>(1, (chunk_size + eff_samples_per_chunk - 1U)
                                           / eff_samples_per_chunk)
            : 1U;

    const RfiEvalScratchView sc = get_eval_scratch(stream, n_freq, n_chunks);
    const unsigned int freq_blocks =
        static_cast<unsigned int>((n_freq + EVAL_WARPS_PER_BLOCK - 1U) / EVAL_WARPS_PER_BLOCK);
    const unsigned int block_threads = EVAL_WARPS_PER_BLOCK * 32U;

    rfi_phase_a_kernel<<<freq_blocks, block_threads, 0, stream>>>(
        d_chunk_power, d_chunk_sk, d_static_notch, d_spatial_managed, d_exempt_channels, sc, n_freq,
        nc, cfg.edge_channels_to_ignore);

    rfi_phase_b_kernel<<<freq_blocks, block_threads, 0, stream>>>(
        d_chunk_power, d_chunk_sk, d_chunk_sat_fraction, d_chunk_arr_s1, d_chunk_arr_s2,
        d_chunk_neff, d_channel_gains, d_chunk_rfi_mask, sc, n_time, chunk_size, n_chunks, n_freq,
        nc, eff_samples_per_chunk, approx_stride, sk_sigma_unit, cfg.enable_sk_check,
        cfg.sk_sigma_threshold, cfg.enable_multidepth_sk, cfg.multidepth_sk_sigma_threshold,
        cfg.enable_time_burst_check, cfg.burst_sigma_threshold, cfg.enable_freq_mad_check,
        cfg.freq_window_half_width, cfg.mad_sigma_threshold, cfg.enable_saturation_check,
        cfg.saturation_fraction_threshold, cfg.enable_morphology_sir, cfg.enable_persistent_ema,
        cfg.enable_ema_freq_prewhite, state);

    if (cfg.enable_array_burst_detector && nc >= 4) {
        rfi_phase_b5_array_burst_kernel<<<1, 256, 0, stream>>>(
            d_chunk_rfi_mask, sc, n_freq, nc, cfg.array_burst_sigma_threshold,
            cfg.array_burst_min_occupancy, cfg.array_burst_ema_alpha, state);
    }

    const bool run_shoulder = cfg.enable_freq_shoulder_check && cfg.freq_shoulder_half_width > 0;
    if (run_shoulder) {
        rfi_phase_c1_shoulder_kernel<<<freq_blocks, block_threads, 0, stream>>>(
            d_chunk_power, d_channel_gains, d_chunk_rfi_mask, sc, n_chunks, n_freq,
            cfg.freq_shoulder_half_width, cfg.shoulder_sigma_threshold);
    }

    rfi_phase_c2_finalize_kernel<<<freq_blocks, block_threads, 0, stream>>>(
        d_chunk_power, d_chunk_sk, d_chunk_rfi_mask, d_channel_stats, d_valid_sample_counts, sc,
        n_time, chunk_size, n_chunks, n_freq, nc, run_shoulder, cfg.enable_time_burst_check,
        cfg.burst_sigma_threshold, cfg.enable_freq_mad_check, cfg.mad_sigma_threshold,
        cfg.enable_persistent_ema, cfg.ema_alpha, cfg.enable_persistence_lock,
        cfg.persistence_trigger_frames, cfg.persistence_hold_frames,
        cfg.persistence_trigger_fraction, state);
}

void launch_excise_rfi_chunks(int4x2_t* __restrict__ d_voltages,
                              const std::uint8_t* __restrict__ d_chunk_rfi_mask,
                              const float* __restrict__ d_ema_power,
                              const float* __restrict__ d_chunk_power, std::size_t n_time,
                              std::size_t n_freq, std::size_t n_elem, std::size_t chunk_size,
                              RfiExcisionMode mode, DirectInputFormat input_format,
                              std::uint64_t frame_seed, cudaStream_t stream) {
    if (d_voltages == nullptr || d_chunk_rfi_mask == nullptr || n_time == 0 || n_freq == 0
        || n_elem == 0 || chunk_size == 0) {
        return;
    }

    const std::size_t n_chunks = (n_time + chunk_size - 1) / chunk_size;
    auto* raw_bytes = reinterpret_cast<std::uint8_t*>(d_voltages);
    const std::uint8_t zero_byte =
        (input_format == DirectInputFormat::INT4X2_SWAPPED_WITHOFFSET) ? 0x88u : 0x00u;

    const bool use_vec_zero =
        (mode == RfiExcisionMode::ZERO_BLANK) && ((n_elem & 15ULL) == 0ULL);
    unsigned int bx = 64U;
    unsigned int by = 4U;
    if (use_vec_zero) {
        const unsigned int vec_elems = static_cast<unsigned int>(n_elem >> 4);
        bx = std::max(1U, std::min(16U, vec_elems));
        by = 256U / bx;
    }
    dim3 block(bx, by);
    dim3 grid(static_cast<unsigned int>(n_freq), static_cast<unsigned int>(n_chunks));

    if (mode == RfiExcisionMode::NOISE_REPLACE) {
        if (input_format == DirectInputFormat::INT4X2_SWAPPED_WITHOFFSET) {
            excise_rfi_chunks_kernel<DirectInputFormat::INT4X2_SWAPPED_WITHOFFSET, true>
                <<<grid, block, 0, stream>>>(raw_bytes, d_chunk_rfi_mask, d_ema_power,
                                             d_chunk_power, n_time, n_freq, n_elem, chunk_size,
                                             zero_byte, frame_seed);
        } else if (input_format == DirectInputFormat::INT4X2_SWAPPED) {
            excise_rfi_chunks_kernel<DirectInputFormat::INT4X2_SWAPPED, true>
                <<<grid, block, 0, stream>>>(raw_bytes, d_chunk_rfi_mask, d_ema_power,
                                             d_chunk_power, n_time, n_freq, n_elem, chunk_size,
                                             zero_byte, frame_seed);
        } else {
            excise_rfi_chunks_kernel<DirectInputFormat::INT4X2, true><<<grid, block, 0, stream>>>(
                raw_bytes, d_chunk_rfi_mask, d_ema_power, d_chunk_power, n_time, n_freq, n_elem,
                chunk_size, zero_byte, frame_seed);
        }
    } else {
        if (input_format == DirectInputFormat::INT4X2_SWAPPED_WITHOFFSET) {
            excise_rfi_chunks_kernel<DirectInputFormat::INT4X2_SWAPPED_WITHOFFSET, false>
                <<<grid, block, 0, stream>>>(raw_bytes, d_chunk_rfi_mask, d_ema_power,
                                             d_chunk_power, n_time, n_freq, n_elem, chunk_size,
                                             zero_byte, frame_seed);
        } else {
            excise_rfi_chunks_kernel<DirectInputFormat::INT4X2, false><<<grid, block, 0, stream>>>(
                raw_bytes, d_chunk_rfi_mask, d_ema_power, d_chunk_power, n_time, n_freq, n_elem,
                chunk_size, zero_byte, frame_seed);
        }
    }
}

} // namespace kotekan
