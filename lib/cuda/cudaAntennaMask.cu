#include "cudaAntennaMask.hpp"
#include "cudaUtils.hpp"

#include <algorithm>
#include <array>
#include <cuda_runtime.h>
#include <device_launch_parameters.h>

namespace kotekan {

namespace {

int get_cached_sm_count() {
    static std::array<int, 32> cached_sms{};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 32) {
        return 64;
    }
    if (cached_sms[dev] == 0) {
        int sms = 0;
        if (cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) == cudaSuccess
            && sms > 0) {
            cached_sms[dev] = sms;
        } else {
            cached_sms[dev] = 64;
        }
    }
    return cached_sms[dev];
}

} // namespace

// ============================================================================
// Device Helpers (Fast Branchless Bitfield Extraction)
// ============================================================================

template <DirectInputFormat INPUT_FMT = DirectInputFormat::INT4X2>
__device__ __forceinline__ void decode_int4x2_fast(std::uint32_t byte_val, int& re, int& im) {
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

// ============================================================================
// Multi-Moment Coalesced Inspection Kernel
// ============================================================================

template <int BLOCK_ANT, int BLOCK_SPEC, DirectInputFormat INPUT_FMT = DirectInputFormat::INT4X2>
__global__ void __launch_bounds__(256, 4)
inspect_antenna_moments_kernel(
    const std::uint8_t* __restrict__ raw_bytes,
    AntennaRawStats* __restrict__ raw_stats,
    float* __restrict__ antenna_powers,
    std::uint32_t* __restrict__ antenna_clips,
    std::size_t num_inspected_spectra,
    std::size_t n_elem,
    std::size_t sample_stride)
{
    const unsigned int ant = threadIdx.x;
    const unsigned int spec_lane = threadIdx.y;
    const bool valid_ant = (ant < n_elem);

    unsigned long long local_re2 = 0ULL;
    unsigned long long local_im2 = 0ULL;
    unsigned long long local_p2  = 0ULL;
    long long local_re           = 0LL;
    long long local_im           = 0LL;
    std::uint32_t local_clips    = 0U;

    // Assign each block a contiguous slice of inspected spectra for linear DRAM/L2 streaming.
    const std::size_t total_blocks = static_cast<std::size_t>(gridDim.x);
    const std::size_t blk_id = static_cast<std::size_t>(blockIdx.x);
    const std::size_t s_begin = (num_inspected_spectra * blk_id) / total_blocks;
    const std::size_t s_end = (num_inspected_spectra * (blk_id + 1)) / total_blocks;

    if (valid_ant && s_begin + spec_lane < s_end) {
        const std::size_t stride_bytes = sample_stride * n_elem;
        const std::size_t step_bytes = static_cast<std::size_t>(BLOCK_SPEC) * stride_bytes;
        const std::size_t n_iters = (s_end - (s_begin + spec_lane) + BLOCK_SPEC - 1) / BLOCK_SPEC;

        const std::uint8_t* ptr = raw_bytes + (s_begin + spec_lane) * stride_bytes + ant;

        // Accumulate in 32-bit registers in chunks of <= 131072 samples (max p^2 = 16384;
        // 131072 * 16384 = 2^31 < UINT32_MAX) and flush to 64-bit to stay overflow-free.
        std::size_t rem = n_iters;
        while (rem > 0) {
            const std::size_t chunk = (rem < 131072U) ? rem : 131072U;
            std::uint32_t c_re2 = 0U;
            std::uint32_t c_im2 = 0U;
            std::uint32_t c_p2  = 0U;
            int c_re            = 0;
            int c_im            = 0;
            std::uint32_t c_clips = 0U;

            std::size_t k = 0;
            for (; k + 4 <= chunk; k += 4) {
                const std::uint32_t b0 = __ldg(ptr);
                const std::uint32_t b1 = __ldg(ptr + step_bytes);
                const std::uint32_t b2 = __ldg(ptr + step_bytes * 2);
                const std::uint32_t b3 = __ldg(ptr + step_bytes * 3);
                ptr += step_bytes * 4;

                const std::uint32_t bv[4] = {b0, b1, b2, b3};
                #pragma unroll
                for (int u = 0; u < 4; ++u) {
                    int re, im;
                    decode_int4x2_fast<INPUT_FMT>(bv[u], re, im);
                    const int r2 = re * re;
                    const int i2 = im * im;
                    const int p  = r2 + i2;
                    c_re  += re;
                    c_im  += im;
                    c_re2 += static_cast<std::uint32_t>(r2);
                    c_im2 += static_cast<std::uint32_t>(i2);
                    c_p2  += static_cast<std::uint32_t>(p * p);
                    c_clips += static_cast<std::uint32_t>((re >= 7) | (re <= -7))
                             + static_cast<std::uint32_t>((im >= 7) | (im <= -7));
                }
            }
            for (; k < chunk; ++k) {
                const std::uint32_t byte_val = __ldg(ptr);
                ptr += step_bytes;
                int re, im;
                decode_int4x2_fast<INPUT_FMT>(byte_val, re, im);
                const int r2 = re * re;
                const int i2 = im * im;
                const int p  = r2 + i2;
                c_re  += re;
                c_im  += im;
                c_re2 += static_cast<std::uint32_t>(r2);
                c_im2 += static_cast<std::uint32_t>(i2);
                c_p2  += static_cast<std::uint32_t>(p * p);
                c_clips += static_cast<std::uint32_t>((re >= 7) | (re <= -7))
                         + static_cast<std::uint32_t>((im >= 7) | (im <= -7));
            }

            local_re2   += static_cast<unsigned long long>(c_re2);
            local_im2   += static_cast<unsigned long long>(c_im2);
            local_p2    += static_cast<unsigned long long>(c_p2);
            local_re    += static_cast<long long>(c_re);
            local_im    += static_cast<long long>(c_im);
            local_clips += c_clips;
            rem -= chunk;
        }
    }

    // Intra-block reduction across BLOCK_SPEC rows using a single 2 KB shared buffer
    // (all threads participate in __syncthreads() even when n_elem < BLOCK_ANT).
    if constexpr (BLOCK_SPEC > 1) {
        __shared__ unsigned long long s_u64[BLOCK_SPEC][BLOCK_ANT];

        auto reduce_u64 = [&](unsigned long long& val) {
            s_u64[spec_lane][ant] = val;
            __syncthreads();
            if (spec_lane == 0 && valid_ant) {
                #pragma unroll
                for (int r = 1; r < BLOCK_SPEC; ++r) {
                    val += s_u64[r][ant];
                }
            }
            __syncthreads();
        };

        reduce_u64(local_re2);
        reduce_u64(local_im2);
        reduce_u64(local_p2);

        unsigned long long u_re = static_cast<unsigned long long>(local_re);
        reduce_u64(u_re);
        local_re = static_cast<long long>(u_re);

        unsigned long long u_im = static_cast<unsigned long long>(local_im);
        reduce_u64(u_im);
        local_im = static_cast<long long>(u_im);

        unsigned long long u_clips = static_cast<unsigned long long>(local_clips);
        reduce_u64(u_clips);
        local_clips = static_cast<std::uint32_t>(u_clips);
    }

    if (spec_lane == 0 && valid_ant) {
        if (raw_stats != nullptr) {
            if (local_re2 != 0ULL) atomicAdd(&raw_stats[ant].sum_re2, local_re2);
            if (local_im2 != 0ULL) atomicAdd(&raw_stats[ant].sum_im2, local_im2);
            if (local_p2  != 0ULL) atomicAdd(&raw_stats[ant].sum_p2,  local_p2);
            if (local_re  != 0LL) {
                atomicAdd(reinterpret_cast<unsigned long long*>(&raw_stats[ant].sum_re),
                          static_cast<unsigned long long>(local_re));
            }
            if (local_im  != 0LL) {
                atomicAdd(reinterpret_cast<unsigned long long*>(&raw_stats[ant].sum_im),
                          static_cast<unsigned long long>(local_im));
            }
            if (local_clips != 0U) atomicAdd(&raw_stats[ant].clips, local_clips);
        }
        const unsigned long long total_p = local_re2 + local_im2;
        if (antenna_powers != nullptr && total_p > 0ULL && num_inspected_spectra > 0) {
            const float norm_p =
                static_cast<float>(static_cast<double>(total_p) / static_cast<double>(num_inspected_spectra));
            atomicAdd(&antenna_powers[ant], norm_p);
        }
        if (antenna_clips != nullptr && local_clips > 0U) {
            atomicAdd(&antenna_clips[ant], local_clips);
        }
    }
}

// ============================================================================
// Coalesced Blanking & Extraction Kernels
// ============================================================================

// Fast 128-bit uint4 masked blanking for n_ant % 16 == 0 (e.g. 64, 128, 256, 512).
// Skips all-alive groups completely and issues write-only stores on all-bad groups.
__global__ void __launch_bounds__(256, 4)
zero_bad_antennas_u4_kernel(
    uint4* __restrict__ raw_u4,
    const int* __restrict__ bad_antennas,
    int num_bad_antennas,
    std::size_t total_spectra,
    int n_groups,
    std::uint8_t zero_byte)
{
    constexpr int MAX_GROUPS = MAX_MASK_ANTENNAS / 16; // 32
    __shared__ uint4 s_keep[MAX_GROUPS];
    __shared__ uint4 s_fill[MAX_GROUPS];
    __shared__ std::uint8_t s_mode[MAX_GROUPS]; // 0=all-alive, 1=all-bad, 2=mixed
    __shared__ int s_active_g[MAX_GROUPS];
    __shared__ int s_num_active;

    const unsigned int tid = threadIdx.x;
    if (tid < static_cast<unsigned int>(n_groups)) {
        s_keep[tid] = make_uint4(0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu);
        s_fill[tid] = make_uint4(0U, 0U, 0U, 0U);
    }
    __syncthreads();

    if (tid == 0) {
        std::uint8_t* keep_bytes = reinterpret_cast<std::uint8_t*>(s_keep);
        std::uint8_t* fill_bytes = reinterpret_cast<std::uint8_t*>(s_fill);
        const int n_ant = n_groups * 16;
        for (int i = 0; i < num_bad_antennas; ++i) {
            const int a = bad_antennas[i];
            if (a >= 0 && a < n_ant) {
                keep_bytes[a] = 0x00U;
                fill_bytes[a] = zero_byte;
            }
        }
        int active = 0;
        for (int g = 0; g < n_groups; ++g) {
            const uint4 k = s_keep[g];
            const std::uint32_t all_on = k.x & k.y & k.z & k.w;
            const std::uint32_t any_on = k.x | k.y | k.z | k.w;
            if (all_on == 0xFFFFFFFFu) {
                s_mode[g] = 0U;
            } else {
                s_mode[g] = (any_on == 0U) ? 1U : 2U;
                s_active_g[active++] = g;
            }
        }
        s_num_active = active;
    }
    __syncthreads();

    const int num_active = s_num_active;
    if (num_active == 0) return;

    const std::size_t total_work = total_spectra * static_cast<std::size_t>(num_active);
    const std::size_t grid_stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;

    for (std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + tid;
         idx < total_work; idx += grid_stride) {
        const std::size_t s = idx / static_cast<std::size_t>(num_active);
        const int ag = static_cast<int>(idx - s * static_cast<std::size_t>(num_active));
        const int g = s_active_g[ag];
        const std::size_t u4_idx = s * static_cast<std::size_t>(n_groups) + g;
        const uint4 fill = s_fill[g];
        if (s_mode[g] == 1U) {
            raw_u4[u4_idx] = fill;
        } else {
            const uint4 keep = s_keep[g];
            const uint4 cur = raw_u4[u4_idx];
            raw_u4[u4_idx] = make_uint4((cur.x & keep.x) | fill.x, (cur.y & keep.y) | fill.y,
                                        (cur.z & keep.z) | fill.z, (cur.w & keep.w) | fill.w);
        }
    }
}

__global__ void zero_bad_antennas_coalesced_kernel(
    std::uint8_t* __restrict__ raw_bytes,
    const int* __restrict__ bad_antennas,
    int num_bad_antennas,
    std::size_t total_spectra,
    std::size_t n_ant,
    std::uint8_t zero_byte)
{
    __shared__ int s_bad[MAX_MASK_ANTENNAS];
    const unsigned int tid = threadIdx.y * blockDim.x + threadIdx.x;
    const unsigned int block_threads = blockDim.x * blockDim.y;

    for (unsigned int i = tid; i < static_cast<unsigned int>(num_bad_antennas); i += block_threads) {
        s_bad[i] = bad_antennas[i];
    }
    __syncthreads();

    // 2D mapping: threadIdx.x indexes bad antennas, threadIdx.y indexes spectra
    const std::size_t s = static_cast<std::size_t>(blockIdx.x) * blockDim.y + threadIdx.y;
    if (s >= total_spectra) return;

    std::uint8_t* row_ptr = raw_bytes + s * n_ant;
    for (int i = static_cast<int>(threadIdx.x); i < num_bad_antennas; i += static_cast<int>(blockDim.x)) {
        row_ptr[s_bad[i]] = zero_byte;
    }
}

// Vectorized 32-bit store path for max_alive_antennas % 4 == 0 (e.g. 16, 32, 64).
__global__ void __launch_bounds__(256, 4)
extract_alive_antennas_u32_kernel(
    const std::uint8_t* __restrict__ in_bytes,
    std::uint32_t* __restrict__ out_u32,
    const int* __restrict__ alive_antennas,
    int num_to_extract,
    int words_per_spec,
    std::size_t total_spectra,
    std::size_t n_ant,
    std::uint8_t zero_byte)
{
    __shared__ int s_alive[MAX_MASK_ANTENNAS];
    const unsigned int tid = threadIdx.x;
    for (unsigned int i = tid; i < static_cast<unsigned int>(num_to_extract); i += blockDim.x) {
        s_alive[i] = alive_antennas[i];
    }
    __syncthreads();

    const std::size_t total_words = total_spectra * static_cast<std::size_t>(words_per_spec);
    const std::size_t grid_stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
    const std::uint32_t zb = static_cast<std::uint32_t>(zero_byte);

    for (std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + tid;
         idx < total_words; idx += grid_stride) {
        const std::size_t s = idx / static_cast<std::size_t>(words_per_spec);
        const int w = static_cast<int>(idx - s * static_cast<std::size_t>(words_per_spec));
        const int base = w * 4;
        const std::uint8_t* in_row = in_bytes + s * n_ant;

        const std::uint32_t b0 =
            (base + 0 < num_to_extract) ? static_cast<std::uint32_t>(__ldg(&in_row[s_alive[base + 0]])) : zb;
        const std::uint32_t b1 =
            (base + 1 < num_to_extract) ? static_cast<std::uint32_t>(__ldg(&in_row[s_alive[base + 1]])) : zb;
        const std::uint32_t b2 =
            (base + 2 < num_to_extract) ? static_cast<std::uint32_t>(__ldg(&in_row[s_alive[base + 2]])) : zb;
        const std::uint32_t b3 =
            (base + 3 < num_to_extract) ? static_cast<std::uint32_t>(__ldg(&in_row[s_alive[base + 3]])) : zb;

        out_u32[idx] = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
    }
}

__global__ void extract_alive_antennas_coalesced_kernel(
    const std::uint8_t* __restrict__ in_bytes,
    std::uint8_t* __restrict__ out_bytes,
    const int* __restrict__ alive_antennas,
    int num_to_extract,
    int max_alive_antennas,
    std::size_t total_spectra,
    std::size_t n_ant,
    std::uint8_t zero_byte)
{
    __shared__ int s_alive[MAX_MASK_ANTENNAS];
    const unsigned int tid = threadIdx.y * blockDim.x + threadIdx.x;
    const unsigned int block_threads = blockDim.x * blockDim.y;

    for (unsigned int i = tid; i < static_cast<unsigned int>(num_to_extract); i += block_threads) {
        s_alive[i] = alive_antennas[i];
    }
    __syncthreads();

    // One warp (blockDim.x = 32) per spectrum s -> 100% coalesced writes to out_row
    const std::size_t s = static_cast<std::size_t>(blockIdx.x) * blockDim.y + threadIdx.y;
    if (s >= total_spectra) return;

    const std::uint8_t* in_row = in_bytes + s * n_ant;
    std::uint8_t* out_row = out_bytes + s * static_cast<std::size_t>(max_alive_antennas);

    for (int i = static_cast<int>(threadIdx.x); i < max_alive_antennas; i += static_cast<int>(blockDim.x)) {
        out_row[i] = (i < num_to_extract) ? __ldg(&in_row[s_alive[i]]) : zero_byte;
    }
}

__global__ void inject_faults_coalesced_kernel(
    std::uint8_t* __restrict__ raw_bytes,
    const std::uint8_t* __restrict__ fault_types,
    std::size_t total_spectra,
    std::size_t n_ant,
    unsigned int seed)
{
    __shared__ std::uint8_t s_faults[MAX_MASK_ANTENNAS];
    const unsigned int tid = threadIdx.y * blockDim.x + threadIdx.x;
    const unsigned int block_threads = blockDim.x * blockDim.y;

    for (unsigned int a = tid; a < static_cast<unsigned int>(n_ant); a += block_threads) {
        s_faults[a] = fault_types[a];
    }
    __syncthreads();

    const std::size_t s = static_cast<std::size_t>(blockIdx.x) * blockDim.y + threadIdx.y;
    if (s >= total_spectra) return;

    std::uint8_t* row_ptr = raw_bytes + s * n_ant;
    for (std::size_t a = threadIdx.x; a < n_ant; a += blockDim.x) {
        const std::uint8_t ft = s_faults[a];
        if (ft == 1U) {
            // Dead antenna
            row_ptr[a] = 0U;
        } else if (ft == 2U) {
            // Saturated ADC rails (+7 / -8)
            std::uint32_t h = seed + static_cast<unsigned int>(s) * 31U + static_cast<unsigned int>(a) * 104729U;
            h = (h ^ (h >> 16U)) * 0x45d9f3bU;
            const int r = (h & 1U) ? 7 : -8;
            const int i = (h & 2U) ? 7 : -8;
            row_ptr[a] = static_cast<std::uint8_t>((r & 0x0FU) | ((i & 0x0FU) << 4U));
        } else if (ft == 3U) {
            // Stuck bit / DC lock (constant 3 + 2j -> power = 13, 0 clips)
            row_ptr[a] = static_cast<std::uint8_t>((3 & 0x0FU) | ((2 & 0x0FU) << 4U));
        } else if (ft == 4U) {
            // Impulsive RFI (1% duty-cycle rail bursts -> normal mean power, high kurtosis)
            if ((s & 127U) == 0U) {
                row_ptr[a] = static_cast<std::uint8_t>((7 & 0x0FU) | ((7 & 0x0FU) << 4U));
            }
        }
    }
}

// ============================================================================
// Launch Wrappers
// ============================================================================

void launch_inspect_antenna_moments_fmt(
    const int4x2_t* __restrict__ d_voltages,
    AntennaRawStats* __restrict__ d_raw_stats,
    float* __restrict__ d_antenna_powers,
    std::uint32_t* __restrict__ d_antenna_clips,
    std::size_t n_time,
    std::size_t n_freq,
    std::size_t n_elem,
    std::size_t sample_stride,
    cudaStream_t stream,
    DirectInputFormat input_format)
{
    const std::size_t total_spectra = n_time * n_freq;
    if (total_spectra == 0 || n_elem == 0) return;
    if (sample_stride < 1) sample_stride = 1;

    if (d_raw_stats != nullptr) {
        cudaMemsetAsync(d_raw_stats, 0, n_elem * sizeof(AntennaRawStats), stream);
    }
    if (d_antenna_powers != nullptr) {
        cudaMemsetAsync(d_antenna_powers, 0, n_elem * sizeof(float), stream);
    }
    if (d_antenna_clips != nullptr) {
        cudaMemsetAsync(d_antenna_clips, 0, n_elem * sizeof(std::uint32_t), stream);
    }

    const std::size_t num_inspected_spectra = (total_spectra + sample_stride - 1) / sample_stride;
    const auto* raw_bytes = reinterpret_cast<const std::uint8_t*>(d_voltages);

    // Wave-aligned block count (6 blocks/SM) keeps every SM saturated without tail effects.
    const unsigned int sm_count = static_cast<unsigned int>(get_cached_sm_count());
    const unsigned int max_useful =
        static_cast<unsigned int>(std::max<std::size_t>(1, (num_inspected_spectra + 3) / 4));
    const unsigned int num_blocks = std::min(sm_count * 6U, max_useful);

    auto dispatch_kernel = [&](auto fmt_tag) {
        constexpr DirectInputFormat F_O = decltype(fmt_tag)::value;
        if (n_elem <= 32) {
            const dim3 block(32, 8);
            inspect_antenna_moments_kernel<32, 8, F_O><<<num_blocks, block, 0, stream>>>(
                raw_bytes, d_raw_stats, d_antenna_powers, d_antenna_clips,
                num_inspected_spectra, n_elem, sample_stride);
        } else if (n_elem <= 64) {
            const dim3 block(64, 4);
            inspect_antenna_moments_kernel<64, 4, F_O><<<num_blocks, block, 0, stream>>>(
                raw_bytes, d_raw_stats, d_antenna_powers, d_antenna_clips,
                num_inspected_spectra, n_elem, sample_stride);
        } else if (n_elem <= 128) {
            const dim3 block(128, 2);
            inspect_antenna_moments_kernel<128, 2, F_O><<<num_blocks, block, 0, stream>>>(
                raw_bytes, d_raw_stats, d_antenna_powers, d_antenna_clips,
                num_inspected_spectra, n_elem, sample_stride);
        } else if (n_elem <= 256) {
            const dim3 block(256, 1);
            inspect_antenna_moments_kernel<256, 1, F_O><<<num_blocks, block, 0, stream>>>(
                raw_bytes, d_raw_stats, d_antenna_powers, d_antenna_clips,
                num_inspected_spectra, n_elem, sample_stride);
        } else {
            const dim3 block(512, 1);
            inspect_antenna_moments_kernel<512, 1, F_O><<<num_blocks, block, 0, stream>>>(
                raw_bytes, d_raw_stats, d_antenna_powers, d_antenna_clips,
                num_inspected_spectra, n_elem, sample_stride);
        }
    };

    if (input_format == DirectInputFormat::INT4X2_SWAPPED_WITHOFFSET) {
        dispatch_kernel(
            std::integral_constant<DirectInputFormat,
                                   DirectInputFormat::INT4X2_SWAPPED_WITHOFFSET>{});
    } else if (input_format == DirectInputFormat::INT4X2_SWAPPED) {
        dispatch_kernel(
            std::integral_constant<DirectInputFormat, DirectInputFormat::INT4X2_SWAPPED>{});
    } else {
        dispatch_kernel(
            std::integral_constant<DirectInputFormat, DirectInputFormat::INT4X2>{});
    }
}

void launch_inspect_antenna_health(
    const int4x2_t* __restrict__ d_voltages,
    float* __restrict__ d_antenna_powers,
    std::uint32_t* __restrict__ d_antenna_clips,
    std::size_t n_time,
    std::size_t n_freq,
    std::size_t n_ant,
    std::size_t sample_stride,
    cudaStream_t stream,
    bool is_swapped_withoffset)
{
    launch_inspect_antenna_moments(
        d_voltages, nullptr, d_antenna_powers, d_antenna_clips,
        n_time, n_freq, n_ant, sample_stride, stream, is_swapped_withoffset);
}

void launch_zero_bad_antennas(
    int4x2_t* __restrict__ d_voltages,
    const int* __restrict__ d_bad_antennas,
    int num_bad_antennas,
    std::size_t total_spectra,
    std::size_t n_ant,
    cudaStream_t stream,
    bool is_swapped_withoffset)
{
    if (num_bad_antennas <= 0 || total_spectra == 0) return;

    const std::uint8_t zero_byte = is_swapped_withoffset ? 0x88U : 0x00U;

    if (static_cast<std::size_t>(num_bad_antennas) >= n_ant) {
        cudaMemsetAsync(d_voltages, zero_byte, total_spectra * n_ant * sizeof(std::uint8_t), stream);
        return;
    }

    if ((n_ant % 16) == 0 && n_ant <= MAX_MASK_ANTENNAS
        && (reinterpret_cast<std::uintptr_t>(d_voltages) & 15U) == 0U) {
        const int n_groups = static_cast<int>(n_ant / 16);
        const std::size_t max_work = total_spectra * static_cast<std::size_t>(n_groups);
        const unsigned int sm_count = static_cast<unsigned int>(get_cached_sm_count());
        const unsigned int max_blocks =
            static_cast<unsigned int>(std::min<std::size_t>((max_work + 255) / 256,
                                                            static_cast<std::size_t>(sm_count) * 16));
        zero_bad_antennas_u4_kernel<<<max_blocks, 256U, 0, stream>>>(
            reinterpret_cast<uint4*>(d_voltages), d_bad_antennas, num_bad_antennas, total_spectra,
            n_groups, zero_byte);
        return;
    }

    const unsigned int threads_x = (num_bad_antennas <= 8) ? 8U : ((num_bad_antennas <= 16) ? 16U : 32U);
    const unsigned int threads_y = 256U / threads_x;
    const dim3 block(threads_x, threads_y);
    const unsigned int num_blocks =
        static_cast<unsigned int>((total_spectra + threads_y - 1) / threads_y);

    zero_bad_antennas_coalesced_kernel<<<num_blocks, block, 0, stream>>>(
        reinterpret_cast<std::uint8_t*>(d_voltages),
        d_bad_antennas, num_bad_antennas, total_spectra, n_ant, zero_byte);
}

void launch_extract_alive_antennas(
    const int4x2_t* __restrict__ d_voltages,
    int4x2_t* __restrict__ d_alive_voltages,
    const int* __restrict__ d_alive_antennas,
    int num_to_extract,
    int max_alive_antennas,
    std::size_t total_spectra,
    std::size_t n_ant,
    cudaStream_t stream,
    bool is_swapped_withoffset)
{
    if (max_alive_antennas <= 0 || total_spectra == 0) return;
    if (num_to_extract < 0) num_to_extract = 0;
    if (num_to_extract > static_cast<int>(MAX_MASK_ANTENNAS)) {
        num_to_extract = static_cast<int>(MAX_MASK_ANTENNAS);
    }

    const std::uint8_t zero_byte = is_swapped_withoffset ? 0x88U : 0x00U;

    if ((max_alive_antennas % 4) == 0
        && (reinterpret_cast<std::uintptr_t>(d_alive_voltages) & 3U) == 0U) {
        const int words_per_spec = max_alive_antennas / 4;
        const std::size_t total_words = total_spectra * static_cast<std::size_t>(words_per_spec);
        const unsigned int sm_count = static_cast<unsigned int>(get_cached_sm_count());
        const unsigned int num_blocks = static_cast<unsigned int>(
            std::min<std::size_t>((total_words + 255) / 256, static_cast<std::size_t>(sm_count) * 16));
        extract_alive_antennas_u32_kernel<<<num_blocks, 256U, 0, stream>>>(
            reinterpret_cast<const std::uint8_t*>(d_voltages),
            reinterpret_cast<std::uint32_t*>(d_alive_voltages), d_alive_antennas, num_to_extract,
            words_per_spec, total_spectra, n_ant, zero_byte);
        return;
    }

    // 32 threads (1 warp) per spectrum row -> coalesced reads & writes
    constexpr unsigned int WARP_SIZE = 32U;
    constexpr unsigned int SPECTRA_PER_BLOCK = 8U;
    const dim3 block(WARP_SIZE, SPECTRA_PER_BLOCK);
    const unsigned int num_blocks =
        static_cast<unsigned int>((total_spectra + SPECTRA_PER_BLOCK - 1) / SPECTRA_PER_BLOCK);

    extract_alive_antennas_coalesced_kernel<<<num_blocks, block, 0, stream>>>(
        reinterpret_cast<const std::uint8_t*>(d_voltages),
        reinterpret_cast<std::uint8_t*>(d_alive_voltages),
        d_alive_antennas, num_to_extract, max_alive_antennas, total_spectra, n_ant, zero_byte);
}

void launch_inject_faults(
    int4x2_t* __restrict__ d_voltages,
    const std::uint8_t* __restrict__ d_fault_types,
    std::size_t total_spectra,
    std::size_t n_ant,
    unsigned int seed,
    cudaStream_t stream)
{
    if (total_spectra == 0 || n_ant == 0) return;

    constexpr unsigned int WARP_SIZE = 32U;
    constexpr unsigned int SPECTRA_PER_BLOCK = 8U;
    const dim3 block(WARP_SIZE, SPECTRA_PER_BLOCK);
    const unsigned int num_blocks =
        static_cast<unsigned int>((total_spectra + SPECTRA_PER_BLOCK - 1) / SPECTRA_PER_BLOCK);

    inject_faults_coalesced_kernel<<<num_blocks, block, 0, stream>>>(
        reinterpret_cast<std::uint8_t*>(d_voltages),
        d_fault_types, total_spectra, n_ant, seed);
}

template <DirectInputFormat INPUT_FMT = DirectInputFormat::INT4X2>
__global__ void __launch_bounds__(64, 4)
inspect_channel_coherence_kernel(
    const std::uint8_t* __restrict__ raw_bytes,
    float* __restrict__ d_chan_power,
    float* __restrict__ d_chan_coh,
    std::size_t n_time,
    std::size_t n_freq,
    std::size_t n_elem)
{
    constexpr int MAX_COH_ANT = 64;
    constexpr int MAX_COH_SAMPLES = 256;
    constexpr int MAX_COH_WORDS = MAX_COH_SAMPLES / 4; // 64 packed int8x4 words

    // Padded to 65 columns so thread a reading row a has zero bank conflicts;
    // broadcasts across b have zero bank conflicts.
    __shared__ std::int32_t s_re_p[MAX_COH_ANT][MAX_COH_WORDS + 1];
    __shared__ std::int32_t s_im_p[MAX_COH_ANT][MAX_COH_WORDS + 1];
    __shared__ float s_pwr[MAX_COH_ANT];
    __shared__ std::uint8_t s_valid[MAX_COH_ANT];

    const unsigned int f = blockIdx.x;
    const unsigned int a = threadIdx.x;
    if (f >= n_freq) return;

    const std::size_t target_t = (n_time < static_cast<std::size_t>(MAX_COH_SAMPLES))
                                     ? n_time
                                     : static_cast<std::size_t>(MAX_COH_SAMPLES);
    const std::size_t raw_step = (target_t > 0) ? (n_time / target_t) : 1;
    const std::size_t t_step = (raw_step > 1) ? raw_step : 1;

    unsigned int sum_p = 0U;
    unsigned int sum_p2 = 0U;
    int valid_t = 0;
    std::int32_t pack_re = 0;
    std::int32_t pack_im = 0;

    for (std::size_t idx = 0; idx < target_t; ++idx) {
        const std::size_t t = idx * t_step;
        if (t >= n_time) break;

        int re = 0;
        int im = 0;
        if (a < n_elem) {
            const std::size_t offset = (t * n_freq + f) * n_elem + a;
            const std::uint32_t byte_val = __ldg(&raw_bytes[offset]);
            decode_int4x2_fast<INPUT_FMT>(byte_val, re, im);
        }

        const int row_non_zero = __syncthreads_or((re != 0) || (im != 0));
        if (row_non_zero != 0 && valid_t < MAX_COH_SAMPLES) {
            const int shift = (valid_t & 3) * 8;
            pack_re |= (re & 0xFF) << shift;
            pack_im |= (im & 0xFF) << shift;
            const unsigned int p = static_cast<unsigned int>(re * re + im * im);
            sum_p += p;
            sum_p2 += p * p;
            ++valid_t;
            if ((valid_t & 3) == 0 && a < MAX_COH_ANT) {
                const int w = (valid_t >> 2) - 1;
                s_re_p[a][w] = pack_re;
                s_im_p[a][w] = pack_im;
                pack_re = 0;
                pack_im = 0;
            }
        }
    }
    if ((valid_t & 3) != 0 && a < MAX_COH_ANT) {
        s_re_p[a][valid_t >> 2] = pack_re;
        s_im_p[a][valid_t >> 2] = pack_im;
    }

    float p_a = 0.0f;
    float k_a = 0.0f;
    if (a < n_elem && valid_t > 0) {
        p_a = static_cast<float>(sum_p) / static_cast<float>(valid_t);
        const float m4 = static_cast<float>(sum_p2) / static_cast<float>(valid_t);
        k_a = (p_a > 1e-4f) ? (m4 / (p_a * p_a)) : 0.0f;
    }

    if (a < MAX_COH_ANT) {
        s_pwr[a] = p_a;
        s_valid[a] = (a < n_elem && p_a > 0.5f && p_a < 40.0f && k_a < 2.8f) ? 1U : 0U;
    }
    __syncthreads();

    float max_coh = 0.0f;
    if (a < n_elem && valid_t > 0 && p_a > 0.5f) {
        const int lim =
            (n_elem < static_cast<std::size_t>(MAX_COH_ANT)) ? static_cast<int>(n_elem) : MAX_COH_ANT;
        const int n_words = (valid_t + 3) >> 2;
        const float inv_vt = 1.0f / static_cast<float>(valid_t);
        for (int b = 0; b < lim; ++b) {
            if (b == static_cast<int>(a) || s_valid[b] == 0U) continue;
            // Exclude same-RFSoC ADC-tile interleaving crosstalk partners (|a - b| % 8 == 0)
            // and adjacent board/balun trace neighbors (|a - b| <= 2 on the same RFSoC)
            if (n_elem == 64 && ((a / 32U) == (static_cast<unsigned int>(b) / 32U))) {
                const int diff = (static_cast<int>(a) > b) ? (static_cast<int>(a) - b) : (b - static_cast<int>(a));
                if ((diff & 7) == 0 || diff <= 2) continue;
            }

            int re_ab = 0;
            int im_pos = 0;
            int im_neg = 0;
            for (int w = 0; w < n_words; ++w) {
                const std::int32_t ra4 = s_re_p[a][w];
                const std::int32_t ia4 = s_im_p[a][w];
                const std::int32_t rb4 = s_re_p[b][w];
                const std::int32_t ib4 = s_im_p[b][w];
                re_ab = __dp4a(ra4, rb4, re_ab);
                re_ab = __dp4a(ia4, ib4, re_ab);
                im_pos = __dp4a(ia4, rb4, im_pos);
                im_neg = __dp4a(ra4, ib4, im_neg);
            }
            const float im_ab = static_cast<float>(im_pos - im_neg);
            const float re_f = static_cast<float>(re_ab);
            const float mag = sqrtf(re_f * re_f + im_ab * im_ab);
            const float denom = sqrtf(p_a * s_pwr[b]);
            if (denom > 1e-6f * inv_vt) {
                const float coh = (mag * inv_vt) / denom;
                if (coh > max_coh) {
                    max_coh = coh;
                }
            }
        }
    }

    if (a < n_elem) {
        const std::size_t out_idx = static_cast<std::size_t>(f) * n_elem + a;
        d_chan_power[out_idx] = p_a;
        d_chan_coh[out_idx] = max_coh;
    }
}

void launch_inspect_channel_coherence_fmt(
    const int4x2_t* __restrict__ d_voltages,
    float* __restrict__ d_chan_power,
    float* __restrict__ d_chan_coh,
    std::size_t n_time,
    std::size_t n_freq,
    std::size_t n_elem,
    cudaStream_t stream,
    DirectInputFormat input_format)
{
    if (n_time == 0 || n_freq == 0 || n_elem == 0 || n_elem > 64) return;
    const auto* raw_bytes = reinterpret_cast<const std::uint8_t*>(d_voltages);
    const dim3 grid(static_cast<unsigned int>(n_freq));
    const dim3 block(64U);
    if (input_format == DirectInputFormat::INT4X2_SWAPPED_WITHOFFSET) {
        inspect_channel_coherence_kernel<DirectInputFormat::INT4X2_SWAPPED_WITHOFFSET>
            <<<grid, block, 0, stream>>>(raw_bytes, d_chan_power, d_chan_coh, n_time, n_freq,
                                         n_elem);
    } else if (input_format == DirectInputFormat::INT4X2_SWAPPED) {
        inspect_channel_coherence_kernel<DirectInputFormat::INT4X2_SWAPPED>
            <<<grid, block, 0, stream>>>(raw_bytes, d_chan_power, d_chan_coh, n_time, n_freq,
                                         n_elem);
    } else {
        inspect_channel_coherence_kernel<DirectInputFormat::INT4X2>
            <<<grid, block, 0, stream>>>(raw_bytes, d_chan_power, d_chan_coh, n_time, n_freq,
                                         n_elem);
    }
}

} // namespace kotekan
