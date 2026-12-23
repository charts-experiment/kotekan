#include "cudaPirateBeamQuantize.hpp"

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <limits.h>

namespace kotekan {
namespace {

constexpr int QUANT_MIN_CODE = -7;
constexpr int QUANT_MAX_CODE = +7;
constexpr int QUANT_MASK_CODE = -8;
constexpr float MAD_TO_SIGMA = 1.4826022185f;
constexpr int PIRATE_BEAM_TILE = 8;

__device__ __forceinline__ int sane_lrint_dev(float x) {
    if (isnan(x))
        return 0;
    if (x < static_cast<float>(INT_MIN))
        return INT_MIN;
    if (x >= static_cast<float>(INT_MAX))
        return INT_MAX;
    return __float2int_rn(x);
}

// Warp-shuffle-accelerated 256-element bitonic sort:
// Uses register __shfl_xor_sync for all intra-warp substeps (j <= 16), eliminating
// 26 of 36 __syncthreads() barriers per sort (52 barriers saved per minichunk).
__device__ __forceinline__ void bitonic_sort_256(float* s_data, int tid) {
    const int lane = tid & 31;
    // Stage k = 2..32: entirely inside each warp in registers!
    float v = s_data[tid];
    #pragma unroll
    for (int k = 2; k <= 32; k <<= 1) {
        const bool asc = ((tid & k) == 0);
        #pragma unroll
        for (int j = k >> 1; j > 0; j >>= 1) {
            const float other = __shfl_xor_sync(0xffffffffU, v, j);
            const bool lo = ((lane & j) == 0);
            const bool take = lo ? (asc ? (v > other) : (v < other))
                                 : (asc ? (v < other) : (v > other));
            if (take) {
                v = other;
            }
        }
    }
    s_data[tid] = v;
    __syncthreads();

    // Stages k = 64, 128, 256: shared memory for j >= 32, then register shuffle for j = 16..1.
    for (int k = 64; k <= 256; k <<= 1) {
        const bool asc = ((tid & k) == 0);
        for (int j = k >> 1; j >= 32; j >>= 1) {
            const int ixj = tid ^ j;
            if (ixj > tid) {
                const float a = s_data[tid];
                const float b = s_data[ixj];
                if (asc ? (a > b) : (a < b)) {
                    s_data[tid] = b;
                    s_data[ixj] = a;
                }
            }
            __syncthreads();
        }
        float w = s_data[tid];
        #pragma unroll
        for (int j = 16; j > 0; j >>= 1) {
            const float other = __shfl_xor_sync(0xffffffffU, w, j);
            const bool lo = ((lane & j) == 0);
            const bool take = lo ? (asc ? (w > other) : (w < other))
                                 : (asc ? (w < other) : (w > other));
            if (take) {
                w = other;
            }
        }
        s_data[tid] = w;
        __syncthreads();
    }
}

// F-first grid (blockIdx.x = f, blockIdx.y = tau) for sequential DRAM page streaming,
// hoisted RFI mask check, FP32 non-negative power accumulation, and coalesced [tau][f][b] output.
__global__ void __launch_bounds__(64, 8) pirate_decimate_intensity_kernel(
    const float2* __restrict__ d_formed_beams,
    const std::uint8_t* __restrict__ d_rfi_mask,
    float* __restrict__ d_intensity,
    std::uint8_t* __restrict__ d_valid,
    int num_beams,
    int max_beams,
    int num_freq,
    int num_pols,
    int n_time,
    int n_frb,
    int decimation,
    int rfi_chunk_size,
    int n_rfi_chunks,
    float rfi_mask_fraction_threshold,
    bool enable_incoherent_subtraction) {
    const int f = static_cast<int>(blockIdx.x);
    const int tau = static_cast<int>(blockIdx.y);
    if (tau >= n_frb || f >= num_freq)
        return;

    const int tid = static_cast<int>(threadIdx.x);
    const int t0 = tau * decimation;
    const int t1 = min(n_time, t0 + decimation);
    const int n_src = max(0, t1 - t0);

    // Check RFI mask once via lane 0 and broadcast validity + clean-chunk fast flag.
    __shared__ std::uint8_t s_rfi_valid;
    __shared__ std::uint8_t s_rfi_all_clean;
    __shared__ float s_inc_mean;
    __shared__ float s_warp_reduce[4];
    __shared__ int s_warp_cnt[4];

    if (tid == 0) {
        std::uint8_t ok = 1;
        std::uint8_t all_clean = 1;
        if (d_rfi_mask != nullptr && n_rfi_chunks > 0 && rfi_chunk_size > 0 && n_src > 0) {
            const int c0 = min(t0 / rfi_chunk_size, n_rfi_chunks - 1);
            const int c1 = min((t1 - 1) / rfi_chunk_size, n_rfi_chunks - 1);
            if (c0 == c1) {
                const bool flagged = (d_rfi_mask[c0 * num_freq + f] != 0);
                all_clean = flagged ? 0 : 1;
                ok = flagged ? 0 : 1;
            } else {
                int masked = 0;
                for (int t = t0; t < t1; ++t) {
                    const int c = min(t / rfi_chunk_size, n_rfi_chunks - 1);
                    if (d_rfi_mask[c * num_freq + f] != 0) {
                        ++masked;
                    }
                }
                all_clean = (masked == 0) ? 1 : 0;
                const float frac = static_cast<float>(masked) / static_cast<float>(n_src);
                if (frac >= rfi_mask_fraction_threshold || masked >= n_src) {
                    ok = 0;
                }
            }
        }
        s_rfi_valid = ok;
        s_rfi_all_clean = all_clean;
        d_valid[static_cast<std::size_t>(f) * n_frb + tau] = ok;
        s_inc_mean = 0.0f;
    }
    __syncthreads();

    const bool rfi_ok = (s_rfi_valid != 0);
    const bool rfi_all_clean = (s_rfi_all_clean != 0);
    const std::size_t out_row =
        (static_cast<std::size_t>(tau) * num_freq + f) * static_cast<std::size_t>(num_beams);
    const std::size_t t_stride =
        static_cast<std::size_t>(num_freq) * static_cast<std::size_t>(max_beams)
        * static_cast<std::size_t>(num_pols);
    const std::size_t f_base =
        static_cast<std::size_t>(f) * static_cast<std::size_t>(max_beams)
        * static_cast<std::size_t>(num_pols);

    float beam_sum = 0.0f;
    int beam_cnt = 0;

    for (int b = tid; b < num_beams; b += blockDim.x) {
        float val = NAN;
        if (rfi_ok && n_src > 0) {
            float accum = 0.0f;
            int valid_samples = 0;
            const std::size_t fb_off = f_base + static_cast<std::size_t>(b) * num_pols;

            if (rfi_all_clean && num_pols == 1) {
                const float2* ptr =
                    d_formed_beams + static_cast<std::size_t>(t0) * t_stride + fb_off;
                for (int dt = 0; dt < n_src; ++dt) {
                    const float2 v = __ldg(ptr);
                    ptr += t_stride;
                    if (isfinite(v.x) && isfinite(v.y)) {
                        accum = fmaf(v.x, v.x, fmaf(v.y, v.y, accum));
                        ++valid_samples;
                    }
                }
            } else {
                for (int t = t0; t < t1; ++t) {
                    if (!rfi_all_clean) {
                        const int c = min(t / rfi_chunk_size, n_rfi_chunks - 1);
                        if (__ldg(&d_rfi_mask[c * num_freq + f]) != 0)
                            continue;
                    }
                    const std::size_t base = static_cast<std::size_t>(t) * t_stride + fb_off;
                    float pwr = 0.0f;
                    bool sample_finite = true;
                    for (int p = 0; p < num_pols; ++p) {
                        const float2 v = __ldg(&d_formed_beams[base + p]);
                        if (!isfinite(v.x) || !isfinite(v.y)) {
                            sample_finite = false;
                            break;
                        }
                        pwr = fmaf(v.x, v.x, fmaf(v.y, v.y, pwr));
                    }
                    if (sample_finite) {
                        accum += pwr;
                        ++valid_samples;
                    }
                }
            }
            if (valid_samples > 0) {
                val = accum / static_cast<float>(valid_samples);
                beam_sum += val;
                ++beam_cnt;
            }
        }
        d_intensity[out_row + b] = val;
    }

    if (enable_incoherent_subtraction && num_beams >= 2 && rfi_ok) {
        const unsigned mask = 0xffffffffU;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            beam_sum += __shfl_down_sync(mask, beam_sum, off);
            beam_cnt += __shfl_down_sync(mask, beam_cnt, off);
        }
        const int warp = tid >> 5;
        const int lane = tid & 31;
        if (lane == 0) {
            s_warp_reduce[warp] = beam_sum;
            s_warp_cnt[warp] = beam_cnt;
        }
        __syncthreads();
        if (tid == 0) {
            float total_sum = 0.0f;
            int total_cnt = 0;
            const int n_warps = (blockDim.x + 31) >> 5;
            for (int w = 0; w < n_warps; ++w) {
                total_sum += s_warp_reduce[w];
                total_cnt += s_warp_cnt[w];
            }
            s_inc_mean = (total_cnt > 0) ? (total_sum / static_cast<float>(total_cnt)) : 0.0f;
        }
        __syncthreads();

        const float mean_b = s_inc_mean;
        for (int b = tid; b < num_beams; b += blockDim.x) {
            const float cur = d_intensity[out_row + b];
            if (isfinite(cur)) {
                d_intensity[out_row + b] = cur - mean_b;
            }
        }
    }
}

// Coalesced beam-tiled detrend + cancellation-free 2-pass stddev + warp-shuffle bitonic MAD.
__global__ void __launch_bounds__(256, 4) pirate_detrend_and_quantize_kernel(
    const float* __restrict__ d_intensity,
    const std::uint8_t* __restrict__ d_valid,
    std::uint8_t* __restrict__ d_pirate_out,
    int num_beams,
    int num_freq,
    int n_frb,
    bool enable_highpass_detrend,
    int half_win,
    bool use_robust_mad_scale,
    float stddev_cutoff) {
    const int f = static_cast<int>(blockIdx.x);
    const int b0 = static_cast<int>(blockIdx.y) * PIRATE_BEAM_TILE;
    const int mc = static_cast<int>(blockIdx.z);
    const int tau = static_cast<int>(threadIdx.x); // 0..255

    if (f >= num_freq || b0 >= num_beams)
        return;

    const int tau_base = mc * static_cast<int>(PIRATE_SAMPLES_PER_MINICHUNK);
    if (tau_base + static_cast<int>(PIRATE_SAMPLES_PER_MINICHUNK) > n_frb)
        return;

    const int nb_tile = min(PIRATE_BEAM_TILE, num_beams - b0);

    __shared__ float s_tile[PIRATE_BEAM_TILE][PIRATE_SAMPLES_PER_MINICHUNK];
    __shared__ std::uint8_t s_f_valid[PIRATE_SAMPLES_PER_MINICHUNK];
    __shared__ double s_prefix_sum[PIRATE_SAMPLES_PER_MINICHUNK];
    __shared__ int s_prefix_cnt[PIRATE_SAMPLES_PER_MINICHUNK];
    __shared__ float s_sort[PIRATE_SAMPLES_PER_MINICHUNK];
    __shared__ int8_t s_q[PIRATE_SAMPLES_PER_MINICHUNK];
    __shared__ int s_warp_cnt[8];
    __shared__ double s_warp_dsum[8];
    __shared__ int s_valid_count;
    __shared__ double s_mean_d;
    __shared__ float s_mean;
    __shared__ float s_stddev;
    __shared__ float s_offset;
    __shared__ float s_scale;

    // 1. Load per-sample channel validity once for the whole beam tile
    s_f_valid[tau] = d_valid[static_cast<std::size_t>(f) * n_frb + (tau_base + tau)];

    // 2. Coalesced load of [256 tau x nb_tile beams] from d_intensity[tau][f][b]
    const int total_tile_elems = static_cast<int>(PIRATE_SAMPLES_PER_MINICHUNK) * nb_tile;
    const std::size_t f_beam_stride =
        static_cast<std::size_t>(num_freq) * static_cast<std::size_t>(num_beams);
    const std::size_t f_off = static_cast<std::size_t>(f) * static_cast<std::size_t>(num_beams) + b0;
    for (int idx = tau; idx < total_tile_elems; idx += 256) {
        const int t_loc = idx / nb_tile;
        const int b_loc = idx - t_loc * nb_tile;
        const std::size_t g_idx = static_cast<std::size_t>(tau_base + t_loc) * f_beam_stride
                                  + f_off + b_loc;
        s_tile[b_loc][t_loc] = __ldg(&d_intensity[g_idx]);
    }
    __syncthreads();

    const int warp = tau >> 5;
    const int lane = tau & 31;
    const std::size_t mc_bytes =
        static_cast<std::size_t>(num_beams) * num_freq * PIRATE_BYTES_PER_CHAN;
    std::uint8_t* mc_base = d_pirate_out + static_cast<std::size_t>(mc) * mc_bytes;
    __half* scales_base = reinterpret_cast<__half*>(mc_base);
    std::uint8_t* data_base =
        mc_base + static_cast<std::size_t>(num_beams) * num_freq * PIRATE_SCALES_BYTES_PER_CHAN;

    for (int bi = 0; bi < nb_tile; ++bi) {
        const int b = b0 + bi;
        const float raw_val = s_tile[bi][tau];
        const bool is_valid = (s_f_valid[tau] != 0) && isfinite(raw_val);

        float val = raw_val;
        if (enable_highpass_detrend && half_win >= 1) {
            // O(1)-per-sample detrend via inclusive prefix sum in double precision
            s_prefix_sum[tau] = is_valid ? static_cast<double>(raw_val) : 0.0;
            s_prefix_cnt[tau] = is_valid ? 1 : 0;
            __syncthreads();

            for (int step = 1; step < static_cast<int>(PIRATE_SAMPLES_PER_MINICHUNK); step <<= 1) {
                double ps = s_prefix_sum[tau];
                int pc = s_prefix_cnt[tau];
                if (tau >= step) {
                    ps += s_prefix_sum[tau - step];
                    pc += s_prefix_cnt[tau - step];
                }
                __syncthreads();
                s_prefix_sum[tau] = ps;
                s_prefix_cnt[tau] = pc;
                __syncthreads();
            }

            if (is_valid) {
                const int lo = max(0, tau - half_win);
                const int hi =
                    min(static_cast<int>(PIRATE_SAMPLES_PER_MINICHUNK) - 1, tau + half_win);
                const double wsum = s_prefix_sum[hi] - ((lo > 0) ? s_prefix_sum[lo - 1] : 0.0);
                const int wcnt = s_prefix_cnt[hi] - ((lo > 0) ? s_prefix_cnt[lo - 1] : 0);
                if (wcnt > 0) {
                    val = raw_val - static_cast<float>(wsum / static_cast<double>(wcnt));
                }
            }
        }

        const bool final_valid = is_valid && isfinite(val);
        s_sort[tau] = final_valid ? val : FLT_MAX;

        // Pass 1: exact double-precision mean across valid samples
        int w_cnt = final_valid ? 1 : 0;
        double w_sum = final_valid ? static_cast<double>(val) : 0.0;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            w_cnt += __shfl_down_sync(0xffffffffU, w_cnt, off);
            int lo_i = __shfl_down_sync(0xffffffffU, __double2loint(w_sum), off);
            int hi_i = __shfl_down_sync(0xffffffffU, __double2hiint(w_sum), off);
            w_sum += __hiloint2double(hi_i, lo_i);
        }
        if (lane == 0) {
            s_warp_cnt[warp] = w_cnt;
            s_warp_dsum[warp] = w_sum;
        }
        __syncthreads();

        if (tau == 0) {
            int cnt = 0;
            double sum = 0.0;
            #pragma unroll
            for (int w = 0; w < 8; ++w) {
                cnt += s_warp_cnt[w];
                sum += s_warp_dsum[w];
            }
            s_valid_count = cnt;
            s_mean_d = (cnt > 0) ? (sum / static_cast<double>(cnt)) : 0.0;
            s_mean = static_cast<float>(s_mean_d);
        }
        __syncthreads();

        // Pass 2: cancellation-free centered variance sum((val - mean)^2) in double precision
        const double diff = final_valid ? (static_cast<double>(val) - s_mean_d) : 0.0;
        double w_sq = diff * diff;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            int lo_i = __shfl_down_sync(0xffffffffU, __double2loint(w_sq), off);
            int hi_i = __shfl_down_sync(0xffffffffU, __double2hiint(w_sq), off);
            w_sq += __hiloint2double(hi_i, lo_i);
        }
        if (lane == 0) {
            s_warp_dsum[warp] = w_sq;
        }
        __syncthreads();

        if (tau == 0) {
            double sq_sum = 0.0;
            #pragma unroll
            for (int w = 0; w < 8; ++w) {
                sq_sum += s_warp_dsum[w];
            }
            s_stddev = (s_valid_count > 0)
                           ? static_cast<float>(sqrt(fmax(0.0, sq_sum / static_cast<double>(s_valid_count))))
                           : 0.0f;
        }
        __syncthreads();

        if (use_robust_mad_scale) {
            bitonic_sort_256(s_sort, tau);
            if (tau == 0) {
                if (s_valid_count > 0) {
                    const int mid = s_valid_count >> 1;
                    s_offset =
                        (s_valid_count & 1) ? s_sort[mid] : 0.5f * (s_sort[mid - 1] + s_sort[mid]);
                } else {
                    s_offset = 0.0f;
                }
            }
            __syncthreads();

            const float med = s_offset;
            s_sort[tau] = final_valid ? fabsf(val - med) : FLT_MAX;
            __syncthreads();
            bitonic_sort_256(s_sort, tau);

            if (tau == 0) {
                float offset = med;
                float sigma = 0.0f;
                if (s_valid_count > 0) {
                    const int mid = s_valid_count >> 1;
                    const float mad =
                        (s_valid_count & 1) ? s_sort[mid] : 0.5f * (s_sort[mid - 1] + s_sort[mid]);
                    sigma = MAD_TO_SIGMA * mad;
                    if (sigma <= 1.0e-12f && s_stddev > 1.0e-12f) {
                        offset = s_mean;
                        sigma = s_stddev;
                    }
                } else {
                    offset = 0.0f;
                }
                s_offset = offset;
                s_scale = (2.0f * stddev_cutoff * sigma) / 15.0f;
            }
        } else if (tau == 0) {
            s_offset = s_mean;
            s_scale = (s_valid_count > 0) ? ((2.0f * stddev_cutoff * s_stddev) / 15.0f) : 0.0f;
        }
        __syncthreads();

        if (tau == 0) {
            __half scaleh = __float2half(s_scale);
            __half offseth = __float2half(s_offset);
            if (s_valid_count == 0 || !isfinite(__half2float(scaleh))
                || !isfinite(__half2float(offseth))) {
                scaleh = __float2half(0.0f);
                offseth = __float2half(0.0f);
            }
            const std::size_t s_idx = (static_cast<std::size_t>(b) * num_freq + f) * 2;
            scales_base[s_idx + 0] = scaleh;
            scales_base[s_idx + 1] = offseth;
            s_scale = __half2float(scaleh);
            s_offset = __half2float(offseth);
        }
        __syncthreads();

        const float scale = s_scale;
        const float offset = s_offset;
        int q = QUANT_MASK_CODE;
        if (final_valid) {
            if (scale <= 0.0f) {
                q = 0;
            } else {
                const int j = sane_lrint_dev((val - offset) / scale);
                q = max(QUANT_MIN_CODE, min(QUANT_MAX_CODE, j));
            }
        }
        s_q[tau] = static_cast<int8_t>(q);
        __syncthreads();

        if ((tau & 1) == 0) {
            const int i = tau >> 1;
            const int q0 = static_cast<int>(s_q[tau]);
            const int q1 = static_cast<int>(s_q[tau + 1]);
            const std::uint8_t packed =
                static_cast<std::uint8_t>((q0 & 0x0f) | ((q1 & 0x0f) << 4));
            const std::size_t d_idx =
                (static_cast<std::size_t>(b) * num_freq + f) * PIRATE_DATA_BYTES_PER_CHAN + i;
            data_base[d_idx] = packed;
        }
        __syncthreads();
    }
}

} // namespace

void launch_pirate_beam_quantize(const float2* d_formed_beams,
                                 const std::uint8_t* d_rfi_mask,
                                 float* d_scratch_intensity,
                                 std::uint8_t* d_scratch_valid,
                                 std::uint8_t* d_pirate_out,
                                 const PirateBeamQuantizeConfig& cfg,
                                 cudaStream_t stream) {
    if (!d_formed_beams || !d_scratch_intensity || !d_scratch_valid || !d_pirate_out)
        return;
    if (cfg.num_beams == 0 || cfg.max_beams == 0 || cfg.num_freq == 0 || cfg.seq_per_frb_time_sample == 0)
        return;

    const std::size_t n_frb = cfg.samples_per_data_set / cfg.seq_per_frb_time_sample;
    const std::size_t num_minichunks = n_frb / PIRATE_SAMPLES_PER_MINICHUNK;
    if (n_frb == 0 || num_minichunks == 0)
        return;

    const int n_rfi_chunks = (cfg.rfi_chunk_size > 0)
                                 ? static_cast<int>((cfg.samples_per_data_set + cfg.rfi_chunk_size - 1)
                                                    / cfg.rfi_chunk_size)
                                 : 0;

    // 1. Time decimate voltages -> intensity [tau][f][b] + optional incoherent-beam subtraction
    {
        const dim3 grid1(static_cast<unsigned>(cfg.num_freq), static_cast<unsigned>(n_frb));
        const int block_b = (cfg.num_beams <= 32) ? 32 : 64;
        pirate_decimate_intensity_kernel<<<grid1, block_b, 0, stream>>>(
            d_formed_beams, d_rfi_mask, d_scratch_intensity, d_scratch_valid,
            static_cast<int>(cfg.num_beams), static_cast<int>(cfg.max_beams),
            static_cast<int>(cfg.num_freq), static_cast<int>(cfg.num_pols),
            static_cast<int>(cfg.samples_per_data_set), static_cast<int>(n_frb),
            static_cast<int>(cfg.seq_per_frb_time_sample), static_cast<int>(cfg.rfi_chunk_size),
            n_rfi_chunks, cfg.rfi_mask_fraction_threshold, cfg.enable_incoherent_subtraction);
    }

    // 2. High-pass detrend + robust MAD / stddev quantization -> pirate v2 wire format
    {
        int win = std::max(3, std::min(255, cfg.highpass_window_samples));
        if ((win & 1) == 0)
            win = std::min(255, win + 1);
        const int half_win = win / 2;

        const unsigned beam_tiles =
            static_cast<unsigned>((cfg.num_beams + PIRATE_BEAM_TILE - 1) / PIRATE_BEAM_TILE);
        const dim3 grid2(static_cast<unsigned>(cfg.num_freq), beam_tiles,
                         static_cast<unsigned>(num_minichunks));
        pirate_detrend_and_quantize_kernel<<<grid2, PIRATE_SAMPLES_PER_MINICHUNK, 0, stream>>>(
            d_scratch_intensity, d_scratch_valid, d_pirate_out, static_cast<int>(cfg.num_beams),
            static_cast<int>(cfg.num_freq), static_cast<int>(n_frb),
            cfg.enable_highpass_detrend, half_win, cfg.use_robust_mad_scale, cfg.stddev_cutoff);
    }
}

} // namespace kotekan
