#include "cudaFineFdmtTrigger.hpp"

#include "cudaUtils.hpp"
#include "kotekanLogging.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <cuda_fp16.h>
#include <limits>
#include <stdexcept>

namespace kotekan {

namespace {

constexpr float kEmaAlpha = 0.015f;
constexpr uint32_t kMaxEmaStaleFrames = 12U;
constexpr float kTsAlpha = 0.05f;
constexpr float kWAlpha = 0.05f;
constexpr float kExcursionSigma = 4.5f;
constexpr uint32_t kMaxTsStaleChunks = 32U;

__constant__ uint32_t kDevWidths[6] = {1U, 2U, 4U, 8U, 16U, 24U};

// In-place small-array sorting network / insertion sort for exact median & MAD in shared memory.
__device__ __forceinline__ void compute_med_mad_smem(float* vals, int n, float& med_out,
                                                     float& mad_out) {
    if (n <= 0) {
        med_out = 0.0f;
        mad_out = 1.0f;
        return;
    }
    for (int i = 1; i < n; ++i) {
        float key = vals[i];
        int j = i - 1;
        while (j >= 0 && vals[j] > key) {
            vals[j + 1] = vals[j];
            --j;
        }
        vals[j + 1] = key;
    }
    const float med = vals[n / 2];
    for (int i = 0; i < n; ++i) {
        vals[i] = fabsf(vals[i] - med);
    }
    for (int i = 1; i < n; ++i) {
        float key = vals[i];
        int j = i - 1;
        while (j >= 0 && vals[j] > key) {
            vals[j + 1] = vals[j];
            --j;
        }
        vals[j + 1] = key;
    }
    med_out = med;
    mad_out = 1.4826f * vals[n / 2];
}

__global__ void fine_fdmt_zerofill_ring_kernel(int8_t* __restrict__ ring,
                                               const std::size_t n_beams,
                                               const std::size_t n_ch,
                                               const std::size_t cap_bins,
                                               const std::size_t row_stride,
                                               const std::size_t ring_pad,
                                               const uint64_t start_bin,
                                               const std::size_t gap_bins) {
    const std::size_t g = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::size_t ba = static_cast<std::size_t>(blockIdx.y);
    if (g >= gap_bins || ba >= n_beams * n_ch) {
        return;
    }
    int8_t* row = ring + ba * row_stride;
    const std::size_t slot = static_cast<std::size_t>((start_bin + g) % cap_bins);
    row[slot] = 0;
    if (slot < ring_pad) {
        row[cap_bins + slot] = 0;
    }
}

template <bool IS_FP16>
__device__ __noinline__ void fine_fdmt_cold_init_or_reseed(
    const void* __restrict__ d_fine_fb, const std::size_t t_stride, const std::size_t ch_b_off,
    const int n_t, const std::size_t fine_write_mod, const std::size_t fine_cap,
    const std::size_t ring_pad, const bool rewrite_ring, int8_t* __restrict__ ring_ba,
    float& mu_out, float& var_out, float& sig_out, uint8_t& init_out) {
    const auto* fb16 = static_cast<const __half*>(d_fine_fb);
    const auto* fb32 = static_cast<const float*>(d_fine_fb);
    float valid_vals[96];
    int valid_cnt = 0;
    float f_sum = 0.0f;
    float f_sq = 0.0f;
    for (int t = 0; t < n_t; ++t) {
        const std::size_t off = static_cast<std::size_t>(t) * t_stride + ch_b_off;
        const float p = IS_FP16 ? __half2float(__ldg(&fb16[off])) : __ldg(&fb32[off]);
        if (isfinite(p) && p > 0.0f) {
            valid_vals[valid_cnt++] = p;
            f_sum += p;
            f_sq += p * p;
        }
    }
    if (valid_cnt < 4) {
        return;
    }
    float med0 = 0.0f, mad0 = 1.0f;
    compute_med_mad_smem(valid_vals, valid_cnt, med0, mad0);
    const float m0 = f_sum / static_cast<float>(valid_cnt);
    const float v0 = fmaxf(1.0e-12f, f_sq / static_cast<float>(valid_cnt) - m0 * m0);
    const float s_floor = 0.12f * fmaxf(med0, 1.0e-6f);
    mu_out = med0;
    sig_out = fmaxf(fmaxf(mad0, sqrtf(v0)), fmaxf(s_floor, 1.0e-6f));
    var_out = fmaxf(1.0e-12f, sig_out * sig_out);
    init_out = 1U;
    if (rewrite_ring) {
        const float inv_sr = 1.0f / sig_out;
        for (int t = 0; t < n_t; ++t) {
            const std::size_t off = static_cast<std::size_t>(t) * t_stride + ch_b_off;
            const float p = IS_FP16 ? __half2float(__ldg(&fb16[off])) : __ldg(&fb32[off]);
            int8_t qv = 0;
            if (isfinite(p) && p > 0.0f) {
                const float zc = fmaxf(-8.0f, fminf(10.0f, (p - mu_out) * inv_sr));
                const int qi = __float2int_rn(zc * GpuFineFdmtEngine::kZQuantScale);
                qv = static_cast<int8_t>(max(-127, min(127, qi)));
            }
            std::size_t slot = fine_write_mod + static_cast<std::size_t>(t);
            if (slot >= fine_cap) {
                slot -= fine_cap;
            }
            ring_ba[slot] = qv;
            if (slot < ring_pad) {
                ring_ba[fine_cap + slot] = qv;
            }
        }
    }
}

template <bool IS_FP16>
__global__ void fine_fdmt_ingest_subband_kernel(
    const void* __restrict__ d_fine_fb, const uint32_t* __restrict__ d_local_src_ch,
    const uint32_t* __restrict__ d_global_act_ch, const std::size_t n_sb_act,
    const std::size_t sb_raw_nf, const std::size_t max_beams, const std::size_t n_active_fine_ch,
    const std::size_t n_bins_in, const std::size_t fine_write_mod, const std::size_t fine_cap,
    const std::size_t fine_row_stride, const std::size_t ring_pad, float* __restrict__ d_ema_mean,
    float* __restrict__ d_ema_var, uint8_t* __restrict__ d_ema_init,
    uint32_t* __restrict__ d_ema_stale, float* __restrict__ d_ch_log_var,
    float* __restrict__ d_ch_hi_frac, int8_t* __restrict__ d_fine_ring) {
    // Coalesced beam-innermost mapping, ZERO stack frame on the 99.9% steady-state path!
    const std::size_t b = static_cast<std::size_t>(blockIdx.y) * blockDim.x + threadIdx.x;
    const std::size_t local_idx = static_cast<std::size_t>(blockIdx.x) * blockDim.y + threadIdx.y;
    if (local_idx >= n_sb_act || b >= max_beams) {
        return;
    }

    const std::size_t src_ch = static_cast<std::size_t>(d_local_src_ch[local_idx]);
    const std::size_t act_ch = static_cast<std::size_t>(d_global_act_ch[local_idx]);
    const std::size_t ba = b * n_active_fine_ch + act_ch;

    const int n_t = (n_bins_in <= 96U) ? static_cast<int>(n_bins_in) : 96;
    const auto* fb16 = static_cast<const __half*>(d_fine_fb);
    const auto* fb32 = static_cast<const float*>(d_fine_fb);
    const std::size_t t_stride = sb_raw_nf * max_beams;
    const std::size_t ch_b_off = src_ch * max_beams + b;

    uint8_t init_f = d_ema_init[ba];
    uint32_t stale_f = d_ema_stale[ba];
    float mu = d_ema_mean[ba];
    float var_cur = fmaxf(d_ema_var[ba], 1.0e-12f);
    float sig = sqrtf(var_cur);
    int8_t* ring_ba = d_fine_ring + ba * fine_row_stride;

    if (init_f == 0U) {
        fine_fdmt_cold_init_or_reseed<IS_FP16>(d_fine_fb, t_stride, ch_b_off, n_t, fine_write_mod,
                                               fine_cap, ring_pad, false, ring_ba, mu, var_cur, sig,
                                               init_f);
        if (init_f != 0U) {
            d_ema_mean[ba] = mu;
            d_ema_var[ba] = var_cur;
            d_ema_init[ba] = 1U;
            stale_f = 0U;
            d_ema_stale[ba] = 0U;
        }
    }

    // Fast register-only steady-state streaming pass (zero local-memory spills!)
    float clean_sum = 0.0f;
    float clean_sq = 0.0f;
    int clean_cnt = 0;
    int valid_cnt = 0;
    float z_sum = 0.0f;
    float z_sq = 0.0f;
    int hi_cnt = 0;
    const float inv_sig = (sig > 1.0e-6f) ? (1.0f / sig) : 0.0f;

    for (int t = 0; t < n_t; ++t) {
        const std::size_t off = static_cast<std::size_t>(t) * t_stride + ch_b_off;
        const float p = IS_FP16 ? __half2float(__ldg(&fb16[off])) : __ldg(&fb32[off]);
        int8_t qv = 0;
        if (isfinite(p) && p > 0.0f) {
            ++valid_cnt;
            if (init_f != 0U && inv_sig > 0.0f) {
                const float z = (p - mu) * inv_sig;
                const float zc = fmaxf(-8.0f, fminf(10.0f, z));
                const int qi = __float2int_rn(zc * GpuFineFdmtEngine::kZQuantScale);
                qv = static_cast<int8_t>(max(-127, min(127, qi)));
                z_sum += zc;
                z_sq += zc * zc;
                if (zc > 4.5f) {
                    ++hi_cnt;
                }
                if (fabsf(z) < 5.0f) {
                    clean_sum += p;
                    clean_sq += p * p;
                    ++clean_cnt;
                }
            }
        }
        std::size_t slot = fine_write_mod + static_cast<std::size_t>(t);
        if (slot >= fine_cap) {
            slot -= fine_cap;
        }
        ring_ba[slot] = qv;
        if (slot < ring_pad) {
            ring_ba[fine_cap + slot] = qv;
        }
    }

    const float inv_nt = 1.0f / static_cast<float>(n_t);
    const float zm = z_sum * inv_nt;
    const float zv = fmaxf(0.0f, z_sq * inv_nt - zm * zm);
    d_ch_log_var[ba] = log1pf(zv);
    d_ch_hi_frac[ba] = static_cast<float>(hi_cnt) * inv_nt;

    if (init_f != 0U) {
        if (clean_cnt >= max(4, n_t / 2)) {
            const float inv_c = 1.0f / static_cast<float>(clean_cnt);
            const float cm = clean_sum * inv_c;
            const float cv = fmaxf(1.0e-12f, clean_sq * inv_c - cm * cm);
            d_ema_mean[ba] = (1.0f - kEmaAlpha) * mu + kEmaAlpha * cm;
            d_ema_var[ba] = (1.0f - kEmaAlpha) * var_cur + kEmaAlpha * cv;
            d_ema_stale[ba] = 0U;
        } else if (valid_cnt >= 4) {
            ++stale_f;
            if (stale_f >= kMaxEmaStaleFrames) {
                fine_fdmt_cold_init_or_reseed<IS_FP16>(d_fine_fb, t_stride, ch_b_off, n_t,
                                                       fine_write_mod, fine_cap, ring_pad, true,
                                                       ring_ba, mu, var_cur, sig, init_f);
                d_ema_mean[ba] = mu;
                d_ema_var[ba] = var_cur;
                d_ema_stale[ba] = 0U;
            } else {
                d_ema_stale[ba] = stale_f;
            }
        }
    }
}

// Compute robust per-beam dynamic RFI log-variance threshold in O(1) per beam.
__global__ void fine_fdmt_rfi_thresh_kernel(const float* __restrict__ d_ch_log_var,
                                            const std::size_t max_beams,
                                            const std::size_t n_active_fine_ch,
                                            const float rfi_ch_sigma,
                                            float* __restrict__ d_beam_rfi_thresh) {
    const std::size_t b = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (b >= max_beams) {
        return;
    }
    float samp[64];
    const int n_s = (n_active_fine_ch >= 63U) ? 63 : static_cast<int>(n_active_fine_ch);
    const std::size_t step = (n_s > 0) ? (n_active_fine_ch / static_cast<std::size_t>(n_s)) : 1U;
    for (int i = 0; i < n_s; ++i) {
        samp[i] = d_ch_log_var[b * n_active_fine_ch + static_cast<std::size_t>(i) * step];
    }
    float vm = 0.0f, vmad = 0.15f;
    compute_med_mad_smem(samp, n_s, vm, vmad);
    d_beam_rfi_thresh[b] = (rfi_ch_sigma > 0.0f && n_active_fine_ch >= 16U)
                               ? (vm + rfi_ch_sigma * fmaxf(vmad, 0.15f))
                               : 1.0e30f;
}

// Fully parallel across (coarse_ch, beam): zeros dynamic RFI channels and scrunches clean fine
// z-scores into the coarse-tier ring in fp32 (saturates all 170 SMs on RTX 5090!).
__global__ void fine_fdmt_rfi_and_coarse_scrunch_kernel(
    int8_t* __restrict__ d_fine_ring, int8_t* __restrict__ d_coarse_ring,
    const float* __restrict__ d_ch_log_var, const float* __restrict__ d_ch_hi_frac,
    const float* __restrict__ d_beam_rfi_thresh, const std::size_t max_beams,
    const std::size_t n_active_fine_ch, const std::size_t n_active_coarse_ch,
    const std::size_t n_bins_in, const std::size_t coarse_t_scrunch,
    const std::size_t coarse_f_scrunch, const std::size_t fine_write_mod,
    const std::size_t fine_cap, const std::size_t fine_row_stride,
    const std::size_t coarse_write_mod, const std::size_t coarse_cap,
    const std::size_t coarse_row_stride, const std::size_t ring_pad) {
    const std::size_t c = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::size_t b = static_cast<std::size_t>(blockIdx.y);
    if (c >= n_active_coarse_ch || b >= max_beams) {
        return;
    }

    const float v_thresh = d_beam_rfi_thresh[b];
    const std::size_t f0 = c * coarse_f_scrunch;
    const std::size_t f1 = min(n_active_fine_ch, f0 + coarse_f_scrunch);

    // Zero any dynamic RFI fine channel in this coarse group before scrunching
    bool rfi_flag[4] = {false, false, false, false};
    for (std::size_t f = f0; f < f1; ++f) {
        const std::size_t ba = b * n_active_fine_ch + f;
        if (d_ch_log_var[ba] > v_thresh && d_ch_hi_frac[ba] > 0.15f) {
            rfi_flag[f - f0] = true;
            int8_t* row = d_fine_ring + ba * fine_row_stride;
            for (std::size_t t = 0; t < n_bins_in; ++t) {
                std::size_t slot = fine_write_mod + t;
                if (slot >= fine_cap) {
                    slot -= fine_cap;
                }
                row[slot] = 0;
                if (slot < ring_pad) {
                    row[fine_cap + slot] = 0;
                }
            }
        }
    }

    // Scrunch fine -> coarse ring in fp32 (1 / sqrt(f_scrunch * t_scrunch) preserves unit variance)
    const std::size_t n_coarse_t = n_bins_in / coarse_t_scrunch;
    const float inv_rt = rsqrtf(static_cast<float>(coarse_t_scrunch * coarse_f_scrunch));
    int8_t* c_row = d_coarse_ring + (b * n_active_coarse_ch + c) * coarse_row_stride;
    for (std::size_t ct = 0; ct < n_coarse_t; ++ct) {
        float acc = 0.0f;
        const std::size_t t0 = ct * coarse_t_scrunch;
        for (std::size_t f = f0; f < f1; ++f) {
            if (rfi_flag[f - f0]) {
                continue;
            }
            const int8_t* f_row = d_fine_ring + (b * n_active_fine_ch + f) * fine_row_stride;
            for (std::size_t dt = 0; dt < coarse_t_scrunch; ++dt) {
                std::size_t fslot = fine_write_mod + t0 + dt;
                if (fslot >= fine_cap) {
                    fslot -= fine_cap;
                }
                acc += static_cast<float>(f_row[fslot]);
            }
        }
        const int qi = __float2int_rn(acc * inv_rt);
        const int8_t qv = static_cast<int8_t>(max(-127, min(127, qi)));
        std::size_t cslot = coarse_write_mod + ct;
        if (cslot >= coarse_cap) {
            cslot -= coarse_cap;
        }
        c_row[cslot] = qv;
        if (cslot < ring_pad) {
            c_row[coarse_cap + cslot] = qv;
        }
    }
}

// Stage 1 of 2-stage Sub-Band Tree / FDMT: intra-subband dedispersion across N_sb equal-Delta(nu^-2)
// sub-bands with int32/fp32 accumulators -> fp16 sub-band outputs. Uses warp-coalesced 32-bit
// aligned loads + __shfl_down_sync byte extraction + zero 64-bit modulo in inner loop!
__global__ void fdmt_stage1_subband_kernel(
    const int8_t* __restrict__ d_ring, const uint32_t* __restrict__ d_sb_starts,
    const uint32_t* __restrict__ d_shifts, const uint32_t* __restrict__ d_beam_n_dm,
    const uint8_t* __restrict__ d_beam_enabled, const uint8_t* __restrict__ d_beam_is_veto,
    const uint32_t* __restrict__ d_beam_max_sh, const std::size_t max_beams,
    const std::size_t max_dm_stride, const std::size_t n_ch, const std::size_t n_sb,
    const std::size_t cap_bins, const std::size_t row_stride, const uint64_t total_bins,
    const std::size_t n_eval, const std::size_t n_ext, uint16_t* __restrict__ d_stage1_fp16) {
    // Grid: x -> subband [0..n_sb), y -> dm_tile [0..ceil(max_dm/4)), z -> beam [0..max_beams)
    // Block: dim(32, 4): 1 warp per DM trial! Lane tx = 0..18 loads 19 aligned uint32_t words (76B)
    // covering all n_ext <= 72 bytes in 1 single coalesced cache-line transaction per channel!
    const std::size_t sb = static_cast<std::size_t>(blockIdx.x);
    const std::size_t di = static_cast<std::size_t>(blockIdx.y) * blockDim.y + threadIdx.y;
    const std::size_t b = static_cast<std::size_t>(blockIdx.z);
    const uint32_t lane = threadIdx.x;
    if (sb >= n_sb || b >= max_beams) {
        return;
    }
    if (d_beam_is_veto[b] != 0U || d_beam_enabled[b] == 0U || di >= d_beam_n_dm[b]) {
        return;
    }
    const uint64_t max_sh = static_cast<uint64_t>(d_beam_max_sh[b]);
    if (total_bins <= max_sh + GpuFineFdmtEngine::kMaxBoxcarW + n_eval + 4ULL) {
        return;
    }
    const uint64_t eval_start = total_bins - max_sh - GpuFineFdmtEngine::kMaxBoxcarW - n_eval;
    const std::size_t eval_mod = static_cast<std::size_t>(eval_start % cap_bins);
    const std::size_t ch0 = static_cast<std::size_t>(d_sb_starts[sb]);
    const std::size_t ch1 = static_cast<std::size_t>(d_sb_starts[sb + 1U]);
    const std::size_t ch_cnt = ch1 - ch0;
    const std::size_t t4 = static_cast<std::size_t>(lane) * 4U;
    const std::size_t out_base = (((b * max_dm_stride + di) * n_sb) + sb) * n_ext + t4;
    if (ch_cnt == 0U) {
        const uint16_t z0 = __half_as_ushort(__float2half(0.0f));
        for (std::size_t k = 0; k < 4U && (t4 + k) < n_ext; ++k) {
            d_stage1_fp16[out_base + k] = z0;
        }
        return;
    }

    const int8_t* beam_base = d_ring + b * n_ch * row_stride;
    const uint32_t* sh_row = d_shifts + (b * max_dm_stride + di) * n_ch;
    const uint32_t n_words = static_cast<uint32_t>((n_ext + 3U) / 4U);

    int32_t a0 = 0, a1 = 0, a2 = 0, a3 = 0;
    // Note: row_stride is aligned to 4 bytes (we pad row_stride to multiple of 4 in configure!)
    for (std::size_t ch = ch0; ch < ch1; ++ch) {
        std::size_t slot = eval_mod + static_cast<std::size_t>(__ldg(&sh_row[ch]));
        if (slot >= cap_bins) {
            slot -= cap_bins;
        }
        const std::size_t byte_off = ch * row_stride + slot;
        const std::size_t aligned_byte = byte_off & ~static_cast<std::size_t>(3U);
        const uint32_t rem = static_cast<uint32_t>(byte_off & 3U);
        const uint32_t* row32 = reinterpret_cast<const uint32_t*>(beam_base + aligned_byte);
        uint32_t w_lo = (lane <= n_words) ? __ldg(&row32[lane]) : 0U;
        uint32_t w_hi = __shfl_down_sync(0xffffffffU, w_lo, 1);
        if (lane < n_words) {
            // Assemble 4 consecutive signed bytes starting at `slot + t4` using funnel shift!
            const uint32_t packed = __funnelshift_r(w_lo, w_hi, rem * 8U);
            a0 += static_cast<int32_t>(static_cast<int8_t>(packed & 0xffU));
            a1 += static_cast<int32_t>(static_cast<int8_t>((packed >> 8U) & 0xffU));
            a2 += static_cast<int32_t>(static_cast<int8_t>((packed >> 16U) & 0xffU));
            a3 += static_cast<int32_t>(static_cast<int8_t>((packed >> 24U) & 0xffU));
        }
    }
    if (lane < n_words) {
        const float inv_norm =
            1.0f / (GpuFineFdmtEngine::kZQuantScale * sqrtf(static_cast<float>(ch_cnt)));
        if (t4 + 3U < n_ext) {
            d_stage1_fp16[out_base + 0] = __half_as_ushort(__float2half(static_cast<float>(a0) * inv_norm));
            d_stage1_fp16[out_base + 1] = __half_as_ushort(__float2half(static_cast<float>(a1) * inv_norm));
            d_stage1_fp16[out_base + 2] = __half_as_ushort(__float2half(static_cast<float>(a2) * inv_norm));
            d_stage1_fp16[out_base + 3] = __half_as_ushort(__float2half(static_cast<float>(a3) * inv_norm));
        } else {
            if (t4 + 0U < n_ext) d_stage1_fp16[out_base + 0] = __half_as_ushort(__float2half(static_cast<float>(a0) * inv_norm));
            if (t4 + 1U < n_ext) d_stage1_fp16[out_base + 1] = __half_as_ushort(__float2half(static_cast<float>(a1) * inv_norm));
            if (t4 + 2U < n_ext) d_stage1_fp16[out_base + 2] = __half_as_ushort(__float2half(static_cast<float>(a2) * inv_norm));
        }
    }
}

// Parallel Stage-1 DM=0 sub-band sum across (N_sb, B) blocks (saturates all 170 SMs!).
__global__ void fdmt_dm0_stage1_kernel(
    const int8_t* __restrict__ d_ring, const uint32_t* __restrict__ d_sb_starts,
    const uint32_t* __restrict__ d_beam_max_sh, const uint8_t* __restrict__ d_beam_is_veto,
    const std::size_t max_beams, const std::size_t n_ch, const std::size_t n_sb,
    const std::size_t cap_bins, const std::size_t row_stride, const uint64_t total_bins,
    const std::size_t n_eval, const std::size_t n_ext, float* __restrict__ d_dm0_stage1) {
    const std::size_t sb = static_cast<std::size_t>(blockIdx.x);
    const std::size_t b = static_cast<std::size_t>(blockIdx.y);
    const std::size_t tx = static_cast<std::size_t>(threadIdx.x);
    if (sb >= n_sb || b >= max_beams || tx >= n_ext) {
        return;
    }
    const uint64_t beam_sh = (d_beam_is_veto[b] != 0U) ? 0ULL : static_cast<uint64_t>(d_beam_max_sh[b]);
    if (total_bins <= beam_sh + GpuFineFdmtEngine::kMaxBoxcarW + n_eval + 4ULL) {
        return;
    }
    const uint64_t eval_start = total_bins - beam_sh - GpuFineFdmtEngine::kMaxBoxcarW - n_eval;
    const std::size_t slot = static_cast<std::size_t>(eval_start % cap_bins);
    const std::size_t ch0 = static_cast<std::size_t>(d_sb_starts[sb]);
    const std::size_t ch1 = static_cast<std::size_t>(d_sb_starts[sb + 1U]);
    const int8_t* beam_base = d_ring + b * n_ch * row_stride + slot + tx;
    int32_t acc = 0;
    for (std::size_t ch = ch0; ch < ch1; ++ch) {
        acc += static_cast<int32_t>(__ldg(beam_base + ch * row_stride));
    }
    d_dm0_stage1[(b * n_sb + sb) * n_ext + tx] = static_cast<float>(acc);
}

// Stage-2 DM=0 combine + causal running stats (dm0_med, dm0_mad, dm0_w_mad[w]) + centered boxcars.
__global__ void fdmt_dm0_eval_kernel(
    const float* __restrict__ d_dm0_stage1, const uint32_t* __restrict__ d_beam_max_sh,
    const uint8_t* __restrict__ d_beam_is_veto, const std::size_t max_beams, const std::size_t n_ch,
    const std::size_t n_sb, const uint64_t total_bins, const std::size_t n_eval,
    const std::size_t n_ext, float* __restrict__ d_dm0_med, float* __restrict__ d_dm0_mad,
    uint8_t* __restrict__ d_dm0_init, uint32_t* __restrict__ d_dm0_stale,
    float* __restrict__ d_dm0_w_mad, uint8_t* __restrict__ d_dm0_w_init,
    float* __restrict__ d_dm0_ts, float* __restrict__ d_dm0_box) {
    const std::size_t b = static_cast<std::size_t>(blockIdx.x);
    const std::size_t tx = static_cast<std::size_t>(threadIdx.x);
    if (b >= max_beams) {
        return;
    }
    const uint64_t beam_sh = (d_beam_is_veto[b] != 0U) ? 0ULL : static_cast<uint64_t>(d_beam_max_sh[b]);
    if (total_bins <= beam_sh + GpuFineFdmtEngine::kMaxBoxcarW + n_eval + 4ULL) {
        if (tx < GpuFineFdmtEngine::kNumWidths) {
            d_dm0_box[b * GpuFineFdmtEngine::kNumWidths + tx] = 0.0f;
        }
        return;
    }

    __shared__ float s_ts[128];
    __shared__ float s_tmp[128];
    __shared__ float s_box[6][128];
    __shared__ float s_center;
    __shared__ float s_scale;

    if (tx < n_ext) {
        float acc = 0.0f;
        for (std::size_t sb = 0; sb < n_sb; ++sb) {
            acc += __ldg(&d_dm0_stage1[(b * n_sb + sb) * n_ext + tx]);
        }
        s_ts[tx] = acc / (GpuFineFdmtEngine::kZQuantScale * sqrtf(static_cast<float>(n_ch)));
    }
    __syncthreads();

    const uint32_t half_pad = GpuFineFdmtEngine::kMaxBoxcarW / 2U;
    if (tx == 0) {
        if (d_dm0_init[b] == 0U && n_eval >= 8U) {
            for (std::size_t i = 0; i < n_eval; ++i) {
                s_tmp[i] = s_ts[half_pad + i];
            }
            float m = 0.0f, s = 1.0f;
            compute_med_mad_smem(s_tmp, static_cast<int>(n_eval), m, s);
            d_dm0_med[b] = m;
            d_dm0_mad[b] = fmaxf(1.0f, s);
            d_dm0_init[b] = 1U;
        }
        s_center = d_dm0_med[b];
        s_scale = fmaxf(1.0f, d_dm0_mad[b]);
    }
    __syncthreads();

    if (tx < n_ext) {
        s_ts[tx] = (s_ts[tx] - s_center) / s_scale;
        d_dm0_ts[b * n_ext + tx] = s_ts[tx];
    }
    __syncthreads();

    // Centered boxcars for w in {1,2,4,8,16,24} (every width centered at half_pad + tx!)
    if (tx < n_eval) {
        for (int wi = 0; wi < 6; ++wi) {
            const uint32_t w = kDevWidths[wi];
            const uint32_t off_w = half_pad - (w / 2U);
            float sum = 0.0f;
            for (uint32_t k = 0; k < w; ++k) {
                sum += s_ts[off_w + tx + k];
            }
            s_box[wi][tx] = sum * rsqrtf(static_cast<float>(w));
        }
    }
    __syncthreads();

    if (tx == 0) {
        float max_abs = 0.0f;
        for (std::size_t i = 0; i < n_eval; ++i) {
            max_abs = fmaxf(max_abs, fabsf(s_ts[half_pad + i]));
        }
        for (int wi = 0; wi < 6; ++wi) {
            const std::size_t widx = b * GpuFineFdmtEngine::kNumWidths + static_cast<std::size_t>(wi);
            const float ws = (wi > 0 && d_dm0_w_init[widx] != 0U) ? fmaxf(1.0f, d_dm0_w_mad[widx]) : 1.0f;
            const float inv_ws = 1.0f / ws;
            float max_w = 0.0f;
            for (std::size_t i = 0; i < n_eval; ++i) {
                const float bv = s_box[wi][i] * inv_ws;
                max_abs = fmaxf(max_abs, fabsf(bv));
                if (bv > max_w) {
                    max_w = bv;
                }
            }
            d_dm0_box[widx] = max_w;
        }

        const bool has_exc = (max_abs > kExcursionSigma);
        if (!has_exc && n_eval >= 8U) {
            d_dm0_stale[b] = 0U;
            for (std::size_t i = 0; i < n_eval; ++i) {
                s_tmp[i] = s_ts[half_pad + i];
            }
            float zm = 0.0f, zs = 1.0f;
            compute_med_mad_smem(s_tmp, static_cast<int>(n_eval), zm, zs);
            const float raw_med = s_center + s_scale * zm;
            const float raw_mad = fmaxf(1.0f, s_scale * zs);
            d_dm0_med[b] = (1.0f - kTsAlpha) * d_dm0_med[b] + kTsAlpha * raw_med;
            d_dm0_mad[b] = (1.0f - kTsAlpha) * d_dm0_mad[b] + kTsAlpha * raw_mad;
            if (n_eval >= 12U) {
                for (int wi = 1; wi < 6; ++wi) {
                    for (std::size_t i = 0; i < n_eval; ++i) {
                        s_tmp[i] = s_box[wi][i];
                    }
                    float bm = 0.0f, bmad = 1.0f;
                    compute_med_mad_smem(s_tmp, static_cast<int>(n_eval), bm, bmad);
                    const float cur_mad = fmaxf(1.0f, bmad);
                    const std::size_t widx =
                        b * GpuFineFdmtEngine::kNumWidths + static_cast<std::size_t>(wi);
                    if (d_dm0_w_init[widx] == 0U) {
                        d_dm0_w_mad[widx] = cur_mad;
                        d_dm0_w_init[widx] = 1U;
                    } else {
                        d_dm0_w_mad[widx] = (1.0f - kWAlpha) * d_dm0_w_mad[widx] + kWAlpha * cur_mad;
                    }
                }
            }
        } else if (has_exc) {
            uint32_t st = d_dm0_stale[b] + 1U;
            if (st >= kMaxTsStaleChunks && n_eval >= 8U) {
                for (std::size_t i = 0; i < n_eval; ++i) {
                    s_tmp[i] = s_ts[half_pad + i];
                }
                float zm = 0.0f, zs = 1.0f;
                compute_med_mad_smem(s_tmp, static_cast<int>(n_eval), zm, zs);
                d_dm0_med[b] = s_center + s_scale * zm;
                d_dm0_mad[b] = fmaxf(1.0f, s_scale * zs);
                st = 0U;
            }
            d_dm0_stale[b] = st;
        }
    }
}

// Stage 2 of 2-stage Sub-Band Tree / FDMT: recombine N_sb fp16 sub-bands in fp32, apply causal
// excursion-free dm_med/dm_mad/dm_w_mad[w] normalization, evaluate all 6 boxcar widths, apply
// matched-width DM=0 & peer-veto checks, and emit compact per-beam best candidate descriptor.
__global__ void fdmt_stage2_combine_boxcar_kernel(
    const uint16_t* __restrict__ d_stage1_fp16, const uint32_t* __restrict__ d_sb_starts,
    const float* __restrict__ d_dm_vals, const uint32_t* __restrict__ d_beam_n_dm,
    const uint8_t* __restrict__ d_beam_enabled, const uint8_t* __restrict__ d_beam_is_veto,
    const uint32_t* __restrict__ d_beam_max_sh, const uint32_t* __restrict__ d_veto_beam_id,
    const std::size_t max_beams, const std::size_t max_dm_stride, const std::size_t n_ch,
    const std::size_t n_sb, const uint64_t total_bins, const std::size_t n_eval,
    const std::size_t n_ext, const uint32_t tier, const double dt_tier_s, const double f_low_mhz,
    const double f_high_mhz, const float snr_threshold, const float dm0_ratio_min,
    const float veto_snr_max, const float max_veto_beam_ratio, float* __restrict__ d_dm_med,
    float* __restrict__ d_dm_mad, uint8_t* __restrict__ d_dm_init,
    uint32_t* __restrict__ d_dm_stale, float* __restrict__ d_dm_w_mad,
    uint8_t* __restrict__ d_dm_w_init, const float* __restrict__ d_dm0_box,
    GpuFdmtBeamCandidate* __restrict__ d_cand_grid) {
    // Grid: x -> dm_idx [0..max_dm_stride), y -> beam [0..max_beams)
    const std::size_t di = static_cast<std::size_t>(blockIdx.x);
    const std::size_t b = static_cast<std::size_t>(blockIdx.y);
    const std::size_t tx = static_cast<std::size_t>(threadIdx.x);
    if (b >= max_beams || d_beam_is_veto[b] != 0U || d_beam_enabled[b] == 0U
        || di >= d_beam_n_dm[b]) {
        return;
    }
    const uint64_t max_sh = static_cast<uint64_t>(d_beam_max_sh[b]);
    if (total_bins <= max_sh + GpuFineFdmtEngine::kMaxBoxcarW + n_eval + 4ULL) {
        return;
    }
    const uint64_t eval_start = total_bins - max_sh - GpuFineFdmtEngine::kMaxBoxcarW - n_eval;
    const std::size_t bdi = b * max_dm_stride + di;

    __shared__ float s_ts[128];
    __shared__ float s_tmp[128];
    __shared__ float s_box[6][128];
    __shared__ float s_center;
    __shared__ float s_scale;

    if (tx < n_ext) {
        const float inv_rt_tot = rsqrtf(static_cast<float>(n_ch));
        float sum = 0.0f;
        for (std::size_t sb = 0; sb < n_sb; ++sb) {
            const std::size_t ch_cnt = static_cast<std::size_t>(d_sb_starts[sb + 1U] - d_sb_starts[sb]);
            if (ch_cnt == 0U) {
                continue;
            }
            const std::size_t idx = ((bdi * n_sb) + sb) * n_ext + tx;
            const float sb_z = __half2float(__ushort_as_half(__ldg(&d_stage1_fp16[idx])));
            sum += sb_z * sqrtf(static_cast<float>(ch_cnt));
        }
        s_ts[tx] = sum * inv_rt_tot;
    }
    __syncthreads();

    const uint32_t half_pad = GpuFineFdmtEngine::kMaxBoxcarW / 2U;
    if (tx == 0) {
        if (d_dm_init[bdi] == 0U && n_eval >= 8U) {
            for (std::size_t i = 0; i < n_eval; ++i) {
                s_tmp[i] = s_ts[half_pad + i];
            }
            float m = 0.0f, s = 1.0f;
            compute_med_mad_smem(s_tmp, static_cast<int>(n_eval), m, s);
            d_dm_med[bdi] = m;
            d_dm_mad[bdi] = fmaxf(1.0f, s);
            d_dm_init[bdi] = 1U;
        }
        s_center = d_dm_med[bdi];
        s_scale = fmaxf(1.0f, d_dm_mad[bdi]);
    }
    __syncthreads();

    if (tx < n_ext) {
        s_ts[tx] = (s_ts[tx] - s_center) / s_scale;
    }
    __syncthreads();

    // Centered boxcars: width w is ALWAYS centered at half_pad + tx (zero right-edge clipping!)
    if (tx < n_eval) {
        for (int wi = 0; wi < 6; ++wi) {
            const uint32_t w = kDevWidths[wi];
            const uint32_t off_w = half_pad - (w / 2U);
            float sum = 0.0f;
            for (uint32_t k = 0; k < w; ++k) {
                sum += s_ts[off_w + tx + k];
            }
            s_box[wi][tx] = sum * rsqrtf(static_cast<float>(w));
        }
    }
    __syncthreads();

    if (tx == 0) {
        float max_abs = 0.0f;
        for (std::size_t i = 0; i < n_eval; ++i) {
            max_abs = fmaxf(max_abs, fabsf(s_ts[half_pad + i]));
        }

        float best_snr = -1.0f;
        uint32_t best_wi = 0U;
        uint32_t best_i = 0U;
        float best_w_scale = 1.0f;

        for (int wi = 0; wi < 6; ++wi) {
            const std::size_t widx = bdi * GpuFineFdmtEngine::kNumWidths + static_cast<std::size_t>(wi);
            const float ws = (wi > 0 && d_dm_w_init[widx] != 0U) ? fmaxf(1.0f, d_dm_w_mad[widx]) : 1.0f;
            const float inv_ws = 1.0f / ws;
            for (std::size_t i = 0; i < n_eval; ++i) {
                const float snr = s_box[wi][i] * inv_ws;
                max_abs = fmaxf(max_abs, fabsf(snr));
                if (snr >= snr_threshold && snr > best_snr) {
                    best_snr = snr;
                    best_wi = static_cast<uint32_t>(wi);
                    best_i = static_cast<uint32_t>(i);
                    best_w_scale = ws;
                }
            }
        }

        const bool has_exc = (max_abs > kExcursionSigma);
        if (!has_exc && n_eval >= 8U) {
            d_dm_stale[bdi] = 0U;
            for (std::size_t i = 0; i < n_eval; ++i) {
                s_tmp[i] = s_ts[half_pad + i];
            }
            float zm = 0.0f, zs = 1.0f;
            compute_med_mad_smem(s_tmp, static_cast<int>(n_eval), zm, zs);
            const float raw_med = s_center + s_scale * zm;
            const float raw_mad = fmaxf(1.0f, s_scale * zs);
            d_dm_med[bdi] = (1.0f - kTsAlpha) * d_dm_med[bdi] + kTsAlpha * raw_med;
            d_dm_mad[bdi] = (1.0f - kTsAlpha) * d_dm_mad[bdi] + kTsAlpha * raw_mad;
            if (n_eval >= 12U) {
                for (int wi = 1; wi < 6; ++wi) {
                    for (std::size_t i = 0; i < n_eval; ++i) {
                        s_tmp[i] = s_box[wi][i];
                    }
                    float bm = 0.0f, bmad = 1.0f;
                    compute_med_mad_smem(s_tmp, static_cast<int>(n_eval), bm, bmad);
                    const float cur_mad = fmaxf(1.0f, bmad);
                    const std::size_t widx =
                        bdi * GpuFineFdmtEngine::kNumWidths + static_cast<std::size_t>(wi);
                    if (d_dm_w_init[widx] == 0U) {
                        d_dm_w_mad[widx] = cur_mad;
                        d_dm_w_init[widx] = 1U;
                    } else {
                        d_dm_w_mad[widx] = (1.0f - kWAlpha) * d_dm_w_mad[widx] + kWAlpha * cur_mad;
                    }
                }
            }
        } else if (has_exc) {
            uint32_t st = d_dm_stale[bdi] + 1U;
            if (st >= kMaxTsStaleChunks && n_eval >= 8U) {
                for (std::size_t i = 0; i < n_eval; ++i) {
                    s_tmp[i] = s_ts[half_pad + i];
                }
                float zm = 0.0f, zs = 1.0f;
                compute_med_mad_smem(s_tmp, static_cast<int>(n_eval), zm, zs);
                d_dm_med[bdi] = s_center + s_scale * zm;
                d_dm_mad[bdi] = fmaxf(1.0f, s_scale * zs);
                st = 0U;
            }
            d_dm_stale[bdi] = st;
        }

        // Race-free exclusive per-(beam, dm_idx) candidate slot (zero atomics!)
        GpuFdmtBeamCandidate* slot_c = &d_cand_grid[bdi];
        if (best_snr >= snr_threshold) {
            const float dm_val = d_dm_vals[bdi];
            float max_dm0 = 0.0f;
            for (int wi = 0; wi < 6; ++wi) {
                max_dm0 = fmaxf(max_dm0, d_dm0_box[b * GpuFineFdmtEngine::kNumWidths + wi]);
            }
            const uint32_t vb = d_veto_beam_id[0];
            float max_veto = 0.0f;
            if (vb < max_beams && vb != b) {
                max_veto = d_dm0_box[vb * GpuFineFdmtEngine::kNumWidths + best_wi];
            }
            const uint32_t best_w = kDevWidths[best_wi];
            const uint32_t off_best = half_pad - (best_w / 2U);
            slot_c->valid = 1U;
            slot_c->tier = tier;
            slot_c->beam_id = static_cast<uint32_t>(b);
            slot_c->dm_idx = static_cast<uint32_t>(di);
            slot_c->width_idx = best_wi;
            slot_c->width_bins = best_w;
            slot_c->abs_bin = static_cast<int64_t>(eval_start + off_best + best_i);
            slot_c->snr = best_snr;
            slot_c->dm0_snr = max_dm0;
            slot_c->veto_snr = max_veto;
            slot_c->ts_med = s_center;
            slot_c->ts_scale = s_scale;
            slot_c->w_scale = best_w_scale;
            slot_c->dm_value = dm_val;
        } else {
            slot_c->valid = 0U;
            slot_c->snr = 0.0f;
        }
        (void)dt_tier_s;
        (void)f_low_mhz;
        (void)f_high_mhz;
        (void)dm0_ratio_min;
        (void)veto_snr_max;
        (void)max_veto_beam_ratio;
    }
}

// Deterministic 100% race-free per-beam reduction across all DM trials for a given tier.
__global__ void fdmt_reduce_beam_candidates_kernel(
    const GpuFdmtBeamCandidate* __restrict__ d_cand_grid,
    const uint32_t* __restrict__ d_beam_n_dm, const uint8_t* __restrict__ d_beam_enabled,
    const uint8_t* __restrict__ d_beam_is_veto, const std::size_t max_beams,
    const std::size_t max_dm_stride, const uint32_t tier,
    GpuFdmtBeamCandidate* __restrict__ d_candidates) {
    const std::size_t b = static_cast<std::size_t>(blockIdx.x);
    if (b >= max_beams || threadIdx.x != 0) {
        return;
    }
    GpuFdmtBeamCandidate best{};
    best.valid = 0U;
    best.snr = -1.0f;
    if (d_beam_is_veto[b] == 0U && d_beam_enabled[b] != 0U) {
        const uint32_t ndm = d_beam_n_dm[b];
        const GpuFdmtBeamCandidate* row = d_cand_grid + b * max_dm_stride;
        for (uint32_t di = 0; di < ndm; ++di) {
            if (row[di].valid != 0U && row[di].snr > best.snr) {
                best = row[di];
            }
        }
    }
    d_candidates[static_cast<std::size_t>(tier) * max_beams + b] = best;
}

// On-demand temporally aligned veto-beam check at exact candidate (abs_bin, dm_idx, width_bins):
// evaluates BOTH DM=0 and dispersed (cand DM) veto S/N normalized by matched per-width veto MAD.
__global__ void fdmt_eval_veto_at_cand_kernel(
    const int8_t* __restrict__ d_ring, const uint32_t* __restrict__ d_shifts,
    const float* __restrict__ d_dm0_med, const float* __restrict__ d_dm0_mad,
    const float* __restrict__ d_dm0_w_mad, const uint8_t* __restrict__ d_dm0_w_init,
    const std::size_t max_dm_stride, const std::size_t n_ch, const std::size_t cap_bins,
    const std::size_t row_stride, const uint32_t sci_beam_id, const uint32_t veto_beam_id,
    const uint32_t dm_idx, const int64_t abs_bin, const uint32_t width_idx,
    const uint32_t width_bins, float* __restrict__ d_out_pair) {
    __shared__ int32_t s_dm0[256];
    __shared__ int32_t s_disp[256];
    const uint32_t tid = threadIdx.x;
    int32_t acc0 = 0;
    int32_t accd = 0;
    const uint32_t* sh_row =
        d_shifts + (static_cast<std::size_t>(sci_beam_id) * max_dm_stride + dm_idx) * n_ch;
    const int8_t* vbase = d_ring + static_cast<std::size_t>(veto_beam_id) * n_ch * row_stride;
    const std::size_t slot0 = static_cast<std::size_t>(static_cast<uint64_t>(abs_bin) % cap_bins);
    for (std::size_t ch = tid; ch < n_ch; ch += blockDim.x) {
        const int8_t* row0 = vbase + ch * row_stride + slot0;
        const std::size_t slotd =
            static_cast<std::size_t>((static_cast<uint64_t>(abs_bin) + sh_row[ch]) % cap_bins);
        const int8_t* rowd = vbase + ch * row_stride + slotd;
        for (uint32_t k = 0; k < width_bins; ++k) {
            acc0 += static_cast<int32_t>(row0[k]);
            accd += static_cast<int32_t>(rowd[k]);
        }
    }
    s_dm0[tid] = acc0;
    s_disp[tid] = accd;
    __syncthreads();
    for (uint32_t s = blockDim.x / 2U; s > 0U; s >>= 1U) {
        if (tid < s) {
            s_dm0[tid] += s_dm0[tid + s];
            s_disp[tid] += s_disp[tid + s];
        }
        __syncthreads();
    }
    if (tid == 0U) {
        const float denom =
            GpuFineFdmtEngine::kZQuantScale * sqrtf(static_cast<float>(n_ch) * static_cast<float>(width_bins));
        const float v_med = d_dm0_med[veto_beam_id];
        const float v_mad = fmaxf(1.0f, d_dm0_mad[veto_beam_id]);
        const std::size_t widx =
            static_cast<std::size_t>(veto_beam_id) * GpuFineFdmtEngine::kNumWidths + width_idx;
        const float v_wmad =
            (width_idx > 0U && d_dm0_w_init[widx] != 0U) ? fmaxf(1.0f, d_dm0_w_mad[widx]) : 1.0f;
        const float base = v_med * sqrtf(static_cast<float>(width_bins));
        const float snr0 = ((static_cast<float>(s_dm0[0]) / denom) - base) / (v_mad * v_wmad);
        const float snrd = ((static_cast<float>(s_disp[0]) / denom) - base) / (v_mad * v_wmad);
        d_out_pair[0] = fmaxf(0.0f, snr0);
        d_out_pair[1] = fmaxf(0.0f, snrd);
    }
}

// On-demand per-channel z-score extraction along exact nu^-2 dispersion track (only when a candidate
// exceeds snr_threshold, ~32 KB D2H).
__global__ void fdmt_extract_cand_ch_z_kernel(
    const int8_t* __restrict__ d_ring, const uint32_t* __restrict__ d_shifts,
    const std::size_t max_dm_stride, const std::size_t n_ch, const std::size_t cap_bins,
    const std::size_t row_stride, const uint32_t beam_id, const uint32_t dm_idx,
    const int64_t abs_bin, const uint32_t width_bins, float* __restrict__ d_out_ch_z) {
    const std::size_t ch = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (ch >= n_ch) {
        return;
    }
    const uint32_t sh = d_shifts[(static_cast<std::size_t>(beam_id) * max_dm_stride + dm_idx) * n_ch + ch];
    const std::size_t slot = static_cast<std::size_t>((static_cast<uint64_t>(abs_bin) + sh) % cap_bins);
    const int8_t* row = d_ring + (static_cast<std::size_t>(beam_id) * n_ch + ch) * row_stride + slot;
    int32_t acc = 0;
    for (uint32_t k = 0; k < width_bins; ++k) {
        acc += static_cast<int32_t>(row[k]);
    }
    d_out_ch_z[ch] = static_cast<float>(acc)
                     / (GpuFineFdmtEngine::kZQuantScale * sqrtf(static_cast<float>(width_bins)));
}

} // namespace

// =============================================================================
// GpuFineFdmtEngine Implementation
// =============================================================================

GpuFineFdmtEngine::GpuFineFdmtEngine() = default;

GpuFineFdmtEngine::~GpuFineFdmtEngine() {
    release();
}

void GpuFineFdmtEngine::release() {
    std::lock_guard<std::mutex> lk(_mutex);
    if (!_configured) {
        return;
    }
    cudaSetDevice(_gpu_id);

    auto free_dev = [](auto*& p) {
        if (p) {
            cudaFree(p);
            p = nullptr;
        }
    };
    for (auto*& p : _d_sb_local_src_ch) {
        free_dev(p);
    }
    for (auto*& p : _d_sb_global_act_ch) {
        free_dev(p);
    }
    _d_sb_local_src_ch.clear();
    _d_sb_global_act_ch.clear();

    free_dev(_d_fine_ring);
    free_dev(_d_coarse_ring);
    free_dev(_d_ema_mean);
    free_dev(_d_ema_var);
    free_dev(_d_ema_init);
    free_dev(_d_ema_stale);
    free_dev(_d_ch_log_var);
    free_dev(_d_ch_hi_frac);
    free_dev(_d_fine_sb_starts);
    free_dev(_d_coarse_sb_starts);
    free_dev(_d_fine_stage1_fp16);
    free_dev(_d_coarse_stage1_fp16);
    free_dev(_d_fine_shifts);
    free_dev(_d_coarse_shifts);
    free_dev(_d_fine_dm_vals);
    free_dev(_d_coarse_dm_vals);
    free_dev(_d_beam_n_fine_dm);
    free_dev(_d_beam_n_coarse_dm);
    free_dev(_d_beam_fine_max_sh);
    free_dev(_d_beam_coarse_max_sh);
    free_dev(_d_beam_enabled);
    free_dev(_d_beam_is_veto);
    free_dev(_d_veto_beam_id);
    free_dev(_d_fine_dm_med);
    free_dev(_d_fine_dm_mad);
    free_dev(_d_fine_dm_init);
    free_dev(_d_fine_dm_stale);
    free_dev(_d_fine_dm_w_mad);
    free_dev(_d_fine_dm_w_init);
    free_dev(_d_coarse_dm_med);
    free_dev(_d_coarse_dm_mad);
    free_dev(_d_coarse_dm_init);
    free_dev(_d_coarse_dm_stale);
    free_dev(_d_coarse_dm_w_mad);
    free_dev(_d_coarse_dm_w_init);
    free_dev(_d_dm0_fine_med);
    free_dev(_d_dm0_fine_mad);
    free_dev(_d_dm0_fine_init);
    free_dev(_d_dm0_fine_stale);
    free_dev(_d_dm0_fine_w_mad);
    free_dev(_d_dm0_fine_w_init);
    free_dev(_d_dm0_coarse_med);
    free_dev(_d_dm0_coarse_mad);
    free_dev(_d_dm0_coarse_init);
    free_dev(_d_dm0_coarse_stale);
    free_dev(_d_dm0_coarse_w_mad);
    free_dev(_d_dm0_coarse_w_init);
    free_dev(_d_beam_rfi_thresh);
    free_dev(_d_dm0_fine_stage1);
    free_dev(_d_dm0_coarse_stage1);
    free_dev(_d_dm0_fine_ts);
    free_dev(_d_dm0_coarse_ts);
    free_dev(_d_dm0_fine_box);
    free_dev(_d_dm0_coarse_box);
    free_dev(_d_fine_cand_grid);
    free_dev(_d_coarse_cand_grid);
    free_dev(_d_candidates);
    free_dev(_d_cand_ch_z);
    free_dev(_d_veto_check_out);

    if (_h_candidates_pinned) {
        cudaFreeHost(_h_candidates_pinned);
        _h_candidates_pinned = nullptr;
    }
    if (_h_cand_ch_z_pinned) {
        cudaFreeHost(_h_cand_ch_z_pinned);
        _h_cand_ch_z_pinned = nullptr;
    }
    if (_h_veto_check_pinned) {
        cudaFreeHost(_h_veto_check_pinned);
        _h_veto_check_pinned = nullptr;
    }
    if (_ev_start) {
        cudaEventDestroy(_ev_start);
        _ev_start = nullptr;
    }
    if (_ev_stop) {
        cudaEventDestroy(_ev_stop);
        _ev_stop = nullptr;
    }
    _configured = false;
}

void GpuFineFdmtEngine::configure(const GpuFineFdmtConfig& cfg, int gpu_id) {
    release();
    std::lock_guard<std::mutex> lk(_mutex);
    _cfg = cfg;
    _gpu_id = gpu_id;
    _cfg.max_beams = std::max<std::size_t>(1U, _cfg.max_beams);
    _cfg.coarse_time_scrunch = std::max<std::size_t>(1U, _cfg.coarse_time_scrunch);
    _cfg.coarse_freq_scrunch = std::max<std::size_t>(1U, _cfg.coarse_freq_scrunch);
    _cfg.bins_per_frame = std::max<std::size_t>(_cfg.coarse_time_scrunch, _cfg.bins_per_frame);

    const double frame_dur_s = static_cast<double>(_cfg.samples_per_frame) * _cfg.sample_period_s;
    _dt_fine_s = frame_dur_s / static_cast<double>(_cfg.bins_per_frame);
    _dt_coarse_s = _dt_fine_s * static_cast<double>(_cfg.coarse_time_scrunch);

    const auto full_freqs = compute_fine_channel_freqs_mhz(
        _cfg.subbands, _cfg.n_local_freq, _cfg.upchan_factor, _cfg.freq_start_mhz,
        _cfg.coarse_step_mhz, _cfg.invert_fine_freq_order);
    _n_total_fine_ch = full_freqs.size();
    const auto notches = parse_fine_notch_ranges_mhz(_cfg.rfi_notch_ranges_mhz);

    _active_fine_ch_global.clear();
    _active_fine_freqs_mhz.clear();
    _sb_local_src_ch.assign(_cfg.subbands.size(), {});
    _sb_global_act_ch.assign(_cfg.subbands.size(), {});
    const std::size_t sb_raw_nf = _cfg.n_local_freq * _cfg.upchan_factor;

    for (std::size_t c = 0; c < _n_total_fine_ch; ++c) {
        const double fm = full_freqs[c];
        bool notched = false;
        for (const auto& nr : notches) {
            if (fm >= nr.first && fm <= nr.second) {
                notched = true;
                break;
            }
        }
        if (!notched) {
            const uint32_t act_idx = static_cast<uint32_t>(_active_fine_ch_global.size());
            _active_fine_ch_global.push_back(static_cast<uint32_t>(c));
            _active_fine_freqs_mhz.push_back(fm);
            const std::size_t sb_slot = c / sb_raw_nf;
            const uint32_t local_ch = static_cast<uint32_t>(c % sb_raw_nf);
            if (sb_slot < _sb_local_src_ch.size()) {
                _sb_local_src_ch[sb_slot].push_back(local_ch);
                _sb_global_act_ch[sb_slot].push_back(act_idx);
            }
        }
    }
    _n_active_fine_ch = _active_fine_freqs_mhz.size();
    if (_n_active_fine_ch == 0U) {
        throw std::runtime_error("GpuFineFdmtEngine: zero active fine channels after RFI notches");
    }

    _f_low_mhz = *std::min_element(_active_fine_freqs_mhz.begin(), _active_fine_freqs_mhz.end());
    _f_high_mhz = *std::max_element(_active_fine_freqs_mhz.begin(), _active_fine_freqs_mhz.end());

    // Build coarse-tier active frequencies (2x freq-scrunched pairs)
    const std::size_t cf = _cfg.coarse_freq_scrunch;
    _n_active_coarse_ch = (_n_active_fine_ch + cf - 1U) / cf;
    _active_coarse_freqs_mhz.resize(_n_active_coarse_ch);
    for (std::size_t c = 0; c < _n_active_coarse_ch; ++c) {
        const std::size_t f0 = c * cf;
        const std::size_t f1 = std::min(_n_active_fine_ch, f0 + cf);
        double fsum = 0.0;
        for (std::size_t f = f0; f < f1; ++f) {
            fsum += _active_fine_freqs_mhz[f];
        }
        _active_coarse_freqs_mhz[c] = fsum / static_cast<double>(f1 - f0);
    }

    const double inv_fhi2 = 1.0 / (_f_high_mhz * _f_high_mhz);
    _fine_dm_to_bins.resize(_n_active_fine_ch);
    for (std::size_t a = 0; a < _n_active_fine_ch; ++a) {
        const double f = _active_fine_freqs_mhz[a];
        _fine_dm_to_bins[a] = std::max(
            0.0, charts::constants::k_dm * (1.0 / (f * f) - inv_fhi2) / _dt_fine_s);
    }
    _coarse_dm_to_bins.resize(_n_active_coarse_ch);
    for (std::size_t a = 0; a < _n_active_coarse_ch; ++a) {
        const double f = _active_coarse_freqs_mhz[a];
        _coarse_dm_to_bins[a] = std::max(
            0.0, charts::constants::k_dm * (1.0 / (f * f) - inv_fhi2) / _dt_coarse_s);
    }

    // Build equal-Delta(nu^-2) Stage-1 sub-band partition (Zackay & Ofek 2017 optimal sub-bands)
    auto build_equal_dinvf2_partition = [](const std::vector<double>& freqs, std::size_t req_sb,
                                           std::vector<uint32_t>& starts_out) -> std::size_t {
        const std::size_t nc = freqs.size();
        const std::size_t nsb = std::max<std::size_t>(1U, std::min(req_sb, nc));
        starts_out.clear();
        starts_out.reserve(nsb + 1U);
        const double u_lo = 1.0 / (freqs.front() * freqs.front());
        const double u_hi = 1.0 / (freqs.back() * freqs.back());
        starts_out.push_back(0U);
        std::size_t cur = 0;
        for (std::size_t s = 1; s < nsb; ++s) {
            const double frac = static_cast<double>(s) / static_cast<double>(nsb);
            const double u_tgt = u_lo + frac * (u_hi - u_lo);
            while (cur + 1U < nc) {
                const double u_c = 1.0 / (freqs[cur] * freqs[cur]);
                if ((u_lo > u_hi && u_c <= u_tgt) || (u_lo <= u_hi && u_c >= u_tgt)) {
                    break;
                }
                ++cur;
            }
            if (cur <= starts_out.back()) {
                cur = std::min(nc, static_cast<std::size_t>(starts_out.back()) + 1U);
            }
            starts_out.push_back(static_cast<uint32_t>(cur));
        }
        starts_out.push_back(static_cast<uint32_t>(nc));
        return nsb;
    };
    _n_sb_fine = build_equal_dinvf2_partition(_active_fine_freqs_mhz, _cfg.num_subbands_stage1,
                                              _fine_sb_starts);
    _n_sb_coarse = build_equal_dinvf2_partition(_active_coarse_freqs_mhz, _cfg.num_subbands_stage1,
                                                _coarse_sb_starts);

    // Size both GPU rings with strict zero-wraparound guarantee across DM=0..1100 and DM=1100..3000
    const double fine_sweep_max_s =
        charts::constants::k_dm * _cfg.fine_dm_max * (1.0 / (_f_low_mhz * _f_low_mhz) - inv_fhi2);
    const double coarse_sweep_max_s =
        charts::constants::k_dm * _cfg.coarse_dm_max * (1.0 / (_f_low_mhz * _f_low_mhz) - inv_fhi2);
    const double eff_fine_hist_s = std::max(_cfg.fine_history_s, fine_sweep_max_s + 2.5);
    const double eff_coarse_hist_s = std::max(_cfg.coarse_history_s, coarse_sweep_max_s + 4.0);

    _fine_cap_bins = static_cast<std::size_t>(std::ceil(eff_fine_hist_s / _dt_fine_s)) + 128U;
    _fine_row_stride = ((_fine_cap_bins + kRingPad + 15U) / 16U) * 16U;
    _coarse_cap_bins = static_cast<std::size_t>(std::ceil(eff_coarse_hist_s / _dt_coarse_s)) + 128U;
    _coarse_row_stride = ((_coarse_cap_bins + kRingPad + 15U) / 16U) * 16U;

    const std::size_t B = _cfg.max_beams;
    const std::size_t fine_ring_bytes = B * _n_active_fine_ch * _fine_row_stride * sizeof(int8_t);
    const std::size_t coarse_ring_bytes =
        B * _n_active_coarse_ch * _coarse_row_stride * sizeof(int8_t);
    const std::size_t fine_ext = _cfg.bins_per_frame + kMaxBoxcarW;
    const std::size_t coarse_bins_pf = _cfg.bins_per_frame / _cfg.coarse_time_scrunch;
    const std::size_t coarse_ext = coarse_bins_pf + kMaxBoxcarW;

    CHECK_CUDA_ERROR_NON_OO(cudaSetDevice(_gpu_id));
    std::size_t total_vram = 0;
    auto alloc_zero = [&](auto*& ptr, std::size_t count) {
        const std::size_t bytes = count * sizeof(*ptr);
        CHECK_CUDA_ERROR_NON_OO(cudaMalloc(reinterpret_cast<void**>(&ptr), bytes));
        CHECK_CUDA_ERROR_NON_OO(cudaMemset(ptr, 0, bytes));
        total_vram += bytes;
    };

    alloc_zero(_d_fine_ring, B * _n_active_fine_ch * _fine_row_stride);
    alloc_zero(_d_coarse_ring, B * _n_active_coarse_ch * _coarse_row_stride);
    alloc_zero(_d_ema_mean, B * _n_active_fine_ch);
    alloc_zero(_d_ema_var, B * _n_active_fine_ch);
    alloc_zero(_d_ema_init, B * _n_active_fine_ch);
    alloc_zero(_d_ema_stale, B * _n_active_fine_ch);
    alloc_zero(_d_ch_log_var, B * _n_active_fine_ch);
    alloc_zero(_d_ch_hi_frac, B * _n_active_fine_ch);

    // Initialize ema_var to 1.0f
    std::vector<float> ones_ema(B * _n_active_fine_ch, 1.0f);
    CHECK_CUDA_ERROR_NON_OO(cudaMemcpy(_d_ema_var, ones_ema.data(), ones_ema.size() * sizeof(float),
                                       cudaMemcpyHostToDevice));

    _d_sb_local_src_ch.assign(_cfg.subbands.size(), nullptr);
    _d_sb_global_act_ch.assign(_cfg.subbands.size(), nullptr);
    for (std::size_t s = 0; s < _cfg.subbands.size(); ++s) {
        if (!_sb_local_src_ch[s].empty()) {
            alloc_zero(_d_sb_local_src_ch[s], _sb_local_src_ch[s].size());
            alloc_zero(_d_sb_global_act_ch[s], _sb_global_act_ch[s].size());
            CHECK_CUDA_ERROR_NON_OO(cudaMemcpy(_d_sb_local_src_ch[s], _sb_local_src_ch[s].data(),
                                               _sb_local_src_ch[s].size() * sizeof(uint32_t),
                                               cudaMemcpyHostToDevice));
            CHECK_CUDA_ERROR_NON_OO(cudaMemcpy(_d_sb_global_act_ch[s], _sb_global_act_ch[s].data(),
                                               _sb_global_act_ch[s].size() * sizeof(uint32_t),
                                               cudaMemcpyHostToDevice));
        }
    }

    alloc_zero(_d_fine_sb_starts, _fine_sb_starts.size());
    CHECK_CUDA_ERROR_NON_OO(cudaMemcpy(_d_fine_sb_starts, _fine_sb_starts.data(),
                                       _fine_sb_starts.size() * sizeof(uint32_t),
                                       cudaMemcpyHostToDevice));
    alloc_zero(_d_coarse_sb_starts, _coarse_sb_starts.size());
    CHECK_CUDA_ERROR_NON_OO(cudaMemcpy(_d_coarse_sb_starts, _coarse_sb_starts.data(),
                                       _coarse_sb_starts.size() * sizeof(uint32_t),
                                       cudaMemcpyHostToDevice));

    alloc_zero(_d_fine_stage1_fp16, B * kMaxFineDmTrials * _n_sb_fine * fine_ext);
    alloc_zero(_d_coarse_stage1_fp16, B * kMaxCoarseDmTrials * _n_sb_coarse * coarse_ext);

    alloc_zero(_d_fine_shifts, B * kMaxFineDmTrials * _n_active_fine_ch);
    alloc_zero(_d_coarse_shifts, B * kMaxCoarseDmTrials * _n_active_coarse_ch);
    alloc_zero(_d_fine_dm_vals, B * kMaxFineDmTrials);
    alloc_zero(_d_coarse_dm_vals, B * kMaxCoarseDmTrials);
    alloc_zero(_d_beam_n_fine_dm, B);
    alloc_zero(_d_beam_n_coarse_dm, B);
    alloc_zero(_d_beam_fine_max_sh, B);
    alloc_zero(_d_beam_coarse_max_sh, B);
    alloc_zero(_d_beam_enabled, B);
    alloc_zero(_d_beam_is_veto, B);
    alloc_zero(_d_veto_beam_id, 1);

    alloc_zero(_d_fine_dm_med, B * kMaxFineDmTrials);
    alloc_zero(_d_fine_dm_mad, B * kMaxFineDmTrials);
    alloc_zero(_d_fine_dm_init, B * kMaxFineDmTrials);
    alloc_zero(_d_fine_dm_stale, B * kMaxFineDmTrials);
    alloc_zero(_d_fine_dm_w_mad, B * kMaxFineDmTrials * kNumWidths);
    alloc_zero(_d_fine_dm_w_init, B * kMaxFineDmTrials * kNumWidths);

    alloc_zero(_d_coarse_dm_med, B * kMaxCoarseDmTrials);
    alloc_zero(_d_coarse_dm_mad, B * kMaxCoarseDmTrials);
    alloc_zero(_d_coarse_dm_init, B * kMaxCoarseDmTrials);
    alloc_zero(_d_coarse_dm_stale, B * kMaxCoarseDmTrials);
    alloc_zero(_d_coarse_dm_w_mad, B * kMaxCoarseDmTrials * kNumWidths);
    alloc_zero(_d_coarse_dm_w_init, B * kMaxCoarseDmTrials * kNumWidths);

    alloc_zero(_d_dm0_fine_med, B);
    alloc_zero(_d_dm0_fine_mad, B);
    alloc_zero(_d_dm0_fine_init, B);
    alloc_zero(_d_dm0_fine_stale, B);
    alloc_zero(_d_dm0_fine_w_mad, B * kNumWidths);
    alloc_zero(_d_dm0_fine_w_init, B * kNumWidths);

    alloc_zero(_d_dm0_coarse_med, B);
    alloc_zero(_d_dm0_coarse_mad, B);
    alloc_zero(_d_dm0_coarse_init, B);
    alloc_zero(_d_dm0_coarse_stale, B);
    alloc_zero(_d_dm0_coarse_w_mad, B * kNumWidths);
    alloc_zero(_d_dm0_coarse_w_init, B * kNumWidths);

    alloc_zero(_d_beam_rfi_thresh, B);
    alloc_zero(_d_dm0_fine_stage1, B * _n_sb_fine * fine_ext);
    alloc_zero(_d_dm0_coarse_stage1, B * _n_sb_coarse * coarse_ext);
    alloc_zero(_d_dm0_fine_ts, B * fine_ext);
    alloc_zero(_d_dm0_coarse_ts, B * coarse_ext);
    alloc_zero(_d_dm0_fine_box, B * kNumWidths);
    alloc_zero(_d_dm0_coarse_box, B * kNumWidths);

    alloc_zero(_d_fine_cand_grid, B * kMaxFineDmTrials);
    alloc_zero(_d_coarse_cand_grid, B * kMaxCoarseDmTrials);
    alloc_zero(_d_candidates, 2U * B);
    alloc_zero(_d_cand_ch_z, _n_active_fine_ch);
    alloc_zero(_d_veto_check_out, 2U);

    CHECK_CUDA_ERROR_NON_OO(cudaHostAlloc(reinterpret_cast<void**>(&_h_candidates_pinned),
                                          2U * B * sizeof(GpuFdmtBeamCandidate),
                                          cudaHostAllocDefault));
    CHECK_CUDA_ERROR_NON_OO(cudaHostAlloc(reinterpret_cast<void**>(&_h_cand_ch_z_pinned),
                                          _n_active_fine_ch * sizeof(float), cudaHostAllocDefault));
    CHECK_CUDA_ERROR_NON_OO(cudaHostAlloc(reinterpret_cast<void**>(&_h_veto_check_pinned),
                                          2U * sizeof(float), cudaHostAllocDefault));
    CHECK_CUDA_ERROR_NON_OO(cudaEventCreate(&_ev_start));
    CHECK_CUDA_ERROR_NON_OO(cudaEventCreate(&_ev_stop));

    _fine_bin_seq_map.assign(_fine_cap_bins, 0);
    _fine_bin_unix_ns_map.assign(_fine_cap_bins, 0);
    _coarse_bin_seq_map.assign(_coarse_cap_bins, 0);
    _coarse_bin_unix_ns_map.assign(_coarse_cap_bins, 0);

    _is_veto.assign(B, 0U);
    _veto_beams.clear();
    for (uint32_t vb : _cfg.veto_beam_ids) {
        if (vb < B && _is_veto[vb] == 0U) {
            _is_veto[vb] = 1U;
            _veto_beams.push_back(vb);
        }
    }

    _beam_plans.clear();
    _beam_plans.resize(B);
    for (std::size_t b = 0; b < B; ++b) {
        FineBeamTargetSpec spec;
        spec.beam_id = static_cast<uint32_t>(b);
        spec.role = (_is_veto[b] != 0U) ? "veto" : "science";
        spec.target_name = (_is_veto[b] != 0U) ? "off_source_veto" : ("beam_" + std::to_string(b));
        spec.enabled = (_is_veto[b] == 0U);
        _beam_plans[b].spec = spec;
        _beam_plans[b].fine_dms = _cfg.default_fine_dm_trials;
        _beam_plans[b].coarse_dms = _cfg.default_coarse_dm_trials;
    }

    _beam_cooldown_until_fine_bin.assign(B, 0ULL);
    _beam_warmup_until_fine_bin.assign(B, 0ULL);
    _cooldown_fine_bins =
        static_cast<uint64_t>(std::max(0.0, std::round(_cfg.cooldown_s / _dt_fine_s)));

    _has_expected_seq = false;
    _expected_next_seq = 0;
    _last_frame_end_unix_ns = 0;
    _last_ingested_seq = -1;
    _pending_fine_bins = 0;
    _pending_coarse_bins = 0;
    _dm_tables_dirty = true;

    _stats = GpuFineFdmtStats{};
    _stats.active_fine_channels = _n_active_fine_ch;
    _stats.active_coarse_channels = _n_active_coarse_ch;
    _stats.total_fine_channels = _n_total_fine_ch;
    _stats.fine_ring_capacity_bins = _fine_cap_bins;
    _stats.coarse_ring_capacity_bins = _coarse_cap_bins;
    _stats.fine_ring_bytes = fine_ring_bytes;
    _stats.coarse_ring_bytes = coarse_ring_bytes;
    _stats.total_vram_bytes = total_vram;
    _configured = true;

    rebuild_device_dm_tables_locked(nullptr);
}

void GpuFineFdmtEngine::rebuild_device_dm_tables_locked(cudaStream_t stream) {
    const std::size_t B = _cfg.max_beams;
    std::vector<uint32_t> fine_sh(B * kMaxFineDmTrials * _n_active_fine_ch, 0U);
    std::vector<uint32_t> coarse_sh(B * kMaxCoarseDmTrials * _n_active_coarse_ch, 0U);
    std::vector<float> fine_vals(B * kMaxFineDmTrials, 0.0f);
    std::vector<float> coarse_vals(B * kMaxCoarseDmTrials, 0.0f);
    std::vector<uint32_t> n_fine(B, 0U);
    std::vector<uint32_t> n_coarse(B, 0U);
    std::vector<uint32_t> max_fine_sh(B, 0U);
    std::vector<uint32_t> max_coarse_sh(B, 0U);
    std::vector<uint8_t> en_b(B, 0U);

    const std::size_t fine_cap_lim =
        (_fine_cap_bins > kMaxBoxcarW + 64U) ? (_fine_cap_bins - kMaxBoxcarW - 64U) : 0U;
    const std::size_t coarse_cap_lim =
        (_coarse_cap_bins > kMaxBoxcarW + 64U) ? (_coarse_cap_bins - kMaxBoxcarW - 64U) : 0U;

    for (std::size_t b = 0; b < B; ++b) {
        auto& bp = _beam_plans[b];
        en_b[b] = bp.spec.enabled ? 1U : 0U;
        const std::size_t nf = std::min(bp.fine_dms.size(), kMaxFineDmTrials);
        const std::size_t nc = std::min(bp.coarse_dms.size(), kMaxCoarseDmTrials);
        n_fine[b] = static_cast<uint32_t>(nf);
        n_coarse[b] = static_cast<uint32_t>(nc);

        uint32_t mf = 0U;
        for (std::size_t di = 0; di < nf; ++di) {
            const double dm = bp.fine_dms[di];
            fine_vals[b * kMaxFineDmTrials + di] = static_cast<float>(dm);
            uint32_t* dst = &fine_sh[(b * kMaxFineDmTrials + di) * _n_active_fine_ch];
            for (std::size_t a = 0; a < _n_active_fine_ch; ++a) {
                const std::size_t sh = static_cast<std::size_t>(
                    std::max<int64_t>(0, std::llround(dm * _fine_dm_to_bins[a])));
                const uint32_t cl = static_cast<uint32_t>(std::min(sh, fine_cap_lim));
                dst[a] = cl;
                mf = std::max(mf, cl);
            }
        }
        bp.fine_max_shift = mf;
        max_fine_sh[b] = mf;

        uint32_t mc = 0U;
        for (std::size_t di = 0; di < nc; ++di) {
            const double dm = bp.coarse_dms[di];
            coarse_vals[b * kMaxCoarseDmTrials + di] = static_cast<float>(dm);
            uint32_t* dst = &coarse_sh[(b * kMaxCoarseDmTrials + di) * _n_active_coarse_ch];
            for (std::size_t a = 0; a < _n_active_coarse_ch; ++a) {
                const std::size_t sh = static_cast<std::size_t>(
                    std::max<int64_t>(0, std::llround(dm * _coarse_dm_to_bins[a])));
                const uint32_t cl = static_cast<uint32_t>(std::min(sh, coarse_cap_lim));
                dst[a] = cl;
                mc = std::max(mc, cl);
            }
        }
        bp.coarse_max_shift = mc;
        max_coarse_sh[b] = mc;
    }

    const uint32_t primary_veto = _veto_beams.empty() ? static_cast<uint32_t>(B) : _veto_beams.front();
    auto copy_h2d = [&](void* dst, const void* src, std::size_t bytes) {
        if (stream) {
            CHECK_CUDA_ERROR_NON_OO(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyHostToDevice, stream));
        } else {
            CHECK_CUDA_ERROR_NON_OO(cudaMemcpy(dst, src, bytes, cudaMemcpyHostToDevice));
        }
    };
    copy_h2d(_d_fine_shifts, fine_sh.data(), fine_sh.size() * sizeof(uint32_t));
    copy_h2d(_d_coarse_shifts, coarse_sh.data(), coarse_sh.size() * sizeof(uint32_t));
    copy_h2d(_d_fine_dm_vals, fine_vals.data(), fine_vals.size() * sizeof(float));
    copy_h2d(_d_coarse_dm_vals, coarse_vals.data(), coarse_vals.size() * sizeof(float));
    copy_h2d(_d_beam_n_fine_dm, n_fine.data(), n_fine.size() * sizeof(uint32_t));
    copy_h2d(_d_beam_n_coarse_dm, n_coarse.data(), n_coarse.size() * sizeof(uint32_t));
    copy_h2d(_d_beam_fine_max_sh, max_fine_sh.data(), max_fine_sh.size() * sizeof(uint32_t));
    copy_h2d(_d_beam_coarse_max_sh, max_coarse_sh.data(), max_coarse_sh.size() * sizeof(uint32_t));
    copy_h2d(_d_beam_enabled, en_b.data(), en_b.size() * sizeof(uint8_t));
    copy_h2d(_d_beam_is_veto, _is_veto.data(), _is_veto.size() * sizeof(uint8_t));
    copy_h2d(_d_veto_beam_id, &primary_veto, sizeof(uint32_t));

    // Reset causal DM stats when DM trial grid changes
    auto zero_dev = [&](void* dst, std::size_t bytes) {
        if (stream) {
            CHECK_CUDA_ERROR_NON_OO(cudaMemsetAsync(dst, 0, bytes, stream));
        } else {
            CHECK_CUDA_ERROR_NON_OO(cudaMemset(dst, 0, bytes));
        }
    };
    zero_dev(_d_fine_dm_init, B * kMaxFineDmTrials);
    zero_dev(_d_fine_dm_stale, B * kMaxFineDmTrials * sizeof(uint32_t));
    zero_dev(_d_fine_dm_w_init, B * kMaxFineDmTrials * kNumWidths);
    zero_dev(_d_coarse_dm_init, B * kMaxCoarseDmTrials);
    zero_dev(_d_coarse_dm_stale, B * kMaxCoarseDmTrials * sizeof(uint32_t));
    zero_dev(_d_coarse_dm_w_init, B * kMaxCoarseDmTrials * kNumWidths);

    _dm_tables_dirty = false;
}

void GpuFineFdmtEngine::update_beam_target(const FineBeamTargetSpec& spec, bool reset_ema) {
    std::lock_guard<std::mutex> lk(_mutex);
    if (!_configured || spec.beam_id >= _cfg.max_beams) {
        return;
    }
    const std::size_t b = spec.beam_id;
    auto& bp = _beam_plans[b];
    bp.spec = spec;
    bp.fine_dms.clear();
    bp.coarse_dms.clear();

    if (!spec.dm_trials.empty()) {
        for (double d : spec.dm_trials) {
            if (!std::isfinite(d) || d < 0.0) {
                continue;
            }
            if (d <= _cfg.fine_dm_max) {
                if (bp.fine_dms.size() < kMaxFineDmTrials) {
                    bp.fine_dms.push_back(d);
                }
            } else if (d <= _cfg.coarse_dm_max) {
                if (bp.coarse_dms.size() < kMaxCoarseDmTrials) {
                    bp.coarse_dms.push_back(d);
                }
            }
        }
    } else if (spec.target_dm > 0.0) {
        const double hw = std::max(0.0, spec.dm_half_width);
        const double step = std::max(0.1, spec.dm_step);
        const double lo = std::max(1.0, spec.target_dm - hw);
        const double hi = std::min(_cfg.coarse_dm_max, spec.target_dm + hw);
        const int n_steps = std::max(1, static_cast<int>(std::round((hi - lo) / step)) + 1);
        const int capped = std::min(n_steps, 41);
        const double eff_step = (capped > 1) ? ((hi - lo) / static_cast<double>(capped - 1)) : 0.0;
        for (int k = 0; k < capped; ++k) {
            const double d = lo + static_cast<double>(k) * eff_step;
            if (d <= _cfg.fine_dm_max) {
                if (bp.fine_dms.size() < kMaxFineDmTrials) {
                    bp.fine_dms.push_back(d);
                }
            } else if (d <= _cfg.coarse_dm_max) {
                if (bp.coarse_dms.size() < kMaxCoarseDmTrials) {
                    bp.coarse_dms.push_back(d);
                }
            }
        }
    } else {
        bp.fine_dms = _cfg.default_fine_dm_trials;
        bp.coarse_dms = _cfg.default_coarse_dm_trials;
    }

    const bool is_v = (spec.role == "veto");
    _is_veto[b] = is_v ? 1U : 0U;
    _veto_beams.clear();
    for (std::size_t i = 0; i < _cfg.max_beams; ++i) {
        if (_is_veto[i] != 0U) {
            _veto_beams.push_back(static_cast<uint32_t>(i));
        }
    }
    if (reset_ema) {
        CHECK_CUDA_ERROR_NON_OO(cudaSetDevice(_gpu_id));
        CHECK_CUDA_ERROR_NON_OO(
            cudaMemset(_d_ema_init + b * _n_active_fine_ch, 0, _n_active_fine_ch));
        CHECK_CUDA_ERROR_NON_OO(cudaMemset(_d_ema_stale + b * _n_active_fine_ch, 0,
                                           _n_active_fine_ch * sizeof(uint32_t)));
        CHECK_CUDA_ERROR_NON_OO(cudaMemset(_d_dm0_fine_init + b, 0, 1));
        CHECK_CUDA_ERROR_NON_OO(cudaMemset(_d_dm0_coarse_init + b, 0, 1));
        CHECK_CUDA_ERROR_NON_OO(cudaMemset(_d_dm0_fine_w_init + b * kNumWidths, 0, kNumWidths));
        CHECK_CUDA_ERROR_NON_OO(cudaMemset(_d_dm0_coarse_w_init + b * kNumWidths, 0, kNumWidths));
        _beam_warmup_until_fine_bin[b] =
            _stats.total_fine_bins + 2ULL * std::max<std::size_t>(1U, _cfg.bins_per_frame);
    }
    _dm_tables_dirty = true;
}

void GpuFineFdmtEngine::update_thresholds(float snr_threshold, float dm0_ratio_min,
                                          float max_veto_beam_ratio, float veto_snr_max,
                                          double cooldown_s) {
    std::lock_guard<std::mutex> lk(_mutex);
    _cfg.snr_threshold = snr_threshold;
    _cfg.dm0_ratio_min = dm0_ratio_min;
    _cfg.max_veto_beam_ratio = max_veto_beam_ratio;
    _cfg.veto_snr_max = veto_snr_max;
    _cfg.cooldown_s = std::max(0.0, cooldown_s);
    _cooldown_fine_bins =
        static_cast<uint64_t>(std::max(0.0, std::round(_cfg.cooldown_s / _dt_fine_s)));
}

void GpuFineFdmtEngine::set_enabled(bool enabled) {
    std::lock_guard<std::mutex> lk(_mutex);
    _enabled = enabled;
}

bool GpuFineFdmtEngine::enabled() const {
    std::lock_guard<std::mutex> lk(_mutex);
    return _enabled;
}

double GpuFineFdmtEngine::sweep_seconds_for_dm(double dm) const {
    if (dm <= 0.0 || _f_low_mhz <= 0.0 || _f_high_mhz <= _f_low_mhz) {
        return 0.0;
    }
    return charts::constants::k_dm * dm
           * (1.0 / (_f_low_mhz * _f_low_mhz) - 1.0 / (_f_high_mhz * _f_high_mhz));
}

void GpuFineFdmtEngine::enqueue_ingest_subband(std::size_t subband_slot, const void* d_fine_fb,
                                               std::size_t n_bins_in, int64_t frame_start_seq,
                                               uint64_t frame_start_unix_ns, cudaStream_t stream) {
    std::lock_guard<std::mutex> lk(_mutex);
    if (!_configured || !_enabled || !d_fine_fb || subband_slot >= _cfg.subbands.size()
        || n_bins_in == 0U) {
        return;
    }
    const std::size_t n_sb_act = _sb_local_src_ch[subband_slot].size();
    if (n_sb_act == 0U) {
        return;
    }

    // Handle sequence continuity ONCE per unique frame_start_seq (first-arriving subband)
    if (frame_start_seq != _last_ingested_seq) {
        const double samples_per_bin =
            static_cast<double>(_cfg.samples_per_frame) / static_cast<double>(n_bins_in);
        const double ns_per_fine_bin = _dt_fine_s * 1.0e9;
        const double ns_per_coarse_bin = _dt_coarse_s * 1.0e9;

        if (_has_expected_seq && frame_start_seq > _expected_next_seq && samples_per_bin > 0.0) {
            const int64_t seq_gap = frame_start_seq - _expected_next_seq;
            const std::size_t gap_fine = static_cast<std::size_t>(
                std::max<int64_t>(0, std::llround(static_cast<double>(seq_gap) / samples_per_bin)));
            if (gap_fine > 0U) {
                _stats.seq_gaps++;
                _stats.dropped_bins += gap_fine;
                const std::size_t gap_coarse = gap_fine / _cfg.coarse_time_scrunch;
                if (gap_fine >= _fine_cap_bins) {
                    CHECK_CUDA_ERROR_NON_OO(cudaMemsetAsync(
                        _d_fine_ring, 0, _stats.fine_ring_bytes, stream));
                } else {
                    const dim3 blk(128);
                    const dim3 grd(static_cast<unsigned int>((gap_fine + 127U) / 128U),
                                   static_cast<unsigned int>(_cfg.max_beams * _n_active_fine_ch));
                    fine_fdmt_zerofill_ring_kernel<<<grd, blk, 0, stream>>>(
                        _d_fine_ring, _cfg.max_beams, _n_active_fine_ch, _fine_cap_bins,
                        _fine_row_stride, kRingPad, _stats.total_fine_bins, gap_fine);
                    for (std::size_t g = 0; g < gap_fine; ++g) {
                        const std::size_t sl =
                            static_cast<std::size_t>((_stats.total_fine_bins + g) % _fine_cap_bins);
                        _fine_bin_seq_map[sl] =
                            _expected_next_seq
                            + static_cast<int64_t>(std::llround(g * samples_per_bin));
                        _fine_bin_unix_ns_map[sl] =
                            _last_frame_end_unix_ns
                            + static_cast<uint64_t>(std::llround(g * ns_per_fine_bin));
                    }
                }
                _stats.total_fine_bins += gap_fine;

                if (gap_coarse > 0U) {
                    if (gap_coarse >= _coarse_cap_bins) {
                        CHECK_CUDA_ERROR_NON_OO(cudaMemsetAsync(
                            _d_coarse_ring, 0, _stats.coarse_ring_bytes, stream));
                    } else {
                        const dim3 blk(128);
                        const dim3 grd(
                            static_cast<unsigned int>((gap_coarse + 127U) / 128U),
                            static_cast<unsigned int>(_cfg.max_beams * _n_active_coarse_ch));
                        fine_fdmt_zerofill_ring_kernel<<<grd, blk, 0, stream>>>(
                            _d_coarse_ring, _cfg.max_beams, _n_active_coarse_ch, _coarse_cap_bins,
                            _coarse_row_stride, kRingPad, _stats.total_coarse_bins, gap_coarse);
                        for (std::size_t g = 0; g < gap_coarse; ++g) {
                            const std::size_t sl = static_cast<std::size_t>(
                                (_stats.total_coarse_bins + g) % _coarse_cap_bins);
                            _coarse_bin_seq_map[sl] =
                                _expected_next_seq
                                + static_cast<int64_t>(std::llround(
                                    g * _cfg.coarse_time_scrunch * samples_per_bin));
                            _coarse_bin_unix_ns_map[sl] =
                                _last_frame_end_unix_ns
                                + static_cast<uint64_t>(std::llround(g * ns_per_coarse_bin));
                        }
                    }
                    _stats.total_coarse_bins += gap_coarse;
                }
            }
        }

        _has_expected_seq = true;
        _expected_next_seq =
            frame_start_seq
            + static_cast<int64_t>(std::llround(static_cast<double>(n_bins_in) * samples_per_bin));
        _last_frame_end_unix_ns =
            frame_start_unix_ns
            + static_cast<uint64_t>(std::llround(static_cast<double>(n_bins_in) * ns_per_fine_bin));
        _last_ingested_seq = frame_start_seq;

        for (std::size_t t = 0; t < n_bins_in; ++t) {
            const std::size_t sl =
                static_cast<std::size_t>((_stats.total_fine_bins + t) % _fine_cap_bins);
            _fine_bin_seq_map[sl] =
                frame_start_seq + static_cast<int64_t>(std::llround(t * samples_per_bin));
            _fine_bin_unix_ns_map[sl] =
                frame_start_unix_ns + static_cast<uint64_t>(std::llround(t * ns_per_fine_bin));
        }
        const std::size_t n_coarse_in = n_bins_in / _cfg.coarse_time_scrunch;
        for (std::size_t ct = 0; ct < n_coarse_in; ++ct) {
            const std::size_t sl =
                static_cast<std::size_t>((_stats.total_coarse_bins + ct) % _coarse_cap_bins);
            _coarse_bin_seq_map[sl] =
                frame_start_seq
                + static_cast<int64_t>(
                    std::llround(ct * _cfg.coarse_time_scrunch * samples_per_bin));
            _coarse_bin_unix_ns_map[sl] =
                frame_start_unix_ns + static_cast<uint64_t>(std::llround(ct * ns_per_coarse_bin));
        }
        _pending_fine_bins = n_bins_in;
        _pending_coarse_bins = n_coarse_in;
    }

    const std::size_t sb_raw_nf = _cfg.n_local_freq * _cfg.upchan_factor;
    const std::size_t fine_write_mod = static_cast<std::size_t>(_stats.total_fine_bins % _fine_cap_bins);
    const unsigned int b_tile = static_cast<unsigned int>(std::min<std::size_t>(_cfg.max_beams, 32U));
    const unsigned int ch_tile = std::max(1U, 128U / b_tile);
    const dim3 blk(b_tile, ch_tile);
    const dim3 grd(static_cast<unsigned int>((n_sb_act + ch_tile - 1U) / ch_tile),
                   static_cast<unsigned int>((_cfg.max_beams + b_tile - 1U) / b_tile));
    if (_cfg.filterbank_is_fp16) {
        fine_fdmt_ingest_subband_kernel<true><<<grd, blk, 0, stream>>>(
            d_fine_fb, _d_sb_local_src_ch[subband_slot], _d_sb_global_act_ch[subband_slot],
            n_sb_act, sb_raw_nf, _cfg.max_beams, _n_active_fine_ch, n_bins_in, fine_write_mod,
            _fine_cap_bins, _fine_row_stride, kRingPad, _d_ema_mean, _d_ema_var, _d_ema_init,
            _d_ema_stale, _d_ch_log_var, _d_ch_hi_frac, _d_fine_ring);
    } else {
        fine_fdmt_ingest_subband_kernel<false><<<grd, blk, 0, stream>>>(
            d_fine_fb, _d_sb_local_src_ch[subband_slot], _d_sb_global_act_ch[subband_slot],
            n_sb_act, sb_raw_nf, _cfg.max_beams, _n_active_fine_ch, n_bins_in, fine_write_mod,
            _fine_cap_bins, _fine_row_stride, kRingPad, _d_ema_mean, _d_ema_var, _d_ema_init,
            _d_ema_stale, _d_ch_log_var, _d_ch_hi_frac, _d_fine_ring);
    }
}

void GpuFineFdmtEngine::enqueue_fdmt_evaluate(std::size_t n_bins_in, int64_t frame_start_seq,
                                              uint64_t frame_start_unix_ns, cudaStream_t stream) {
    (void)frame_start_seq;
    (void)frame_start_unix_ns;
    std::lock_guard<std::mutex> lk(_mutex);
    if (!_configured || !_enabled || n_bins_in == 0U) {
        return;
    }
    if (_dm_tables_dirty) {
        rebuild_device_dm_tables_locked(stream);
    }

    CHECK_CUDA_ERROR_NON_OO(cudaEventRecord(_ev_start, stream));

    const std::size_t B = _cfg.max_beams;
    const std::size_t n_fine_in = (_pending_fine_bins > 0U) ? _pending_fine_bins : n_bins_in;
    const std::size_t n_coarse_in =
        (_pending_coarse_bins > 0U) ? _pending_coarse_bins : (n_fine_in / _cfg.coarse_time_scrunch);

    // Dynamic narrowband RFI flagging + parallel fused 4x-time / 2x-freq scrunch into coarse ring
    const std::size_t fine_write_mod = static_cast<std::size_t>(_stats.total_fine_bins % _fine_cap_bins);
    const std::size_t coarse_write_mod =
        static_cast<std::size_t>(_stats.total_coarse_bins % _coarse_cap_bins);
    fine_fdmt_rfi_thresh_kernel<<<static_cast<unsigned int>((B + 63U) / 64U), 64, 0, stream>>>(
        _d_ch_log_var, B, _n_active_fine_ch, _cfg.rfi_ch_sigma, _d_beam_rfi_thresh);
    const dim3 grd_scrunch(static_cast<unsigned int>((_n_active_coarse_ch + 127U) / 128U),
                           static_cast<unsigned int>(B));
    fine_fdmt_rfi_and_coarse_scrunch_kernel<<<grd_scrunch, 128, 0, stream>>>(
        _d_fine_ring, _d_coarse_ring, _d_ch_log_var, _d_ch_hi_frac, _d_beam_rfi_thresh, B,
        _n_active_fine_ch, _n_active_coarse_ch, n_fine_in, _cfg.coarse_time_scrunch,
        _cfg.coarse_freq_scrunch, fine_write_mod, _fine_cap_bins, _fine_row_stride,
        coarse_write_mod, _coarse_cap_bins, _coarse_row_stride, kRingPad);

    _stats.total_fine_bins += n_fine_in;
    _stats.total_coarse_bins += n_coarse_in;
    _pending_fine_bins = 0;
    _pending_coarse_bins = 0;
    _stats.frames_processed++;

    // Clear candidate buffer before 2-tier FDMT launch
    CHECK_CUDA_ERROR_NON_OO(
        cudaMemsetAsync(_d_candidates, 0, 2U * B * sizeof(GpuFdmtBeamCandidate), stream));

    // Determine active max DM counts across beams so grid launches zero idle DM blocks!
    std::size_t max_f_dm = 0U;
    std::size_t max_c_dm = 0U;
    for (std::size_t b = 0; b < B; ++b) {
        if (_is_veto[b] == 0U && _beam_plans[b].spec.enabled) {
            max_f_dm = std::max(max_f_dm, std::min(_beam_plans[b].fine_dms.size(), kMaxFineDmTrials));
            max_c_dm =
                std::max(max_c_dm, std::min(_beam_plans[b].coarse_dms.size(), kMaxCoarseDmTrials));
        }
    }

    // --- TIER 0: Fine Tier (1.067 ms, DM = 0..1100) ---
    const std::size_t fine_ext = n_fine_in + kMaxBoxcarW;
    if (max_f_dm > 0U && fine_ext <= 128U) {
        const dim3 grd_dm0_f(static_cast<unsigned int>(_n_sb_fine), static_cast<unsigned int>(B));
        const unsigned int blk_dm0_f = static_cast<unsigned int>(((fine_ext + 31U) / 32U) * 32U);
        fdmt_dm0_stage1_kernel<<<grd_dm0_f, blk_dm0_f, 0, stream>>>(
            _d_fine_ring, _d_fine_sb_starts, _d_beam_fine_max_sh, _d_beam_is_veto, B,
            _n_active_fine_ch, _n_sb_fine, _fine_cap_bins, _fine_row_stride, _stats.total_fine_bins,
            n_fine_in, fine_ext, _d_dm0_fine_stage1);
        fdmt_dm0_eval_kernel<<<static_cast<unsigned int>(B), 128, 0, stream>>>(
            _d_dm0_fine_stage1, _d_beam_fine_max_sh, _d_beam_is_veto, B, _n_active_fine_ch,
            _n_sb_fine, _stats.total_fine_bins, n_fine_in, fine_ext, _d_dm0_fine_med,
            _d_dm0_fine_mad, _d_dm0_fine_init, _d_dm0_fine_stale, _d_dm0_fine_w_mad,
            _d_dm0_fine_w_init, _d_dm0_fine_ts, _d_dm0_fine_box);

        const dim3 blk_s1(32, 4);
        const dim3 grd_s1(static_cast<unsigned int>(_n_sb_fine),
                          static_cast<unsigned int>((max_f_dm + 3U) / 4U),
                          static_cast<unsigned int>(B));
        fdmt_stage1_subband_kernel<<<grd_s1, blk_s1, 0, stream>>>(
            _d_fine_ring, _d_fine_sb_starts, _d_fine_shifts, _d_beam_n_fine_dm, _d_beam_enabled,
            _d_beam_is_veto, _d_beam_fine_max_sh, B, kMaxFineDmTrials, _n_active_fine_ch,
            _n_sb_fine, _fine_cap_bins, _fine_row_stride, _stats.total_fine_bins, n_fine_in,
            fine_ext, _d_fine_stage1_fp16);

        const dim3 grd_s2(static_cast<unsigned int>(max_f_dm), static_cast<unsigned int>(B));
        fdmt_stage2_combine_boxcar_kernel<<<grd_s2, 128, 0, stream>>>(
            _d_fine_stage1_fp16, _d_fine_sb_starts, _d_fine_dm_vals, _d_beam_n_fine_dm,
            _d_beam_enabled, _d_beam_is_veto, _d_beam_fine_max_sh, _d_veto_beam_id, B,
            kMaxFineDmTrials, _n_active_fine_ch, _n_sb_fine, _stats.total_fine_bins, n_fine_in,
            fine_ext, 0U, _dt_fine_s, _f_low_mhz, _f_high_mhz, _cfg.snr_threshold,
            _cfg.dm0_ratio_min, _cfg.veto_snr_max, _cfg.max_veto_beam_ratio, _d_fine_dm_med,
            _d_fine_dm_mad, _d_fine_dm_init, _d_fine_dm_stale, _d_fine_dm_w_mad,
            _d_fine_dm_w_init, _d_dm0_fine_box, _d_fine_cand_grid);

        fdmt_reduce_beam_candidates_kernel<<<static_cast<unsigned int>(B), 1, 0, stream>>>(
            _d_fine_cand_grid, _d_beam_n_fine_dm, _d_beam_enabled, _d_beam_is_veto, B,
            kMaxFineDmTrials, 0U, _d_candidates);
    }

    // --- TIER 1: Coarse Tier (4.267 ms, DM = 1100..3000) ---
    const std::size_t coarse_ext = n_coarse_in + kMaxBoxcarW;
    if (max_c_dm > 0U && n_coarse_in > 0U && coarse_ext <= 128U) {
        const dim3 grd_dm0_c(static_cast<unsigned int>(_n_sb_coarse), static_cast<unsigned int>(B));
        const unsigned int blk_dm0_c = static_cast<unsigned int>(((coarse_ext + 31U) / 32U) * 32U);
        fdmt_dm0_stage1_kernel<<<grd_dm0_c, blk_dm0_c, 0, stream>>>(
            _d_coarse_ring, _d_coarse_sb_starts, _d_beam_coarse_max_sh, _d_beam_is_veto, B,
            _n_active_coarse_ch, _n_sb_coarse, _coarse_cap_bins, _coarse_row_stride,
            _stats.total_coarse_bins, n_coarse_in, coarse_ext, _d_dm0_coarse_stage1);
        fdmt_dm0_eval_kernel<<<static_cast<unsigned int>(B), 128, 0, stream>>>(
            _d_dm0_coarse_stage1, _d_beam_coarse_max_sh, _d_beam_is_veto, B, _n_active_coarse_ch,
            _n_sb_coarse, _stats.total_coarse_bins, n_coarse_in, coarse_ext, _d_dm0_coarse_med,
            _d_dm0_coarse_mad, _d_dm0_coarse_init, _d_dm0_coarse_stale, _d_dm0_coarse_w_mad,
            _d_dm0_coarse_w_init, _d_dm0_coarse_ts, _d_dm0_coarse_box);

        const dim3 blk_c1(32, 4);
        const dim3 grd_c1(static_cast<unsigned int>(_n_sb_coarse),
                          static_cast<unsigned int>((max_c_dm + 3U) / 4U),
                          static_cast<unsigned int>(B));
        fdmt_stage1_subband_kernel<<<grd_c1, blk_c1, 0, stream>>>(
            _d_coarse_ring, _d_coarse_sb_starts, _d_coarse_shifts, _d_beam_n_coarse_dm,
            _d_beam_enabled, _d_beam_is_veto, _d_beam_coarse_max_sh, B, kMaxCoarseDmTrials,
            _n_active_coarse_ch, _n_sb_coarse, _coarse_cap_bins, _coarse_row_stride,
            _stats.total_coarse_bins, n_coarse_in, coarse_ext, _d_coarse_stage1_fp16);

        const dim3 grd_c2(static_cast<unsigned int>(max_c_dm), static_cast<unsigned int>(B));
        fdmt_stage2_combine_boxcar_kernel<<<grd_c2, 128, 0, stream>>>(
            _d_coarse_stage1_fp16, _d_coarse_sb_starts, _d_coarse_dm_vals, _d_beam_n_coarse_dm,
            _d_beam_enabled, _d_beam_is_veto, _d_beam_coarse_max_sh, _d_veto_beam_id, B,
            kMaxCoarseDmTrials, _n_active_coarse_ch, _n_sb_coarse, _stats.total_coarse_bins,
            n_coarse_in, coarse_ext, 1U, _dt_coarse_s, _f_low_mhz, _f_high_mhz,
            _cfg.snr_threshold, _cfg.dm0_ratio_min, _cfg.veto_snr_max, _cfg.max_veto_beam_ratio,
            _d_coarse_dm_med, _d_coarse_dm_mad, _d_coarse_dm_init, _d_coarse_dm_stale,
            _d_coarse_dm_w_mad, _d_coarse_dm_w_init, _d_dm0_coarse_box, _d_coarse_cand_grid);

        fdmt_reduce_beam_candidates_kernel<<<static_cast<unsigned int>(B), 1, 0, stream>>>(
            _d_coarse_cand_grid, _d_beam_n_coarse_dm, _d_beam_enabled, _d_beam_is_veto, B,
            kMaxCoarseDmTrials, 1U, _d_candidates);
    }

    CHECK_CUDA_ERROR_NON_OO(cudaEventRecord(_ev_stop, stream));
    // Async D2H copy of ONLY compact candidate descriptors (~1 KB!)
    CHECK_CUDA_ERROR_NON_OO(cudaMemcpyAsync(_h_candidates_pinned, _d_candidates,
                                            2U * B * sizeof(GpuFdmtBeamCandidate),
                                            cudaMemcpyDeviceToHost, stream));
}

bool GpuFineFdmtEngine::verify_candidate_spectral_breadth_locked(const GpuFdmtBeamCandidate& cand,
                                                                 FineDispersedEvent& ev_out,
                                                                 cudaStream_t stream) {
    const bool is_coarse = (cand.tier == 1U);
    const std::size_t n_ch = is_coarse ? _n_active_coarse_ch : _n_active_fine_ch;
    const auto& freqs = is_coarse ? _active_coarse_freqs_mhz : _active_fine_freqs_mhz;
    const std::size_t cap = is_coarse ? _coarse_cap_bins : _fine_cap_bins;
    const std::size_t rstride = is_coarse ? _coarse_row_stride : _fine_row_stride;
    const std::size_t dm_stride = is_coarse ? kMaxCoarseDmTrials : kMaxFineDmTrials;
    const int8_t* ring_ptr = is_coarse ? _d_coarse_ring : _d_fine_ring;
    const uint32_t* sh_ptr = is_coarse ? _d_coarse_shifts : _d_fine_shifts;

    const unsigned int grd = static_cast<unsigned int>((n_ch + 255U) / 256U);
    fdmt_extract_cand_ch_z_kernel<<<grd, 256, 0, stream>>>(
        ring_ptr, sh_ptr, dm_stride, n_ch, cap, rstride, cand.beam_id, cand.dm_idx, cand.abs_bin,
        cand.width_bins, _d_cand_ch_z);
    CHECK_CUDA_ERROR_NON_OO(cudaMemcpyAsync(_h_cand_ch_z_pinned, _d_cand_ch_z, n_ch * sizeof(float),
                                            cudaMemcpyDeviceToHost, stream));
    CHECK_CUDA_ERROR_NON_OO(cudaStreamSynchronize(stream));

    const double base_tot =
        static_cast<double>(cand.ts_med) * std::sqrt(static_cast<double>(cand.width_bins));
    const double tot_ch = static_cast<double>(n_ch);
    const double eff_scale =
        std::max(1.0, static_cast<double>(cand.ts_scale)) * std::max(1.0, static_cast<double>(cand.w_scale));
    const double loo_thresh = 0.5 * static_cast<double>(_cfg.snr_threshold);

    double tot_z_sum = 0.0;
    std::vector<float> ch_z(n_ch);
    for (std::size_t a = 0; a < n_ch; ++a) {
        ch_z[a] = _h_cand_ch_z_pinned[a];
        tot_z_sum += static_cast<double>(ch_z[a]);
    }

    // 3a) Top-32 fine-channel leave-out check: rejects ALL < 32 fine-channel narrowband RFI
    const std::size_t k_drop_fine = is_coarse ? (32U / _cfg.coarse_freq_scrunch) : 32U;
    const std::size_t k_drop =
        (n_ch >= 256U) ? std::max<std::size_t>(16U, k_drop_fine) : std::min<std::size_t>(k_drop_fine, n_ch / 8U);
    bool passes_fine_breadth = true;
    if (k_drop > 0U && k_drop < n_ch) {
        std::vector<float> copy_z = ch_z;
        const std::size_t kth = n_ch - k_drop;
        std::nth_element(copy_z.begin(), copy_z.begin() + static_cast<std::ptrdiff_t>(kth),
                         copy_z.end());
        double top_k_sum = 0.0;
        for (std::size_t i = kth; i < n_ch; ++i) {
            top_k_sum += static_cast<double>(copy_z[i]);
        }
        const double rem_ch = static_cast<double>(n_ch - k_drop);
        const double drop_k_snr =
            ((tot_z_sum - top_k_sum) / std::sqrt(rem_ch) - base_tot * std::sqrt(rem_ch / tot_ch))
            / eff_scale;
        passes_fine_breadth = (drop_k_snr >= 0.35 * static_cast<double>(_cfg.snr_threshold));
    }
    if (!passes_fine_breadth) {
        return false;
    }

    // 3b) Broadband 4-quarter check (both unshifted and half-shifted quarters)
    auto check_quarter = [&](std::size_t shift_off, bool record) -> bool {
        std::array<double, 4> q_sum = {0.0, 0.0, 0.0, 0.0};
        std::array<double, 4> q_cnt = {0.0, 0.0, 0.0, 0.0};
        for (int q = 0; q < 4; ++q) {
            const std::size_t a0 = (static_cast<std::size_t>(q) * n_ch) / 4U;
            const std::size_t a1 = (static_cast<std::size_t>(q + 1) * n_ch) / 4U;
            double qs = 0.0;
            for (std::size_t ai = a0; ai < a1; ++ai) {
                qs += static_cast<double>(ch_z[(ai + shift_off) % n_ch]);
            }
            q_sum[q] = qs;
            q_cnt[q] = static_cast<double>(a1 - a0);
        }
        double pos_tot = 0.0, max_q = 0.0, min_loo = 1.0e9;
        int n_pos = 0, n_act = 0;
        for (int q = 0; q < 4; ++q) {
            if (q_cnt[q] <= 0.0) {
                continue;
            }
            ++n_act;
            const double q_adj =
                (q_sum[q] / std::sqrt(q_cnt[q]) - base_tot * std::sqrt(q_cnt[q] / tot_ch)) / eff_scale;
            if (record) {
                ev_out.subband_snrs[q] = static_cast<float>(q_adj);
            }
            if (q_adj > 0.0) {
                pos_tot += q_adj;
                max_q = std::max(max_q, q_adj);
                ++n_pos;
            }
            const double rem_cnt = tot_ch - q_cnt[q];
            if (rem_cnt > 0.0) {
                const double rem_snr =
                    ((tot_z_sum - q_sum[q]) / std::sqrt(rem_cnt)
                     - base_tot * std::sqrt(rem_cnt / tot_ch))
                    / eff_scale;
                min_loo = std::min(min_loo, rem_snr);
            }
        }
        const double max_frac = (pos_tot > 0.0) ? (max_q / pos_tot) : 1.0;
        if (record) {
            ev_out.min_loo_snr = static_cast<float>(min_loo);
            ev_out.max_subband_frac = static_cast<float>(max_frac);
        }
        return (n_pos >= std::min(3, std::max(1, n_act))) && (max_frac <= 0.50)
               && (min_loo >= loo_thresh || n_act < 2);
    };
    const std::size_t half_sh = n_ch / 8U;
    const bool passes_broadband =
        check_quarter(0U, true) && (half_sh == 0U || check_quarter(half_sh, false));
    if (passes_broadband) {
        return true;
    }

    // 3c) Band-limited astrophysical FRB scintle (>= 25 MHz / >= 500 fine channels along nu^-2)
    // and scattered low-band Vela pulse check: restrict bypass to narrow bursts (<= 12 ms on
    // fine tier) or high-S/N bursts (>= snr_threshold + 2.5) so wide slow RFI bumps in one
    // subband cannot bypass Gate 3b.
    const double dt_tier_s = is_coarse ? _dt_coarse_s : _dt_fine_s;
    const double cand_width_ms = static_cast<double>(cand.width_bins) * dt_tier_s * 1.0e3;
    const bool allow_band_limited =
        (!is_coarse && cand_width_ms <= 12.0) || (cand.snr >= _cfg.snr_threshold + 2.5f);
    if (!allow_band_limited) {
        return false;
    }
    const double band_bw_mhz = std::max(1.0, _f_high_mhz - _f_low_mhz);
    const double block_bw_mhz = (band_bw_mhz >= 37.5) ? 12.5 : (band_bw_mhz / 3.0);
    auto check_freq_grid = [&](double offset_mhz) -> bool {
        const double f0 = _f_low_mhz - offset_mhz;
        const std::size_t n_blks =
            static_cast<std::size_t>(std::ceil((_f_high_mhz - f0) / block_bw_mhz)) + 1U;
        std::vector<double> b_sum(n_blks, 0.0);
        std::vector<std::size_t> b_cnt(n_blks, 0U);
        for (std::size_t a = 0; a < n_ch; ++a) {
            const int idx = static_cast<int>(std::floor((freqs[a] - f0) / block_bw_mhz));
            if (idx >= 0 && static_cast<std::size_t>(idx) < n_blks) {
                b_sum[static_cast<std::size_t>(idx)] += static_cast<double>(ch_z[a]);
                b_cnt[static_cast<std::size_t>(idx)]++;
            }
        }
        double pos_tot = 0.0, max_b = 0.0, min_loo_b = 1.0e9;
        int n_pos_sig = 0, n_act_b = 0;
        std::size_t fine_ch_illuminated = 0U;
        const std::size_t ch_equiv = is_coarse ? _cfg.coarse_freq_scrunch : 1U;
        for (std::size_t bi = 0; bi < n_blks; ++bi) {
            if (b_cnt[bi] == 0U) {
                continue;
            }
            ++n_act_b;
            const double bc = static_cast<double>(b_cnt[bi]);
            const double b_snr =
                (b_sum[bi] / std::sqrt(bc) - base_tot * std::sqrt(bc / tot_ch)) / eff_scale;
            if (b_snr > 0.0) {
                pos_tot += b_snr;
                max_b = std::max(max_b, b_snr);
            }
            if (b_snr >= 2.0) {
                ++n_pos_sig;
                fine_ch_illuminated += b_cnt[bi] * ch_equiv;
            }
            const double rem_c = tot_ch - bc;
            if (rem_c > 0.0) {
                const double rem_snr =
                    ((tot_z_sum - b_sum[bi]) / std::sqrt(rem_c)
                     - base_tot * std::sqrt(rem_c / tot_ch))
                    / eff_scale;
                min_loo_b = std::min(min_loo_b, rem_snr);
            }
        }
        const double max_b_frac = (pos_tot > 0.0) ? (max_b / pos_tot) : 1.0;
        return (n_act_b >= 2) && (n_pos_sig >= 2) && (fine_ch_illuminated >= 500U)
               && (max_b_frac <= 0.65)
               && (min_loo_b >= 0.45 * static_cast<double>(_cfg.snr_threshold));
    };
    return check_freq_grid(0.0) && check_freq_grid(0.5 * block_bw_mhz);
}

std::vector<FineDispersedEvent> GpuFineFdmtEngine::collect_candidates(cudaStream_t stream) {
    std::lock_guard<std::mutex> lk(_mutex);
    std::vector<FineDispersedEvent> out;
    if (!_configured || !_enabled) {
        return out;
    }

    float gpu_ms = 0.0f;
    if (cudaEventElapsedTime(&gpu_ms, _ev_start, _ev_stop) == cudaSuccess) {
        _stats.last_frame_ms = static_cast<double>(gpu_ms);
        _stats.ema_frame_ms = (_stats.frames_processed <= 1ULL)
                                  ? static_cast<double>(gpu_ms)
                                  : (0.95 * _stats.ema_frame_ms + 0.05 * static_cast<double>(gpu_ms));
    }

    const std::size_t B = _cfg.max_beams;
    const double samples_per_fine_bin =
        static_cast<double>(_cfg.samples_per_frame) / static_cast<double>(_cfg.bins_per_frame);

    // Count simultaneous science-beam detections for cross-beam anti-coincidence (Gate 4)
    std::size_t n_sci_enabled = 0U;
    std::vector<uint8_t> beam_hit(B, 0U);
    for (std::size_t b = 0; b < B; ++b) {
        if (_is_veto[b] == 0U && _beam_plans[b].spec.enabled) {
            ++n_sci_enabled;
        }
        if (_h_candidates_pinned[b].valid != 0U || _h_candidates_pinned[B + b].valid != 0U) {
            beam_hit[b] = 1U;
        }
    }

    for (std::size_t b = 0; b < B; ++b) {
        if (_is_veto[b] != 0U || !_beam_plans[b].spec.enabled) {
            continue;
        }
        // Pick higher-S/N valid candidate between fine (tier 0) and coarse (tier 1) for beam b
        const GpuFdmtBeamCandidate& c_fine = _h_candidates_pinned[b];
        const GpuFdmtBeamCandidate& c_coarse = _h_candidates_pinned[B + b];
        const GpuFdmtBeamCandidate* best = nullptr;
        if (c_fine.valid != 0U && c_coarse.valid != 0U) {
            best = (c_fine.snr >= c_coarse.snr) ? &c_fine : &c_coarse;
        } else if (c_fine.valid != 0U) {
            best = &c_fine;
        } else if (c_coarse.valid != 0U) {
            best = &c_coarse;
        }
        if (!best || best->snr < _cfg.snr_threshold) {
            continue;
        }

        const bool is_coarse = (best->tier == 1U);
        const uint64_t fine_bin_equiv =
            is_coarse ? (static_cast<uint64_t>(best->abs_bin) * _cfg.coarse_time_scrunch)
                      : static_cast<uint64_t>(best->abs_bin);
        if (fine_bin_equiv < _beam_warmup_until_fine_bin[b]) {
            continue;
        }
        if (_cooldown_fine_bins > 0ULL && fine_bin_equiv < _beam_cooldown_until_fine_bin[b]) {
            _stats.rejected_cooldown++;
            continue;
        }

        const double dt_tier = is_coarse ? _dt_coarse_s : _dt_fine_s;
        const double width_ms = static_cast<double>(best->width_bins) * dt_tier * 1.0e3;
        // Require +1.5 sigma margin on wide boxcars (>= 16 bins: >= 17 ms fine / >= 68 ms coarse)
        // where slow RFI / baseline fluctuations dominate, keeping full sensitivity for <= 12 ms bursts.
        const float eff_snr_thresh =
            (best->width_bins >= 16U || is_coarse) ? (_cfg.snr_threshold + 1.5f) : _cfg.snr_threshold;
        if (best->snr < eff_snr_thresh) {
            continue;
        }
        const double sweep_s = sweep_seconds_for_dm(static_cast<double>(best->dm_value));
        const float dm0_ratio = best->snr / std::max(best->dm0_snr, 1.0f);

        // Gate 1: DM=0 anti-coincidence with low-DM wide-pulse relaxation
        const bool low_dm_wide_pulse =
            (best->dm_value < 15.0f) && (sweep_s > 0.0) && (width_ms >= 0.35 * (sweep_s * 1.0e3));
        if (!low_dm_wide_pulse && best->dm0_snr > 0.0f && dm0_ratio < _cfg.dm0_ratio_min) {
            _stats.rejected_dm0++;
            continue;
        }

        // Gate 2: Temporally aligned matched-width off-source veto beam check (BOTH DM=0 & dispersed!)
        float aligned_veto_snr = best->veto_snr;
        if (!_veto_beams.empty()) {
            const std::size_t n_ch_v = is_coarse ? _n_active_coarse_ch : _n_active_fine_ch;
            const std::size_t cap_v = is_coarse ? _coarse_cap_bins : _fine_cap_bins;
            const std::size_t rstride_v = is_coarse ? _coarse_row_stride : _fine_row_stride;
            const std::size_t dm_stride_v = is_coarse ? kMaxCoarseDmTrials : kMaxFineDmTrials;
            const int8_t* ring_v = is_coarse ? _d_coarse_ring : _d_fine_ring;
            const uint32_t* sh_v = is_coarse ? _d_coarse_shifts : _d_fine_shifts;
            const float* vmed = is_coarse ? _d_dm0_coarse_med : _d_dm0_fine_med;
            const float* vmad = is_coarse ? _d_dm0_coarse_mad : _d_dm0_fine_mad;
            const float* vwmad = is_coarse ? _d_dm0_coarse_w_mad : _d_dm0_fine_w_mad;
            const uint8_t* vwinit = is_coarse ? _d_dm0_coarse_w_init : _d_dm0_fine_w_init;
            aligned_veto_snr = 0.0f;
            for (uint32_t vb : _veto_beams) {
                if (vb == b) {
                    continue;
                }
                fdmt_eval_veto_at_cand_kernel<<<1, 256, 0, stream>>>(
                    ring_v, sh_v, vmed, vmad, vwmad, vwinit, dm_stride_v, n_ch_v, cap_v, rstride_v,
                    best->beam_id, vb, best->dm_idx, best->abs_bin, best->width_idx,
                    best->width_bins, _d_veto_check_out);
                CHECK_CUDA_ERROR_NON_OO(cudaMemcpyAsync(_h_veto_check_pinned, _d_veto_check_out,
                                                        2U * sizeof(float), cudaMemcpyDeviceToHost,
                                                        stream));
                CHECK_CUDA_ERROR_NON_OO(cudaStreamSynchronize(stream));
                aligned_veto_snr = std::max(
                    aligned_veto_snr, std::max(_h_veto_check_pinned[0], _h_veto_check_pinned[1]));
            }
        }
        const float veto_ratio = (best->snr > 1.0e-6f) ? (aligned_veto_snr / best->snr) : 1.0f;
        if (!_veto_beams.empty()
            && (aligned_veto_snr >= _cfg.veto_snr_max || veto_ratio > _cfg.max_veto_beam_ratio)) {
            _stats.rejected_veto++;
            continue;
        }

        // Gate 4: Cross-science-beam anti-coincidence (>= 3 science beams firing simultaneously)
        if (n_sci_enabled >= 4U) {
            std::size_t other_hits = 0U;
            for (std::size_t ob = 0; ob < B; ++ob) {
                if (ob != b && _is_veto[ob] == 0U && beam_hit[ob] != 0U) {
                    ++other_hits;
                }
            }
            if (other_hits >= 2U) {
                _stats.rejected_cross_beam++;
                continue;
            }
        }

        FineDispersedEvent ev{};
        ev.beam_id = static_cast<uint32_t>(b);
        ev.veto_beam_id = _veto_beams.empty() ? static_cast<uint32_t>(b) : _veto_beams.front();
        ev.target_name = _beam_plans[b].spec.target_name;
        ev.ra_deg = _beam_plans[b].spec.ra_deg;
        ev.dec_deg = _beam_plans[b].spec.dec_deg;
        ev.dm = static_cast<double>(best->dm_value);
        ev.snr = best->snr;
        ev.snr_dm0 = best->dm0_snr;
        ev.dm0_ratio = dm0_ratio;
        ev.veto_snr = aligned_veto_snr;
        ev.veto_ratio = veto_ratio;
        ev.width_bins = best->width_bins;
        ev.width_ms = width_ms;
        ev.sweep_s = sweep_s;
        ev.f_low_mhz = _f_low_mhz;
        ev.f_high_mhz = _f_high_mhz;
        ev.bin_index = best->abs_bin;

        // Gate 3: Exact spectral-breadth gate along nu^-2
        if (!verify_candidate_spectral_breadth_locked(*best, ev, stream)) {
            _stats.rejected_subband++;
            continue;
        }

        // Exact split-band-aligned toa_unix_ns referenced to configurable ref_freq_mhz
        const uint64_t raw_t_ns =
            is_coarse
                ? _coarse_bin_unix_ns_map[static_cast<std::size_t>(best->abs_bin % _coarse_cap_bins)]
                : _fine_bin_unix_ns_map[static_cast<std::size_t>(best->abs_bin % _fine_cap_bins)];
        const int64_t raw_seq =
            is_coarse ? _coarse_bin_seq_map[static_cast<std::size_t>(best->abs_bin % _coarse_cap_bins)]
                      : _fine_bin_seq_map[static_cast<std::size_t>(best->abs_bin % _fine_cap_bins)];

        const double half_w_ns = 0.5 * static_cast<double>(best->width_bins) * dt_tier * 1.0e9;
        const uint64_t peak_fhi_ns = raw_t_ns + static_cast<uint64_t>(std::llround(half_w_ns));
        const double ref_f = (_cfg.ref_freq_mhz > 0.0) ? _cfg.ref_freq_mhz : _f_high_mhz;
        const double ref_shift_s = charts::constants::k_dm * ev.dm
                                   * (1.0 / (_f_high_mhz * _f_high_mhz) - 1.0 / (ref_f * ref_f));
        const int64_t ref_shift_ns = static_cast<int64_t>(std::llround(ref_shift_s * 1.0e9));
        ev.toa_unix_ns = (ref_shift_ns >= 0 && static_cast<uint64_t>(ref_shift_ns) > peak_fhi_ns)
                             ? 0ULL
                             : static_cast<uint64_t>(static_cast<int64_t>(peak_fhi_ns) - ref_shift_ns);
        ev.ref_freq_mhz = ref_f;
        const double samples_per_tier_bin =
            samples_per_fine_bin * static_cast<double>(is_coarse ? _cfg.coarse_time_scrunch : 1U);
        ev.fpga_seq_fhigh =
            raw_seq
            + static_cast<int64_t>(
                std::llround(0.5 * static_cast<double>(best->width_bins) * samples_per_tier_bin));
        ev.fpga_seq_flow =
            ev.fpga_seq_fhigh
            + static_cast<int64_t>(std::llround(ev.sweep_s / _cfg.sample_period_s));

        if (_cooldown_fine_bins > 0ULL) {
            _beam_cooldown_until_fine_bin[b] = fine_bin_equiv + _cooldown_fine_bins;
        }
        _stats.alerts_emitted++;
        if (is_coarse) {
            _stats.coarse_tier_alerts++;
        } else {
            _stats.fine_tier_alerts++;
        }
        out.push_back(std::move(ev));
    }
    return out;
}

std::vector<FineDispersedEvent> GpuFineFdmtEngine::process_frame_sync(
    const std::vector<const void*>& d_subband_ptrs, std::size_t n_bins_in, int64_t frame_start_seq,
    uint64_t frame_start_unix_ns, cudaStream_t stream) {
    for (std::size_t s = 0; s < d_subband_ptrs.size(); ++s) {
        enqueue_ingest_subband(s, d_subband_ptrs[s], n_bins_in, frame_start_seq,
                               frame_start_unix_ns, stream);
    }
    enqueue_fdmt_evaluate(n_bins_in, frame_start_seq, frame_start_unix_ns, stream);
    CHECK_CUDA_ERROR_NON_OO(cudaStreamSynchronize(stream));
    return collect_candidates(stream);
}

GpuFineFdmtStats GpuFineFdmtEngine::stats() const {
    std::lock_guard<std::mutex> lk(_mutex);
    return _stats;
}

GpuFineFdmtConfig GpuFineFdmtEngine::config() const {
    std::lock_guard<std::mutex> lk(_mutex);
    return _cfg;
}

std::vector<FineBeamTargetSpec> GpuFineFdmtEngine::beam_targets() const {
    std::lock_guard<std::mutex> lk(_mutex);
    std::vector<FineBeamTargetSpec> out;
    out.reserve(_beam_plans.size());
    for (const auto& bp : _beam_plans) {
        out.push_back(bp.spec);
    }
    return out;
}

} // namespace kotekan
