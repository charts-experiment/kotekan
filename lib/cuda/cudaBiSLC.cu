#include "cudaBiSLC.hpp"
#include "cudaUtils.hpp"

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cuda_runtime.h>
#include <stdexcept>
#include <vector>

namespace kotekan {

void compute_beam_coupling_and_inverses(
    float2* M_out,
    float2* A_out,
    const DirectBeamTarget* targets,
    const std::vector<double>& frequencies_hz,
    const float3* antenna_positions,
    const std::uint8_t* antenna_mask,
    std::size_t num_beams,
    std::size_t n_freq,
    std::size_t n_elem,
    std::size_t n_active,
    float diag_loading,
    const float* norm_taper,
    std::uint64_t beam_calibration_mask) {

    if (num_beams == 0 || n_freq == 0 || n_elem == 0) return;

    const std::size_t B = std::min(num_beams, MAX_BISLC_BEAMS);
    double diag_pow = static_cast<double>(n_active);
    if (norm_taper != nullptr) {
        double sum_t = 0.0;
        for (std::size_t a = 0; a < n_elem; ++a) {
            const float t_a = norm_taper[a];
            if (t_a > 0.0f) {
                sum_t += static_cast<double>(t_a);
            }
        }
        diag_pow = sum_t;
    }
    const double inv_diag = (diag_pow > 0.0) ? (1.0 / diag_pow) : 0.0;
    constexpr double TWO_PI = charts::constants::two_pi;
    constexpr double C = charts::constants::speed_of_light_m_per_s;

    std::vector<double2> A_local(B * B);
    std::vector<float2> M_local(B * B);

    for (std::size_t f = 0; f < n_freq; ++f) {
        const double k = TWO_PI * frequencies_hz[f] / C;

        for (std::size_t i = 0; i < B; ++i) {
            A_local[i * B + i] = make_double2(1.0, 0.0);
            const bool cal_i = (i >= 64) || (((beam_calibration_mask >> i) & 1ULL) != 0ULL);
            for (std::size_t j = i + 1; j < B; ++j) {
                const bool cal_j = (j >= 64) || (((beam_calibration_mask >> j) & 1ULL) != 0ULL);
                if (!cal_i || !cal_j) {
                    A_local[i * B + j] = make_double2(0.0, 0.0);
                    A_local[j * B + i] = make_double2(0.0, 0.0);
                    continue;
                }

                // Phase sign matching DirectBeamformer response to source j steered at i: s_i - s_j.
                // A is Hermitian: A_{j, i} = conj(A_{i, j}).
                const double dl =
                    static_cast<double>(targets[i].direction.x) - static_cast<double>(targets[j].direction.x);
                const double dm =
                    static_cast<double>(targets[i].direction.y) - static_cast<double>(targets[j].direction.y);
                const double dn =
                    static_cast<double>(targets[i].direction.z) - static_cast<double>(targets[j].direction.z);

                double sum_r = 0.0;
                double sum_i = 0.0;

                for (std::size_t a = 0; a < n_elem; ++a) {
                    double w_t = 1.0;
                    if (norm_taper != nullptr) {
                        const float t_a = norm_taper[a];
                        if (t_a <= 0.0f) continue;
                        w_t = static_cast<double>(t_a);
                    } else if (antenna_mask != nullptr && antenna_mask[a] == 0) {
                        continue;
                    }

                    const float3 pos = antenna_positions[a];
                    const double delay_m = static_cast<double>(pos.x) * dl +
                                           static_cast<double>(pos.y) * dm +
                                           static_cast<double>(pos.z) * dn;
                    const double phase = k * delay_m;
                    sum_r += w_t * std::cos(phase);
                    sum_i += w_t * std::sin(phase);
                }

                const double ar = sum_r * inv_diag;
                const double ai = sum_i * inv_diag;
                A_local[i * B + j] = make_double2(ar, ai);
                A_local[j * B + i] = make_double2(ar, -ai);
            }
        }

        invert_complex_matrix(A_local.data(), M_local.data(), B, diag_loading,
                              beam_calibration_mask);

        const std::size_t f_offset = f * B * B;
        for (std::size_t idx = 0; idx < B * B; ++idx) {
            M_out[f_offset + idx] = M_local[idx];
            if (A_out != nullptr) {
                A_out[f_offset + idx] =
                    make_float2(static_cast<float>(A_local[idx].x), static_cast<float>(A_local[idx].y));
            }
        }
    }
}

namespace {

// ============================================================================
// GPU Kernel 1: Hermitian FP64 A(f) Assembly & FP64 Gauss-Jordan Inversion
// ============================================================================
template <int MAX_B>
__global__ void __launch_bounds__(256)
compute_and_invert_bislc_matrices_kernel(
    float2* __restrict__ d_M,
    float2* __restrict__ d_A,
    const DirectDirection3D* __restrict__ d_dirs,
    const double* __restrict__ d_wavenumbers,
    const float3* __restrict__ d_positions,
    const std::uint8_t* __restrict__ d_mask,
    const float* __restrict__ d_norm_taper,
    const std::size_t B,
    const std::size_t n_freq,
    const std::size_t n_elem,
    const float diag_loading,
    const std::uint64_t beam_calibration_mask) {

    const std::size_t f = blockIdx.x;
    if (f >= n_freq || B == 0 || B > MAX_B) return;

    const unsigned int tid = threadIdx.x;
    const double k = __ldg(&d_wavenumbers[f]);

    __shared__ double2 s_aug[MAX_B][2 * MAX_B];
    __shared__ double2 s_factors[MAX_B];
    __shared__ double s_diag_pow;

    if (tid == 0) {
        if (d_norm_taper != nullptr) {
            double diag_sum = 0.0;
            for (std::size_t a = 0; a < n_elem; ++a) {
                const float t_a = __ldg(&d_norm_taper[a]);
                if (t_a > 0.0f) {
                    diag_sum += static_cast<double>(t_a);
                }
            }
            s_diag_pow = diag_sum;
        } else {
            unsigned int cnt = 0;
            for (std::size_t a = 0; a < n_elem; ++a) {
                if (d_mask == nullptr || __ldg(&d_mask[a]) != 0) {
                    cnt++;
                }
            }
            s_diag_pow = static_cast<double>(cnt);
        }
    }
    __syncthreads();

    const double inv_diag = (s_diag_pow > 0.0) ? (1.0 / s_diag_pow) : 0.0;
    const double eps = static_cast<double>(diag_loading);
    const std::size_t total_pairs = B * B;

    // Step 1: Compute upper triangle (i <= j) in FP64 and mirror conjugate to lower triangle.
    for (std::size_t idx = tid; idx < total_pairs; idx += blockDim.x) {
        const std::size_t i = idx / B;
        const std::size_t j = idx % B;
        s_aug[i][B + j] = (i == j) ? make_double2(1.0, 0.0) : make_double2(0.0, 0.0);
        if (i > j) {
            continue;
        }

        const bool cal_i = (i >= 64) || (((beam_calibration_mask >> i) & 1ULL) != 0ULL);
        const bool cal_j = (j >= 64) || (((beam_calibration_mask >> j) & 1ULL) != 0ULL);

        if (i == j) {
            const double2 a_val = make_double2(1.0, 0.0);
            if (d_A != nullptr) {
                d_A[f * total_pairs + idx] = make_float2(1.0f, 0.0f);
            }
            s_aug[i][i] = cal_i ? make_double2(1.0 + eps, 0.0) : a_val;
            continue;
        }

        double2 a_val = make_double2(0.0, 0.0);
        if (cal_i && cal_j) {
            const DirectDirection3D di = d_dirs[i];
            const DirectDirection3D dj = d_dirs[j];
            const double dl = static_cast<double>(di.x) - static_cast<double>(dj.x);
            const double dm = static_cast<double>(di.y) - static_cast<double>(dj.y);
            const double dn = static_cast<double>(di.z) - static_cast<double>(dj.z);

            double sum_r = 0.0;
            double sum_i = 0.0;
            for (std::size_t a = 0; a < n_elem; ++a) {
                double w_t = 1.0;
                if (d_norm_taper != nullptr) {
                    const float t_a = __ldg(&d_norm_taper[a]);
                    if (t_a <= 0.0f) continue;
                    w_t = static_cast<double>(t_a);
                } else if (d_mask != nullptr && __ldg(&d_mask[a]) == 0) {
                    continue;
                }
                const float3 pos = d_positions[a];
                const double delay_m = static_cast<double>(pos.x) * dl +
                                       static_cast<double>(pos.y) * dm +
                                       static_cast<double>(pos.z) * dn;
                const double phase = k * delay_m;
                double s, c;
                sincos(phase, &s, &c);
                sum_r = fma(w_t, c, sum_r);
                sum_i = fma(w_t, s, sum_i);
            }
            a_val = make_double2(sum_r * inv_diag, sum_i * inv_diag);
        }

        const double2 a_conj = make_double2(a_val.x, -a_val.y);
        s_aug[i][j] = a_val;
        s_aug[j][i] = a_conj;
        if (d_A != nullptr) {
            d_A[f * total_pairs + i * B + j] =
                make_float2(static_cast<float>(a_val.x), static_cast<float>(a_val.y));
            d_A[f * total_pairs + j * B + i] =
                make_float2(static_cast<float>(a_conj.x), static_cast<float>(a_conj.y));
        }
    }
    __syncthreads();

    // Step 2: Parallel FP64 Gauss-Jordan elimination with partial pivoting in shared memory.
    __shared__ std::size_t s_pivot_row;
    __shared__ double2 s_pivot_val;
    __shared__ bool s_singular;

    if (tid == 0) s_singular = false;
    __syncthreads();

    for (std::size_t col = 0; col < B; ++col) {
        if (tid == 0) {
            std::size_t best_r = col;
            double max_norm = s_aug[col][col].x * s_aug[col][col].x +
                              s_aug[col][col].y * s_aug[col][col].y;
            for (std::size_t r = col + 1; r < B; ++r) {
                const double2 v = s_aug[r][col];
                const double n_sq = v.x * v.x + v.y * v.y;
                if (n_sq > max_norm) {
                    max_norm = n_sq;
                    best_r = r;
                }
            }
            s_pivot_row = best_r;
            const double scale = 1.0 + fabs(eps);
            const double tol = fmax(1.0e-12, static_cast<double>(B) * DBL_EPSILON) * scale;
            if (!(max_norm > tol * tol)) {
                s_singular = true;
            }
        }
        __syncthreads();

        if (s_singular) break;

        if (s_pivot_row != col && tid < 2 * B) {
            const double2 tmp = s_aug[col][tid];
            s_aug[col][tid] = s_aug[s_pivot_row][tid];
            s_aug[s_pivot_row][tid] = tmp;
        }
        __syncthreads();

        if (tid == 0) {
            s_pivot_val = s_aug[col][col];
        }
        __syncthreads();

        if (tid < 2 * B) {
            const double2 num = s_aug[col][tid];
            const double den = s_pivot_val.x * s_pivot_val.x + s_pivot_val.y * s_pivot_val.y;
            const double inv_den = 1.0 / den;
            s_aug[col][tid] = make_double2(
                (num.x * s_pivot_val.x + num.y * s_pivot_val.y) * inv_den,
                (num.y * s_pivot_val.x - num.x * s_pivot_val.y) * inv_den);
        }
        __syncthreads();

        if (tid < B) {
            s_factors[tid] = s_aug[tid][col];
        }
        __syncthreads();

        for (std::size_t idx = tid; idx < B * (2 * B); idx += blockDim.x) {
            const std::size_t r = idx / (2 * B);
            const std::size_t c = idx % (2 * B);
            if (r != col && c >= col) {
                const double2 factor = s_factors[r];
                const double2 p_row_val = s_aug[col][c];
                s_aug[r][c].x -= (factor.x * p_row_val.x - factor.y * p_row_val.y);
                s_aug[r][c].y -= (factor.x * p_row_val.y + factor.y * p_row_val.x);
            }
        }
        __syncthreads();
    }

    // Step 3: Write FP32 inverse M(f) to global memory with stride B * B
    for (std::size_t idx = tid; idx < total_pairs; idx += blockDim.x) {
        const std::size_t i = idx / B;
        const std::size_t j = idx % B;
        if (s_singular) {
            d_M[f * total_pairs + idx] =
                (i == j) ? make_float2(1.0f, 0.0f) : make_float2(0.0f, 0.0f);
        } else {
            const double2 v = s_aug[i][B + j];
            d_M[f * total_pairs + idx] =
                make_float2(static_cast<float>(v.x), static_cast<float>(v.y));
        }
    }
}

// ============================================================================
// GPU Kernel 2: Bank-Conflict-Free Blackwell BiSLC Unmixing Kernels
// ============================================================================
constexpr int WARPS_PER_BLOCK = 4;
constexpr int TIME_CHUNK_SIZE = 256;

// Note: cleaned and formed may alias in in-place mode; do not mark them __restrict__.
template <int B_MAX, int N_POL, int FREQ_LANES = 32>
__global__ void __launch_bounds__(FREQ_LANES * WARPS_PER_BLOCK, 4)
bislc_unmixing_blackwell_kernel(
    float2* cleaned,
    const float2* formed,
    const float2* __restrict__ unmix_matrices,
    const std::size_t n_time,
    const std::size_t n_freq,
    const std::size_t active_beams,
    const std::size_t max_beams_stride) {

    // Transposed layout [B_MAX][B_MAX][FREQ_LANES]: lane is innermost!
    __shared__ float2 s_M[B_MAX][B_MAX][FREQ_LANES];

    const unsigned int lane = threadIdx.x;    // 0..FREQ_LANES - 1
    const unsigned int warp_id = threadIdx.y; // 0..WARPS_PER_BLOCK - 1
    const unsigned int tid = warp_id * FREQ_LANES + lane;
    const unsigned int block_threads = WARPS_PER_BLOCK * FREQ_LANES;

    const std::size_t f_base = static_cast<std::size_t>(blockIdx.x) * FREQ_LANES;
    const std::size_t f = f_base + lane;
    const std::size_t t_base = static_cast<std::size_t>(blockIdx.y) * TIME_CHUNK_SIZE;

    const std::size_t elems_per_mat = active_beams * active_beams;
    const std::size_t total_mat_elems = FREQ_LANES * elems_per_mat;

    for (std::size_t idx = tid; idx < total_mat_elems; idx += block_threads) {
        const std::size_t f_slot = idx / elems_per_mat;
        const std::size_t m_elem = idx % elems_per_mat;
        const std::size_t row = m_elem / active_beams;
        const std::size_t col = m_elem % active_beams;
        const std::size_t f_curr = f_base + f_slot;

        if (f_curr < n_freq && row < B_MAX && col < B_MAX) {
            s_M[row][col][f_slot] = __ldg(&unmix_matrices[f_curr * elems_per_mat + m_elem]);
        }
    }
    __syncthreads();

    if (f >= n_freq) return;

    constexpr std::size_t SAMPLES_PER_WARP = TIME_CHUNK_SIZE / WARPS_PER_BLOCK; // 64
    const std::size_t t_start = t_base + warp_id * SAMPLES_PER_WARP;
    const std::size_t t_end =
        (t_start + SAMPLES_PER_WARP < n_time) ? (t_start + SAMPLES_PER_WARP) : n_time;

    if (t_start >= n_time) return;

    const std::size_t beam_pol_stride = max_beams_stride * N_POL;
    const std::size_t stride_time = n_freq * beam_pol_stride;
    const std::size_t base_offset = (t_start * n_freq + f) * beam_pol_stride;

    const float2* in_ptr = formed + base_offset;
    float2* out_ptr = cleaned + base_offset;

    for (std::size_t t = t_start; t < t_end; ++t) {
        float2 y[B_MAX][N_POL];
        #pragma unroll
        for (int b = 0; b < B_MAX; ++b) {
            if (b < active_beams) {
                #pragma unroll
                for (int p = 0; p < N_POL; ++p) {
                    y[b][p] = in_ptr[b * N_POL + p];
                }
            }
        }

        #pragma unroll
        for (int i = 0; i < B_MAX; ++i) {
            if (i < active_beams) {
                float sr[N_POL] = {0.0f};
                float si[N_POL] = {0.0f};

                #pragma unroll
                for (int j = 0; j < B_MAX; ++j) {
                    if (j < active_beams) {
                        const float2 mij = s_M[i][j][lane];
                        #pragma unroll
                        for (int p = 0; p < N_POL; ++p) {
                            const float2 yj = y[j][p];
                            sr[p] = fmaf(mij.x, yj.x, fmaf(-mij.y, yj.y, sr[p]));
                            si[p] = fmaf(mij.x, yj.y, fmaf(mij.y, yj.x, si[p]));
                        }
                    }
                }

                #pragma unroll
                for (int p = 0; p < N_POL; ++p) {
                    out_ptr[i * N_POL + p] = make_float2(sr[p], si[p]);
                }
            }
        }

        for (std::size_t i = active_beams; i < max_beams_stride; ++i) {
            #pragma unroll
            for (int p = 0; p < N_POL; ++p) {
                out_ptr[i * N_POL + p] = make_float2(0.0f, 0.0f);
            }
        }

        in_ptr += stride_time;
        out_ptr += stride_time;
    }
}

// Warp-parallel beam-major kernel for 9 <= active_beams <= 32:
// Each warp (32 lanes) owns 1 frequency and 1 time sample, with lane i owning beam i.
// Guarantees 100% coalesced beam loads/stores, bank-conflict-free s_M_T[j][i],
// and warp-shuffle broadcasts of y[j] (only 2*N_POL registers for y instead of 64*N_POL).
template <int N_POL>
__global__ void __launch_bounds__(128, 8)
bislc_unmixing_warp_beam_kernel(
    float2* cleaned,
    const float2* formed,
    const float2* __restrict__ unmix_matrices,
    const std::size_t n_time,
    const std::size_t n_freq,
    const std::size_t active_beams,
    const std::size_t max_beams_stride) {

    // Transposed M(f): s_MT[col][row] so at step j, lane i reads s_MT[j][i] contiguously.
    __shared__ float2 s_MT[32][32];

    const unsigned int lane = threadIdx.x;    // 0..31 -> beam index i
    const unsigned int warp_id = threadIdx.y; // 0..3
    const unsigned int tid = warp_id * 32U + lane;

    const std::size_t f = blockIdx.x;
    if (f >= n_freq) return;

    const std::size_t elems_per_mat = active_beams * active_beams;
    const float2* M_f = unmix_matrices + f * elems_per_mat;
    for (std::size_t idx = tid; idx < elems_per_mat; idx += 128U) {
        const std::size_t row = idx / active_beams;
        const std::size_t col = idx % active_beams;
        s_MT[col][row] = __ldg(&M_f[idx]);
    }
    __syncthreads();

    const std::size_t t_base = static_cast<std::size_t>(blockIdx.y) * TIME_CHUNK_SIZE;
    const std::size_t t_end =
        (t_base + TIME_CHUNK_SIZE < n_time) ? (t_base + TIME_CHUNK_SIZE) : n_time;
    const std::size_t t_start = t_base + warp_id;
    if (t_start >= t_end) return;

    const std::size_t beam_pol_stride = max_beams_stride * N_POL;
    const std::size_t stride_time = n_freq * beam_pol_stride;
    const std::size_t step_time = 4ULL * stride_time;
    const std::size_t base_offset = (t_start * n_freq + f) * beam_pol_stride;

    const float2* in_ptr = formed + base_offset;
    float2* out_ptr = cleaned + base_offset;
    const int n_b = static_cast<int>(active_beams);
    const bool active_lane = (static_cast<int>(lane) < n_b);

    for (std::size_t t = t_start; t < t_end; t += 4U) {
        float2 y_me[N_POL];
        if (active_lane) {
            #pragma unroll
            for (int p = 0; p < N_POL; ++p) {
                y_me[p] = in_ptr[lane * N_POL + p];
            }
        } else {
            #pragma unroll
            for (int p = 0; p < N_POL; ++p) {
                y_me[p] = make_float2(0.0f, 0.0f);
            }
        }

        float sr[N_POL] = {0.0f};
        float si[N_POL] = {0.0f};
        for (int j = 0; j < n_b; ++j) {
            const float2 mij = active_lane ? s_MT[j][lane] : make_float2(0.0f, 0.0f);
            #pragma unroll
            for (int p = 0; p < N_POL; ++p) {
                const float yjx = __shfl_sync(0xFFFFFFFFu, y_me[p].x, j);
                const float yjy = __shfl_sync(0xFFFFFFFFu, y_me[p].y, j);
                sr[p] = fmaf(mij.x, yjx, fmaf(-mij.y, yjy, sr[p]));
                si[p] = fmaf(mij.x, yjy, fmaf(mij.y, yjx, si[p]));
            }
        }

        if (active_lane) {
            #pragma unroll
            for (int p = 0; p < N_POL; ++p) {
                out_ptr[lane * N_POL + p] = make_float2(sr[p], si[p]);
            }
        } else if (lane < max_beams_stride) {
            #pragma unroll
            for (int p = 0; p < N_POL; ++p) {
                out_ptr[lane * N_POL + p] = make_float2(0.0f, 0.0f);
            }
        }
        if (max_beams_stride > 32U) {
            for (std::size_t i = 32U + lane; i < max_beams_stride; i += 32U) {
                #pragma unroll
                for (int p = 0; p < N_POL; ++p) {
                    out_ptr[i * N_POL + p] = make_float2(0.0f, 0.0f);
                }
            }
        }

        in_ptr += step_time;
        out_ptr += step_time;
    }
}

// ============================================================================
// GPU Kernel 3: Weight-Space Sidelobe Pre-Cancellation W_clean(f) = M(f) * W(f)
// ============================================================================
template <int B_MAX>
__global__ void __launch_bounds__(256)
apply_bislc_to_weights_kernel(
    float2* __restrict__ weights,
    const float2* __restrict__ unmix_matrices,
    const std::size_t active_beams,
    const std::size_t n_freq,
    const std::size_t n_elem) {

    const std::size_t fe_idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::size_t total_fe = n_freq * n_elem;
    if (fe_idx >= total_fe || active_beams <= 1 || active_beams > B_MAX) return;

    const std::size_t freq = fe_idx / n_elem;
    const std::size_t elem = fe_idx % n_elem;
    const std::size_t fe_stride = total_fe; // [beam][freq][elem]

    float2 w_in[B_MAX];
    #pragma unroll
    for (int b = 0; b < B_MAX; ++b) {
        if (b < active_beams) {
            w_in[b] = __ldg(&weights[b * fe_stride + freq * n_elem + elem]);
        }
    }

    const float2* M_f = unmix_matrices + freq * active_beams * active_beams;

    #pragma unroll
    for (int i = 0; i < B_MAX; ++i) {
        if (i < active_beams) {
            float sr = 0.0f;
            float si = 0.0f;
            #pragma unroll
            for (int j = 0; j < B_MAX; ++j) {
                if (j < active_beams) {
                    const float2 mij = __ldg(&M_f[i * active_beams + j]);
                    const float2 wj = w_in[j];
                    sr = fmaf(mij.x, wj.x, fmaf(-mij.y, wj.y, sr));
                    si = fmaf(mij.x, wj.y, fmaf(mij.y, wj.x, si));
                }
            }
            weights[i * fe_stride + freq * n_elem + elem] = make_float2(sr, si);
        }
    }
}

} // namespace

void launch_compute_bislc_matrices_gpu(
    float2* d_unmix_matrices,
    float2* d_coupling_matrices,
    const DirectDirection3D* d_directions,
    const double* d_wavenumbers,
    const float3* d_antenna_positions,
    const std::uint8_t* d_antenna_mask,
    std::size_t num_beams,
    std::size_t n_freq,
    std::size_t n_elem,
    float diag_loading,
    cudaStream_t stream,
    const float* d_norm_taper,
    std::uint64_t beam_calibration_mask) {

    if (num_beams == 0 || n_freq == 0 || n_elem == 0) return;
    const std::size_t B = std::min(num_beams, MAX_BISLC_BEAMS);

    const unsigned int grid = static_cast<unsigned int>(n_freq);
    constexpr unsigned int BLOCK = 256;

    if (B <= 8) {
        compute_and_invert_bislc_matrices_kernel<8><<<grid, BLOCK, 0, stream>>>(
            d_unmix_matrices, d_coupling_matrices, d_directions, d_wavenumbers,
            d_antenna_positions, d_antenna_mask, d_norm_taper, B, n_freq, n_elem, diag_loading,
            beam_calibration_mask);
    } else if (B <= 16) {
        compute_and_invert_bislc_matrices_kernel<16><<<grid, BLOCK, 0, stream>>>(
            d_unmix_matrices, d_coupling_matrices, d_directions, d_wavenumbers,
            d_antenna_positions, d_antenna_mask, d_norm_taper, B, n_freq, n_elem, diag_loading,
            beam_calibration_mask);
    } else {
        compute_and_invert_bislc_matrices_kernel<32><<<grid, BLOCK, 0, stream>>>(
            d_unmix_matrices, d_coupling_matrices, d_directions, d_wavenumbers,
            d_antenna_positions, d_antenna_mask, d_norm_taper, B, n_freq, n_elem, diag_loading,
            beam_calibration_mask);
    }
    CHECK_CUDA_ERROR_NON_OO(cudaGetLastError());
}

void launch_bislc_unmixing(
    float2* d_cleaned_voltages,
    const float2* d_formed_voltages,
    const float2* d_unmix_matrices,
    std::size_t n_time,
    std::size_t n_freq,
    std::size_t num_active_beams,
    std::size_t max_beams_stride,
    cudaStream_t stream,
    std::size_t n_pol) {

    if (num_active_beams == 0 || n_time == 0 || n_freq == 0) return;

    const std::size_t active = std::min(num_active_beams, MAX_BISLC_BEAMS);
    const std::size_t stride = std::max(max_beams_stride, active);
    const unsigned int grid_y =
        static_cast<unsigned int>((n_time + TIME_CHUNK_SIZE - 1U) / TIME_CHUNK_SIZE);

    auto dispatch_b = [&](auto pol_tag) {
        constexpr int NP = decltype(pol_tag)::value;
        if (active <= 2) {
            const unsigned int grid_x = static_cast<unsigned int>((n_freq + 31U) / 32U);
            bislc_unmixing_blackwell_kernel<2, NP, 32>
                <<<dim3(grid_x, grid_y), dim3(32, WARPS_PER_BLOCK), 0, stream>>>(
                    d_cleaned_voltages, d_formed_voltages, d_unmix_matrices, n_time, n_freq, active, stride);
        } else if (active <= 4) {
            const unsigned int grid_x = static_cast<unsigned int>((n_freq + 31U) / 32U);
            bislc_unmixing_blackwell_kernel<4, NP, 32>
                <<<dim3(grid_x, grid_y), dim3(32, WARPS_PER_BLOCK), 0, stream>>>(
                    d_cleaned_voltages, d_formed_voltages, d_unmix_matrices, n_time, n_freq, active, stride);
        } else if (active <= 8) {
            const unsigned int grid_x = static_cast<unsigned int>((n_freq + 31U) / 32U);
            bislc_unmixing_blackwell_kernel<8, NP, 32>
                <<<dim3(grid_x, grid_y), dim3(32, WARPS_PER_BLOCK), 0, stream>>>(
                    d_cleaned_voltages, d_formed_voltages, d_unmix_matrices, n_time, n_freq, active, stride);
        } else {
            bislc_unmixing_warp_beam_kernel<NP>
                <<<dim3(static_cast<unsigned int>(n_freq), grid_y), dim3(32, 4), 0, stream>>>(
                    d_cleaned_voltages, d_formed_voltages, d_unmix_matrices, n_time, n_freq, active, stride);
        }
    };

    if (n_pol >= 2) {
        dispatch_b(std::integral_constant<int, 2>{});
    } else {
        dispatch_b(std::integral_constant<int, 1>{});
    }

    CHECK_CUDA_ERROR_NON_OO(cudaGetLastError());
}

void launch_apply_bislc_to_weights(
    float2* d_weights_inout,
    const float2* d_unmix_matrices,
    std::size_t num_active_beams,
    std::size_t n_freq,
    std::size_t n_elem,
    cudaStream_t stream) {

    const std::size_t active = std::min(num_active_beams, MAX_BISLC_BEAMS);
    const std::size_t total_fe = n_freq * n_elem;
    if (active <= 1 || total_fe == 0) return;

    constexpr unsigned int BLOCK = 256;
    const unsigned int grid = static_cast<unsigned int>((total_fe + BLOCK - 1U) / BLOCK);

    if (active <= 4) {
        apply_bislc_to_weights_kernel<4><<<grid, BLOCK, 0, stream>>>(
            d_weights_inout, d_unmix_matrices, active, n_freq, n_elem);
    } else if (active <= 8) {
        apply_bislc_to_weights_kernel<8><<<grid, BLOCK, 0, stream>>>(
            d_weights_inout, d_unmix_matrices, active, n_freq, n_elem);
    } else if (active <= 16) {
        apply_bislc_to_weights_kernel<16><<<grid, BLOCK, 0, stream>>>(
            d_weights_inout, d_unmix_matrices, active, n_freq, n_elem);
    } else {
        apply_bislc_to_weights_kernel<32><<<grid, BLOCK, 0, stream>>>(
            d_weights_inout, d_unmix_matrices, active, n_freq, n_elem);
    }
    CHECK_CUDA_ERROR_NON_OO(cudaGetLastError());
}

} // namespace kotekan
