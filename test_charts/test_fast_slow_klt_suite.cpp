#include "chartsConstants.hpp"
#include "chartsFastSlowBridge.hpp"
#include "chartsKltSpatialFilter.hpp"
#include "chartsMvdr.hpp"
#include "cudaDirectBeamTracker.hpp"
#include "cudaRfiMitigation.hpp"
#include "cudaUtils.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <random>
#include <vector>

namespace {

using cplx = std::complex<double>;

constexpr double kPi = 3.1415926535897932384626433832795;
constexpr double kTwoPi = kotekan::charts::constants::two_pi;
constexpr double kC = kotekan::charts::constants::speed_of_light_m_per_s;

inline kotekan::int4x2_t pack_int4x2(int re, int im) {
    re = std::max(-7, std::min(7, re));
    im = std::max(-7, std::min(7, im));
    kotekan::int4x2_t p;
    p.val = static_cast<std::uint8_t>(((im & 0x0F) << 4) | (re & 0x0F));
    return p;
}

std::vector<float3> build_charts_positions_desc(int n_elem, float spacing_m) {
    std::vector<float3> pos(static_cast<std::size_t>(n_elem));
    for (int r = 0; r < n_elem; ++r) {
        const int phys = n_elem - 1 - r;
        const int col = phys & 7;
        const int row = phys >> 3;
        pos[static_cast<std::size_t>(r)] = make_float3(
            -static_cast<float>(col) * spacing_m, static_cast<float>(row) * spacing_m, 0.0f);
    }
    return pos;
}

void pack_hermitian_to_astron_int64(const std::vector<cplx>& R, int N, int bs, double scale,
                                    std::int64_t* out_base) {
    const int n_rec = N / bs;
    for (int ry = 0; ry < n_rec; ++ry) {
        for (int rx = 0; rx <= ry; ++rx) {
            const std::size_t blk = static_cast<std::size_t>(ry) * (ry + 1) / 2 + rx;
            for (int py = 0; py < bs; ++py) {
                for (int px = 0; px < bs; ++px) {
                    const int ey = ry * bs + py;
                    const int ex = rx * bs + px;
                    // cudaShuffleAstron + TCCorrelator stores S_ij = conj(R_ij) on INT4X2 inputs.
                    const cplx r_val = std::conj(R[static_cast<std::size_t>(ey) * N + ex]) * scale;
                    const std::size_t idx = ((blk * bs + py) * bs + px) * 2;
                    out_base[idx] = static_cast<std::int64_t>(std::llround(r_val.real()));
                    out_base[idx + 1] = static_cast<std::int64_t>(std::llround(r_val.imag()));
                }
            }
        }
    }
}

bool test_linalg_and_ephemeris() {
    std::printf("[Test 1/5] Hermitian Eigendecomposition, Complex QR, and Solar Ephemeris...\n");
    std::mt19937_64 rng(12345);
    std::normal_distribution<double> nd(0.0, 1.0);

    const int n = 32;
    std::vector<cplx> M(static_cast<std::size_t>(n) * n);
    for (int i = 0; i < n * n; ++i) {
        M[i] = cplx(nd(rng), nd(rng));
    }
    std::vector<cplx> A(static_cast<std::size_t>(n) * n, cplx(0.0, 0.0));
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < n; ++j) {
            cplx acc(0.0, 0.0);
            for (int k = 0; k < n; ++k) {
                acc += M[static_cast<std::size_t>(i) * n + k]
                       * std::conj(M[static_cast<std::size_t>(j) * n + k]);
            }
            A[static_cast<std::size_t>(i) * n + j] = acc;
        }
    }

    std::vector<cplx> A_copy = A;
    std::vector<double> evals;
    std::vector<cplx> evecs;
    if (!charts_klt::hermitian_eigendecompose(A_copy, n, evals, evecs)) {
        std::printf("  FAIL: hermitian_eigendecompose returned false\n");
        return false;
    }

    double frob_a = 0.0;
    double frob_err = 0.0;
    double ortho_err = 0.0;
    for (int i = 0; i < n; ++i) {
        if (i + 1 < n && evals[i] < evals[i + 1] - 1e-10) {
            std::printf("  FAIL: eigenvalues not descending at %d\n", i);
            return false;
        }
        for (int j = 0; j < n; ++j) {
            cplx rec(0.0, 0.0);
            cplx vv(0.0, 0.0);
            for (int k = 0; k < n; ++k) {
                rec += evecs[static_cast<std::size_t>(i) * n + k] * evals[k]
                       * std::conj(evecs[static_cast<std::size_t>(j) * n + k]);
                vv += std::conj(evecs[static_cast<std::size_t>(k) * n + i])
                      * evecs[static_cast<std::size_t>(k) * n + j];
            }
            const cplx orig = A[static_cast<std::size_t>(i) * n + j];
            frob_a += std::norm(orig);
            frob_err += std::norm(orig - rec);
            const cplx target = (i == j) ? cplx(1.0, 0.0) : cplx(0.0, 0.0);
            ortho_err += std::norm(vv - target);
        }
    }
    const double rel_recon = std::sqrt(frob_err / std::max(1.0e-30, frob_a));
    const double rel_ortho = std::sqrt(ortho_err);
    if (rel_recon > 1.0e-10 || rel_ortho > 1.0e-10) {
        std::printf("  FAIL: eigendecomp recon=%.3e ortho=%.3e\n", rel_recon, rel_ortho);
        return false;
    }

    // Complex QR full test
    const int n_qr = 64;
    const int p_qr = 4;
    std::vector<cplx> S(static_cast<std::size_t>(n_qr) * p_qr);
    for (int i = 0; i < n_qr * p_qr; ++i) {
        S[i] = cplx(nd(rng), nd(rng));
    }
    std::vector<cplx> Q_prot, B;
    const int r = charts_klt::complex_qr_full(S, n_qr, p_qr, Q_prot, B);
    if (r != p_qr) {
        std::printf("  FAIL: expected QR rank %d, got %d\n", p_qr, r);
        return false;
    }
    const int n_comp = n_qr - r;
    double cross_err = 0.0;
    for (int i = 0; i < r; ++i) {
        for (int j = 0; j < n_comp; ++j) {
            cplx dot(0.0, 0.0);
            for (int row = 0; row < n_qr; ++row) {
                dot += std::conj(Q_prot[static_cast<std::size_t>(row) * r + i])
                       * B[static_cast<std::size_t>(row) * n_comp + j];
            }
            cross_err = std::max(cross_err, std::abs(dot));
        }
    }
    if (cross_err > 1.0e-10) {
        std::printf("  FAIL: Q_prot^H * B max=%.3e\n", cross_err);
        return false;
    }

    // Solar ephemeris check at Caren: 2026-12-05T16:00:00Z (~local noon CLST) vs 04:00:00Z (night)
    double sl = 0.0, sm = 0.0, sn = 0.0;
    const bool day_up = charts_klt::compute_sun_direction(
        1796486400.0, kotekan::charts::constants::charts_caren_lat_deg,
        kotekan::charts::constants::charts_caren_lon_deg, sl, sm, sn);
    const bool night_up = charts_klt::compute_sun_direction(
        1796443200.0, kotekan::charts::constants::charts_caren_lat_deg,
        kotekan::charts::constants::charts_caren_lon_deg, sl, sm, sn);
    if (!day_up || night_up) {
        std::printf("  FAIL: sun direction check day_up=%d night_up=%d\n", (int)day_up,
                    (int)night_up);
        return false;
    }

    std::printf("  PASS: recon=%.2e ortho=%.2e qr_cross=%.2e sun_day=%d sun_night=%d\n",
                rel_recon, rel_ortho, cross_err, (int)day_up, (int)night_up);
    return true;
}

bool test_klt_engine_rfi_suppression_and_low_ant() {
    std::printf("[Test 2/5] KltSpatialFilterEngine Astron Solve, Suppression, and <4 Antenna Guard...\n");
    const int N = 64;
    const int F = 4;
    const int bs = 2;
    const double n_samp = 15360.0;
    const float spacing = 0.6f;
    const auto pos = build_charts_positions_desc(N, spacing);

    charts_klt::KltSpatialFilterParams params;
    params.num_elements = N;
    params.num_freq = F;
    params.block_size = bs;
    params.samples_per_frame = n_samp;
    params.freqs_hz = {320.0e6, 320.3e6, 320.6e6, 320.9e6};
    params.pos_x_m.resize(N);
    params.pos_y_m.resize(N);
    params.pos_z_m.resize(N);
    for (int e = 0; e < N; ++e) {
        params.pos_x_m[e] = pos[e].x;
        params.pos_y_m[e] = pos[e].y;
        params.pos_z_m[e] = pos[e].z;
    }
    params.mode = charts_klt::SpatialFilterMode::KLT_PROTECTED;
    params.hard_null_rfi_modes = true;
    params.rfi_eigenvalue_ratio_threshold = 10.0;
    params.mode_eigenvalue_ratio_threshold = 6.0;
    params.max_null_modes = 4;
    params.diagonal_loading = 0.05;
    params.max_wng_db = 6.0;
    params.protect_sun = false;
    params.protect_tracked_beams = true;

    charts_klt::KltSpatialFilterEngine engine(params);
    const std::size_t ints_per_freq = engine.vis_elements_per_frame() / F;
    std::vector<std::int64_t> vis_sum(engine.vis_elements_per_frame(), 0);
    std::vector<std::uint64_t> valid_counts(F, static_cast<std::uint64_t>(n_samp));

    const double lt = 0.0, mt = 0.0, nt = 1.0;
    const double ls = -0.25, ms = 0.30, ns = std::sqrt(1.0 - ls * ls - ms * ms); // Bright protected Sun
    const double li = 0.35, mi = -0.20, ni = std::sqrt(1.0 - li * li - mi * mi);

    std::vector<cplx> a_t_f0(N), a_i_f0(N);

    for (int f = 0; f < F; ++f) {
        const double k = kTwoPi * params.freqs_hz[f] / kC;
        std::vector<cplx> a_t(N), a_s(N), a_i(N);
        for (int e = 0; e < N; ++e) {
            const double dt = pos[e].x * lt + pos[e].y * mt + pos[e].z * nt;
            const double ds = pos[e].x * ls + pos[e].y * ms + pos[e].z * ns;
            const double di = pos[e].x * li + pos[e].y * mi + pos[e].z * ni;
            a_t[e] = std::polar(1.0, -k * dt);
            a_s[e] = std::polar(1.0, -k * ds);
            a_i[e] = std::polar(1.0, -k * di);
        }
        if (f == 0) {
            a_t_f0 = a_t;
            a_i_f0 = a_i;
        }
        std::vector<cplx> R(static_cast<std::size_t>(N) * N, cplx(0.0, 0.0));
        const double p_t = 0.5;
        // Bright +30 dB protected source on ch 0 & 1 (ch 1 has NO RFI -> must stay inactive!)
        const double p_s = (f == 0 || f == 1) ? 1000.0 : 0.0;
        const double p_i = (f == 0 || f == 2) ? 300.0 : 0.0; // Strong RFI on ch 0 & 2; clean on 1 & 3
        for (int i = 0; i < N; ++i) {
            for (int j = 0; j < N; ++j) {
                cplx val = p_t * a_t[i] * std::conj(a_t[j]) + p_s * a_s[i] * std::conj(a_s[j])
                           + p_i * a_i[i] * std::conj(a_i[j]);
                if (i == j) {
                    val += cplx(2.88, 0.0);
                }
                R[static_cast<std::size_t>(i) * N + j] = val;
            }
        }
        pack_hermitian_to_astron_int64(R, N, bs, n_samp, &vis_sum[static_cast<std::size_t>(f) * ints_per_freq]);
    }

    std::vector<std::uint8_t> mask_all(N, 1);
    std::vector<std::array<double, 3>> prot_dirs = {{lt, mt, nt}, {ls, ms, ns}};
    kotekan::charts_fast_slow::SpatialFilterSnapshot snap;
    charts_klt::KltDiagnostics diag;
    if (!engine.solve_from_accumulated(vis_sum, valid_counts, 1, mask_all, prot_dirs,
                                       1796443200.0, snap, diag)) {
        std::printf("  FAIL: solve_from_accumulated returned false\n");
        return false;
    }

    if (snap.channel_active[0] != 1 || snap.channel_active[1] != 0 || snap.channel_active[2] != 1
        || snap.channel_active[3] != 0) {
        std::printf("  FAIL: unexpected active channels [%u %u %u %u]\n", snap.channel_active[0],
                    snap.channel_active[1], snap.channel_active[2], snap.channel_active[3]);
        return false;
    }

    // Compute beamformer weight w = K * a_t / (a_t^H K a_t) for channel 0
    std::vector<cplx> u(N, cplx(0.0, 0.0));
    for (int i = 0; i < N; ++i) {
        for (int j = 0; j < N; ++j) {
            const std::size_t off = (static_cast<std::size_t>(i) * N + j) * 2;
            const cplx kij(snap.operators_re_im[off], snap.operators_re_im[off + 1]);
            u[i] += kij * a_t_f0[j];
        }
    }
    cplx denom(0.0, 0.0);
    for (int i = 0; i < N; ++i) {
        denom += std::conj(a_t_f0[i]) * u[i];
    }
    double rfi_klt_resp = 0.0;
    double rfi_das_resp = 0.0;
    cplx rfi_klt_dot(0.0, 0.0), rfi_das_dot(0.0, 0.0);
    cplx tgt_klt_dot(0.0, 0.0);
    for (int i = 0; i < N; ++i) {
        const cplx w_klt = u[i] / denom;
        const cplx w_das = a_t_f0[i] / static_cast<double>(N);
        rfi_klt_dot += std::conj(w_klt) * a_i_f0[i];
        rfi_das_dot += std::conj(w_das) * a_i_f0[i];
        tgt_klt_dot += std::conj(w_klt) * a_t_f0[i];
    }
    rfi_klt_resp = std::norm(rfi_klt_dot);
    rfi_das_resp = std::norm(rfi_das_dot);
    const double supp_db = 10.0 * std::log10(rfi_das_resp / std::max(1.0e-24, rfi_klt_resp));
    const double tgt_gain_err = std::abs(std::abs(tgt_klt_dot) - 1.0);
    if (supp_db < 25.0 || tgt_gain_err > 1.0e-5) {
        std::printf("  FAIL: supp_db=%.2f tgt_gain_err=%.3e\n", supp_db, tgt_gain_err);
        return false;
    }

    // Also test < 4 active antennas (2 readable antennas, 62 masked)
    std::vector<std::uint8_t> mask_two(N, 0);
    mask_two[0] = 1;
    mask_two[37] = 1;
    kotekan::charts_fast_slow::SpatialFilterSnapshot snap_two;
    charts_klt::KltDiagnostics diag_two;
    if (!engine.solve_from_accumulated(vis_sum, valid_counts, 1, mask_two, prot_dirs,
                                       1796443200.0, snap_two, diag_two)) {
        std::printf("  FAIL: solve_from_accumulated failed with 2 active antennas\n");
        return false;
    }
    if (diag_two.num_active_channels != 0) {
        std::printf("  FAIL: expected 0 active channels for <4 antennas, got %d\n",
                    diag_two.num_active_channels);
        return false;
    }

    std::printf("  PASS: interferer suppression=%.2f dB, target gain err=%.2e, <4 ant guard ok\n",
                supp_db, tgt_gain_err);
    return true;
}

bool test_gpu_klt_beamformer_fp16_and_wmma() {
    std::printf("[Test 3/5] GPU KLT Weights + Direct Beamformer (Blackwell B=4 & WMMA B=16, FP32/FP16)...\n");
    const std::size_t n_time = 1024;
    const std::size_t n_freq = 4;
    const std::size_t n_elem = 64;
    const std::size_t max_beams = 16;
    const float spacing = 0.6f;

    const auto h_pos = build_charts_positions_desc(static_cast<int>(n_elem), spacing);
    const std::vector<double> freqs_hz = {320.0e6, 320.3e6, 320.6e6, 320.9e6};
    std::vector<double> h_wavenum(n_freq);
    for (std::size_t f = 0; f < n_freq; ++f) {
        h_wavenum[f] = kTwoPi * freqs_hz[f] / kC;
    }

    // Target at zenith (0, 0), interferer on first sidelobe at (0.22, 0.0)
    const double lt = 0.0, mt = 0.0, nt = 1.0;
    const double li = 0.22, mi = 0.0, ni = std::sqrt(1.0 - li * li - mi * mi);

    // Build synthetic packed voltages [T][F][E] and exact covariance for Stage 4
    std::mt19937 rng(4242);
    std::normal_distribution<double> nd(0.0, 1.0);
    std::vector<kotekan::int4x2_t> h_packed(n_time * n_freq * n_elem);
    std::vector<std::int64_t> vis_sum;
    charts_klt::KltSpatialFilterParams params;
    params.num_elements = static_cast<int>(n_elem);
    params.num_freq = static_cast<int>(n_freq);
    params.block_size = 2;
    params.samples_per_frame = static_cast<double>(n_time);
    params.freqs_hz = freqs_hz;
    params.pos_x_m.resize(n_elem);
    params.pos_y_m.resize(n_elem);
    params.pos_z_m.resize(n_elem);
    for (std::size_t e = 0; e < n_elem; ++e) {
        params.pos_x_m[e] = h_pos[e].x;
        params.pos_y_m[e] = h_pos[e].y;
        params.pos_z_m[e] = h_pos[e].z;
    }
    params.rfi_eigenvalue_ratio_threshold = 8.0;
    params.mode_eigenvalue_ratio_threshold = 5.0;
    params.max_null_modes = 4;
    params.diagonal_loading = 0.05;
    params.max_wng_db = 6.0;
    params.protect_sun = false;
    charts_klt::KltSpatialFilterEngine engine(params);
    const std::size_t ints_per_freq = engine.vis_elements_per_frame() / n_freq;
    vis_sum.assign(engine.vis_elements_per_frame(), 0);
    std::vector<std::uint64_t> valid_counts(n_freq, n_time);

    for (std::size_t f = 0; f < n_freq; ++f) {
        const double k = h_wavenum[f];
        std::vector<cplx> R(n_elem * n_elem, cplx(0.0, 0.0));
        for (std::size_t t = 0; t < n_time; ++t) {
            // Uncorrelated unit target + 22 dB interferer (only on f=0,2) + thermal noise
            const cplx s_t(nd(rng) * 0.35, nd(rng) * 0.35);
            const cplx s_i = (f == 0 || f == 2) ? cplx(nd(rng) * 2.2, nd(rng) * 2.2) : cplx(0.0, 0.0);
            std::vector<cplx> v_row(n_elem);
            for (std::size_t e = 0; e < n_elem; ++e) {
                const double dt = h_pos[e].x * lt + h_pos[e].y * mt + h_pos[e].z * nt;
                const double di = h_pos[e].x * li + h_pos[e].y * mi + h_pos[e].z * ni;
                const cplx n_e(nd(rng) * 0.85, nd(rng) * 0.85);
                const cplx v = s_t * std::polar(1.0, -k * dt) + s_i * std::polar(1.0, -k * di) + n_e;
                const int qr = std::max(-7, std::min(7, static_cast<int>(std::llround(v.real()))));
                const int qi = std::max(-7, std::min(7, static_cast<int>(std::llround(v.imag()))));
                h_packed[(t * n_freq + f) * n_elem + e] = pack_int4x2(qr, qi);
                v_row[e] = cplx(static_cast<double>(qr), static_cast<double>(qi));
            }
            for (std::size_t i = 0; i < n_elem; ++i) {
                for (std::size_t j = i; j < n_elem; ++j) {
                    R[i * n_elem + j] += v_row[i] * std::conj(v_row[j]);
                }
            }
        }
        for (std::size_t i = 0; i < n_elem; ++i) {
            for (std::size_t j = 0; j < i; ++j) {
                R[i * n_elem + j] = std::conj(R[j * n_elem + i]);
            }
        }
        pack_hermitian_to_astron_int64(R, static_cast<int>(n_elem), 2, 1.0,
                                       &vis_sum[f * ints_per_freq]);
    }

    // Solve KLT operators
    std::vector<std::uint8_t> mask_all(n_elem, 1);
    std::vector<std::array<double, 3>> prot = {{lt, mt, nt}};
    kotekan::charts_fast_slow::SpatialFilterSnapshot snap;
    charts_klt::KltDiagnostics diag;
    if (!engine.solve_from_accumulated(vis_sum, valid_counts, 1, mask_all, prot, 1796443200.0,
                                       snap, diag)) {
        std::printf("  FAIL: KLT solve failed\n");
        return false;
    }
    if (snap.channel_active[0] != 1 || snap.channel_active[2] != 1) {
        std::printf("  FAIL: expected RFI channels 0 & 2 active in KLT snapshot\n");
        return false;
    }

    // Build dithered interferer frame (thermal dither prevents noiseless 4-bit quantization harmonics)
    std::vector<kotekan::int4x2_t> h_packed_intf(n_time * n_freq * n_elem);
    for (std::size_t f = 0; f < n_freq; ++f) {
        const double k = h_wavenum[f];
        for (std::size_t t = 0; t < n_time; ++t) {
            const cplx s_i(nd(rng) * 2.2, nd(rng) * 2.2);
            for (std::size_t e = 0; e < n_elem; ++e) {
                const double di = h_pos[e].x * li + h_pos[e].y * mi + h_pos[e].z * ni;
                const cplx dither(nd(rng) * 0.5, nd(rng) * 0.5);
                const cplx v = s_i * std::polar(1.0, -k * di) + dither;
                h_packed_intf[(t * n_freq + f) * n_elem + e] =
                    pack_int4x2(static_cast<int>(std::llround(v.real())),
                                static_cast<int>(std::llround(v.imag())));
            }
        }
    }

    // Allocate GPU buffers
    kotekan::int4x2_t* d_packed = nullptr;
    kotekan::int4x2_t* d_packed_intf = nullptr;
    float2* d_weights = nullptr;
    kotekan::DirectDirection3D* d_dirs = nullptr;
    double* d_wavenum = nullptr;
    float3* d_pos = nullptr;
    float* d_taper = nullptr;
    float2* d_spatial_ops = nullptr;
    std::uint8_t* d_spatial_active = nullptr;
    float2* d_out_fp32 = nullptr;
    void* d_out_fp16 = nullptr;
    float* d_pwr_fp32 = nullptr;
    float* d_pwr_fp16 = nullptr;

    const std::size_t out_elems = n_time * n_freq * max_beams;
    CHECK_CUDA_ERROR_NON_OO(cudaMalloc(&d_packed, h_packed.size()));
    CHECK_CUDA_ERROR_NON_OO(cudaMalloc(&d_packed_intf, h_packed_intf.size()));
    CHECK_CUDA_ERROR_NON_OO(cudaMalloc(&d_weights, max_beams * n_freq * n_elem * sizeof(float2)));
    CHECK_CUDA_ERROR_NON_OO(cudaMalloc(&d_dirs, max_beams * sizeof(kotekan::DirectDirection3D)));
    CHECK_CUDA_ERROR_NON_OO(cudaMalloc(&d_wavenum, n_freq * sizeof(double)));
    CHECK_CUDA_ERROR_NON_OO(cudaMalloc(&d_pos, n_elem * sizeof(float3)));
    CHECK_CUDA_ERROR_NON_OO(cudaMalloc(&d_taper, n_elem * sizeof(float)));
    CHECK_CUDA_ERROR_NON_OO(cudaMalloc(&d_spatial_ops, snap.operators_re_im.size() * sizeof(float)));
    CHECK_CUDA_ERROR_NON_OO(cudaMalloc(&d_spatial_active, n_freq));
    CHECK_CUDA_ERROR_NON_OO(cudaMalloc(&d_out_fp32, out_elems * sizeof(float2)));
    CHECK_CUDA_ERROR_NON_OO(cudaMalloc(&d_out_fp16, out_elems * 4));
    CHECK_CUDA_ERROR_NON_OO(cudaMalloc(&d_pwr_fp32, max_beams * n_freq * sizeof(float)));
    CHECK_CUDA_ERROR_NON_OO(cudaMalloc(&d_pwr_fp16, max_beams * n_freq * sizeof(float)));

    std::vector<float> h_taper(n_elem, 1.0f / std::sqrt(static_cast<float>(n_elem)));
    std::vector<kotekan::DirectDirection3D> h_dirs(max_beams);
    h_dirs[0] = {static_cast<float>(lt), static_cast<float>(mt), static_cast<float>(nt)};
    h_dirs[1] = {static_cast<float>(li), static_cast<float>(mi), static_cast<float>(ni)};
    for (std::size_t b = 2; b < max_beams; ++b) {
        const float l = -0.3f + 0.04f * static_cast<float>(b);
        const float m = 0.1f;
        h_dirs[b] = {l, m, std::sqrt(1.0f - l * l - m * m)};
    }

    CHECK_CUDA_ERROR_NON_OO(cudaMemcpy(d_packed, h_packed.data(), h_packed.size(), cudaMemcpyHostToDevice));
    CHECK_CUDA_ERROR_NON_OO(cudaMemcpy(d_packed_intf, h_packed_intf.data(), h_packed_intf.size(), cudaMemcpyHostToDevice));
    CHECK_CUDA_ERROR_NON_OO(cudaMemcpy(d_dirs, h_dirs.data(), max_beams * sizeof(kotekan::DirectDirection3D), cudaMemcpyHostToDevice));
    CHECK_CUDA_ERROR_NON_OO(cudaMemcpy(d_wavenum, h_wavenum.data(), n_freq * sizeof(double), cudaMemcpyHostToDevice));
    CHECK_CUDA_ERROR_NON_OO(cudaMemcpy(d_pos, h_pos.data(), n_elem * sizeof(float3), cudaMemcpyHostToDevice));
    CHECK_CUDA_ERROR_NON_OO(cudaMemcpy(d_taper, h_taper.data(), n_elem * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA_ERROR_NON_OO(cudaMemcpy(d_spatial_ops, snap.operators_re_im.data(),
                                       snap.operators_re_im.size() * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA_ERROR_NON_OO(cudaMemcpy(d_spatial_active, snap.channel_active.data(), n_freq, cudaMemcpyHostToDevice));

    // Helper lambda to run both B=4 (Blackwell) and B=16 (WMMA) and check FP32 vs FP16 parity
    auto eval_beamformer = [&](std::size_t active_b, const kotekan::int4x2_t* d_in,
                               std::vector<float>& p_fp32, std::vector<float>& p_fp16) -> bool {
        kotekan::launch_direct_beamformer(
            d_in, d_weights, nullptr, d_out_fp32, n_time, n_freq, n_elem, active_b, max_beams,
            256, 4, 4, nullptr, 1, kotekan::DirectPolLayout::INTERLEAVED,
            kotekan::DirectInputFormat::INT4X2, true);
        kotekan::launch_direct_beamformer_fp16(
            d_in, d_weights, nullptr, d_out_fp16, n_time, n_freq, n_elem, active_b, max_beams,
            256, 4, 4, nullptr, 1, kotekan::DirectPolLayout::INTERLEAVED,
            kotekan::DirectInputFormat::INT4X2, true);
        kotekan::launch_reduce_beam_power(d_out_fp32, d_pwr_fp32, n_time, n_freq, active_b, max_beams);
        kotekan::launch_reduce_beam_power_fp16(d_out_fp16, d_pwr_fp16, n_time, n_freq, active_b, max_beams);
        CHECK_CUDA_ERROR_NON_OO(cudaDeviceSynchronize());

        p_fp32.resize(max_beams * n_freq);
        p_fp16.resize(max_beams * n_freq);
        CHECK_CUDA_ERROR_NON_OO(cudaMemcpy(p_fp32.data(), d_pwr_fp32, p_fp32.size() * sizeof(float), cudaMemcpyDeviceToHost));
        CHECK_CUDA_ERROR_NON_OO(cudaMemcpy(p_fp16.data(), d_pwr_fp16, p_fp16.size() * sizeof(float), cudaMemcpyDeviceToHost));

        for (std::size_t b = 0; b < active_b; ++b) {
            for (std::size_t f = 0; f < n_freq; ++f) {
                const float v32 = p_fp32[b * n_freq + f];
                const float v16 = p_fp16[b * n_freq + f];
                if (!std::isfinite(v32) || !std::isfinite(v16)) {
                    std::printf("  FAIL: non-finite power b=%zu f=%zu v32=%f v16=%f\n", b, f, v32, v16);
                    return false;
                }
                const float rel = std::abs(v32 - v16) / std::max(1.0e-3f, std::abs(v32));
                if (rel > 0.02f) {
                    std::printf("  FAIL: FP16/FP32 mismatch b=%zu f=%zu v32=%f v16=%f rel=%.4f\n",
                                b, f, v32, v16, rel);
                    return false;
                }
            }
        }
        return true;
    };

    bool ok = true;
    for (std::size_t active_b : {std::size_t{4}, std::size_t{16}}) {
        // 1. Raw DAS weights on interferer-only frame
        kotekan::launch_generate_steering_weights_tapered(
            d_weights, nullptr, d_dirs, nullptr, d_wavenum, d_pos, d_taper, nullptr, active_b,
            n_freq, n_elem, 0, false, 1.0e-4f, nullptr, ~0ULL);
        std::vector<float2> h_w_das(active_b * n_freq * n_elem);
        CHECK_CUDA_ERROR_NON_OO(cudaMemcpy(h_w_das.data(), d_weights, h_w_das.size() * sizeof(float2), cudaMemcpyDeviceToHost));
        std::vector<float> das_intf_32, das_intf_16;
        if (!eval_beamformer(active_b, d_packed_intf, das_intf_32, das_intf_16)) {
            ok = false;
            continue;
        }

        // 2. Apply KLT spatial filter weights
        kotekan::launch_apply_klt_spatial_filter_weights(
            d_weights, d_dirs, d_wavenum, d_pos, d_taper, nullptr, d_spatial_ops, d_spatial_active,
            active_b, n_freq, n_elem, snap.max_wng_linear, nullptr, ~0ULL);
        std::vector<float2> h_w_klt(active_b * n_freq * n_elem);
        CHECK_CUDA_ERROR_NON_OO(cudaMemcpy(h_w_klt.data(), d_weights, h_w_klt.size() * sizeof(float2), cudaMemcpyDeviceToHost));
        double w_diff = 0.0, w_klt_norm2 = 0.0;
        cplx klt_ai_dot(0.0, 0.0), das_ai_dot(0.0, 0.0), klt_at_dot(0.0, 0.0);
        const double k0 = h_wavenum[0];
        for (std::size_t e = 0; e < n_elem; ++e) {
            const double dr = h_w_klt[e].x - h_w_das[e].x;
            const double di = h_w_klt[e].y - h_w_das[e].y;
            w_diff += dr * dr + di * di;
            w_klt_norm2 += h_w_klt[e].x * h_w_klt[e].x + h_w_klt[e].y * h_w_klt[e].y;
            const double d_i = h_pos[e].x * li + h_pos[e].y * mi + h_pos[e].z * ni;
            const double d_t = h_pos[e].x * lt + h_pos[e].y * mt + h_pos[e].z * nt;
            const cplx ai = std::polar(1.0, -k0 * d_i);
            const cplx at = std::polar(1.0, -k0 * d_t);
            klt_ai_dot += cplx(h_w_klt[e].x, h_w_klt[e].y) * ai;
            das_ai_dot += cplx(h_w_das[e].x, h_w_das[e].y) * ai;
            klt_at_dot += cplx(h_w_klt[e].x, h_w_klt[e].y) * at;
        }
        std::vector<float> klt_intf_32, klt_intf_16;
        if (!eval_beamformer(active_b, d_packed_intf, klt_intf_32, klt_intf_16)) {
            ok = false;
            continue;
        }
        if (active_b == 4) {
            double cpu_klt_p0 = 0.0, cpu_das_p0 = 0.0, cpu_klt_p1 = 0.0;
            for (std::size_t t = 0; t < n_time; ++t) {
                cplx yk0(0,0), yd0(0,0), yk1(0,0);
                for (std::size_t e = 0; e < n_elem; ++e) {
                    const std::uint8_t bv = h_packed_intf[(t * n_freq + 0) * n_elem + e].val;
                    const int vr = (static_cast<int>(bv) << 28) >> 28;
                    const int vi = (static_cast<int>(bv) << 24) >> 28;
                    const cplx v(vr, vi);
                    yk0 += cplx(h_w_klt[e].x, h_w_klt[e].y) * v;
                    yd0 += cplx(h_w_das[e].x, h_w_das[e].y) * v;
                    yk1 += cplx(h_w_klt[(1 * n_freq + 0) * n_elem + e].x, h_w_klt[(1 * n_freq + 0) * n_elem + e].y) * v;
                }
                cpu_klt_p0 += std::norm(yk0);
                cpu_das_p0 += std::norm(yd0);
                cpu_klt_p1 += std::norm(yk1);
            }
            std::printf("  [CPU check f=0] das_b0=%.4f klt_b0=%.4f klt_b1=%.4f | GPU klt_b1=%.4f\n",
                        cpu_das_p0 / n_time, cpu_klt_p0 / n_time, cpu_klt_p1 / n_time,
                        klt_intf_32[1 * n_freq + 0]);
        }
        std::printf("  [diag active_b=%zu] ch0 eig_ratio=%.2f nulled=%u w_diff=%.4e wng=%.4f |w_das^T ai|^2=%.4f |w_klt^T ai|^2=%.4e |w_klt^T at|=%.4f\n",
                    active_b, snap.channel_eig_ratio[0], snap.channel_nulled_modes[0],
                    std::sqrt(w_diff), w_klt_norm2, std::norm(das_ai_dot), std::norm(klt_ai_dot), std::abs(klt_at_dot));

        // 3. Also evaluate on full noisy signal+interferer frame
        std::vector<float> klt_sig_32, klt_sig_16;
        if (!eval_beamformer(active_b, d_packed, klt_sig_32, klt_sig_16)) {
            ok = false;
            continue;
        }

        // Check interferer leakage power in beam 0 on RFI channel 0 dropped substantially
        const float das_leak_f0 = das_intf_32[0 * n_freq + 0];
        const float klt_leak_f0 = klt_intf_32[0 * n_freq + 0];
        const float leak_drop_db = 10.0f * std::log10(das_leak_f0 / std::max(1.0e-9f, klt_leak_f0));
        const double weight_supp_db =
            10.0 * std::log10(std::norm(das_ai_dot) / std::max(1.0e-18, std::norm(klt_ai_dot)));
        // Clean channel 1 must remain identical between DAS and KLT
        const float clean_diff = std::abs(das_intf_32[0 * n_freq + 1] - klt_intf_32[0 * n_freq + 1]);
        std::printf("  active_beams=%zu: weight_supp=%.2f dB, beam_intf_pwr DAS=%.3f -> KLT=%.4f (%.2f dB), clean_diff=%.2e\n",
                    active_b, weight_supp_db, das_leak_f0, klt_leak_f0, leak_drop_db, clean_diff);
        if (weight_supp_db < 20.0 || leak_drop_db < 10.0f || clean_diff > 1.0e-5f) {
            std::printf("  FAIL: insufficient KLT suppression or clean channel modified\n");
            ok = false;
        }
    }

    cudaFree(d_packed);
    cudaFree(d_packed_intf);
    cudaFree(d_weights);
    cudaFree(d_dirs);
    cudaFree(d_wavenum);
    cudaFree(d_pos);
    cudaFree(d_taper);
    cudaFree(d_spatial_ops);
    cudaFree(d_spatial_active);
    cudaFree(d_out_fp32);
    cudaFree(d_out_fp16);
    cudaFree(d_pwr_fp32);
    cudaFree(d_pwr_fp16);
    return ok;
}

bool test_stage2_new_rfi_paths() {
    std::printf("[Test 4/5] Stage 2 RFI: Array-Burst FRB Guard, Persistence Lock, Noise Replace, Spatial Exempt...\n");
    const std::size_t n_time = 15360;
    const std::size_t n_freq = 64;
    const std::size_t n_elem = 64;
    const std::size_t chunk_size = 256;
    const std::size_t n_chunks = n_time / chunk_size; // 60 chunks
    const std::size_t eff_samples = chunk_size;
    const std::vector<int> active_raw = {63, 59, 31, 27};

    std::vector<kotekan::int4x2_t> h_volt(n_time * n_freq * n_elem);
    kotekan::int4x2_t* d_volt = nullptr;
    int* d_active = nullptr;
    float* d_p = nullptr;
    float* d_sk = nullptr;
    float* d_sat = nullptr;
    float* d_s1 = nullptr;
    float* d_s2 = nullptr;
    float* d_neff = nullptr;
    std::uint8_t* d_notch = nullptr;
    std::uint8_t* d_spatial = nullptr;
    std::uint8_t* d_mask = nullptr;
    kotekan::RfiChannelStats* d_stats = nullptr;
    std::uint32_t* d_vc = nullptr;

    float* d_ab_mean = nullptr;
    float* d_ab_mad = nullptr;
    std::uint16_t* d_hits = nullptr;
    std::uint16_t* d_hold = nullptr;
    std::uint8_t* d_reason = nullptr;

    CHECK_CUDA_ERROR_NON_OO(cudaMalloc(&d_volt, h_volt.size()));
    CHECK_CUDA_ERROR_NON_OO(cudaMalloc(&d_active, active_raw.size() * sizeof(int)));
    CHECK_CUDA_ERROR_NON_OO(cudaMalloc(&d_p, n_chunks * n_freq * sizeof(float)));
    CHECK_CUDA_ERROR_NON_OO(cudaMalloc(&d_sk, n_chunks * n_freq * sizeof(float)));
    CHECK_CUDA_ERROR_NON_OO(cudaMalloc(&d_sat, n_chunks * n_freq * sizeof(float)));
    CHECK_CUDA_ERROR_NON_OO(cudaMalloc(&d_s1, n_chunks * n_freq * sizeof(float)));
    CHECK_CUDA_ERROR_NON_OO(cudaMalloc(&d_s2, n_chunks * n_freq * sizeof(float)));
    CHECK_CUDA_ERROR_NON_OO(cudaMalloc(&d_neff, n_chunks * n_freq * sizeof(float)));
    CHECK_CUDA_ERROR_NON_OO(cudaMalloc(&d_notch, n_freq));
    CHECK_CUDA_ERROR_NON_OO(cudaMalloc(&d_spatial, n_freq));
    CHECK_CUDA_ERROR_NON_OO(cudaMalloc(&d_mask, n_chunks * n_freq));
    CHECK_CUDA_ERROR_NON_OO(cudaMalloc(&d_stats, n_freq * sizeof(kotekan::RfiChannelStats)));
    CHECK_CUDA_ERROR_NON_OO(cudaMalloc(&d_vc, n_freq * sizeof(std::uint32_t)));
    CHECK_CUDA_ERROR_NON_OO(cudaMalloc(&d_ab_mean, sizeof(float)));
    CHECK_CUDA_ERROR_NON_OO(cudaMalloc(&d_ab_mad, sizeof(float)));
    CHECK_CUDA_ERROR_NON_OO(cudaMalloc(&d_hits, n_freq * sizeof(std::uint16_t)));
    CHECK_CUDA_ERROR_NON_OO(cudaMalloc(&d_hold, n_freq * sizeof(std::uint16_t)));
    CHECK_CUDA_ERROR_NON_OO(cudaMalloc(&d_reason, n_freq));

    CHECK_CUDA_ERROR_NON_OO(cudaMemcpy(d_active, active_raw.data(), active_raw.size() * sizeof(int), cudaMemcpyHostToDevice));
    CHECK_CUDA_ERROR_NON_OO(cudaMemset(d_notch, 0, n_freq));
    CHECK_CUDA_ERROR_NON_OO(cudaMemset(d_spatial, 0, n_freq));
    CHECK_CUDA_ERROR_NON_OO(cudaMemset(d_ab_mean, 0, sizeof(float)));
    CHECK_CUDA_ERROR_NON_OO(cudaMemset(d_ab_mad, 0, sizeof(float)));
    CHECK_CUDA_ERROR_NON_OO(cudaMemset(d_hits, 0, n_freq * sizeof(std::uint16_t)));
    CHECK_CUDA_ERROR_NON_OO(cudaMemset(d_hold, 0, n_freq * sizeof(std::uint16_t)));
    CHECK_CUDA_ERROR_NON_OO(cudaMemset(d_reason, 0, n_freq));

    std::mt19937 rng(999);
    std::normal_distribution<float> nd(0.0f, 1.2f);
    auto fill_gaussian = [&]() {
        for (std::size_t t = 0; t < n_time; ++t) {
            for (std::size_t f = 0; f < n_freq; ++f) {
                for (int raw : active_raw) {
                    h_volt[(t * n_freq + f) * n_elem + raw] =
                        pack_int4x2(static_cast<int>(std::llround(nd(rng))),
                                    static_cast<int>(std::llround(nd(rng))));
                }
            }
        }
    };

    kotekan::RfiMitigationConfig cfg;
    cfg.enable_persistent_ema = false;
    cfg.enable_array_burst_detector = true;
    cfg.array_burst_min_occupancy = 0.90f;
    cfg.array_burst_sigma_threshold = 4.5f;
    cfg.enable_persistence_lock = true;
    cfg.persistence_trigger_frames = 2;
    cfg.persistence_hold_frames = 3;
    cfg.persistence_trigger_fraction = 0.50f;
    cfg.excision_mode = kotekan::RfiExcisionMode::NOISE_REPLACE;

    kotekan::RfiPersistentState st;
    st.d_array_burst_ema_mean = d_ab_mean;
    st.d_array_burst_ema_mad = d_ab_mad;
    st.d_persist_hit_count = d_hits;
    st.d_persist_hold_rem = d_hold;
    st.d_persist_reason = d_reason;

    std::vector<std::uint8_t> h_spatial(n_freq, 0);
    h_spatial[12] = 1; // Spatial-managed channel must NOT be static/MAD excised
    CHECK_CUDA_ERROR_NON_OO(cudaMemcpy(d_spatial, h_spatial.data(), n_freq, cudaMemcpyHostToDevice));

    // Frame 0: inject narrowband FRB-like burst on ch=20 chunks 10..12, broadband array burst on chunk 30 (all chans),
    // and persistent CW tone on ch=12 (spatial managed) and ch=40 (non-spatial).
    fill_gaussian();
    for (std::size_t t = 10 * chunk_size; t < 13 * chunk_size; ++t) {
        for (int raw : active_raw) {
            h_volt[(t * n_freq + 20) * n_elem + raw] = pack_int4x2(6, -6);
        }
    }
    for (std::size_t t = 30 * chunk_size; t < 31 * chunk_size; ++t) {
        for (std::size_t f = 0; f < n_freq; ++f) {
            for (int raw : active_raw) {
                h_volt[(t * n_freq + f) * n_elem + raw] = pack_int4x2(5, 5);
            }
        }
    }
    for (std::size_t t = 0; t < n_time; ++t) {
        for (int raw : active_raw) {
            h_volt[(t * n_freq + 12) * n_elem + raw] = pack_int4x2(5, 0);
            h_volt[(t * n_freq + 40) * n_elem + raw] = pack_int4x2(5, 0);
        }
    }
    CHECK_CUDA_ERROR_NON_OO(cudaMemcpy(d_volt, h_volt.data(), h_volt.size(), cudaMemcpyHostToDevice));

    kotekan::launch_inspect_rfi_chunks_v2(
        d_volt, d_active, static_cast<int>(active_raw.size()), d_p, d_sk, d_sat, d_s1, d_s2, d_neff,
        n_time, n_freq, n_elem, chunk_size, 1, nullptr, kotekan::DirectInputFormat::INT4X2);
    kotekan::launch_evaluate_rfi_flags_v2(
        d_p, d_sk, d_sat, d_s1, d_s2, d_neff, d_notch, d_spatial, nullptr, d_mask, d_stats, d_vc,
        n_time, chunk_size, n_chunks, n_freq, static_cast<int>(active_raw.size()), eff_samples,
        cfg, nullptr, nullptr, st);
    kotekan::launch_excise_rfi_chunks(
        d_volt, d_mask, nullptr, d_p, n_time, n_freq, n_elem, chunk_size,
        kotekan::RfiExcisionMode::NOISE_REPLACE, kotekan::DirectInputFormat::INT4X2,
        0x123456ULL, nullptr);
    CHECK_CUDA_ERROR_NON_OO(cudaDeviceSynchronize());

    std::vector<kotekan::RfiChannelStats> h_stats(n_freq);
    std::vector<std::uint8_t> h_mask(n_chunks * n_freq);
    std::vector<std::uint32_t> h_vc(n_freq);
    CHECK_CUDA_ERROR_NON_OO(cudaMemcpy(h_stats.data(), d_stats, h_stats.size() * sizeof(kotekan::RfiChannelStats), cudaMemcpyDeviceToHost));
    CHECK_CUDA_ERROR_NON_OO(cudaMemcpy(h_mask.data(), d_mask, h_mask.size(), cudaMemcpyDeviceToHost));
    CHECK_CUDA_ERROR_NON_OO(cudaMemcpy(h_vc.data(), d_vc, h_vc.size() * sizeof(std::uint32_t), cudaMemcpyDeviceToHost));
    CHECK_CUDA_ERROR_NON_OO(cudaMemcpy(h_volt.data(), d_volt, h_volt.size(), cudaMemcpyDeviceToHost));

    // Check broadband burst flagged chunk 30 on ch=5 with RFI_EXT_ARRAY_BURST
    if ((h_stats[5].flag_bits & kotekan::RFI_EXT_ARRAY_BURST) == 0U
        || (h_mask[30 * n_freq + 5] & kotekan::RFI_TIME_BURST) == 0U) {
        std::printf("  FAIL: broadband array burst not detected on ch=5 chunk=30 (bits=0x%x)\n",
                    h_stats[5].flag_bits);
        return false;
    }
    // Check spatial-managed ch=12 is NOT excised by FREQ_MAD or SK_CW_TONE in chunk mask,
    // keeps valid_counts intact (aside from broadband burst chunk 30), and sets RFI_EXT_SPATIAL_MANAGED
    if ((h_stats[12].flag_bits & kotekan::RFI_EXT_SPATIAL_MANAGED) == 0U
        || (h_mask[0 * n_freq + 12] & (kotekan::RFI_FREQ_MAD | kotekan::RFI_SK_CW_TONE | kotekan::RFI_STATIC_NOTCH)) != 0U
        || h_vc[12] < (n_chunks - 2) * chunk_size) {
        std::printf("  FAIL: spatial-managed ch=12 unexpected (stats=0x%x, mask0=0x%x, vc=%u)\n",
                    h_stats[12].flag_bits, h_mask[0 * n_freq + 12], h_vc[12]);
        return false;
    }
    // Check ch=40 non-spatial CW was flagged and excised via noise_replace (non-zero varied samples, vc=0)
    if ((h_stats[40].flag_bits & kotekan::RFI_FREQ_MAD) == 0U || h_vc[40] != 0U) {
        std::printf("  FAIL: ch=40 noise_replace failed (bits=0x%x, vc=%u)\n",
                    h_stats[40].flag_bits, h_vc[40]);
        return false;
    }
    int unique_bytes = 0;
    std::uint8_t first_b = h_volt[(0 * n_freq + 40) * n_elem + active_raw[0]].val;
    for (std::size_t t = 1; t < 64; ++t) {
        if (h_volt[(t * n_freq + 40) * n_elem + active_raw[0]].val != first_b) {
            unique_bytes++;
        }
    }
    if (unique_bytes == 0) {
        std::printf("  FAIL: noise_replace produced constant values on ch=40\n");
        return false;
    }

    // Frame 1: keep ch=40 dirty to trigger persistence lock (persistence_trigger_frames = 2)
    fill_gaussian();
    for (std::size_t t = 0; t < n_time; ++t) {
        for (int raw : active_raw) {
            h_volt[(t * n_freq + 40) * n_elem + raw] = pack_int4x2(5, 0);
        }
    }
    // Also inject a single-channel bright pulse on ch=25 chunk=15 to verify array-burst FRB guard does NOT trigger
    for (std::size_t t = 15 * chunk_size; t < 16 * chunk_size; ++t) {
        for (int raw : active_raw) {
            h_volt[(t * n_freq + 25) * n_elem + raw] = pack_int4x2(7, 7);
        }
    }
    CHECK_CUDA_ERROR_NON_OO(cudaMemcpy(d_volt, h_volt.data(), h_volt.size(), cudaMemcpyHostToDevice));
    kotekan::launch_inspect_rfi_chunks_v2(
        d_volt, d_active, static_cast<int>(active_raw.size()), d_p, d_sk, d_sat, d_s1, d_s2, d_neff,
        n_time, n_freq, n_elem, chunk_size, 1, nullptr, kotekan::DirectInputFormat::INT4X2);
    kotekan::launch_evaluate_rfi_flags_v2(
        d_p, d_sk, d_sat, d_s1, d_s2, d_neff, d_notch, d_spatial, nullptr, d_mask, d_stats, d_vc,
        n_time, chunk_size, n_chunks, n_freq, static_cast<int>(active_raw.size()), eff_samples,
        cfg, nullptr, nullptr, st);
    CHECK_CUDA_ERROR_NON_OO(cudaDeviceSynchronize());
    CHECK_CUDA_ERROR_NON_OO(cudaMemcpy(h_stats.data(), d_stats, h_stats.size() * sizeof(kotekan::RfiChannelStats), cudaMemcpyDeviceToHost));
    if ((h_stats[5].flag_bits & kotekan::RFI_EXT_ARRAY_BURST) != 0U) {
        std::printf("  FAIL: single-channel FRB pulse triggered broadband array_burst!\n");
        return false;
    }

    // Frame 2: clean ch=40 -> persistence lock must hold ch=40 flagged
    fill_gaussian();
    CHECK_CUDA_ERROR_NON_OO(cudaMemcpy(d_volt, h_volt.data(), h_volt.size(), cudaMemcpyHostToDevice));
    kotekan::launch_inspect_rfi_chunks_v2(
        d_volt, d_active, static_cast<int>(active_raw.size()), d_p, d_sk, d_sat, d_s1, d_s2, d_neff,
        n_time, n_freq, n_elem, chunk_size, 1, nullptr, kotekan::DirectInputFormat::INT4X2);
    kotekan::launch_evaluate_rfi_flags_v2(
        d_p, d_sk, d_sat, d_s1, d_s2, d_neff, d_notch, d_spatial, nullptr, d_mask, d_stats, d_vc,
        n_time, chunk_size, n_chunks, n_freq, static_cast<int>(active_raw.size()), eff_samples,
        cfg, nullptr, nullptr, st);
    CHECK_CUDA_ERROR_NON_OO(cudaDeviceSynchronize());
    CHECK_CUDA_ERROR_NON_OO(cudaMemcpy(h_stats.data(), d_stats, h_stats.size() * sizeof(kotekan::RfiChannelStats), cudaMemcpyDeviceToHost));
    if ((h_stats[40].flag_bits & kotekan::RFI_EXT_PERSISTENCE_LOCK) == 0U
        || h_stats[40].flagged_chunk_fraction < 0.99f) {
        std::printf("  FAIL: persistence lock did not hold ch=40 (bits=0x%x, frac=%.2f)\n",
                    h_stats[40].flag_bits, h_stats[40].flagged_chunk_fraction);
        return false;
    }

    // Frame 3: 64 active antennas with steady correlated sky source (SNR_ant = 0.25) + noise.
    // Multi-depth array SK must NOT false-trigger across clean sky channels.
    std::vector<int> all_ants(n_elem);
    for (std::size_t e = 0; e < n_elem; ++e) {
        all_ants[e] = static_cast<int>(e);
    }
    int* d_all64 = nullptr;
    CHECK_CUDA_ERROR_NON_OO(cudaMalloc(&d_all64, n_elem * sizeof(int)));
    CHECK_CUDA_ERROR_NON_OO(cudaMemcpy(d_all64, all_ants.data(), n_elem * sizeof(int), cudaMemcpyHostToDevice));
    for (std::size_t t = 0; t < n_time; ++t) {
        for (std::size_t f = 0; f < n_freq; ++f) {
            const float sr = nd(rng) * 0.5f;
            const float si = nd(rng) * 0.5f;
            for (std::size_t e = 0; e < n_elem; ++e) {
                const int re = static_cast<int>(std::llround(sr + nd(rng)));
                const int im = static_cast<int>(std::llround(si + nd(rng)));
                h_volt[(t * n_freq + f) * n_elem + e] = pack_int4x2(re, im);
            }
        }
    }
    CHECK_CUDA_ERROR_NON_OO(cudaMemcpy(d_volt, h_volt.data(), h_volt.size(), cudaMemcpyHostToDevice));
    kotekan::RfiMitigationConfig cfg_sky;
    cfg_sky.enable_persistent_ema = false;
    cfg_sky.enable_persistence_lock = false;
    kotekan::launch_inspect_rfi_chunks_v2(
        d_volt, d_all64, static_cast<int>(n_elem), d_p, d_sk, d_sat, d_s1, d_s2, d_neff,
        n_time, n_freq, n_elem, chunk_size, 1, nullptr, kotekan::DirectInputFormat::INT4X2);
    kotekan::launch_evaluate_rfi_flags_v2(
        d_p, d_sk, d_sat, d_s1, d_s2, d_neff, d_notch, nullptr, nullptr, d_mask, d_stats, d_vc,
        n_time, chunk_size, n_chunks, n_freq, static_cast<int>(n_elem), eff_samples,
        cfg_sky, nullptr, nullptr, kotekan::RfiPersistentState{});
    CHECK_CUDA_ERROR_NON_OO(cudaDeviceSynchronize());
    CHECK_CUDA_ERROR_NON_OO(cudaMemcpy(h_stats.data(), d_stats, h_stats.size() * sizeof(kotekan::RfiChannelStats), cudaMemcpyDeviceToHost));
    float max_sky_fp = 0.0f;
    for (std::size_t f = 0; f < n_freq; ++f) {
        max_sky_fp = std::max(max_sky_fp, h_stats[f].flagged_chunk_fraction);
    }
    cudaFree(d_all64);
    if (max_sky_fp > 0.05f) {
        std::printf("  FAIL: correlated sky source triggered multidepth_sk false positive (max_frac=%.2f)\n",
                    max_sky_fp);
        return false;
    }

    cudaFree(d_volt);
    cudaFree(d_active);
    cudaFree(d_p);
    cudaFree(d_sk);
    cudaFree(d_sat);
    cudaFree(d_s1);
    cudaFree(d_s2);
    cudaFree(d_neff);
    cudaFree(d_notch);
    cudaFree(d_spatial);
    cudaFree(d_mask);
    cudaFree(d_stats);
    cudaFree(d_vc);
    cudaFree(d_ab_mean);
    cudaFree(d_ab_mad);
    cudaFree(d_hits);
    cudaFree(d_hold);
    cudaFree(d_reason);

    std::printf("  PASS: array burst + FRB guard + persistence lock + noise_replace + spatial handoff ok\n");
    return true;
}

bool test_fast_slow_bridge() {
    std::printf("[Test 5/5] FastSlowBridge Decoupled Snapshot Publishing & Matching...\n");
    auto& bridge = kotekan::charts_fast_slow::FastSlowBridge::instance();

    auto snap = std::make_shared<kotekan::charts_fast_slow::SpatialFilterSnapshot>();
    snap->num_freq = 336;
    snap->num_elements = 64;
    snap->channel_active.assign(336, 0);
    snap->channel_active[42] = 1;
    bridge.publish_spatial_filter("/test_klt", 300000000.0, 336, snap);

    const std::uint64_t g1 = bridge.latest_spatial_filter_generation("/test_klt", 300000000.0, 336);
    auto got = bridge.get_spatial_filter("/test_klt", 300000000.0, 336);
    if (g1 == 0 || !got || got->channel_active[42] != 1) {
        std::printf("  FAIL: spatial filter bridge lookup failed\n");
        return false;
    }

    bridge.publish_spatial_managed_channels(300000000.0, 336, std::vector<std::uint8_t>(336, 1));
    auto sm = bridge.get_spatial_managed_channels(300000000.0, 336);
    if (!sm || sm->managed_channels.size() != 336 || sm->managed_channels[0] != 1) {
        std::printf("  FAIL: spatial managed channels bridge failed\n");
        return false;
    }

    std::printf("  PASS: FastSlowBridge generation=%llu verified\n",
                static_cast<unsigned long long>(g1));
    return true;
}

bool test_klt_engine_off_zenith_protection() {
    std::printf("[Test 2b] KLT engine: beam on a bright off-zenith protected source...\n");
    const int N = 64, F = 1, bs = 2;
    const double n_samp = 614400.0;
    const auto pos = build_charts_positions_desc(N, 0.6f);
    charts_klt::KltSpatialFilterParams params;
    params.num_elements = N;
    params.num_freq = F;
    params.block_size = bs;
    params.samples_per_frame = n_samp;
    params.freqs_hz = {350.0e6};
    params.pos_x_m.resize(N);
    params.pos_y_m.resize(N);
    params.pos_z_m.resize(N);
    for (int e = 0; e < N; ++e) {
        params.pos_x_m[e] = pos[e].x;
        params.pos_y_m[e] = pos[e].y;
        params.pos_z_m[e] = pos[e].z;
    }
    params.protect_sun = false;
    params.protect_tracked_beams = true;

    charts_klt::KltSpatialFilterEngine engine(params);
    const double k = kTwoPi * params.freqs_hz[0] / kC;
    const double ls = -0.25, ms = 0.30, ns = std::sqrt(1.0 - ls * ls - ms * ms);
    const double li = 0.35, mi = -0.20;
    std::vector<cplx> a_s(N), a_i(N);
    for (int e = 0; e < N; ++e) {
        a_s[e] = std::polar(1.0, -k * (pos[e].x * ls + pos[e].y * ms));
        a_i[e] = std::polar(1.0, -k * (pos[e].x * li + pos[e].y * mi));
    }
    std::vector<cplx> R(static_cast<std::size_t>(N) * N);
    for (int i = 0; i < N; ++i) {
        for (int j = 0; j < N; ++j) {
            R[static_cast<std::size_t>(i) * N + j] = 1000.0 * a_s[i] * std::conj(a_s[j])
                + 300.0 * a_i[i] * std::conj(a_i[j])
                + ((i == j) ? cplx(2.88, 0.0) : cplx(0.0, 0.0));
        }
    }
    std::vector<std::int64_t> vis_sum(engine.vis_elements_per_frame(), 0);
    pack_hermitian_to_astron_int64(R, N, bs, n_samp, vis_sum.data());
    std::vector<std::uint64_t> valid_counts(F, static_cast<std::uint64_t>(n_samp));
    std::vector<std::uint8_t> mask_all(N, 1);
    std::vector<std::array<double, 3>> prot_dirs = {{ls, ms, ns}};
    kotekan::charts_fast_slow::SpatialFilterSnapshot snap;
    charts_klt::KltDiagnostics diag;
    if (!engine.solve_from_accumulated(vis_sum, valid_counts, 1, mask_all, prot_dirs,
                                       1796443200.0, snap, diag)
        || snap.channel_active[0] != 1) {
        std::printf("  FAIL: no active channel\n");
        return false;
    }
    std::vector<cplx> u(N, cplx(0.0, 0.0));
    for (int i = 0; i < N; ++i) {
        for (int j = 0; j < N; ++j) {
            const std::size_t off = (static_cast<std::size_t>(i) * N + j) * 2;
            u[i] += cplx(snap.operators_re_im[off], snap.operators_re_im[off + 1]) * a_s[j];
        }
    }
    cplx s_u(0.0, 0.0);
    for (int i = 0; i < N; ++i) {
        s_u += std::conj(a_s[i]) * u[i];
    }
    cplx y_s(0.0, 0.0), y_i(0.0, 0.0), das_i(0.0, 0.0);
    for (int e = 0; e < N; ++e) {
        const cplx w = std::conj(static_cast<double>(N) * u[e] / s_u); // conj(b), |s|^2 = N
        y_s += w * a_s[e];
        y_i += w * a_i[e];
        das_i += std::conj(a_s[e]) * a_i[e];
    }
    const double tracked_db = 20.0 * std::log10(std::abs(y_s) / N);
    const double supp_db =
        20.0 * std::log10(std::abs(das_i) / std::max(1.0e-12, std::abs(y_i)));
    if (std::abs(tracked_db) > 0.1 || supp_db < 25.0) {
        std::printf("  FAIL: tracked source %.2f dB (|.| <= 0.1 expected), interferer suppression "
                    "%.2f dB\n",
                    tracked_db, supp_db);
        return false;
    }
    std::printf("  PASS: tracked protected source %.3f dB, interferer suppression %.1f dB\n",
                tracked_db, supp_db);
    return true;
}

bool test_klt_gain_weighting_modes() {
    std::printf("[Test 2c] GPU KLT gain-weighting modes: plain 1/g for KLT, weighted for DAS...\n");
    // GPU regression test: non-unit element gains |g| = 1 +/- 30% corrupt the raw element
    // voltages (x_e = g_e * v_e). KLT is solved with params.gains = g (plain 1/g correctors
    // inside KLT). DAS correctors are computed for inverse / phase_only / matched / inverse+
    // SEFD. The GPU KLT kernel must use plain 1/g correctors so KLT nulls survive; feeding
    // phase_only/matched/SEFD correctors into the kernel degrades nulls (proving the bug).
    const std::size_t n_time = 1024;
    const std::size_t n_freq = 2;
    const std::size_t n_elem = 64;
    const std::size_t max_beams = 4;
    const float spacing = 0.6f;

    const auto h_pos = build_charts_positions_desc(static_cast<int>(n_elem), spacing);
    const std::vector<double> freqs_hz = {350.0e6, 350.3e6};
    std::vector<double> h_wavenum(n_freq);
    for (std::size_t f = 0; f < n_freq; ++f) {
        h_wavenum[f] = kTwoPi * freqs_hz[f] / kC;
    }

    // Protected off-zenith source (ls, ms) and interferer (li, mi)
    const double ls = -0.25, ms = 0.30, ns = std::sqrt(1.0 - ls * ls - ms * ms);
    const double li = 0.35, mi = -0.20, ni = std::sqrt(1.0 - li * li - mi * mi);

    // Non-unit element gains: |g| in [0.7, 1.3], random phases
    std::mt19937 rng(20241210);
    std::normal_distribution<double> nd(0.0, 1.0);
    std::vector<cplx> g(n_elem, cplx(1.0, 0.0));
    for (std::size_t e = 0; e < n_elem; ++e) {
        const double amp = 0.7 + 0.6 * nd(rng);
        const double ph = 2.0 * kPi * nd(rng);
        g[static_cast<std::size_t>(e)] = cplx(amp * std::cos(ph), amp * std::sin(ph));
    }

    // Build covariance R = sum_t v v^H where v_e = g_e * (steering toward protected source
    // + interferer + noise), for channel 0 only (channel 1 is clean)
    charts_klt::KltSpatialFilterParams params;
    params.num_elements = static_cast<int>(n_elem);
    params.num_freq = static_cast<int>(n_freq);
    params.block_size = 2;
    params.samples_per_frame = static_cast<double>(n_time);
    params.freqs_hz = freqs_hz;
    params.pos_x_m.resize(n_elem);
    params.pos_y_m.resize(n_elem);
    params.pos_z_m.resize(n_elem);
    for (std::size_t e = 0; e < n_elem; ++e) {
        params.pos_x_m[e] = h_pos[e].x;
        params.pos_y_m[e] = h_pos[e].y;
        params.pos_z_m[e] = h_pos[e].z;
    }
    params.gains.resize(n_freq * n_elem, cplx(1.0, 0.0));
    for (std::size_t e = 0; e < n_elem; ++e) {
        params.gains[static_cast<std::size_t>(0) * n_elem + e] = g[e];  // channel 0 has gains
        params.gains[static_cast<std::size_t>(1) * n_elem + e] = cplx(1.0, 0.0);  // channel 1 unity
    }
    params.protect_sun = false;
    params.protect_tracked_beams = true;
    params.rfi_eigenvalue_ratio_threshold = 8.0;
    params.mode_eigenvalue_ratio_threshold = 5.0;
    params.max_null_modes = 4;
    params.diagonal_loading = 0.05;
    params.max_wng_db = 6.0;

    charts_klt::KltSpatialFilterEngine engine(params);
    const std::size_t ints_per_freq = engine.vis_elements_per_frame() / n_freq;
    std::vector<std::int64_t> vis_sum(engine.vis_elements_per_frame(), 0);
    std::vector<std::uint64_t> valid_counts(n_freq, static_cast<std::uint64_t>(n_time));

    for (std::size_t f = 0; f < n_freq; ++f) {
        const double k = h_wavenum[f];
        std::vector<cplx> R(static_cast<std::size_t>(n_elem) * n_elem, cplx(0.0, 0.0));
        const bool use_gains = (f == 0);
        for (std::size_t t = 0; t < n_time; ++t) {
            const cplx s_s(nd(rng) * 1.5, nd(rng) * 1.5);   // bright protected source
            const cplx s_i(nd(rng) * 3.0, nd(rng) * 3.0);   // bright interferer
            const cplx n_e(nd(rng) * 0.5, nd(rng) * 0.5);   // thermal noise
            std::vector<cplx> v_row(n_elem);
            for (std::size_t e = 0; e < n_elem; ++e) {
                const double ds = h_pos[e].x * ls + h_pos[e].y * ms + h_pos[e].z * ns;
                const double di = h_pos[e].x * li + h_pos[e].y * mi + h_pos[e].z * ni;
                const cplx v = s_s * std::polar(1.0, -k * ds)
                             + s_i * std::polar(1.0, -k * di)
                             + n_e;
                const cplx ve = use_gains ? g[static_cast<std::size_t>(e)] * v : v;
                const int qr = std::max(-7, std::min(7, static_cast<int>(std::llround(ve.real()))));
                const int qi = std::max(-7, std::min(7, static_cast<int>(std::llround(ve.imag()))));
                v_row[e] = cplx(static_cast<double>(qr), static_cast<double>(qi));
            }
            for (std::size_t i = 0; i < n_elem; ++i) {
                for (std::size_t j = i; j < n_elem; ++j) {
                    R[i * n_elem + j] += v_row[i] * std::conj(v_row[j]);
                }
            }
        }
        for (std::size_t i = 0; i < n_elem; ++i) {
            for (std::size_t j = 0; j < i; ++j) {
                R[i * n_elem + j] = std::conj(R[j * n_elem + i]);
            }
        }
        pack_hermitian_to_astron_int64(R, static_cast<int>(n_elem), 2, 1.0,
                                       &vis_sum[f * ints_per_freq]);
    }

    // Solve KLT operators (channel 0 active due to interferer, channel 1 clean)
    std::vector<std::uint8_t> mask_all(n_elem, 1);
    std::vector<std::array<double, 3>> prot = {{ls, ms, ns}};
    kotekan::charts_fast_slow::SpatialFilterSnapshot snap;
    charts_klt::KltDiagnostics diag;
    if (!engine.solve_from_accumulated(vis_sum, valid_counts, 1, mask_all, prot,
                                       1796443200.0, snap, diag)) {
        std::printf("  FAIL: KLT solve failed\n");
        return false;
    }
    if (snap.channel_active[0] != 1) {
        std::printf("  FAIL: expected channel 0 active in KLT snapshot\n");
        return false;
    }

    // Allocate GPU buffers
    kotekan::int4x2_t* d_packed_intf = nullptr;
    float2* d_weights = nullptr;
    kotekan::DirectDirection3D* d_dirs = nullptr;
    double* d_wavenum = nullptr;
    float3* d_pos = nullptr;
    float* d_taper = nullptr;
    float2* d_spatial_ops = nullptr;
    std::uint8_t* d_spatial_active = nullptr;
    float2* d_cal_gains = nullptr;
    float2* d_klt_correctors = nullptr;
    float2* d_out_fp32 = nullptr;
    float* d_pwr_fp32 = nullptr;

    const std::size_t out_elems = n_time * n_freq * max_beams;
    CHECK_CUDA_ERROR_NON_OO(cudaMalloc(&d_packed_intf, n_time * n_freq * n_elem * sizeof(kotekan::int4x2_t)));
    CHECK_CUDA_ERROR_NON_OO(cudaMalloc(&d_weights, max_beams * n_freq * n_elem * sizeof(float2)));
    CHECK_CUDA_ERROR_NON_OO(cudaMalloc(&d_dirs, max_beams * sizeof(kotekan::DirectDirection3D)));
    CHECK_CUDA_ERROR_NON_OO(cudaMalloc(&d_wavenum, n_freq * sizeof(double)));
    CHECK_CUDA_ERROR_NON_OO(cudaMalloc(&d_pos, n_elem * sizeof(float3)));
    CHECK_CUDA_ERROR_NON_OO(cudaMalloc(&d_taper, n_elem * sizeof(float)));
    CHECK_CUDA_ERROR_NON_OO(cudaMalloc(&d_spatial_ops, snap.operators_re_im.size() * sizeof(float)));
    CHECK_CUDA_ERROR_NON_OO(cudaMalloc(&d_spatial_active, n_freq));
    CHECK_CUDA_ERROR_NON_OO(cudaMalloc(&d_cal_gains, n_freq * n_elem * sizeof(float2)));
    CHECK_CUDA_ERROR_NON_OO(cudaMalloc(&d_klt_correctors, n_freq * n_elem * sizeof(float2)));
    CHECK_CUDA_ERROR_NON_OO(cudaMalloc(&d_out_fp32, out_elems * sizeof(float2)));
    CHECK_CUDA_ERROR_NON_OO(cudaMalloc(&d_pwr_fp32, max_beams * n_freq * sizeof(float)));

    // Interferer-only frame (dithered)
    std::vector<kotekan::int4x2_t> h_packed_intf(n_time * n_freq * n_elem);
    for (std::size_t f = 0; f < n_freq; ++f) {
        const double k = h_wavenum[f];
        const bool use_gains = (f == 0);
        for (std::size_t t = 0; t < n_time; ++t) {
            const cplx s_i(nd(rng) * 3.0, nd(rng) * 3.0);
            const cplx dither(nd(rng) * 0.5, nd(rng) * 0.5);
            for (std::size_t e = 0; e < n_elem; ++e) {
                const double di = h_pos[e].x * li + h_pos[e].y * mi + h_pos[e].z * ni;
                const cplx v = s_i * std::polar(1.0, -k * di) + dither;
                const cplx ve = use_gains ? g[static_cast<std::size_t>(e)] * v : v;
                h_packed_intf[(t * n_freq + f) * n_elem + e] =
                    pack_int4x2(static_cast<int>(std::llround(ve.real())),
                                static_cast<int>(std::llround(ve.imag())));
            }
        }
    }

    std::vector<float> h_taper(n_elem, 1.0f / std::sqrt(static_cast<float>(n_elem)));
    std::vector<kotekan::DirectDirection3D> h_dirs(max_beams);
    h_dirs[0] = {static_cast<float>(ls), static_cast<float>(ms), static_cast<float>(ns)};  // beam 0: protected source
    h_dirs[1] = {static_cast<float>(li), static_cast<float>(mi), static_cast<float>(ni)};  // beam 1: interferer
    for (std::size_t b = 2; b < max_beams; ++b) {
        const float l = -0.3f + 0.04f * static_cast<float>(b);
        const float m = 0.1f;
        h_dirs[b] = {l, m, std::sqrt(1.0f - l * l - m * m)};
    }

    CHECK_CUDA_ERROR_NON_OO(cudaMemcpy(d_packed_intf, h_packed_intf.data(),
                                       h_packed_intf.size() * sizeof(kotekan::int4x2_t),
                                       cudaMemcpyHostToDevice));
    CHECK_CUDA_ERROR_NON_OO(cudaMemcpy(d_dirs, h_dirs.data(),
                                       max_beams * sizeof(kotekan::DirectDirection3D),
                                       cudaMemcpyHostToDevice));
    CHECK_CUDA_ERROR_NON_OO(cudaMemcpy(d_wavenum, h_wavenum.data(),
                                       n_freq * sizeof(double), cudaMemcpyHostToDevice));
    CHECK_CUDA_ERROR_NON_OO(cudaMemcpy(d_pos, h_pos.data(),
                                       n_elem * sizeof(float3), cudaMemcpyHostToDevice));
    CHECK_CUDA_ERROR_NON_OO(cudaMemcpy(d_taper, h_taper.data(),
                                       n_elem * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA_ERROR_NON_OO(cudaMemcpy(d_spatial_ops, snap.operators_re_im.data(),
                                       snap.operators_re_im.size() * sizeof(float),
                                       cudaMemcpyHostToDevice));
    CHECK_CUDA_ERROR_NON_OO(cudaMemcpy(d_spatial_active, snap.channel_active.data(),
                                       n_freq, cudaMemcpyHostToDevice));

    // Compute DAS correctors for each weighting mode (host side)
    std::vector<int> elem_to_ant(n_elem);
    for (std::size_t e = 0; e < n_elem; ++e) elem_to_ant[static_cast<std::size_t>(e)] = static_cast<int>(e);
    std::vector<charts_klt::cplx> gains_file(n_freq * n_elem, cplx(1.0, 0.0));
    for (std::size_t e = 0; e < n_elem; ++e) {
        gains_file[static_cast<std::size_t>(0) * n_elem + e] = g[e];
    }
    int dropped = 0;
    auto corr_inv = charts_mvdr::calibration_correctors(
        gains_file, static_cast<int>(n_freq), static_cast<int>(n_elem), elem_to_ant,
        &dropped, charts_mvdr::GainWeightMode::inverse, 0.0f);
    auto corr_ph = charts_mvdr::calibration_correctors(
        gains_file, static_cast<int>(n_freq), static_cast<int>(n_elem), elem_to_ant,
        &dropped, charts_mvdr::GainWeightMode::phase_only, 0.0f);

    // Plain 1/g KLT correctors (inverse, no SEFD)
    auto corr_klt = charts_mvdr::calibration_correctors(
        gains_file, static_cast<int>(n_freq), static_cast<int>(n_elem), elem_to_ant,
        &dropped, charts_mvdr::GainWeightMode::inverse, 0.0f);

    // Upload correctors to GPU
    std::vector<float2> h_cal_inv(n_freq * n_elem), h_cal_ph(n_freq * n_elem),
        h_cal_klt(n_freq * n_elem);
    for (std::size_t i = 0; i < n_freq * n_elem; ++i) {
        h_cal_inv[i] = make_float2(static_cast<float>(corr_inv[i].real()),
                                   static_cast<float>(corr_inv[i].imag()));
        h_cal_ph[i] = make_float2(static_cast<float>(corr_ph[i].real()),
                                  static_cast<float>(corr_ph[i].imag()));
        h_cal_klt[i] = make_float2(static_cast<float>(corr_klt[i].real()),
                                   static_cast<float>(corr_klt[i].imag()));
    }

    // Evaluate beam power for a given corrector buffer on GPU
    auto eval_power = [&](const float2* d_correctors, std::uint64_t beam_cal_mask,
                          std::vector<float>& power) -> bool {
        kotekan::launch_generate_steering_weights_tapered(
            d_weights, nullptr, d_dirs, nullptr, d_wavenum, d_pos, d_taper, d_correctors,
            max_beams, n_freq, n_elem, n_time, false, 1.0e-4f, nullptr, beam_cal_mask);
        if (d_correctors == d_klt_correctors) {
            // Apply KLT spatial filter with plain 1/g correctors
            kotekan::launch_apply_klt_spatial_filter_weights(
                d_weights, d_dirs, d_wavenum, d_pos, d_taper, d_klt_correctors, d_spatial_ops,
                d_spatial_active, max_beams, n_freq, n_elem, snap.max_wng_linear, nullptr,
                beam_cal_mask);
        }
        kotekan::launch_reduce_beam_power(d_out_fp32, d_pwr_fp32, n_time, n_freq, max_beams,
                                          max_beams);
        CHECK_CUDA_ERROR_NON_OO(cudaDeviceSynchronize());
        power.resize(max_beams * n_freq);
        CHECK_CUDA_ERROR_NON_OO(cudaMemcpy(power.data(), d_pwr_fp32,
                                           power.size() * sizeof(float),
                                           cudaMemcpyDeviceToHost));
        return true;
    };

    const std::uint64_t all_beams = ~0ULL;

    // DAS with inverse correctors (weighted)
    CHECK_CUDA_ERROR_NON_OO(cudaMemcpy(d_cal_gains, h_cal_inv.data(),
                                       h_cal_inv.size() * sizeof(float2),
                                       cudaMemcpyHostToDevice));
    std::vector<float> pwr_das_inv;
    if (!eval_power(d_cal_gains, all_beams, pwr_das_inv)) return false;

    // KLT with plain 1/g correctors (should null interferer, protect source)
    CHECK_CUDA_ERROR_NON_OO(cudaMemcpy(d_klt_correctors, h_cal_klt.data(),
                                       h_cal_klt.size() * sizeof(float2),
                                       cudaMemcpyHostToDevice));
    std::vector<float> pwr_klt;
    if (!eval_power(d_klt_correctors, all_beams, pwr_klt)) return false;

    // Evaluate on channel 0 (RFI channel): beam 0 = protected source, beam 1 = interferer
    const std::size_t ch0 = 0;
    const float das_inv_p0 = pwr_das_inv[0 * n_freq + ch0];   // DAS beam 0 (protected)
    const float das_inv_p1 = pwr_das_inv[1 * n_freq + ch0];   // DAS beam 1 (interferer)
    const float klt_p0 = pwr_klt[0 * n_freq + ch0];           // KLT beam 0 (protected)
    const float klt_p1 = pwr_klt[1 * n_freq + ch0];           // KLT beam 1 (interferer)

    const double prot_db = 20.0 * std::log10(std::sqrt(klt_p0) / std::sqrt(das_inv_p0));
    const double supp_db =
        10.0 * std::log10(das_inv_p1 / std::max(1.0e-12f, klt_p1));

    std::printf("  ch0: DAS_inv p0=%.4f p1=%.4f | KLT p0=%.4f p1=%.4f | prot=%.2f dB supp=%.2f dB\n",
                das_inv_p0, das_inv_p1, klt_p0, klt_p1, prot_db, supp_db);

    if (std::abs(prot_db) > 0.1) {
        std::printf("  FAIL: protected source off by %.2f dB (|.| <= 0.1 expected)\n", prot_db);
        return false;
    }
    if (supp_db < 25.0) {
        std::printf("  FAIL: interferer suppression %.2f dB (< 25 dB expected)\n", supp_db);
        return false;
    }

    // Verify that feeding phase_only/matched correctors into the KLT kernel degrades nulls
    // (proves the bug: weighted correctors destroy KLT nulls)
    CHECK_CUDA_ERROR_NON_OO(cudaMemcpy(d_klt_correctors, h_cal_ph.data(),
                                       h_cal_ph.size() * sizeof(float2),
                                       cudaMemcpyHostToDevice));
    std::vector<float> pwr_klt_ph;
    if (!eval_power(d_klt_correctors, all_beams, pwr_klt_ph)) return false;
    const float klt_ph_p1 = pwr_klt_ph[1 * n_freq + ch0];
    const double supp_ph_db =
        10.0 * std::log10(das_inv_p1 / std::max(1.0e-12f, klt_ph_p1));
    std::printf("  KLT with phase_only correctors: p1=%.4f supp=%.2f dB (should be degraded)\n",
                klt_ph_p1, supp_ph_db);
    if (supp_ph_db >= supp_db - 3.0) {
        std::printf("  FAIL: phase_only correctors did not degrade KLT nulls (supp=%.2f vs %.2f dB)\n",
                    supp_ph_db, supp_db);
        return false;
    }

    cudaFree(d_packed_intf);
    cudaFree(d_weights);
    cudaFree(d_dirs);
    cudaFree(d_wavenum);
    cudaFree(d_pos);
    cudaFree(d_taper);
    cudaFree(d_spatial_ops);
    cudaFree(d_spatial_active);
    cudaFree(d_cal_gains);
    cudaFree(d_klt_correctors);
    cudaFree(d_out_fp32);
    cudaFree(d_pwr_fp32);

    std::printf("  PASS: KLT plain 1/g protects source (%.2f dB) and suppresses interferer (%.2f dB); "
                "weighted correctors degrade nulls\n",
                prot_db, supp_db);
    return true;
}

} // namespace

int main() {
    std::printf("================================================================================\n");
    std::printf(" CHARTS Fast/Slow KLT + Protected Subspace + Literature RFI + FP16/WMMA Suite\n");
    std::printf("================================================================================\n");

    const bool ok = test_linalg_and_ephemeris()
                    && test_klt_engine_rfi_suppression_and_low_ant()
                    && test_klt_engine_off_zenith_protection()
                    && test_klt_gain_weighting_modes()
                    && test_gpu_klt_beamformer_fp16_and_wmma()
                    && test_stage2_new_rfi_paths()
                    && test_fast_slow_bridge();

    std::printf("================================================================================\n");
    std::printf(" RESULT: %s\n", ok ? "ALL 7 FAST/SLOW KLT TESTS PASSED" : "FAILED");
    std::printf("================================================================================\n");
    return ok ? 0 : 1;
}
