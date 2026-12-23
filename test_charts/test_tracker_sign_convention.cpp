/**
 * @file test_tracker_sign_convention.cpp
 * @brief GPU sign-convention verification for Direct Beam Tracker and format-2 gains.
 *
 * Pins charts/SIGN_CONVENTION.md (#78 task 4):
 *   - Synthetic off-zenith plane wave v = exp(-i k p . s0) at (+l0, +m0) with
 *     complex format-2 gains g (v_obs = g v).
 *   - F-engine bytes x = conj(g v) quantized in two's complement with real in the
 *     high nibble and imag in the low nibble, in descending raw element order r = 63 - a.
 *   - Verifies that DirectInputFormat::INT4X2 with 1/g correctors peaks at (+l0, +m0)
 *     (not at mirrored (-l0, -m0)) on both the warp-tiled and WMMA kernels, recovers full
 *     coherence compared to uncalibrated or conjugated gains, and writes INT4X2 formed-beam
 *     bytes with real in the low nibble.
 */

#include "chartsConstants.hpp"
#include "chartsMvdr.hpp"
#include "cudaDirectBeamTracker.hpp"

#include <cuda_runtime.h>
#include <algorithm>
#undef NDEBUG // the checks below are assert(): keep them in Release builds
#include <cassert>
#include <cmath>
#include <complex>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <random>
#include <vector>

#define CHECK_CUDA(call)                                                                          \
    do {                                                                                          \
        cudaError_t err = call;                                                                   \
        if (err != cudaSuccess) {                                                                 \
            std::cerr << "CUDA error at " << __FILE__ << ":" << __LINE__ << ": "                  \
                      << cudaGetErrorString(err) << "\n";                                         \
            std::exit(EXIT_FAILURE);                                                              \
        }                                                                                         \
    } while (0)

namespace {

inline std::uint8_t pack_fengine_x(int re, int im) {
    // Live F-engine byte x: real in high nibble, imag in low nibble, 4-bit two's complement.
    return static_cast<std::uint8_t>(((re & 0x0F) << 4) | (im & 0x0F));
}

inline std::complex<float> unpack_formed_int4x2(std::uint8_t byte, float scale) {
    // Formed-beam int4x2 output: real in low nibble, imag in high nibble, 4-bit two's complement.
    int rq = static_cast<int>(byte & 0x0Fu);
    int iq = static_cast<int>((byte >> 4) & 0x0Fu);
    if (rq >= 8) rq -= 16;
    if (iq >= 8) iq -= 16;
    return std::complex<float>(static_cast<float>(rq) * scale, static_cast<float>(iq) * scale);
}

double mean_beam_power(const std::vector<float2>& out, std::size_t n_time, std::size_t n_freq,
                       std::size_t n_beams, std::size_t beam_idx) {
    double acc = 0.0;
    const std::size_t count = n_time * n_freq;
    for (std::size_t t = 0; t < n_time; ++t) {
        for (std::size_t f = 0; f < n_freq; ++f) {
            const float2 z = out[(t * n_freq + f) * n_beams + beam_idx];
            acc += static_cast<double>(z.x) * z.x + static_cast<double>(z.y) * z.y;
        }
    }
    return acc / static_cast<double>(count);
}

void run_sign_case(bool sparse_array, bool enable_tensor_core) {
    const std::size_t n_ant = 64;
    const std::size_t n_freq = 16;
    const std::size_t n_time = 256;
    const std::size_t n_beams = 8;
    const float spacing_m = kotekan::charts::constants::charts_default_spacing_m;

    kotekan::DirectBeamTrackerConfig cfg;
    cfg.set_antenna_grid(n_ant, 1, spacing_m, kotekan::DirectPolLayout::INTERLEAVED, true, 8);
    if (sparse_array) {
        // Current 15-antenna active subset (exercises masked taper + calibration mask).
        const int active_ants[] = {0, 1, 2, 3, 4, 5, 6, 8, 9, 12, 13, 42, 43, 45, 46};
        cfg.antenna_mask.fill(0);
        for (int a : active_ants) {
            cfg.antenna_mask[static_cast<std::size_t>((n_ant - 1) - a)] = 1;
        }
        cfg.recompute_normalized_taper();
    }

    const float l0 = 0.28f;
    const float m0 = 0.36f;
    auto make_dir = [](float l, float m) {
        const float r2 = l * l + m * m;
        return kotekan::DirectDirection3D{l, m, (r2 <= 1.0f) ? std::sqrt(1.0f - r2) : 0.0f};
    };

    const std::vector<kotekan::DirectDirection3D> h_dirs = {
        make_dir( l0,  m0), // 0: true source (+l, +m)
        make_dir(-l0, -m0), // 1: mirrored (-l, -m)
        make_dir(-l0,  m0), // 2: l-mirrored (-l, +m)
        make_dir( l0, -m0), // 3: m-mirrored (+l, -m)
        make_dir(0.0f, 0.0f),
        make_dir(0.15f, -0.25f),
        make_dir(-0.40f, 0.10f),
        make_dir(0.45f, -0.05f),
    };

    std::vector<double> h_freqs(n_freq), h_wavenumbers(n_freq);
    for (std::size_t f = 0; f < n_freq; ++f) {
        h_freqs[f] = 350.0e6 + static_cast<double>(f) * 300.0e3;
        h_wavenumbers[f] = 2.0 * M_PI * h_freqs[f] / kotekan::charts::constants::speed_of_light_m_per_s;
    }

    // Format-2 gains g[f][a] (v_obs = g v) with varied amplitudes and uniform random phases in (-pi, pi].
    std::mt19937 rng(20261215);
    std::uniform_real_distribution<double> amp_dist(0.75, 1.35);
    std::uniform_real_distribution<double> ph_dist(-M_PI, M_PI);
    std::vector<std::complex<double>> g_format2(n_freq * n_ant, std::complex<double>(0.0, 0.0));
    std::vector<std::complex<double>> g_conj(n_freq * n_ant, std::complex<double>(0.0, 0.0));
    for (std::size_t f = 0; f < n_freq; ++f) {
        for (std::size_t r = 0; r < n_ant; ++r) {
            if (cfg.antenna_mask[r] == 0) continue;
            const std::size_t a = cfg.raw_elem_to_physical_ant(r);
            const double amp = amp_dist(rng);
            const double ph = ph_dist(rng);
            g_format2[f * n_ant + a] = std::polar(amp, ph);
            g_conj[f * n_ant + a] = std::conj(g_format2[f * n_ant + a]);
        }
    }

    std::vector<int> elem_to_ant(n_ant);
    for (std::size_t r = 0; r < n_ant; ++r) {
        elem_to_ant[r] = static_cast<int>(cfg.raw_elem_to_physical_ant(r));
    }

    int dropped_good = 0, dropped_bad = 0;
    const auto corr_good = charts_mvdr::calibration_correctors(
        g_format2, static_cast<int>(n_freq), static_cast<int>(n_ant), elem_to_ant, &dropped_good,
        charts_mvdr::GainWeightMode::inverse, 0.0f);
    const auto corr_bad = charts_mvdr::calibration_correctors(
        g_conj, static_cast<int>(n_freq), static_cast<int>(n_ant), elem_to_ant, &dropped_bad,
        charts_mvdr::GainWeightMode::inverse, 0.0f);

    std::vector<float2> h_cal_good(corr_good.size()), h_cal_bad(corr_bad.size());
    for (std::size_t i = 0; i < corr_good.size(); ++i) {
        h_cal_good[i] = make_float2(corr_good[i].real(), corr_good[i].imag());
        h_cal_bad[i] = make_float2(corr_bad[i].real(), corr_bad[i].imag());
    }

    // Synthesize F-engine bytes x = conj(g v) for v = exp(-i (k p . s0 + phi_t)),
    // quantized to [-7, +7] with real in the high nibble, imag in the low nibble.
    std::vector<kotekan::int4x2_t> h_packed(n_time * n_freq * n_ant);
    for (std::size_t t = 0; t < n_time; ++t) {
        const double phi_t = 0.37 * static_cast<double>(t);
        for (std::size_t f = 0; f < n_freq; ++f) {
            const double k = h_wavenumbers[f];
            for (std::size_t r = 0; r < n_ant; ++r) {
                if (cfg.antenna_mask[r] == 0) {
                    h_packed[(t * n_freq + f) * n_ant + r].val = 0;
                    continue;
                }
                const std::size_t a = cfg.raw_elem_to_physical_ant(r);
                const float3 pos = cfg.antenna_positions[r];
                const double delay_m =
                    static_cast<double>(pos.x) * l0 + static_cast<double>(pos.y) * m0;
                const std::complex<double> v = std::polar(1.0, -(k * delay_m + phi_t));
                const std::complex<double> v_obs = g_format2[f * n_ant + a] * v;
                // Scale so |g| * amp <= 6.5 avoids clipping while keeping strong SNR.
                const std::complex<double> x = 4.0 * std::conj(v_obs);
                const int re_q = std::clamp(static_cast<int>(std::llround(x.real())), -7, 7);
                const int im_q = std::clamp(static_cast<int>(std::llround(x.imag())), -7, 7);
                h_packed[(t * n_freq + f) * n_ant + r].val = pack_fengine_x(re_q, im_q);
            }
        }
    }

    kotekan::int4x2_t* d_packed = nullptr;
    float2* d_weights = nullptr;
    float2* d_voltages = nullptr;
    std::uint8_t* d_voltages_int4 = nullptr;
    kotekan::DirectDirection3D* d_dirs = nullptr;
    double* d_wavenumbers = nullptr;
    float3* d_positions = nullptr;
    float* d_taper = nullptr;
    float2* d_cal = nullptr;

    CHECK_CUDA(cudaMalloc(&d_packed, h_packed.size() * sizeof(kotekan::int4x2_t)));
    CHECK_CUDA(cudaMalloc(&d_weights, n_beams * n_freq * n_ant * sizeof(float2)));
    CHECK_CUDA(cudaMalloc(&d_voltages, n_time * n_freq * n_beams * sizeof(float2)));
    CHECK_CUDA(cudaMalloc(&d_voltages_int4, n_time * n_freq * n_beams * sizeof(std::uint8_t)));
    CHECK_CUDA(cudaMalloc(&d_dirs, n_beams * sizeof(kotekan::DirectDirection3D)));
    CHECK_CUDA(cudaMalloc(&d_wavenumbers, n_freq * sizeof(double)));
    CHECK_CUDA(cudaMalloc(&d_positions, n_ant * sizeof(float3)));
    CHECK_CUDA(cudaMalloc(&d_taper, n_ant * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_cal, h_cal_good.size() * sizeof(float2)));

    CHECK_CUDA(cudaMemcpy(d_packed, h_packed.data(), h_packed.size() * sizeof(kotekan::int4x2_t),
                          cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_dirs, h_dirs.data(), n_beams * sizeof(kotekan::DirectDirection3D),
                          cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_wavenumbers, h_wavenumbers.data(), n_freq * sizeof(double),
                          cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_positions, cfg.antenna_positions.data(), n_ant * sizeof(float3),
                          cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_taper, cfg.normalized_taper_weights.data(), n_ant * sizeof(float),
                          cudaMemcpyHostToDevice));

    cudaStream_t stream = nullptr;
    CHECK_CUDA(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));

    auto eval_run = [&](const float2* h_cal_ptr) -> std::vector<float2> {
        if (h_cal_ptr != nullptr) {
            CHECK_CUDA(cudaMemcpyAsync(d_cal, h_cal_ptr, h_cal_good.size() * sizeof(float2),
                                       cudaMemcpyHostToDevice, stream));
        }
        kotekan::launch_generate_steering_weights_tapered(
            d_weights, d_dirs, d_wavenumbers, d_positions, d_taper,
            (h_cal_ptr != nullptr) ? d_cal : nullptr, n_beams, n_freq, n_ant, false, 1.0e-4f,
            stream);
        kotekan::launch_direct_beamformer(d_packed, d_weights, d_voltages, n_time, n_freq, n_ant,
                                          n_beams, n_beams, 256, 4, 4, stream, 1,
                                          kotekan::DirectPolLayout::INTERLEAVED,
                                          kotekan::DirectInputFormat::INT4X2, enable_tensor_core);
        CHECK_CUDA(cudaStreamSynchronize(stream));
        std::vector<float2> host_out(n_time * n_freq * n_beams);
        CHECK_CUDA(cudaMemcpy(host_out.data(), d_voltages, host_out.size() * sizeof(float2),
                              cudaMemcpyDeviceToHost));
        return host_out;
    };

    const auto out_good = eval_run(h_cal_good.data());
    const auto out_bad = eval_run(h_cal_bad.data());
    const auto out_uncal = eval_run(nullptr);

    double powers[n_beams];
    for (std::size_t b = 0; b < n_beams; ++b) {
        powers[b] = mean_beam_power(out_good, n_time, n_freq, n_beams, b);
    }
    const double p_true = powers[0];
    const double p_mirror = powers[1];
    const double p_lmir = powers[2];
    const double p_mmir = powers[3];
    const double p_bad = mean_beam_power(out_bad, n_time, n_freq, n_beams, 0);
    const double p_uncal = mean_beam_power(out_uncal, n_time, n_freq, n_beams, 0);

    // Expected coherent power with unit-norm taper (sum t_a^2 = 1): |(1/sqrt(N_alive)) * sum 4|^2 = N_alive * 16.
    const double expected_ideal = static_cast<double>(cfg.num_active_antennas) * 16.0;

    std::cout << "  [sparse=" << sparse_array << ", wmma=" << enable_tensor_core << "] "
              << "P(+l,+m)=" << p_true << " (ideal=" << expected_ideal << "), "
              << "P(-l,-m)=" << p_mirror << ", P(-l,+m)=" << p_lmir << ", P(+l,-m)=" << p_mmir
              << ", P_conj_gains=" << p_bad << ", P_uncal=" << p_uncal << "\n";

    // Peak must be at (+l0, +m0) and cleanly beat mirrored directions.
    assert(p_true > 0.90 * expected_ideal);
    for (std::size_t b = 1; b < n_beams; ++b) {
        assert(p_true > 10.0 * powers[b]);
    }
    // 1/g restores coherence compared to wrong-sign conj(g) or uncalibrated data.
    assert(p_true > 5.0 * p_bad);
    assert(p_true > 5.0 * p_uncal);

    // Verify formed-beam int4x2 output packing (real in low nibble, imag in high nibble).
    CHECK_CUDA(cudaMemcpyAsync(d_cal, h_cal_good.data(), h_cal_good.size() * sizeof(float2),
                               cudaMemcpyHostToDevice, stream));
    kotekan::launch_generate_steering_weights_tapered(
        d_weights, d_dirs, d_wavenumbers, d_positions, d_taper, d_cal, n_beams, n_freq, n_ant,
        false, 1.0e-4f, stream);
    const float out_scale = 8.0f;
    kotekan::launch_direct_beamformer_formatted(
        d_packed, d_weights, nullptr, d_voltages_int4, n_time, n_freq, n_ant, n_beams, n_beams, 256,
        4, 4, stream, 1, kotekan::DirectPolLayout::INTERLEAVED, kotekan::DirectInputFormat::INT4X2,
        enable_tensor_core, kotekan::DirectOutputFormat::INT4X2, out_scale);
    CHECK_CUDA(cudaStreamSynchronize(stream));

    std::vector<std::uint8_t> h_out_int4(n_time * n_freq * n_beams);
    CHECK_CUDA(cudaMemcpy(h_out_int4.data(), d_voltages_int4, h_out_int4.size(),
                          cudaMemcpyDeviceToHost));

    double max_re_err = 0.0, max_im_err = 0.0;
    for (std::size_t i = 0; i < h_out_int4.size(); ++i) {
        const std::complex<float> dec = unpack_formed_int4x2(h_out_int4[i], out_scale);
        const float2 ref = out_good[i];
        if (std::abs(ref.x) <= 7.0f * out_scale && std::abs(ref.y) <= 7.0f * out_scale) {
            max_re_err = std::max(max_re_err, static_cast<double>(std::abs(dec.real() - ref.x)));
            max_im_err = std::max(max_im_err, static_cast<double>(std::abs(dec.imag() - ref.y)));
        }
    }
    assert(max_re_err <= 0.51 * out_scale);
    assert(max_im_err <= 0.51 * out_scale);

    CHECK_CUDA(cudaStreamDestroy(stream));
    CHECK_CUDA(cudaFree(d_packed));
    CHECK_CUDA(cudaFree(d_weights));
    CHECK_CUDA(cudaFree(d_voltages));
    CHECK_CUDA(cudaFree(d_voltages_int4));
    CHECK_CUDA(cudaFree(d_dirs));
    CHECK_CUDA(cudaFree(d_wavenumbers));
    CHECK_CUDA(cudaFree(d_positions));
    CHECK_CUDA(cudaFree(d_taper));
    CHECK_CUDA(cudaFree(d_cal));
}

void run_rfi_mask_zero_write_case(bool enable_tensor_core) {
    const std::size_t n_ant = 64;
    const std::size_t n_freq = 4;
    const std::size_t chunk_sz = 256;
    const std::size_t n_chunks = 2;
    const std::size_t n_time = chunk_sz * n_chunks;
    const std::size_t n_beams = enable_tensor_core ? 8 : 2;

    std::vector<kotekan::int4x2_t> h_packed(n_time * n_freq * n_ant);
    for (auto& b : h_packed) {
        b.val = 0x34u; // non-zero voltage (+3, +4)
    }
    std::vector<float2> h_weights(n_beams * n_freq * n_ant, make_float2(0.125f, 0.0f));
    std::vector<std::uint8_t> h_mask(n_chunks * n_freq, 0);
    h_mask[1 * n_freq + 0] = 1; // mask chunk 1, freq 0
    h_mask[0 * n_freq + 2] = 1; // mask chunk 0, freq 2

    kotekan::int4x2_t* d_packed = nullptr;
    float2* d_weights = nullptr;
    std::uint8_t* d_mask = nullptr;
    std::uint8_t* d_out_int4 = nullptr;
    float2* d_out_c64 = nullptr;
    float* d_power = nullptr;
    cudaStream_t stream = nullptr;
    CHECK_CUDA(cudaStreamCreate(&stream));
    CHECK_CUDA(cudaMalloc(&d_packed, h_packed.size() * sizeof(kotekan::int4x2_t)));
    CHECK_CUDA(cudaMalloc(&d_weights, h_weights.size() * sizeof(float2)));
    CHECK_CUDA(cudaMalloc(&d_mask, h_mask.size()));
    CHECK_CUDA(cudaMalloc(&d_out_int4, n_time * n_freq * n_beams));
    CHECK_CUDA(cudaMalloc(&d_out_c64, n_time * n_freq * n_beams * sizeof(float2)));
    CHECK_CUDA(cudaMalloc(&d_power, n_beams * n_freq * sizeof(float)));

    CHECK_CUDA(cudaMemcpy(d_packed, h_packed.data(), h_packed.size(), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_weights, h_weights.data(), h_weights.size() * sizeof(float2),
                          cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_mask, h_mask.data(), h_mask.size(), cudaMemcpyHostToDevice));

    // Pre-dirty output buffers with non-zero bytes to prove masked chunks are explicitly zeroed.
    CHECK_CUDA(cudaMemset(d_out_int4, 0x5A, n_time * n_freq * n_beams));
    CHECK_CUDA(cudaMemset(d_out_c64, 0x5A, n_time * n_freq * n_beams * sizeof(float2)));
    CHECK_CUDA(cudaMemset(d_power, 0x5A, n_beams * n_freq * sizeof(float)));

    kotekan::launch_direct_beamformer_formatted(
        d_packed, d_weights, nullptr, d_out_int4, n_time, n_freq, n_ant, n_beams, n_beams,
        chunk_sz, 4, 4, stream, 1, kotekan::DirectPolLayout::INTERLEAVED,
        kotekan::DirectInputFormat::INT4X2, enable_tensor_core,
        kotekan::DirectOutputFormat::INT4X2, 1.0f, d_mask);
    kotekan::launch_direct_beamformer_formatted(
        d_packed, d_weights, nullptr, d_out_c64, n_time, n_freq, n_ant, n_beams, n_beams,
        chunk_sz, 4, 4, stream, 1, kotekan::DirectPolLayout::INTERLEAVED,
        kotekan::DirectInputFormat::INT4X2, enable_tensor_core,
        kotekan::DirectOutputFormat::COMPLEX64, 1.0f, d_mask);
    CHECK_CUDA(cudaStreamSynchronize(stream));

    std::vector<std::uint8_t> h_int4(n_time * n_freq * n_beams);
    std::vector<float2> h_c64(n_time * n_freq * n_beams);
    CHECK_CUDA(cudaMemcpy(h_int4.data(), d_out_int4, h_int4.size(), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(h_c64.data(), d_out_c64, h_c64.size() * sizeof(float2),
                          cudaMemcpyDeviceToHost));

#define CHECK_TRUE(cond, msg)                                                                     \
    do {                                                                                          \
        if (!(cond)) {                                                                            \
            std::cerr << "CHECK_TRUE failed at " << __FILE__ << ":" << __LINE__ << ": " << (msg)  \
                      << "\n";                                                                    \
            std::exit(EXIT_FAILURE);                                                              \
        }                                                                                         \
    } while (0)

    std::size_t masked_checked = 0;
    std::size_t unmasked_nonzero = 0;
    for (std::size_t t = 0; t < n_time; ++t) {
        const std::size_t c = t / chunk_sz;
        for (std::size_t f = 0; f < n_freq; ++f) {
            const bool masked = h_mask[c * n_freq + f] != 0;
            for (std::size_t b = 0; b < n_beams; ++b) {
                const std::size_t idx = (t * n_freq + f) * n_beams + b;
                if (masked) {
                    CHECK_TRUE(h_int4[idx] == 0u, "masked int4x2 voltage not zero");
                    CHECK_TRUE(h_c64[idx].x == 0.0f && h_c64[idx].y == 0.0f,
                               "masked complex64 voltage not zero");
                    ++masked_checked;
                } else {
                    if (h_int4[idx] != 0u && (h_c64[idx].x != 0.0f || h_c64[idx].y != 0.0f)) {
                        ++unmasked_nonzero;
                    }
                }
            }
        }
    }
    CHECK_TRUE(masked_checked == 2 * chunk_sz * n_beams, "unexpected masked element count");
    CHECK_TRUE(unmasked_nonzero == (n_chunks * n_freq - 2) * chunk_sz * n_beams,
               "unmasked elements unexpectedly zero");

    // Also verify 2D-FFT beamformer zeroes masked voltage chunks and fully masked freq power.
    const std::size_t fft_beams = 64;
    float2* d_fft_v = nullptr;
    float* d_fft_p = nullptr;
    CHECK_CUDA(cudaMalloc(&d_fft_v, n_time * n_freq * fft_beams * sizeof(float2)));
    CHECK_CUDA(cudaMalloc(&d_fft_p, fft_beams * n_freq * sizeof(float)));
    CHECK_CUDA(cudaMemset(d_fft_v, 0x5A, n_time * n_freq * fft_beams * sizeof(float2)));
    CHECK_CUDA(cudaMemset(d_fft_p, 0x5A, fft_beams * n_freq * sizeof(float)));
    std::vector<std::uint8_t> h_mask_fft = h_mask;
    h_mask_fft[0 * n_freq + 1] = 1;
    h_mask_fft[1 * n_freq + 1] = 1; // fully mask freq 1
    CHECK_CUDA(cudaMemcpy(d_mask, h_mask_fft.data(), h_mask_fft.size(), cudaMemcpyHostToDevice));
    kotekan::launch_factorized_2d_fft_beamformer(
        d_packed, d_fft_v, d_fft_p, nullptr, nullptr, d_mask, n_time, n_freq, 8, fft_beams,
        chunk_sz, false, stream, kotekan::DirectInputFormat::INT4X2);
    CHECK_CUDA(cudaStreamSynchronize(stream));
    std::vector<float2> h_fft_v(n_time * n_freq * fft_beams);
    std::vector<float> h_fft_p(fft_beams * n_freq);
    CHECK_CUDA(cudaMemcpy(h_fft_v.data(), d_fft_v, h_fft_v.size() * sizeof(float2),
                          cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(h_fft_p.data(), d_fft_p, h_fft_p.size() * sizeof(float),
                          cudaMemcpyDeviceToHost));
    for (std::size_t t = 0; t < n_time; ++t) {
        const std::size_t c = t / chunk_sz;
        for (std::size_t f = 0; f < n_freq; ++f) {
            if (h_mask_fft[c * n_freq + f] != 0) {
                for (std::size_t b = 0; b < fft_beams; ++b) {
                    const float2 v = h_fft_v[(t * n_freq + f) * fft_beams + b];
                    CHECK_TRUE(v.x == 0.0f && v.y == 0.0f, "2D-FFT masked voltage not zero");
                }
            }
        }
    }
    for (std::size_t b = 0; b < fft_beams; ++b) {
        CHECK_TRUE(h_fft_p[b * n_freq + 1] == 0.0f, "2D-FFT fully masked freq power not zero");
    }
#undef CHECK_TRUE

    CHECK_CUDA(cudaFree(d_fft_v));
    CHECK_CUDA(cudaFree(d_fft_p));
    CHECK_CUDA(cudaFree(d_packed));
    CHECK_CUDA(cudaFree(d_weights));
    CHECK_CUDA(cudaFree(d_mask));
    CHECK_CUDA(cudaFree(d_out_int4));
    CHECK_CUDA(cudaFree(d_out_c64));
    CHECK_CUDA(cudaFree(d_power));
    CHECK_CUDA(cudaStreamDestroy(stream));
    std::cout << "  [rfi_mask_zero_write wmma=" << enable_tensor_core << "] PASS\n";
}

} // namespace

int main() {
    std::cout << "Testing Direct Beam Tracker sign convention (x = conj(g v), real=high nibble)...\n";
    run_sign_case(false, false);
    run_sign_case(false, true);
    run_sign_case(true, false);
    run_sign_case(true, true);
    run_rfi_mask_zero_write_case(false);
    run_rfi_mask_zero_write_case(true);
    std::cout << "Direct Beam Tracker sign convention tests PASSED.\n";
    return 0;
}
