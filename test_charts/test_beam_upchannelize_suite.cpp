#include "chartsConstants.hpp"
#include "cudaBeamUpchannelize.hpp"
#include "cudaUtils.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <iomanip>
#include <iostream>
#include <random>
#include <vector>

namespace {

constexpr double TWO_PI = kotekan::charts::constants::two_pi;
constexpr double HANN16_SCALE = 0.4082482904638630; // 1 / sqrt(6)

double hann16_coeff(int n) {
    const double h = 0.5 * (1.0 - std::cos(TWO_PI * static_cast<double>(n) / 16.0));
    // Periodic Hann satisfies sum h[n]^2 = 6; dividing by sqrt(6) makes transform mean-power-unitary
    return h * (HANN16_SCALE / 0.5) * 0.5;
}

bool test_dft_parity_both_windows() {
    std::cout << "\n======================================================\n";
    std::cout << "[Test 1/4] 16-pt DFT Parity (Rectangular & Hann + Power)\n";
    std::cout << "======================================================\n";

    constexpr std::size_t n_time = 256;
    constexpr std::size_t n_freq = 4;
    constexpr std::size_t num_beams = 6;
    constexpr std::size_t max_beams_stride = 8;
    constexpr std::size_t n_pol = 2;

    std::mt19937 rng(4242);
    std::normal_distribution<float> dist(0.0f, 1.5f);

    const std::size_t total_elems = n_time * n_freq * max_beams_stride * n_pol;
    std::vector<float2> h_in(total_elems);
    for (auto& v : h_in) {
        v = make_float2(dist(rng), dist(rng));
    }

    float2* d_in = nullptr;
    float2* d_out = nullptr;
    float* d_pow = nullptr;
    CHECK_CUDA_ERROR_NON_OO(cudaMalloc(&d_in, total_elems * sizeof(float2)));
    CHECK_CUDA_ERROR_NON_OO(cudaMalloc(&d_out, total_elems * sizeof(float2)));
    CHECK_CUDA_ERROR_NON_OO(cudaMalloc(&d_pow, num_beams * n_freq * 16 * sizeof(float)));
    CHECK_CUDA_ERROR_NON_OO(
        cudaMemcpy(d_in, h_in.data(), total_elems * sizeof(float2), cudaMemcpyHostToDevice));

    cudaStream_t stream = nullptr;
    CHECK_CUDA_ERROR_NON_OO(cudaStreamCreate(&stream));

    bool ok = true;
    for (const auto win :
         {kotekan::BeamUpchanWindowType::RECTANGULAR, kotekan::BeamUpchanWindowType::HANN}) {
        kotekan::BeamUpchannelizeConfig cfg;
        cfg.n_time = n_time;
        cfg.n_freq = n_freq;
        cfg.num_beams = num_beams;
        cfg.max_beams_stride = max_beams_stride;
        cfg.n_pol = n_pol;
        cfg.upchan_factor = 16;
        cfg.window_type = win;

        CHECK_CUDA_ERROR_NON_OO(cudaMemsetAsync(d_out, 0, total_elems * sizeof(float2), stream));
        kotekan::launch_beam_upchannelize_16pt(d_in, d_out, d_pow, cfg, stream);
        CHECK_CUDA_ERROR_NON_OO(cudaStreamSynchronize(stream));

        std::vector<float2> gpu_out(total_elems);
        std::vector<float> gpu_pow(num_beams * n_freq * 16);
        CHECK_CUDA_ERROR_NON_OO(
            cudaMemcpy(gpu_out.data(), d_out, total_elems * sizeof(float2), cudaMemcpyDeviceToHost));
        CHECK_CUDA_ERROR_NON_OO(cudaMemcpy(gpu_pow.data(), d_pow,
                                           num_beams * n_freq * 16 * sizeof(float),
                                           cudaMemcpyDeviceToHost));

        const std::size_t n_time_out = n_time / 16;
        const std::size_t n_freq_out = n_freq * 16;
        double max_v_err = 0.0;
        double max_p_rel_err = 0.0;

        for (std::size_t b = 0; b < num_beams; ++b) {
            for (std::size_t f = 0; f < n_freq; ++f) {
                std::vector<double> cpu_p(16, 0.0);
                for (std::size_t tb = 0; tb < n_time_out; ++tb) {
                    for (std::size_t pol = 0; pol < n_pol; ++pol) {
                        for (int out_k = 0; out_k < 16; ++out_k) {
                            const int k_dft = (out_k + 8) & 15;
                            std::complex<double> acc(0.0, 0.0);
                            for (int n = 0; n < 16; ++n) {
                                const std::size_t t = tb * 16 + static_cast<std::size_t>(n);
                                const float2 v =
                                    h_in[((t * n_freq + f) * max_beams_stride + b) * n_pol + pol];
                                const double w =
                                    (win == kotekan::BeamUpchanWindowType::HANN)
                                        ? hann16_coeff(n)
                                        : 0.25;
                                const double ang = -TWO_PI * static_cast<double>(k_dft * n) / 16.0;
                                const std::complex<double> tw(std::cos(ang), std::sin(ang));
                                acc += std::complex<double>(v.x * w, v.y * w) * tw;
                            }
                            const std::size_t out_idx =
                                ((tb * n_freq_out + f * 16 + static_cast<std::size_t>(out_k))
                                     * max_beams_stride
                                 + b)
                                    * n_pol
                                + pol;
                            const double er = static_cast<double>(gpu_out[out_idx].x) - acc.real();
                            const double ei = static_cast<double>(gpu_out[out_idx].y) - acc.imag();
                            max_v_err = std::max(max_v_err, std::sqrt(er * er + ei * ei));
                            cpu_p[static_cast<std::size_t>(out_k)] += std::norm(acc);
                        }
                    }
                }
                for (int out_k = 0; out_k < 16; ++out_k) {
                    const double cp = cpu_p[static_cast<std::size_t>(out_k)]
                                      / static_cast<double>(n_time_out);
                    const double gp = gpu_pow[b * n_freq_out + f * 16 + static_cast<std::size_t>(out_k)];
                    const double rel = std::abs(gp - cp) / std::max(1.0e-3, cp);
                    max_p_rel_err = std::max(max_p_rel_err, rel);
                }
            }
        }

        std::cout << "  - Window " << kotekan::beam_upchan_window_to_string(win)
                  << ": max_v_err=" << std::scientific << max_v_err
                  << ", max_p_rel_err=" << max_p_rel_err << std::fixed << "\n";
        if (max_v_err >= 1.0e-5 || max_p_rel_err >= 1.0e-5) {
            ok = false;
        }
    }

    cudaFree(d_in);
    cudaFree(d_out);
    cudaFree(d_pow);
    cudaStreamDestroy(stream);
    return ok;
}

bool test_parseval_and_cw_isolation() {
    std::cout << "\n======================================================\n";
    std::cout << "[Test 2/4] Parseval Energy & CW Sidelobe Isolation (< -30 dB Hann)\n";
    std::cout << "======================================================\n";

    constexpr std::size_t n_time = 1024;
    constexpr std::size_t n_freq = 2;
    constexpr std::size_t num_beams = 2;

    std::mt19937 rng(9911);
    std::normal_distribution<float> noise(0.0f, 1.0f);

    // Beam 0: broadband noise (Parseval check)
    // Beam 1: pure CW tone at k_off = +2.5 bins inside coarse channel -> peak near out_k = 10/11
    std::vector<float2> h_in(n_time * n_freq * num_beams);
    double in_energy_rect = 0.0;
    for (std::size_t t = 0; t < n_time; ++t) {
        for (std::size_t f = 0; f < n_freq; ++f) {
            const float2 z0 = make_float2(noise(rng), noise(rng));
            h_in[(t * n_freq + f) * num_beams + 0] = z0;
            in_energy_rect += static_cast<double>(z0.x) * z0.x + static_cast<double>(z0.y) * z0.y;

            const double ang = TWO_PI * 2.5 * static_cast<double>(t) / 16.0;
            h_in[(t * n_freq + f) * num_beams + 1] =
                make_float2(static_cast<float>(std::cos(ang)), static_cast<float>(std::sin(ang)));
        }
    }

    float2* d_in = nullptr;
    float2* d_out = nullptr;
    float* d_pow = nullptr;
    CHECK_CUDA_ERROR_NON_OO(cudaMalloc(&d_in, h_in.size() * sizeof(float2)));
    CHECK_CUDA_ERROR_NON_OO(cudaMalloc(&d_out, h_in.size() * sizeof(float2)));
    CHECK_CUDA_ERROR_NON_OO(cudaMalloc(&d_pow, num_beams * n_freq * 16 * sizeof(float)));
    CHECK_CUDA_ERROR_NON_OO(
        cudaMemcpy(d_in, h_in.data(), h_in.size() * sizeof(float2), cudaMemcpyHostToDevice));

    cudaStream_t stream = nullptr;
    CHECK_CUDA_ERROR_NON_OO(cudaStreamCreate(&stream));

    bool ok = true;
    // Check Rectangular exact Parseval on noise beam 0
    {
        kotekan::BeamUpchannelizeConfig cfg;
        cfg.n_time = n_time;
        cfg.n_freq = n_freq;
        cfg.num_beams = num_beams;
        cfg.max_beams_stride = num_beams;
        cfg.window_type = kotekan::BeamUpchanWindowType::RECTANGULAR;
        kotekan::launch_beam_upchannelize_16pt(d_in, d_out, d_pow, cfg, stream);
        CHECK_CUDA_ERROR_NON_OO(cudaStreamSynchronize(stream));

        std::vector<float2> gpu_out(h_in.size());
        CHECK_CUDA_ERROR_NON_OO(cudaMemcpy(gpu_out.data(), d_out, gpu_out.size() * sizeof(float2),
                                           cudaMemcpyDeviceToHost));
        double out_energy = 0.0;
        for (std::size_t tb = 0; tb < n_time / 16; ++tb) {
            for (std::size_t f = 0; f < n_freq; ++f) {
                for (int k = 0; k < 16; ++k) {
                    const float2 v = gpu_out[((tb * (n_freq * 16) + f * 16 + k) * num_beams) + 0];
                    out_energy += static_cast<double>(v.x) * v.x + static_cast<double>(v.y) * v.y;
                }
            }
        }
        const double parseval_rel = std::abs(out_energy - in_energy_rect) / in_energy_rect;
        std::cout << "  - Rectangular Parseval rel diff: " << std::scientific << parseval_rel
                  << std::fixed << "\n";
        if (parseval_rel >= 1.0e-5) {
            ok = false;
        }
    }

    // Check Hann normalized noise Parseval + CW sidelobe isolation (< -30 dB outside main lobe)
    {
        kotekan::BeamUpchannelizeConfig cfg;
        cfg.n_time = n_time;
        cfg.n_freq = n_freq;
        cfg.num_beams = num_beams;
        cfg.max_beams_stride = num_beams;
        cfg.window_type = kotekan::BeamUpchanWindowType::HANN;
        kotekan::launch_beam_upchannelize_16pt(d_in, d_out, d_pow, cfg, stream);
        CHECK_CUDA_ERROR_NON_OO(cudaStreamSynchronize(stream));

        std::vector<float> gpu_pow(num_beams * n_freq * 16);
        CHECK_CUDA_ERROR_NON_OO(cudaMemcpy(gpu_pow.data(), d_pow,
                                           gpu_pow.size() * sizeof(float), cudaMemcpyDeviceToHost));

        // Average input power per time sample across noise beam 0 matches mean sum across 16 fine bins
        double mean_in_p = in_energy_rect / static_cast<double>(n_freq);
        double out_noise_p = 0.0;
        for (std::size_t k = 0; k < 16; ++k) {
            out_noise_p += static_cast<double>(gpu_pow[0 * (n_freq * 16) + k]);
        }
        out_noise_p *= static_cast<double>(n_time / 16);
        const double single_freq_in = mean_in_p;
        const double hann_noise_rel = std::abs(out_noise_p - single_freq_in) / single_freq_in;

        // Beam 1 CW tone at +2.5 bins: shifted indices peak around k = 8+2 = 10 and 8+3 = 11
        double peak_cw = 0.0;
        double max_far_sidelobe = 0.0;
        for (int k = 0; k < 16; ++k) {
            const double p = gpu_pow[1 * (n_freq * 16) + static_cast<std::size_t>(k)];
            peak_cw = std::max(peak_cw, p);
            if (k < 8 || k > 13) {
                max_far_sidelobe = std::max(max_far_sidelobe, p);
            }
        }
        const double isolation_db =
            10.0 * std::log10(std::max(max_far_sidelobe, 1.0e-12) / std::max(peak_cw, 1.0e-12));
        std::cout << "  - Hann broadband power rel diff: " << std::setprecision(4) << hann_noise_rel
                  << ", CW off-bin sidelobe isolation: " << std::setprecision(2) << isolation_db
                  << " dB (< -30.0 dB required)\n";
        if (hann_noise_rel > 0.15 || isolation_db >= -30.0) {
            ok = false;
        }
    }

    cudaFree(d_in);
    cudaFree(d_out);
    cudaFree(d_pow);
    cudaStreamDestroy(stream);
    return ok;
}

bool test_dm_smearing_reduction() {
    std::cout << "\n======================================================\n";
    std::cout << "[Test 3/4] Dedispersion DM=100 @ 300 MHz Smearing Reduction (16x)\n";
    std::cout << "======================================================\n";

    // CHARTS parameters: 390.625 kHz coarse, 2.56 us sample period, DM=100 around 300 MHz
    constexpr double dm = 100.0;
    constexpr double k_dm = 4.148808e3; // MHz^2 pc^-1 cm^3 s
    constexpr double f0_mhz = 300.0;
    constexpr double df_coarse_mhz = 0.390625;
    constexpr double df_fine_mhz = df_coarse_mhz / 16.0; // 24.4140625 kHz
    constexpr double dt_coarse_s = 2.56e-6;
    constexpr double dt_fine_s = dt_coarse_s * 16.0;     // 40.96 us

    // Intra-channel analytical smearing check: exact 16x reduction
    const double smear_coarse_ms =
        8.3e6 * dm * df_coarse_mhz / (f0_mhz * f0_mhz * f0_mhz);
    const double smear_fine_ms =
        8.3e6 * dm * df_fine_mhz / (f0_mhz * f0_mhz * f0_mhz);
    const double analytical_ratio = smear_coarse_ms / smear_fine_ms;

    // Synthesize narrowband RF burst sweeping quadratically across 32 coarse channels at DM=100
    constexpr std::size_t n_time = 15360; // 39.3216 ms
    constexpr std::size_t n_freq = 32;    // 300.0 .. 312.5 MHz
    constexpr std::size_t num_beams = 1;
    const double t_ref_s = 0.025; // arrive at highest frequency at 25 ms so full sweep fits
    const double f_top_mhz = f0_mhz + (static_cast<double>(n_freq) - 0.5) * df_coarse_mhz;
    constexpr double intrinsic_sigma_s = 1.5e-4; // 0.15 ms intrinsic Gaussian pulse

    std::vector<float2> h_in(n_time * n_freq, make_float2(0.0f, 0.0f));
    for (std::size_t f = 0; f < n_freq; ++f) {
        const double f_c_mhz = f0_mhz + (static_cast<double>(f) + 0.5) * df_coarse_mhz;
        for (std::size_t t = 0; t < n_time; ++t) {
            const double t_s = static_cast<double>(t) * dt_coarse_s;
            // Coherent swept sub-pulse inside coarse channel: instantaneous frequency moves with t
            // Solve dispersion delay t_arr(freq) = t_ref + k_dm * DM * (freq^-2 - f_top^-2)
            // Across the coarse channel, synthesize sum over 16 fine sub-tones properly dispersed
            double re = 0.0, im = 0.0;
            for (int sub = 0; sub < 16; ++sub) {
                const double offset_hz =
                    (static_cast<double>(sub) - 7.5) * (df_fine_mhz * 1.0e6);
                const double f_sub_mhz = f_c_mhz + offset_hz * 1.0e-6;
                const double t_arr = t_ref_s + k_dm * dm
                                                   * (1.0 / (f_sub_mhz * f_sub_mhz)
                                                      - 1.0 / (f_top_mhz * f_top_mhz));
                const double dt = t_s - t_arr;
                const double env = std::exp(-0.5 * (dt * dt) / (intrinsic_sigma_s * intrinsic_sigma_s));
                const double ph = TWO_PI * offset_hz * t_s;
                re += env * std::cos(ph);
                im += env * std::sin(ph);
            }
            h_in[t * n_freq + f] = make_float2(static_cast<float>(re), static_cast<float>(im));
        }
    }

    float2* d_in = nullptr;
    float2* d_out = nullptr;
    CHECK_CUDA_ERROR_NON_OO(cudaMalloc(&d_in, h_in.size() * sizeof(float2)));
    CHECK_CUDA_ERROR_NON_OO(cudaMalloc(&d_out, h_in.size() * sizeof(float2)));
    CHECK_CUDA_ERROR_NON_OO(
        cudaMemcpy(d_in, h_in.data(), h_in.size() * sizeof(float2), cudaMemcpyHostToDevice));

    kotekan::BeamUpchannelizeConfig cfg;
    cfg.n_time = n_time;
    cfg.n_freq = n_freq;
    cfg.num_beams = num_beams;
    cfg.max_beams_stride = num_beams;
    cfg.window_type = kotekan::BeamUpchanWindowType::HANN;

    cudaStream_t stream = nullptr;
    CHECK_CUDA_ERROR_NON_OO(cudaStreamCreate(&stream));
    kotekan::launch_beam_upchannelize_16pt(d_in, d_out, nullptr, cfg, stream);
    CHECK_CUDA_ERROR_NON_OO(cudaStreamSynchronize(stream));

    std::vector<float2> h_out(h_in.size());
    CHECK_CUDA_ERROR_NON_OO(
        cudaMemcpy(h_out.data(), d_out, h_out.size() * sizeof(float2), cudaMemcpyDeviceToHost));

    // Compare dedispersed peak and FWHM between coarse-resolved (390.625 kHz @ 40.96 us) vs fine (24.414 kHz @ 40.96 us)
    const std::size_t n_tb = n_time / 16;
    std::vector<double> ts_coarse(n_tb, 0.0);
    std::vector<double> ts_fine(n_tb, 0.0);
    const std::size_t n_freq_out = n_freq * 16;

    for (std::size_t tb = 0; tb < n_tb; ++tb) {
        // Coarse dedispersion
        for (std::size_t f = 0; f < n_freq; ++f) {
            const double fc = f0_mhz + (static_cast<double>(f) + 0.5) * df_coarse_mhz;
            const double delay_s = k_dm * dm * (1.0 / (fc * fc) - 1.0 / (f_top_mhz * f_top_mhz));
            const std::size_t shift = static_cast<std::size_t>(std::llround(delay_s / dt_fine_s));
            const std::size_t tb_src = tb + shift;
            if (tb_src < n_tb) {
                double p = 0.0;
                for (int s = 0; s < 16; ++s) {
                    const float2 v = h_in[(tb_src * 16 + s) * n_freq + f];
                    p += static_cast<double>(v.x) * v.x + static_cast<double>(v.y) * v.y;
                }
                ts_coarse[tb] += p / 16.0;
            }
        }
        // Fine dedispersion
        for (std::size_t kf = 0; kf < n_freq_out; ++kf) {
            const std::size_t fc_idx = kf / 16;
            const int sub = static_cast<int>(kf % 16) - 8;
            const double ff_mhz =
                f0_mhz + (static_cast<double>(fc_idx) + 0.5) * df_coarse_mhz
                + static_cast<double>(sub) * df_fine_mhz;
            const double delay_s =
                k_dm * dm * (1.0 / (ff_mhz * ff_mhz) - 1.0 / (f_top_mhz * f_top_mhz));
            const std::size_t shift = static_cast<std::size_t>(std::llround(delay_s / dt_fine_s));
            const std::size_t tb_src = tb + shift;
            if (tb_src < n_tb) {
                const float2 v = h_out[tb_src * n_freq_out + kf];
                ts_fine[tb] += static_cast<double>(v.x) * v.x + static_cast<double>(v.y) * v.y;
            }
        }
    }

    auto measure_fwhm_ms = [&](const std::vector<double>& ts, double& peak_out) {
        peak_out = *std::max_element(ts.begin(), ts.end());
        std::size_t above = 0;
        for (double v : ts) {
            if (v >= 0.5 * peak_out) {
                ++above;
            }
        }
        return static_cast<double>(above) * dt_fine_s * 1.0e3;
    };

    double coarse_peak = 0.0, fine_peak = 0.0;
    const double coarse_fwhm_ms = measure_fwhm_ms(ts_coarse, coarse_peak);
    const double fine_fwhm_ms = measure_fwhm_ms(ts_fine, fine_peak);

    std::cout << "  - Analytical DM=100 @ 300 MHz smearing: coarse=" << std::setprecision(2)
              << smear_coarse_ms << " ms -> fine=" << smear_fine_ms << " ms ("
              << analytical_ratio << "x reduction)\n";
    std::cout << "  - Dedispersed FWHM: coarse=" << coarse_fwhm_ms
              << " ms -> fine=" << fine_fwhm_ms << " ms (compression "
              << (coarse_fwhm_ms / std::max(fine_fwhm_ms, 1.0e-3)) << "x)\n";

    cudaFree(d_in);
    cudaFree(d_out);
    cudaStreamDestroy(stream);
    return (std::abs(analytical_ratio - 16.0) < 1.0e-6) && (fine_fwhm_ms < 0.2 * coarse_fwhm_ms);
}

bool test_production_latency() {
    std::cout << "\n======================================================\n";
    std::cout << "[Test 4/4] RTX 5090 Production Latency (15360 x 336 x 16 & x 64)\n";
    std::cout << "======================================================\n";

    constexpr std::size_t n_time = 15360;
    constexpr std::size_t n_freq = 336;
    cudaStream_t stream = nullptr;
    CHECK_CUDA_ERROR_NON_OO(cudaStreamCreate(&stream));
    cudaEvent_t ev_start = nullptr;
    cudaEvent_t ev_stop = nullptr;
    CHECK_CUDA_ERROR_NON_OO(cudaEventCreate(&ev_start));
    CHECK_CUDA_ERROR_NON_OO(cudaEventCreate(&ev_stop));

    bool ok = true;
    for (const std::size_t n_beams : {std::size_t{16}, std::size_t{64}}) {
        const std::size_t elems = n_time * n_freq * n_beams;
        float2* d_in = nullptr;
        float2* d_out = nullptr;
        float* d_pow = nullptr;
        CHECK_CUDA_ERROR_NON_OO(cudaMalloc(&d_in, elems * sizeof(float2)));
        CHECK_CUDA_ERROR_NON_OO(cudaMalloc(&d_out, elems * sizeof(float2)));
        CHECK_CUDA_ERROR_NON_OO(cudaMalloc(&d_pow, n_beams * n_freq * 16 * sizeof(float)));
        CHECK_CUDA_ERROR_NON_OO(cudaMemset(d_in, 0, elems * sizeof(float2)));

        kotekan::BeamUpchannelizeConfig cfg;
        cfg.n_time = n_time;
        cfg.n_freq = n_freq;
        cfg.num_beams = n_beams;
        cfg.max_beams_stride = n_beams;
        cfg.window_type = kotekan::BeamUpchanWindowType::HANN;

        for (int w = 0; w < 3; ++w) {
            kotekan::launch_beam_upchannelize_16pt(d_in, d_out, d_pow, cfg, stream);
        }
        CHECK_CUDA_ERROR_NON_OO(cudaStreamSynchronize(stream));

        constexpr int iters = 20;
        CHECK_CUDA_ERROR_NON_OO(cudaEventRecord(ev_start, stream));
        for (int i = 0; i < iters; ++i) {
            kotekan::launch_beam_upchannelize_16pt(d_in, d_out, d_pow, cfg, stream);
        }
        CHECK_CUDA_ERROR_NON_OO(cudaEventRecord(ev_stop, stream));
        CHECK_CUDA_ERROR_NON_OO(cudaEventSynchronize(ev_stop));

        float elapsed_ms = 0.0f;
        CHECK_CUDA_ERROR_NON_OO(cudaEventElapsedTime(&elapsed_ms, ev_start, ev_stop));
        const float per_frame_ms = elapsed_ms / static_cast<float>(iters);
        const double io_gb = static_cast<double>(2 * elems * sizeof(float2)) / 1.0e9;
        const double gbps = io_gb / (static_cast<double>(per_frame_ms) * 1.0e-3);
        std::cout << "  - " << n_beams << " beams (15360 x 336): " << std::setprecision(3)
                  << per_frame_ms << " ms (" << std::setprecision(1) << gbps
                  << " GB/s, budget <= 51.2 ms)\n";
        if (per_frame_ms >= 51.2f) {
            ok = false;
        }

        cudaFree(d_in);
        cudaFree(d_out);
        cudaFree(d_pow);
    }

    cudaEventDestroy(ev_start);
    cudaEventDestroy(ev_stop);
    cudaStreamDestroy(stream);
    return ok;
}

bool test_multiformat_filterbank_parity_and_sign() {
    std::cout << "\n======================================================\n";
    std::cout << "[Test 5/7] Multi-Format Fine Filterbank Parity, Sign (-1), & Dropout Mask\n";
    std::cout << "======================================================\n";

    constexpr std::size_t n_time = 640; // 40 blocks -> 2 bins at presum_blocks=20
    constexpr std::size_t n_freq = 4;
    constexpr std::size_t num_beams = 3;
    constexpr std::size_t max_beams_stride = 4; // beam 3 inactive -> must be zeroed
    constexpr std::size_t presum_blocks = 20;
    constexpr std::size_t n_bins = (n_time / 16) / presum_blocks;
    constexpr float int4_scale = 0.6f;

    std::mt19937 rng(777);
    std::uniform_int_distribution<int> qdist(-7, 7);

    // Pack int4x2 [n_time, n_freq, max_beams_stride], zero out block 5 (dropped packet)
    // and inject a pure analysis-convention tone v[n] = exp(-i*2*pi*(+3)*n/16) on beam 0, freq 1
    // (corresponds to sky freq +3/16 * BW -> out_k = 7 + 3 = 10 when invert_fine_freq_order=true).
    const std::size_t total_elems = n_time * n_freq * max_beams_stride;
    std::vector<std::uint8_t> h_int4(total_elems, 0);
    std::vector<float2> h_fp32(total_elems, make_float2(0.0f, 0.0f));

    for (std::size_t t = 0; t < n_time; ++t) {
        const std::size_t blk = t / 16;
        for (std::size_t f = 0; f < n_freq; ++f) {
            for (std::size_t b = 0; b < max_beams_stride; ++b) {
                const std::size_t idx = (t * n_freq + f) * max_beams_stride + b;
                if (blk == 5) {
                    continue; // Dropped packet block -> all zeros
                }
                int rq = qdist(rng);
                int iq = qdist(rng);
                if (b == 0 && f == 1) {
                    const double ang = -TWO_PI * 3.0 * static_cast<double>(t) / 16.0;
                    rq = static_cast<int>(std::lround(6.0 * std::cos(ang)));
                    iq = static_cast<int>(std::lround(6.0 * std::sin(ang)));
                }
                if (rq == 0 && iq == 0) {
                    rq = 1;
                }
                h_int4[idx] = static_cast<std::uint8_t>((rq & 0x0F) | ((iq & 0x0F) << 4));
                h_fp32[idx] = make_float2(static_cast<float>(rq) * int4_scale,
                                          static_cast<float>(iq) * int4_scale);
            }
        }
    }

    std::uint8_t* d_int4 = nullptr;
    float2* d_fp32 = nullptr;
    __half* d_fb_fp16 = nullptr;
    float* d_fb_fp32 = nullptr;
    const std::size_t fb_elems = n_bins * (n_freq * 16) * max_beams_stride;
    CHECK_CUDA_ERROR_NON_OO(cudaMalloc(&d_int4, total_elems * sizeof(std::uint8_t)));
    CHECK_CUDA_ERROR_NON_OO(cudaMalloc(&d_fp32, total_elems * sizeof(float2)));
    CHECK_CUDA_ERROR_NON_OO(cudaMalloc(&d_fb_fp16, fb_elems * sizeof(__half)));
    CHECK_CUDA_ERROR_NON_OO(cudaMalloc(&d_fb_fp32, fb_elems * sizeof(float)));
    CHECK_CUDA_ERROR_NON_OO(cudaMemcpy(d_int4, h_int4.data(), total_elems, cudaMemcpyHostToDevice));
    CHECK_CUDA_ERROR_NON_OO(
        cudaMemcpy(d_fp32, h_fp32.data(), total_elems * sizeof(float2), cudaMemcpyHostToDevice));

    cudaStream_t stream = nullptr;
    CHECK_CUDA_ERROR_NON_OO(cudaStreamCreate(&stream));

    kotekan::BeamUpchannelizeConfig cfg;
    cfg.n_time = n_time;
    cfg.n_freq = n_freq;
    cfg.num_beams = num_beams;
    cfg.max_beams_stride = max_beams_stride;
    cfg.n_pol = 1;
    cfg.upchan_factor = 16;
    cfg.window_type = kotekan::BeamUpchanWindowType::RECTANGULAR;
    cfg.invert_fine_freq_order = true;
    cfg.filterbank_presum_blocks = presum_blocks;
    cfg.input_scale = int4_scale;

    // Run INT4X2 -> FLOAT16 and COMPLEX64 -> FLOAT32
    cfg.input_format = kotekan::DirectOutputFormat::INT4X2;
    cfg.filterbank_format = kotekan::BeamUpchanFilterbankFormat::FLOAT16;
    kotekan::launch_beam_upchannelize_filterbank_16pt(d_int4, d_fb_fp16, cfg, stream);

    cfg.input_format = kotekan::DirectOutputFormat::COMPLEX64;
    cfg.filterbank_format = kotekan::BeamUpchanFilterbankFormat::FLOAT32;
    kotekan::launch_beam_upchannelize_filterbank_16pt(d_fp32, d_fb_fp32, cfg, stream);
    CHECK_CUDA_ERROR_NON_OO(cudaStreamSynchronize(stream));

    std::vector<__half> gpu_fb16(fb_elems);
    std::vector<float> gpu_fb32(fb_elems);
    CHECK_CUDA_ERROR_NON_OO(
        cudaMemcpy(gpu_fb16.data(), d_fb_fp16, fb_elems * sizeof(__half), cudaMemcpyDeviceToHost));
    CHECK_CUDA_ERROR_NON_OO(
        cudaMemcpy(gpu_fb32.data(), d_fb_fp32, fb_elems * sizeof(float), cudaMemcpyDeviceToHost));

    // CPU exact reference (excluding dropped block 5 from valid_blocks denominator)
    bool ok = true;
    double max_fp32_err = 0.0;
    double max_fp16_rel = 0.0;
    for (std::size_t bin = 0; bin < n_bins; ++bin) {
        for (std::size_t f = 0; f < n_freq; ++f) {
            for (std::size_t b = 0; b < max_beams_stride; ++b) {
                double ref[16] = {0.0};
                std::size_t valid_cnt = 0;
                if (b < num_beams) {
                    for (std::size_t blk = 0; blk < presum_blocks; ++blk) {
                        const std::size_t tb = bin * presum_blocks + blk;
                        if (tb == 5)
                            continue;
                        ++valid_cnt;
                        for (int out_k = 0; out_k < 16; ++out_k) {
                            const int dft_k = (7 - out_k) & 15;
                            std::complex<double> acc(0.0, 0.0);
                            for (int n = 0; n < 16; ++n) {
                                const float2 v =
                                    h_fp32[((tb * 16 + static_cast<std::size_t>(n)) * n_freq + f)
                                               * max_beams_stride
                                           + b];
                                const double ang = -TWO_PI * static_cast<double>(dft_k * n) / 16.0;
                                acc += std::complex<double>(v.x * 0.25, v.y * 0.25)
                                       * std::complex<double>(std::cos(ang), std::sin(ang));
                            }
                            ref[out_k] += std::norm(acc);
                        }
                    }
                }
                for (int out_k = 0; out_k < 16; ++out_k) {
                    const double exp_v = (valid_cnt > 0) ? (ref[out_k] / valid_cnt) : 0.0;
                    const std::size_t idx =
                        (bin * (n_freq * 16) + f * 16 + static_cast<std::size_t>(out_k))
                            * max_beams_stride
                        + b;
                    const double g32 = static_cast<double>(gpu_fb32[idx]);
                    const double g16 = static_cast<double>(__half2float(gpu_fb16[idx]));
                    max_fp32_err = std::max(max_fp32_err, std::abs(g32 - exp_v));
                    if (exp_v > 1.0e-3) {
                        max_fp16_rel = std::max(max_fp16_rel, std::abs(g16 - exp_v) / exp_v);
                    } else if (b >= num_beams && (g32 != 0.0 || g16 != 0.0)) {
                        ok = false;
                    }
                }
            }
        }
    }

    // Verify injected analysis-convention sky tone (+3/16 BW) landed at exact bin out_k = 10
    int peak_k = -1;
    float peak_val = -1.0f;
    for (int out_k = 0; out_k < 16; ++out_k) {
        const std::size_t idx = (0 * (n_freq * 16) + 1 * 16 + static_cast<std::size_t>(out_k))
                                    * max_beams_stride
                                + 0;
        const float v = __half2float(gpu_fb16[idx]);
        if (v > peak_val) {
            peak_val = v;
            peak_k = out_k;
        }
    }
    if (peak_k != 10 || max_fp32_err >= 1.0e-4 || max_fp16_rel >= 2.0e-3) {
        ok = false;
    }
    std::cout << "  - max_fp32_err=" << std::scientific << max_fp32_err
              << ", max_fp16_rel=" << max_fp16_rel << std::fixed
              << ", tone_peak_bin=" << peak_k << " (expected 10)\n";

    cudaFree(d_int4);
    cudaFree(d_fp32);
    cudaFree(d_fb_fp16);
    cudaFree(d_fb_fp32);
    cudaStreamDestroy(stream);
    return ok;
}

bool test_high_dm_int4_filterbank_recovery() {
    std::cout << "\n======================================================\n";
    std::cout << "[Test 6/7] High-DM (DM=528) int4x2 -> 18.75 kHz / 1.067 ms Filterbank vs Coarse\n";
    std::cout << "======================================================\n";

    // Verify 18.75 kHz fine filterbank compresses a DM=528 pulse near 300 MHz (coarse smear 48.7 ms
    // vs fine smear 3.04 ms) from quantized int4x2 voltages.
    constexpr double dm = 528.0;
    constexpr double k_dm = 4.148808e3;
    constexpr double f0_mhz = 300.0;
    constexpr double df_coarse_mhz = 0.3;
    constexpr double df_fine_mhz = df_coarse_mhz / 16.0;
    constexpr double dt_coarse_s = 10.0e-6 / 3.0;
    constexpr std::size_t presum_blocks = 20;
    constexpr double dt_bin_s = dt_coarse_s * 16.0 * presum_blocks; // 1.06667 ms
    constexpr std::size_t n_time = 15360 * 3;                       // 153.6 ms = 144 bins
    constexpr std::size_t n_freq = 4;                               // 300.0 .. 300.9 MHz
    constexpr std::size_t n_bins = n_time / (16 * presum_blocks);
    constexpr float scale = 0.6f;

    const double f_top_mhz = f0_mhz + (n_freq - 1) * df_coarse_mhz + 0.5 * df_coarse_mhz;
    const double t_ref_s = 0.015;
    constexpr double intrinsic_sigma_s = 8.0e-4; // 0.8 ms pulse

    std::vector<std::uint8_t> h_int4(n_time * n_freq, 0);
    std::mt19937 rng(2026);
    std::normal_distribution<double> nrm(0.0, 0.8);

    for (std::size_t f = 0; f < n_freq; ++f) {
        const double fc = f0_mhz + static_cast<double>(f) * df_coarse_mhz;
        for (std::size_t t = 0; t < n_time; ++t) {
            const double t_s = static_cast<double>(t) * dt_coarse_s;
            double re = nrm(rng);
            double im = nrm(rng);
            for (int out_k = 0; out_k < 16; ++out_k) {
                const double off_mhz = (static_cast<double>(out_k) - 7.0) * df_fine_mhz;
                const double ff = fc + off_mhz;
                const double t_arr =
                    t_ref_s + k_dm * dm * (1.0 / (ff * ff) - 1.0 / (f_top_mhz * f_top_mhz));
                const double dt = t_s - t_arr;
                if (std::abs(dt) < 4.0 * intrinsic_sigma_s) {
                    const double env =
                        4.5 * std::exp(-0.5 * (dt * dt) / (intrinsic_sigma_s * intrinsic_sigma_s));
                    // Analysis voltage v = conj(x) has negative frequency offset sign
                    const double ph = -TWO_PI * (off_mhz * 1.0e6) * t_s;
                    re += env * std::cos(ph);
                    im += env * std::sin(ph);
                }
            }
            const int rq = std::clamp(static_cast<int>(std::lround(re / scale)), -7, 7);
            const int iq = std::clamp(static_cast<int>(std::lround(im / scale)), -7, 7);
            h_int4[t * n_freq + f] =
                static_cast<std::uint8_t>((rq & 0x0F) | ((iq & 0x0F) << 4));
        }
    }

    std::uint8_t* d_in = nullptr;
    __half* d_fb = nullptr;
    CHECK_CUDA_ERROR_NON_OO(cudaMalloc(&d_in, h_int4.size()));
    CHECK_CUDA_ERROR_NON_OO(cudaMalloc(&d_fb, n_bins * n_freq * 16 * sizeof(__half)));
    CHECK_CUDA_ERROR_NON_OO(cudaMemcpy(d_in, h_int4.data(), h_int4.size(), cudaMemcpyHostToDevice));

    kotekan::BeamUpchannelizeConfig cfg;
    cfg.n_time = n_time;
    cfg.n_freq = n_freq;
    cfg.num_beams = 1;
    cfg.max_beams_stride = 1;
    cfg.window_type = kotekan::BeamUpchanWindowType::RECTANGULAR;
    cfg.input_format = kotekan::DirectOutputFormat::INT4X2;
    cfg.input_scale = scale;
    cfg.invert_fine_freq_order = true;
    cfg.filterbank_presum_blocks = presum_blocks;
    cfg.filterbank_format = kotekan::BeamUpchanFilterbankFormat::FLOAT16;

    cudaStream_t stream = nullptr;
    CHECK_CUDA_ERROR_NON_OO(cudaStreamCreate(&stream));
    kotekan::launch_beam_upchannelize_filterbank_16pt(d_in, d_fb, cfg, stream);
    CHECK_CUDA_ERROR_NON_OO(cudaStreamSynchronize(stream));

    std::vector<__half> h_fb(n_bins * n_freq * 16);
    CHECK_CUDA_ERROR_NON_OO(
        cudaMemcpy(h_fb.data(), d_fb, h_fb.size() * sizeof(__half), cudaMemcpyDeviceToHost));

    // Dedisperse fine filterbank vs coarse-averaged power at DM=528
    std::vector<double> ts_fine(n_bins, 0.0);
    std::vector<double> ts_coarse(n_bins, 0.0);
    for (std::size_t bin = 0; bin < n_bins; ++bin) {
        for (std::size_t f = 0; f < n_freq; ++f) {
            const double fc = f0_mhz + static_cast<double>(f) * df_coarse_mhz;
            const std::size_t sh_c = static_cast<std::size_t>(std::llround(
                k_dm * dm * (1.0 / (fc * fc) - 1.0 / (f_top_mhz * f_top_mhz)) / dt_bin_s));
            if (bin + sh_c < n_bins) {
                double pc = 0.0;
                for (int out_k = 0; out_k < 16; ++out_k) {
                    pc += __half2float(h_fb[(bin + sh_c) * (n_freq * 16) + f * 16 + out_k]);
                }
                ts_coarse[bin] += pc;
            }
            for (int out_k = 0; out_k < 16; ++out_k) {
                const double ff = fc + (static_cast<double>(out_k) - 7.0) * df_fine_mhz;
                const std::size_t sh_f = static_cast<std::size_t>(std::llround(
                    k_dm * dm * (1.0 / (ff * ff) - 1.0 / (f_top_mhz * f_top_mhz)) / dt_bin_s));
                if (bin + sh_f < n_bins) {
                    ts_fine[bin] += __half2float(h_fb[(bin + sh_f) * (n_freq * 16) + f * 16 + out_k]);
                }
            }
        }
    }

    auto calc_snr = [](const std::vector<double>& ts) {
        std::vector<double> s = ts;
        std::sort(s.begin(), s.end());
        const double med = s[s.size() / 2];
        double sum_sq = 0.0;
        std::size_t n_off = s.size() / 2;
        for (std::size_t i = 0; i < n_off; ++i) {
            const double d = s[i] - med;
            sum_sq += d * d;
        }
        const double rms = std::sqrt(sum_sq / std::max<std::size_t>(1, n_off));
        const double pk = *std::max_element(ts.begin(), ts.end());
        return (pk - med) / std::max(rms, 1.0e-6);
    };

    const double snr_fine = calc_snr(ts_fine);
    const double snr_coarse = calc_snr(ts_coarse);
    std::cout << "  - DM=528 @ 300 MHz peak S/N: coarse(300 kHz)=" << std::setprecision(1)
              << snr_coarse << " -> fine(18.75 kHz fp16)=" << snr_fine << " ("
              << (snr_fine / std::max(snr_coarse, 1.0e-3)) << "x gain)\n";

    cudaFree(d_in);
    cudaFree(d_fb);
    cudaStreamDestroy(stream);
    return (snr_fine > 15.0) && (snr_fine > 2.5 * snr_coarse);
}

bool test_filterbank_production_latency() {
    std::cout << "\n======================================================\n";
    std::cout << "[Test 7/7] RTX 5090 Filterbank Latency (int4x2 -> fp16, presum=20, 8 & 64 beams)\n";
    std::cout << "======================================================\n";

    constexpr std::size_t n_time = 15360;
    constexpr std::size_t n_freq = 336;
    constexpr std::size_t presum_blocks = 20;
    constexpr std::size_t n_bins = (n_time / 16) / presum_blocks;

    cudaStream_t stream = nullptr;
    CHECK_CUDA_ERROR_NON_OO(cudaStreamCreate(&stream));
    cudaEvent_t ev_start = nullptr, ev_stop = nullptr;
    CHECK_CUDA_ERROR_NON_OO(cudaEventCreate(&ev_start));
    CHECK_CUDA_ERROR_NON_OO(cudaEventCreate(&ev_stop));

    bool ok = true;
    for (const std::size_t n_beams : {std::size_t{8}, std::size_t{64}}) {
        const std::size_t in_bytes = n_time * n_freq * n_beams * sizeof(std::uint8_t);
        const std::size_t out_bytes = n_bins * (n_freq * 16) * n_beams * sizeof(__half);
        std::uint8_t* d_in = nullptr;
        __half* d_fb = nullptr;
        CHECK_CUDA_ERROR_NON_OO(cudaMalloc(&d_in, in_bytes));
        CHECK_CUDA_ERROR_NON_OO(cudaMalloc(&d_fb, out_bytes));
        CHECK_CUDA_ERROR_NON_OO(cudaMemset(d_in, 0x22, in_bytes));

        kotekan::BeamUpchannelizeConfig cfg;
        cfg.n_time = n_time;
        cfg.n_freq = n_freq;
        cfg.num_beams = n_beams;
        cfg.max_beams_stride = n_beams;
        cfg.window_type = kotekan::BeamUpchanWindowType::RECTANGULAR;
        cfg.input_format = kotekan::DirectOutputFormat::INT4X2;
        cfg.input_scale = 0.6f;
        cfg.invert_fine_freq_order = true;
        cfg.filterbank_presum_blocks = presum_blocks;
        cfg.filterbank_format = kotekan::BeamUpchanFilterbankFormat::FLOAT16;

        for (int w = 0; w < 5; ++w) {
            kotekan::launch_beam_upchannelize_filterbank_16pt(d_in, d_fb, cfg, stream);
        }
        CHECK_CUDA_ERROR_NON_OO(cudaStreamSynchronize(stream));

        constexpr int iters = 50;
        CHECK_CUDA_ERROR_NON_OO(cudaEventRecord(ev_start, stream));
        for (int i = 0; i < iters; ++i) {
            kotekan::launch_beam_upchannelize_filterbank_16pt(d_in, d_fb, cfg, stream);
        }
        CHECK_CUDA_ERROR_NON_OO(cudaEventRecord(ev_stop, stream));
        CHECK_CUDA_ERROR_NON_OO(cudaEventSynchronize(ev_stop));

        float elapsed_ms = 0.0f;
        CHECK_CUDA_ERROR_NON_OO(cudaEventElapsedTime(&elapsed_ms, ev_start, ev_stop));
        const float per_frame_ms = elapsed_ms / static_cast<float>(iters);
        const double io_gb = static_cast<double>(in_bytes + out_bytes) / 1.0e9;
        const double gbps = io_gb / (static_cast<double>(per_frame_ms) * 1.0e-3);
        std::cout << "  - " << n_beams << " beams (int4x2->fp16 fb, "
                  << (out_bytes / (1024.0 * 1024.0)) << " MiB/frame): " << std::setprecision(3)
                  << per_frame_ms << " ms (" << std::setprecision(1) << gbps
                  << " GB/s, " << std::setprecision(2) << (per_frame_ms / 51.2 * 100.0)
                  << "% of 51.2 ms budget)\n";
        if (per_frame_ms >= 5.0f) {
            ok = false;
        }
        cudaFree(d_in);
        cudaFree(d_fb);
    }

    cudaEventDestroy(ev_start);
    cudaEventDestroy(ev_stop);
    cudaStreamDestroy(stream);
    return ok;
}

} // namespace

int main() {
    const bool t1 = test_dft_parity_both_windows();
    const bool t2 = test_parseval_and_cw_isolation();
    const bool t3 = test_dm_smearing_reduction();
    const bool t4 = test_production_latency();
    const bool t5 = test_multiformat_filterbank_parity_and_sign();
    const bool t6 = test_high_dm_int4_filterbank_recovery();
    const bool t7 = test_filterbank_production_latency();
    std::cout << "\nSummary: DFT=" << (t1 ? "PASS" : "FAIL")
              << ", Parseval/CW=" << (t2 ? "PASS" : "FAIL")
              << ", DM-Smear=" << (t3 ? "PASS" : "FAIL")
              << ", Latency=" << (t4 ? "PASS" : "FAIL")
              << ", FB-Parity=" << (t5 ? "PASS" : "FAIL")
              << ", HighDM=" << (t6 ? "PASS" : "FAIL")
              << ", FB-Latency=" << (t7 ? "PASS" : "FAIL") << "\n";
    return (t1 && t2 && t3 && t4 && t5 && t6 && t7) ? 0 : 1;
}
