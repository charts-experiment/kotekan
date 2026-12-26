#include "cudaAntennaMask.hpp"
#include "cudaDirectBeamTracker.hpp"
#include "cudaRfiMitigation.hpp"
#include "cudaTransientTrigger.hpp"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <iostream>
#include <numeric>
#include <random>
#include <string>
#include <vector>

using namespace kotekan;

namespace {

#define CHECK_CUDA(call)                                                                           \
    do {                                                                                           \
        cudaError_t _e = (call);                                                                   \
        if (_e != cudaSuccess) {                                                                   \
            std::fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(_e), __FILE__,     \
                         __LINE__);                                                                \
            std::exit(1);                                                                          \
        }                                                                                          \
    } while (0)

#define REQUIRE(cond, msg)                                                                         \
    do {                                                                                           \
        if (!(cond)) {                                                                             \
            std::fprintf(stderr, "ASSERTION FAILED: %s (%s:%d)\n", (msg), __FILE__, __LINE__);     \
            std::exit(1);                                                                          \
        }                                                                                          \
    } while (0)

std::uint8_t pack_int4_byte(int re, int im) {
    re = std::max(-7, std::min(7, re));
    im = std::max(-7, std::min(7, im));
    return static_cast<std::uint8_t>(((im & 0x0F) << 4) | (re & 0x0F));
}

float2 unpack_int4_byte(std::uint8_t b, float scale) {
    int re = static_cast<int>(b & 0x0Fu);
    int im = static_cast<int>((b >> 4) & 0x0Fu);
    if (re >= 8) re -= 16;
    if (im >= 8) im -= 16;
    return make_float2(static_cast<float>(re) * scale, static_cast<float>(im) * scale);
}

// ============================================================================
// Test 1: 64 / 128 / 256-Antenna WMMA Parity & Filterbank Reduction
// ============================================================================
void test_wmma_256ant_and_filterbank() {
    std::printf("\n[TEST 1] 64/128/256-Ant WMMA Parity & Multi-Format Filterbank...\n");
    cudaStream_t stream;
    CHECK_CUDA(cudaStreamCreate(&stream));

    std::mt19937 rng(42);
    std::uniform_int_distribution<int> dist_i4(-5, 5);
    std::uniform_real_distribution<float> dist_ph(-3.14159f, 3.14159f);

    const std::size_t n_time = 512;
    const std::size_t n_freq = 8;
    const std::vector<std::size_t> elem_cases = {64, 128, 256};
    const std::vector<std::size_t> beam_cases = {8, 16, 32};

    for (std::size_t n_elem : elem_cases) {
        for (std::size_t n_beams : beam_cases) {
            std::vector<std::uint8_t> h_in(n_time * n_freq * n_elem);
            for (auto& v : h_in) {
                v = pack_int4_byte(dist_i4(rng), dist_i4(rng));
            }
            const float amp = 1.0f / std::sqrt(static_cast<float>(n_elem));
            std::vector<float2> h_w(n_beams * n_freq * n_elem);
            for (auto& w : h_w) {
                float ph = dist_ph(rng);
                w = make_float2(std::cos(ph) * amp, std::sin(ph) * amp);
            }

            int4x2_t* d_in = nullptr;
            float2* d_w = nullptr;
            float2* d_out_wmma = nullptr;
            float2* d_out_fma = nullptr;
            CHECK_CUDA(cudaMalloc(&d_in, h_in.size()));
            CHECK_CUDA(cudaMalloc(&d_w, h_w.size() * sizeof(float2)));
            CHECK_CUDA(cudaMalloc(&d_out_wmma, n_time * n_freq * n_beams * sizeof(float2)));
            CHECK_CUDA(cudaMalloc(&d_out_fma, n_time * n_freq * n_beams * sizeof(float2)));
            CHECK_CUDA(cudaMemcpy(d_in, h_in.data(), h_in.size(), cudaMemcpyHostToDevice));
            CHECK_CUDA(
                cudaMemcpy(d_w, h_w.data(), h_w.size() * sizeof(float2), cudaMemcpyHostToDevice));

            launch_direct_beamformer_formatted(
                d_in, d_w, nullptr, d_out_wmma, n_time, n_freq, n_elem, n_beams, n_beams, 256, 4,
                4, stream, 1, DirectPolLayout::INTERLEAVED, DirectInputFormat::INT4X2, true,
                DirectOutputFormat::COMPLEX64, 1.0f);
            launch_direct_beamformer_formatted(
                d_in, d_w, nullptr, d_out_fma, n_time, n_freq, n_elem, n_beams, n_beams, 256, 4, 4,
                stream, 1, DirectPolLayout::INTERLEAVED, DirectInputFormat::INT4X2, false,
                DirectOutputFormat::COMPLEX64, 1.0f);
            CHECK_CUDA(cudaStreamSynchronize(stream));

            std::vector<float2> h_wmma(n_time * n_freq * n_beams);
            std::vector<float2> h_fma(n_time * n_freq * n_beams);
            CHECK_CUDA(cudaMemcpy(h_wmma.data(), d_out_wmma, h_wmma.size() * sizeof(float2),
                                  cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(h_fma.data(), d_out_fma, h_fma.size() * sizeof(float2),
                                  cudaMemcpyDeviceToHost));

            double max_abs_err = 0.0;
            double sum_sq_ref = 0.0;
            double sum_sq_err = 0.0;
            for (std::size_t i = 0; i < h_wmma.size(); ++i) {
                double er = static_cast<double>(h_wmma[i].x) - static_cast<double>(h_fma[i].x);
                double ei = static_cast<double>(h_wmma[i].y) - static_cast<double>(h_fma[i].y);
                double e = std::sqrt(er * er + ei * ei);
                max_abs_err = std::max(max_abs_err, e);
                sum_sq_err += er * er + ei * ei;
                sum_sq_ref += static_cast<double>(h_fma[i].x) * h_fma[i].x
                              + static_cast<double>(h_fma[i].y) * h_fma[i].y;
            }
            const double rel_l2 = std::sqrt(sum_sq_err / std::max(sum_sq_ref, 1e-12));
            std::printf("  N=%3zu B=%2zu: max_abs_err=%.5f rel_l2=%.6f\n", n_elem, n_beams,
                        max_abs_err, rel_l2);
            REQUIRE(rel_l2 < 5e-3, "WMMA vs FMA relative L2 error too large");

            // Also verify filterbank reduction on COMPLEX64 and INT4X2
            if (n_elem == 256 && n_beams == 16) {
                const std::size_t presum = 64;
                const std::size_t n_bins = n_time / presum;
                float* d_fb = nullptr;
                CHECK_CUDA(cudaMalloc(&d_fb, n_bins * n_freq * n_beams * sizeof(float)));
                launch_reduce_beam_filterbank_formatted(
                    d_out_fma, d_fb, n_time, n_freq, n_beams, n_beams, presum, stream, 1, nullptr,
                    256, DirectOutputFormat::COMPLEX64, 1.0f);
                CHECK_CUDA(cudaStreamSynchronize(stream));
                std::vector<float> h_fb(n_bins * n_freq * n_beams);
                CHECK_CUDA(cudaMemcpy(h_fb.data(), d_fb, h_fb.size() * sizeof(float),
                                      cudaMemcpyDeviceToHost));
                double max_fb_err = 0.0;
                for (std::size_t bi = 0; bi < n_bins; ++bi) {
                    for (std::size_t f = 0; f < n_freq; ++f) {
                        for (std::size_t b = 0; b < n_beams; ++b) {
                            double acc = 0.0;
                            for (std::size_t k = 0; k < presum; ++k) {
                                const float2 v =
                                    h_fma[((bi * presum + k) * n_freq + f) * n_beams + b];
                                acc += static_cast<double>(v.x) * v.x + static_cast<double>(v.y) * v.y;
                            }
                            const double ref = acc / static_cast<double>(presum);
                            const double got = h_fb[(bi * n_freq + f) * n_beams + b];
                            max_fb_err = std::max(max_fb_err, std::abs(got - ref));
                        }
                    }
                }
                std::printf("  Filterbank (COMPLEX64) max_abs_err=%.6f\n", max_fb_err);
                REQUIRE(max_fb_err < 1e-4, "Filterbank reduction error too large");

                // Test INT4X2 beamformer + INT4X2 filterbank
                std::uint8_t* d_out_i4 = nullptr;
                CHECK_CUDA(cudaMalloc(&d_out_i4, n_time * n_freq * n_beams));
                launch_direct_beamformer_formatted(
                    d_in, d_w, nullptr, d_out_i4, n_time, n_freq, n_elem, n_beams, n_beams, 256, 4,
                    4, stream, 1, DirectPolLayout::INTERLEAVED, DirectInputFormat::INT4X2, true,
                    DirectOutputFormat::INT4X2, 0.6f);
                launch_reduce_beam_filterbank_formatted(
                    d_out_i4, d_fb, n_time, n_freq, n_beams, n_beams, presum, stream, 1, nullptr,
                    256, DirectOutputFormat::INT4X2, 0.6f);
                CHECK_CUDA(cudaStreamSynchronize(stream));
                std::vector<std::uint8_t> h_i4(n_time * n_freq * n_beams);
                CHECK_CUDA(cudaMemcpy(h_i4.data(), d_out_i4, h_i4.size(), cudaMemcpyDeviceToHost));
                CHECK_CUDA(cudaMemcpy(h_fb.data(), d_fb, h_fb.size() * sizeof(float),
                                      cudaMemcpyDeviceToHost));
                double max_fb_i4_err = 0.0;
                for (std::size_t bi = 0; bi < n_bins; ++bi) {
                    for (std::size_t f = 0; f < n_freq; ++f) {
                        for (std::size_t b = 0; b < n_beams; ++b) {
                            double acc = 0.0;
                            for (std::size_t k = 0; k < presum; ++k) {
                                const float2 v = unpack_int4_byte(
                                    h_i4[((bi * presum + k) * n_freq + f) * n_beams + b], 0.6f);
                                acc += static_cast<double>(v.x) * v.x + static_cast<double>(v.y) * v.y;
                            }
                            const double ref = acc / static_cast<double>(presum);
                            const double got = h_fb[(bi * n_freq + f) * n_beams + b];
                            max_fb_i4_err = std::max(max_fb_i4_err, std::abs(got - ref));
                        }
                    }
                }
                std::printf("  Filterbank (INT4X2)    max_abs_err=%.6f\n", max_fb_i4_err);
                REQUIRE(max_fb_i4_err < 1e-4, "INT4X2 filterbank reduction error too large");
                CHECK_CUDA(cudaFree(d_out_i4));
                CHECK_CUDA(cudaFree(d_fb));
            }

            CHECK_CUDA(cudaFree(d_in));
            CHECK_CUDA(cudaFree(d_w));
            CHECK_CUDA(cudaFree(d_out_wmma));
            CHECK_CUDA(cudaFree(d_out_fma));
        }
    }
    CHECK_CUDA(cudaStreamDestroy(stream));
    std::printf("  [PASS] Test 1\n");
}

// ============================================================================
// Test 2: Multi-Format Transient Trigger (INT4X2/INT8X2/FP16/COMPLEX64) + Veto Beam
// ============================================================================
void test_multiformat_trigger_and_veto_beam() {
    std::printf("\n[TEST 2] Multi-Format cudaTransientTrigger + Off-Source Veto Beam...\n");
    cudaStream_t stream;
    CHECK_CUDA(cudaStreamCreate(&stream));

    const std::size_t n_time = 2048;
    const std::size_t n_freq = 32;
    const std::size_t n_beams = 8;
    const std::size_t veto_beam = 7;
    const std::uint64_t veto_mask = (1ULL << veto_beam);

    std::mt19937 rng(123);
    std::normal_distribution<float> gauss(0.0f, 1.0f);

    const std::vector<DirectOutputFormat> fmts = {
        DirectOutputFormat::COMPLEX64,
        DirectOutputFormat::FP16,
        DirectOutputFormat::INT8X2,
        DirectOutputFormat::INT4X2,
    };

    float2* d_metrics = nullptr;
    TransientSubframeMetrics* d_res = nullptr;
    CHECK_CUDA(cudaMalloc(&d_metrics, n_freq * sizeof(float2)));
    CHECK_CUDA(cudaMalloc(&d_res, sizeof(TransientSubframeMetrics)));

    for (auto fmt : fmts) {
        const float scale = (fmt == DirectOutputFormat::INT4X2)
                                ? 0.6f
                                : ((fmt == DirectOutputFormat::INT8X2) ? 0.05f : 1.0f);
        const std::size_t elem_bytes = (fmt == DirectOutputFormat::COMPLEX64)
                                           ? 8
                                           : ((fmt == DirectOutputFormat::FP16)
                                                  ? 4
                                                  : ((fmt == DirectOutputFormat::INT8X2) ? 2 : 1));
        const std::size_t n_tot = n_time * n_freq * n_beams;
        void* d_buf = nullptr;
        CHECK_CUDA(cudaMalloc(&d_buf, n_tot * elem_bytes));

        auto run_case = [&](bool inject_veto_rfi) -> TransientSubframeMetrics {
            std::vector<std::uint8_t> h_raw(n_tot * elem_bytes, 0);
            for (std::size_t t = 0; t < n_time; ++t) {
                const bool in_burst = (t >= 900 && t < 964);
                for (std::size_t f = 0; f < n_freq; ++f) {
                    for (std::size_t b = 0; b < n_beams; ++b) {
                        float amp = 1.0f;
                        if (in_burst && (b == 3 || (inject_veto_rfi && b == veto_beam))) {
                            amp = 4.0f;
                        }
                        const float re = gauss(rng) * amp;
                        const float im = gauss(rng) * amp;
                        const std::size_t idx = (t * n_freq + f) * n_beams + b;
                        if (fmt == DirectOutputFormat::COMPLEX64) {
                            reinterpret_cast<float2*>(h_raw.data())[idx] = make_float2(re, im);
                        } else if (fmt == DirectOutputFormat::FP16) {
                            reinterpret_cast<__half2*>(h_raw.data())[idx] =
                                __floats2half2_rn(re, im);
                        } else if (fmt == DirectOutputFormat::INT8X2) {
                            int qre = std::max(
                                -127, std::min(127, static_cast<int>(std::lround(re / scale))));
                            int qim = std::max(
                                -127, std::min(127, static_cast<int>(std::lround(im / scale))));
                            reinterpret_cast<char2*>(h_raw.data())[idx] =
                                make_char2(static_cast<signed char>(qre), static_cast<signed char>(qim));
                        } else {
                            int qre = std::max(
                                -7, std::min(7, static_cast<int>(std::lround(re / scale))));
                            int qim = std::max(
                                -7, std::min(7, static_cast<int>(std::lround(im / scale))));
                            h_raw[idx] = pack_int4_byte(qre, qim);
                        }
                    }
                }
            }
            CHECK_CUDA(cudaMemcpy(d_buf, h_raw.data(), h_raw.size(), cudaMemcpyHostToDevice));
            launch_transient_detection_metrics_formatted(
                d_buf, d_metrics, n_time, n_freq, n_beams, n_beams, stream, nullptr, 256, fmt,
                scale, 3, veto_beam);
            launch_transient_subframe_coincidence_formatted(
                d_buf, d_res, n_time, n_freq, n_beams, n_beams, 64, stream, nullptr, 256, nullptr,
                fmt, scale, veto_mask);
            CHECK_CUDA(cudaStreamSynchronize(stream));
            TransientSubframeMetrics res{};
            CHECK_CUDA(cudaMemcpy(&res, d_res, sizeof(res), cudaMemcpyDeviceToHost));
            return res;
        };

        auto r_true = run_case(false);
        auto r_rfi = run_case(true);
        std::printf("  fmt=%d | True burst: peak_beam=%u conf=%.2f veto_ratio=%.3f | "
                    "Veto RFI: peak_beam=%u conf=%.2f veto_ratio=%.3f\n",
                    static_cast<int>(fmt), r_true.peak_beam_id, r_true.max_sidelobe_confidence,
                    r_true.veto_excess_ratio, r_rfi.peak_beam_id, r_rfi.max_sidelobe_confidence,
                    r_rfi.veto_excess_ratio);
        REQUIRE(r_true.peak_beam_id == 3, "Expected peak on science beam 3");
        REQUIRE(r_true.max_sidelobe_confidence > 0.5f,
                "Expected strong SPOTLIGHT sidelobe confidence on beam 3");
        REQUIRE(r_true.veto_excess_ratio < 0.25f, "True burst should have low veto ratio");
        REQUIRE(r_rfi.veto_excess_ratio > 0.65f, "Common-mode RFI must trigger high veto ratio");

        CHECK_CUDA(cudaFree(d_buf));
    }

    CHECK_CUDA(cudaFree(d_metrics));
    CHECK_CUDA(cudaFree(d_res));
    CHECK_CUDA(cudaStreamDestroy(stream));
    std::printf("  [PASS] Test 2\n");
}

// ============================================================================
// Test 3: Multi-Second Dispersed Pulse + DM=0 RFI + Veto-Beam RFI Injection
// ============================================================================
void test_dispersed_sweep_detector() {
    std::printf(
        "\n[TEST 3] Synthetic Multi-Second Dispersed Pulse + Zero-DM & Veto RFI Injection...\n");
    const std::size_t n_freq = 128; // 300.0 .. 414.3 MHz (0.9 MHz steps)
    const double freq_start_mhz = 300.0;
    const double freq_step_mhz = 0.9;
    const double dt_bin_s = 0.001024; // 1.024 ms bins
    const std::size_t max_beams = 8;
    const uint32_t veto_beam = 7;
    const std::size_t bins_per_frame = 50; // 51.2 ms per frame

    DispersedSweepDetector det;
    det.configure(n_freq, max_beams, freq_start_mhz, freq_step_mhz, dt_bin_s, 18.0,
                  {68.0, 175.0, 332.7, 527.7}, {veto_beam}, 7.0f, 1.5f, 0.45f, 5.0f);
    const double max_sweep_s = static_cast<double>(det.max_shift_bins()) * dt_bin_s;
    std::printf("  Max dispersion sweep across band: %.3f s (ring cap=%zu bins)\n", max_sweep_s,
                det.capacity_bins());
    REQUIRE(max_sweep_s > 9.0, "Expected multi-second sweep at DM=527.7");

    // Precompute 24 seconds of synthetic Gaussian noise power (mean=10, std=1) across 8 beams
    const std::size_t total_frames = 470; // 24.06 s
    const std::size_t total_bins = total_frames * bins_per_frame;
    std::mt19937 rng(777);
    std::normal_distribution<float> noise(10.0f, 1.0f);
    std::vector<float> dyn(total_bins * n_freq * max_beams);
    for (auto& v : dyn) {
        v = std::max(0.1f, noise(rng));
    }

    auto inject_pulse = [&](std::size_t beam, double t0_s, double dm, float amp_sigma,
                            int width_bins) {
        const double f_ref = freq_start_mhz + static_cast<double>(n_freq - 1) * freq_step_mhz;
        for (std::size_t f = 0; f < n_freq; ++f) {
            const double f_mhz = freq_start_mhz + static_cast<double>(f) * freq_step_mhz;
            const double delay_s =
                (dm > 0.0) ? 4148.808 * dm * (1.0 / (f_mhz * f_mhz) - 1.0 / (f_ref * f_ref)) : 0.0;
            const long bin_c = static_cast<long>(std::llround((t0_s + delay_s) / dt_bin_s));
            for (int w = 0; w < width_bins; ++w) {
                const long bi = bin_c + w;
                if (bi >= 0 && bi < static_cast<long>(total_bins)) {
                    dyn[(static_cast<std::size_t>(bi) * n_freq + f) * max_beams + beam] +=
                        amp_sigma;
                }
            }
        }
    };

    // Event 1: True Vela pulse (DM=68.0) on beam 1 at t = 2.5 s (width 2 bins = 2.0 ms)
    inject_pulse(1, 2.5, 68.0, 1.6f, 2);
    // Event 2: Zero-DM broadband local RFI on beam 0 at t = 5.0 s
    inject_pulse(0, 5.0, 0.0, 3.5f, 2);
    // Event 3: Multi-beam RFI (even dispersed at DM=175!) on BOTH beam 3 AND veto beam 7 at t = 7.0 s
    inject_pulse(3, 7.0, 175.0, 2.2f, 2);
    inject_pulse(veto_beam, 7.0, 175.0, 2.2f, 2);
    // Event 4: True FRB 20240114A pulse (DM=527.7, ~10.5 s in-band sweep!) on beam 2 at t = 9.0 s
    inject_pulse(2, 9.0, 527.7, 1.8f, 4);

    std::vector<DispersedCandidateEvent> all_cands;
    const uint64_t t0_ns = 1700000000ULL * 1000000000ULL;
    for (std::size_t fr = 0; fr < total_frames; ++fr) {
        const float* frame_ptr = dyn.data() + fr * bins_per_frame * n_freq * max_beams;
        const uint64_t t_frame_ns =
            t0_ns + static_cast<uint64_t>(std::llround(static_cast<double>(fr * bins_per_frame)
                                                       * dt_bin_s * 1.0e9));
        auto cands = det.push_frame(frame_ptr, bins_per_frame, max_beams, t_frame_ns);
        for (const auto& c : cands) {
            std::printf("  ALERT beam=%u dm=%.1f snr=%.2f snr_dm0=%.2f dm0_ratio=%.2f "
                        "veto_ratio=%.2f width=%u sweep=%.2fs\n",
                        c.beam_id, c.dm, c.snr, c.snr_dm0, c.dm0_ratio, c.veto_ratio,
                        c.width_bins, c.sweep_s);
            all_cands.push_back(c);
        }
    }

    std::printf("  Detector stats: detected=%zu rej_dm0=%llu rej_veto=%llu rej_subband=%llu\n",
                all_cands.size(), static_cast<unsigned long long>(det.rejected_dm0()),
                static_cast<unsigned long long>(det.rejected_veto()),
                static_cast<unsigned long long>(det.rejected_subband()));

    bool got_vela = false;
    bool got_frb = false;
    bool false_beam0 = false;
    bool false_beam3 = false;
    for (const auto& c : all_cands) {
        if (c.beam_id == 1 && std::abs(c.dm - 68.0) < 1.0) got_vela = true;
        if (c.beam_id == 2 && std::abs(c.dm - 527.7) < 1.0) got_frb = true;
        if (c.beam_id == 0) false_beam0 = true;
        if (c.beam_id == 3) false_beam3 = true;
    }
    REQUIRE(got_vela, "Failed to detect synthetic Vela DM=68.0 pulse");
    REQUIRE(got_frb, "Failed to detect synthetic FRB 20240114A DM=527.7 multi-second pulse");
    REQUIRE(!false_beam0, "False positive on beam 0 (zero-DM RFI should be rejected)");
    REQUIRE(!false_beam3, "False positive on beam 3 (veto-beam RFI should be rejected)");
    REQUIRE(det.rejected_veto() > 0, "Expected veto beam rejections > 0");
    std::printf("  [PASS] Test 3\n");
}

// ============================================================================
// Benchmark: Measured RTX 5090 64-Ant & 256-Ant Pipeline Roofline & Beam Budget
// ============================================================================
void run_roofline_benchmark() {
    std::printf("\n[BENCHMARK] Measured RTX 5090 64-Ant & 256-Ant Single-Shard (336 ch) Roofline\n");
    cudaDeviceProp prop{};
    CHECK_CUDA(cudaGetDeviceProperties(&prop, 0));
    std::printf("  GPU: %s | SM %d.%d | SMs=%d | VRAM=%.1f MiB | MemBus=%d-bit\n", prop.name,
                prop.major, prop.minor, prop.multiProcessorCount,
                static_cast<double>(prop.totalGlobalMem) / (1024.0 * 1024.0), prop.memoryBusWidth);

    cudaStream_t stream;
    CHECK_CUDA(cudaStreamCreate(&stream));
    cudaEvent_t ev0, ev1;
    CHECK_CUDA(cudaEventCreate(&ev0));
    CHECK_CUDA(cudaEventCreate(&ev1));

    const std::size_t n_time = 15360; // 51.2 ms real-time budget
    const std::size_t n_freq = 336;   // 1 shard (half of 672-ch band)
    const double frame_ms = 51.2;

    for (std::size_t n_elem : std::vector<std::size_t>{64, 256}) {
        const std::size_t in_bytes = n_time * n_freq * n_elem;
        std::uint8_t* h_in = nullptr;
        int4x2_t* d_in = nullptr;
        CHECK_CUDA(cudaMallocHost(&h_in, in_bytes));
        std::memset(h_in, 0x22, in_bytes);
        CHECK_CUDA(cudaMalloc(&d_in, in_bytes));

        // 1. Measure H2D PCIe bandwidth
        CHECK_CUDA(cudaMemcpyAsync(d_in, h_in, in_bytes, cudaMemcpyHostToDevice, stream));
        CHECK_CUDA(cudaStreamSynchronize(stream));
        constexpr int N_IT = 5;
        CHECK_CUDA(cudaEventRecord(ev0, stream));
        for (int i = 0; i < N_IT; ++i) {
            CHECK_CUDA(cudaMemcpyAsync(d_in, h_in, in_bytes, cudaMemcpyHostToDevice, stream));
        }
        CHECK_CUDA(cudaEventRecord(ev1, stream));
        CHECK_CUDA(cudaEventSynchronize(ev1));
        float h2d_ms = 0.0f;
        CHECK_CUDA(cudaEventElapsedTime(&h2d_ms, ev0, ev1));
        h2d_ms /= N_IT;
        const double h2d_gbps = (static_cast<double>(in_bytes) / 1e9) / (h2d_ms * 1e-3);

        // 2. Measure cudaAntennaMask (sample_stride=4)
        AntennaRawStats* d_raw_stats = nullptr;
        float* d_pow = nullptr;
        std::uint32_t* d_clip = nullptr;
        CHECK_CUDA(cudaMalloc(&d_raw_stats, n_elem * sizeof(AntennaRawStats)));
        CHECK_CUDA(cudaMalloc(&d_pow, n_elem * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_clip, n_elem * sizeof(std::uint32_t)));
        launch_inspect_antenna_moments_fmt(d_in, d_raw_stats, d_pow, d_clip, n_time, n_freq, n_elem,
                                           4, stream, DirectInputFormat::INT4X2);
        CHECK_CUDA(cudaStreamSynchronize(stream));
        CHECK_CUDA(cudaEventRecord(ev0, stream));
        for (int i = 0; i < N_IT; ++i) {
            launch_inspect_antenna_moments_fmt(d_in, d_raw_stats, d_pow, d_clip, n_time, n_freq,
                                               n_elem, 4, stream, DirectInputFormat::INT4X2);
        }
        CHECK_CUDA(cudaEventRecord(ev1, stream));
        CHECK_CUDA(cudaEventSynchronize(ev1));
        float mask_ms = 0.0f;
        CHECK_CUDA(cudaEventElapsedTime(&mask_ms, ev0, ev1));
        mask_ms /= N_IT;

        // 3. Measure cudaRfiMitigation (pass 1 inspect, chunk_size=256, stride=4)
        const std::size_t n_chunks = n_time / 256;
        int* d_act = nullptr;
        std::vector<int> h_act(n_elem);
        std::iota(h_act.begin(), h_act.end(), 0);
        CHECK_CUDA(cudaMalloc(&d_act, n_elem * sizeof(int)));
        CHECK_CUDA(cudaMemcpy(d_act, h_act.data(), n_elem * sizeof(int), cudaMemcpyHostToDevice));
        float *d_cp = nullptr, *d_csk = nullptr, *d_csat = nullptr;
        CHECK_CUDA(cudaMalloc(&d_cp, n_chunks * n_freq * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_csk, n_chunks * n_freq * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_csat, n_chunks * n_freq * sizeof(float)));
        launch_inspect_rfi_chunks_v2(d_in, d_act, static_cast<int>(n_elem), d_cp, d_csk, d_csat,
                                     nullptr, nullptr, nullptr, n_time, n_freq, n_elem, 256, 4,
                                     stream, DirectInputFormat::INT4X2);
        CHECK_CUDA(cudaStreamSynchronize(stream));
        CHECK_CUDA(cudaEventRecord(ev0, stream));
        for (int i = 0; i < N_IT; ++i) {
            launch_inspect_rfi_chunks_v2(d_in, d_act, static_cast<int>(n_elem), d_cp, d_csk, d_csat,
                                         nullptr, nullptr, nullptr, n_time, n_freq, n_elem, 256, 4,
                                         stream, DirectInputFormat::INT4X2);
        }
        CHECK_CUDA(cudaEventRecord(ev1, stream));
        CHECK_CUDA(cudaEventSynchronize(ev1));
        float rfi_ms = 0.0f;
        CHECK_CUDA(cudaEventElapsedTime(&rfi_ms, ev0, ev1));
        rfi_ms /= N_IT;

        std::printf(
            "\n  --- N_ELEM = %zu (1 shard = 336 ch, input=%.1f MB/frame = %.2f GB/s RT) ---\n",
            n_elem, static_cast<double>(in_bytes) / 1e6,
            static_cast<double>(in_bytes) / (frame_ms * 1e6));
        std::printf("  PCIe H2D: %.2f ms (%.2f GB/s) | AntennaMask: %.2f ms | RFI Inspect: %.2f ms\n",
                    h2d_ms, h2d_gbps, mask_ms, rfi_ms);
        std::printf("  %4s | %8s | %8s | %8s | %8s | %8s | %10s | %10s\n", "B", "WMMA ms",
                    "FMA ms", "FB ms", "Trig ms", "D2H(i4)", "VRAM_1sh", "VRAM_2sh");

        for (std::size_t B : std::vector<std::size_t>{1, 4, 8, 16, 32, 64}) {
            float2* d_w = nullptr;
            std::uint8_t* d_out_i4 = nullptr;
            std::uint8_t* h_out_i4 = nullptr;
            float* d_fb = nullptr;
            float2* d_tmet = nullptr;
            TransientSubframeMetrics* d_tres = nullptr;
            const std::size_t out_i4_bytes = n_time * n_freq * B;
            const std::size_t fb_bins = n_time / 96;
            const std::size_t fb_bytes = fb_bins * n_freq * B * sizeof(float);

            CHECK_CUDA(cudaMalloc(&d_w, B * n_freq * n_elem * sizeof(float2)));
            CHECK_CUDA(cudaMemset(d_w, 0, B * n_freq * n_elem * sizeof(float2)));
            CHECK_CUDA(cudaMalloc(&d_out_i4, out_i4_bytes));
            CHECK_CUDA(cudaMallocHost(&h_out_i4, out_i4_bytes));
            CHECK_CUDA(cudaMalloc(&d_fb, fb_bytes));
            CHECK_CUDA(cudaMalloc(&d_tmet, n_freq * sizeof(float2)));
            CHECK_CUDA(cudaMalloc(&d_tres, sizeof(TransientSubframeMetrics)));

            auto time_fn = [&](auto fn) -> float {
                fn();
                CHECK_CUDA(cudaStreamSynchronize(stream));
                CHECK_CUDA(cudaEventRecord(ev0, stream));
                for (int i = 0; i < N_IT; ++i) fn();
                CHECK_CUDA(cudaEventRecord(ev1, stream));
                CHECK_CUDA(cudaEventSynchronize(ev1));
                float ms = 0.0f;
                CHECK_CUDA(cudaEventElapsedTime(&ms, ev0, ev1));
                return ms / N_IT;
            };

            const float wmma_ms = time_fn([&]() {
                launch_direct_beamformer_formatted(
                    d_in, d_w, nullptr, d_out_i4, n_time, n_freq, n_elem, B, B, 256, 4, 4, stream,
                    1, DirectPolLayout::INTERLEAVED, DirectInputFormat::INT4X2, true,
                    DirectOutputFormat::INT4X2, 0.6f);
            });
            const float fma_ms = time_fn([&]() {
                launch_direct_beamformer_formatted(
                    d_in, d_w, nullptr, d_out_i4, n_time, n_freq, n_elem, B, B, 256, 4, 4, stream,
                    1, DirectPolLayout::INTERLEAVED, DirectInputFormat::INT4X2, false,
                    DirectOutputFormat::INT4X2, 0.6f);
            });
            const float fb_ms = time_fn([&]() {
                launch_reduce_beam_filterbank_formatted(
                    d_out_i4, d_fb, n_time, n_freq, B, B, 96, stream, 1, nullptr, 256,
                    DirectOutputFormat::INT4X2, 0.6f);
            });
            const float trig_ms = time_fn([&]() {
                launch_transient_detection_metrics_formatted(
                    d_out_i4, d_tmet, n_time, n_freq, B, B, stream, nullptr, 256,
                    DirectOutputFormat::INT4X2, 0.6f, 0, (B > 1 ? B - 1 : 0));
                launch_transient_subframe_coincidence_formatted(
                    d_out_i4, d_tres, n_time, n_freq, B, B, 256, stream, nullptr, 256, nullptr,
                    DirectOutputFormat::INT4X2, 0.6f, (B > 1 ? (1ULL << (B - 1)) : 0ULL));
            });
            const float d2h_ms = time_fn([&]() {
                CHECK_CUDA(cudaMemcpyAsync(h_out_i4, d_out_i4, out_i4_bytes, cudaMemcpyDeviceToHost,
                                           stream));
            });

            // Exact VRAM per shard (gpu_buffer_depth=3 for voltage + formed_beams + filterbank + weights)
            const double vram_1sh_gb =
                static_cast<double>(3 * in_bytes + 3 * out_i4_bytes + 3 * fb_bytes
                                    + 2 * B * n_freq * n_elem * sizeof(float2))
                / (1024.0 * 1024.0 * 1024.0);
            std::printf("  %4zu | %8.2f | %8.2f | %8.2f | %8.2f | %8.2f | %8.2f GB | %8.2f GB\n",
                        B, wmma_ms, fma_ms, fb_ms, trig_ms, d2h_ms, vram_1sh_gb, 2.0 * vram_1sh_gb);

            CHECK_CUDA(cudaFree(d_w));
            CHECK_CUDA(cudaFree(d_out_i4));
            CHECK_CUDA(cudaFreeHost(h_out_i4));
            CHECK_CUDA(cudaFree(d_fb));
            CHECK_CUDA(cudaFree(d_tmet));
            CHECK_CUDA(cudaFree(d_tres));
        }

        CHECK_CUDA(cudaFree(d_cp));
        CHECK_CUDA(cudaFree(d_csk));
        CHECK_CUDA(cudaFree(d_csat));
        CHECK_CUDA(cudaFree(d_act));
        CHECK_CUDA(cudaFree(d_raw_stats));
        CHECK_CUDA(cudaFree(d_pow));
        CHECK_CUDA(cudaFree(d_clip));
        CHECK_CUDA(cudaFree(d_in));
        CHECK_CUDA(cudaFreeHost(h_in));
    }

    CHECK_CUDA(cudaEventDestroy(ev0));
    CHECK_CUDA(cudaEventDestroy(ev1));
    CHECK_CUDA(cudaStreamDestroy(stream));
}

// ============================================================================
// Test 4: H2 Regressions — EMA Slew Recovery, Cooldown, Notch Mask, All-Beam SK,
//         and Subframe Veto Isolation (clean FRB + unrelated RFI glitch chunk)
// ============================================================================
void test_transient_trigger_h2_regressions() {
    std::printf(
        "\n[TEST 4] H2 Regressions: EMA Slew Recovery, Cooldown, Notch Mask, All-Beam SK, Subframe Veto...\n");

    // 4a. DispersedSweepDetector: EMA slew recovery after +8 sigma power step,
    //     frequency-notch masking, empirical MAD RFI suppression, and per-beam cooldown.
    {
        const std::size_t n_freq = 64;
        const double f0 = 340.0;
        const double df = 1.0; // 340..403 MHz -> notch 357.5-380.0 masks 23 channels
        const double dt_bin_s = 0.001024;
        const std::size_t max_beams = 4;
        const std::size_t veto_beam = 3;
        const std::size_t bins_per_frame = 50;
        const std::size_t cooldown_bins = 2000; // ~2 s per-beam cooldown

        auto notches = parse_notch_ranges_mhz("357.5-380.0");
        DispersedSweepDetector det;
        det.configure(n_freq, max_beams, f0, df, dt_bin_s, 10.0, {120.0}, {veto_beam}, 7.0f, 1.5f,
                      0.45f, 5.0f, notches, cooldown_bins);
        REQUIRE(det.active_freq_count() == n_freq - 23, "Notch range should mask 23 channels");

        std::mt19937 rng(4242);
        std::normal_distribution<float> noise(10.0f, 1.0f);
        const std::size_t total_frames = 220; // ~11.2 s
        const std::size_t total_bins = total_frames * bins_per_frame;
        std::vector<float> dyn(total_bins * n_freq * max_beams);
        for (std::size_t t = 0; t < total_bins; ++t) {
            // Simulate a permanent +10 sigma baseline power step at t = 500 bins (beam slew)
            // on beam 1, plus massive continuous RFI inside the notched band (358..379 MHz).
            const float step_b1 = (t >= 500) ? 10.0f : 0.0f;
            for (std::size_t f = 0; f < n_freq; ++f) {
                const double fmhz = f0 + static_cast<double>(f) * df;
                const bool in_notch = (fmhz >= 357.5 && fmhz <= 380.0);
                for (std::size_t b = 0; b < max_beams; ++b) {
                    float val = std::max(0.1f, noise(rng) + ((b == 1) ? step_b1 : 0.0f));
                    if (in_notch) {
                        val += 200.0f * (1.0f + std::sin(0.3f * static_cast<float>(t)));
                    }
                    dyn[(t * n_freq + f) * max_beams + b] = val;
                }
            }
        }

        // Inject TWO real dispersed pulses on beam 1 AFTER the slew step:
        // Pulse A at t = 3.0 s (after EMA recovers from slew at t ~ 0.7 s),
        // Pulse B only 0.5 s later at t = 3.5 s (inside 2.0 s cooldown -> suppressed),
        // Pulse C at t = 6.5 s (outside cooldown -> detected!).
        const double f_ref = f0 + static_cast<double>(n_freq - 1) * df;
        auto inject = [&](std::size_t beam, double t0_s, float amp) {
            for (std::size_t f = 0; f < n_freq; ++f) {
                const double fmhz = f0 + static_cast<double>(f) * df;
                const double delay_s =
                    4148.808 * 120.0 * (1.0 / (fmhz * fmhz) - 1.0 / (f_ref * f_ref));
                const long bc = static_cast<long>(std::llround((t0_s + delay_s) / dt_bin_s));
                for (int w = 0; w < 2; ++w) {
                    const long bi = bc + w;
                    if (bi >= 0 && bi < static_cast<long>(total_bins)) {
                        dyn[(static_cast<std::size_t>(bi) * n_freq + f) * max_beams + beam] += amp;
                    }
                }
            }
        };
        inject(1, 3.0, 2.5f);
        inject(1, 3.5, 2.5f);
        inject(1, 6.5, 2.5f);

        std::vector<DispersedCandidateEvent> hits;
        for (std::size_t fr = 0; fr < total_frames; ++fr) {
            auto evs = det.push_frame(dyn.data() + fr * bins_per_frame * n_freq * max_beams,
                                      bins_per_frame, max_beams, 1700000000ULL * 1000000000ULL);
            hits.insert(hits.end(), evs.begin(), evs.end());
        }
        std::printf("  EMA reseeds=%llu | hits after slew=%zu\n",
                    static_cast<unsigned long long>(det.ema_reseed_count()), hits.size());
        REQUIRE(det.ema_reseed_count() > 0, "EMA should re-seed after permanent +10 sigma beam slew");
        // Expect Pulse A and Pulse C on beam 1, with Pulse B suppressed by per-beam cooldown.
        std::size_t b1_hits = 0;
        for (const auto& h : hits) {
            if (h.beam_id == 1) ++b1_hits;
        }
        REQUIRE(b1_hits == 2, "Expected exactly 2 hits on beam 1 (Pulse A & C; Pulse B cooled down)");
    }

    // 4b. All-beam SK kernel detects a transient on beam 5 (not just beam 0) AND
    //     subframe coincidence keeps clean FRB on beam 3 un-vetoed despite an unrelated
    //     bright common-mode RFI glitch in a different chunk of the same frame.
    {
        cudaStream_t stream;
        CHECK_CUDA(cudaStreamCreate(&stream));

        const std::size_t n_time = 2048;
        const std::size_t n_freq = 32;
        const std::size_t n_beams = 8;
        const std::size_t veto_beam = 7;
        const std::uint64_t veto_mask = (1ULL << veto_beam);

        std::mt19937 rng(9876);
        std::normal_distribution<float> gauss(0.0f, 1.0f);
        std::vector<float2> h_v(n_time * n_freq * n_beams);
        for (std::size_t t = 0; t < n_time; ++t) {
            const bool in_frb = (t >= 320 && t < 384);   // chunk 5: clean FRB on beam 5 ONLY
            const bool in_rfi = (t >= 1280 && t < 1344); // chunk 20: huge common-mode RFI on all beams + veto
            for (std::size_t f = 0; f < n_freq; ++f) {
                for (std::size_t b = 0; b < n_beams; ++b) {
                    float amp = 1.0f;
                    if (in_frb && b == 5) {
                        amp = 3.5f;
                    }
                    if (in_rfi && (b == 1 || b == veto_beam)) {
                        amp = 10.0f; // Stronger peak SNR than FRB, but common-mode with veto beam!
                    }
                    h_v[(t * n_freq + f) * n_beams + b] =
                        make_float2(gauss(rng) * amp, gauss(rng) * amp);
                }
            }
        }

        float2* d_v = nullptr;
        float2* d_m_all = nullptr;
        TransientSubframeMetrics* d_sub = nullptr;
        CHECK_CUDA(cudaMalloc(&d_v, h_v.size() * sizeof(float2)));
        CHECK_CUDA(cudaMalloc(&d_m_all, n_beams * n_freq * sizeof(float2)));
        CHECK_CUDA(cudaMalloc(&d_sub, sizeof(TransientSubframeMetrics)));
        CHECK_CUDA(cudaMemcpy(d_v, h_v.data(), h_v.size() * sizeof(float2), cudaMemcpyHostToDevice));

        launch_transient_detection_metrics_allbeams_formatted(
            d_v, d_m_all, n_time, n_freq, n_beams, n_beams, stream, nullptr, 256,
            DirectOutputFormat::COMPLEX64, 1.0f, veto_beam);
        launch_transient_subframe_coincidence_formatted(
            d_v, d_sub, n_time, n_freq, n_beams, n_beams, 64, stream, nullptr, 256, nullptr,
            DirectOutputFormat::COMPLEX64, 1.0f, veto_mask);
        CHECK_CUDA(cudaStreamSynchronize(stream));

        std::vector<float2> h_m_all(n_beams * n_freq);
        TransientSubframeMetrics sub{};
        CHECK_CUDA(cudaMemcpy(h_m_all.data(), d_m_all, h_m_all.size() * sizeof(float2),
                              cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(&sub, d_sub, sizeof(sub), cudaMemcpyDeviceToHost));

        // Verify beam 5 has elevated SK (mean SK > 1.3) while quiet beam 0 stays near 1.0
        double mean_sk_b0 = 0.0, mean_sk_b5 = 0.0;
        for (std::size_t f = 0; f < n_freq; ++f) {
            mean_sk_b0 += h_m_all[0 * n_freq + f].x;
            mean_sk_b5 += h_m_all[5 * n_freq + f].x;
        }
        mean_sk_b0 /= static_cast<double>(n_freq);
        mean_sk_b5 /= static_cast<double>(n_freq);
        std::printf("  All-beam SK: b0=%.3f b5=%.3f | Subframe: peak_beam=%u chunk=%u conf=%.2f veto_ratio=%.3f\n",
                    mean_sk_b0, mean_sk_b5, sub.peak_beam_id, sub.peak_chunk_id,
                    sub.max_sidelobe_confidence, sub.veto_excess_ratio);
        REQUIRE(std::abs(mean_sk_b0 - 1.0) < 0.15, "Quiet beam 0 should have SK ~ 1.0");
        REQUIRE(mean_sk_b5 > 1.3, "All-beam SK must detect transient on beam 5");
        REQUIRE(sub.peak_beam_id == 5, "Subframe coincidence must pick clean FRB beam 5");
        REQUIRE(sub.peak_chunk_id == 5, "Subframe coincidence must pick clean FRB chunk 5");
        REQUIRE(sub.veto_excess_ratio < 0.25f,
                "RFI glitch in chunk 20 must NOT overwrite veto_excess_ratio of clean FRB in chunk 5");

        CHECK_CUDA(cudaFree(d_v));
        CHECK_CUDA(cudaFree(d_m_all));
        CHECK_CUDA(cudaFree(d_sub));
        CHECK_CUDA(cudaStreamDestroy(stream));
    }

    std::printf("  [PASS] Test 4\n");
}

// ============================================================================
// Test 5: Overnight Soak Regressions — Single-Channel +500σ RFI Clamping,
//         w=16 Red-Noise Scaling, LOO Subband Gate, & Cross-Science-Beam Veto
// ============================================================================
void test_dispersed_rfi_clamp_rednoise_and_multibeam_veto() {
    std::printf("\n[TEST 5] Dispersed RFI Clamp, Wide-Boxcar Red-Noise, LOO, & Cross-Beam Veto...\n");
    const std::size_t n_freq = 64;
    const double f0 = 400.8;
    const double df = 1.5; // 400.8 .. 495.3 MHz
    const double dt_bin_s = 0.00032; // 0.32 ms (matches live filterbank_presum_samples=96)
    const std::size_t max_beams = 8;
    const uint32_t veto_beam = 7;
    const std::size_t bins_per_frame = 160; // 51.2 ms

    DispersedSweepDetector det;
    det.configure(n_freq, max_beams, f0, df, dt_bin_s, 10.0, {175.0, 527.7}, {veto_beam}, 7.5f,
                  1.5f, 0.45f, 5.0f, {}, 0U);

    const std::size_t total_frames = 180; // ~9.2 s
    const std::size_t total_bins = total_frames * bins_per_frame;
    std::mt19937 rng(20261226);
    std::normal_distribution<float> noise(10.0f, 1.0f);
    std::vector<float> dyn(total_bins * n_freq * max_beams);
    for (std::size_t t = 0; t < total_bins; ++t) {
        // Add slow correlated 5 ms red-noise ripple on beam 4 across all channels (simulates
        // live w=16 baseline ripple that previously produced 96% of false alerts).
        const float ripple_b4 = 0.25f * std::sin(2.0f * 3.14159265f * static_cast<float>(t) / 32.0f);
        for (std::size_t f = 0; f < n_freq; ++f) {
            for (std::size_t b = 0; b < max_beams; ++b) {
                float v = noise(rng) + ((b == 4) ? ripple_b4 : 0.0f);
                dyn[(t * n_freq + f) * max_beams + b] = std::max(0.1f, v);
            }
        }
    }

    const double f_ref = f0 + static_cast<double>(n_freq - 1) * df;
    auto inject_dispersed = [&](std::size_t beam, double t0_s, double dm, float amp, int w_bins) {
        for (std::size_t f = 0; f < n_freq; ++f) {
            const double fmhz = f0 + static_cast<double>(f) * df;
            const double delay_s =
                4148.808 * dm * (1.0 / (fmhz * fmhz) - 1.0 / (f_ref * f_ref));
            const long bc = static_cast<long>(std::llround((t0_s + delay_s) / dt_bin_s));
            for (int w = 0; w < w_bins; ++w) {
                const long bi = bc + w;
                if (bi >= 0 && bi < static_cast<long>(total_bins)) {
                    dyn[(static_cast<std::size_t>(bi) * n_freq + f) * max_beams + beam] += amp;
                }
            }
        }
    };

    // Case A: Single-channel +500 sigma narrowband RFI burst on beam 0 at t=1.5s (16 bins wide)
    for (int w = 0; w < 16; ++w) {
        const std::size_t bi = static_cast<std::size_t>(std::llround(1.5 / dt_bin_s)) + w;
        dyn[(bi * n_freq + 12) * max_beams + 0] += 500.0f;
    }

    // Case B: Multi-beam RFI hitting science beams 1, 3, 5 simultaneously at t=3.0s while
    //         falling in a sidelobe null of veto beam 7 (veto beam stays quiet!).
    inject_dispersed(1, 3.0, 175.0, 2.5f, 4);
    inject_dispersed(3, 3.0, 175.0, 2.5f, 4);
    inject_dispersed(5, 3.0, 175.0, 2.5f, 4);

    // Case C: Real broadband dispersed FRB on beam 2 ONLY at t=4.5s (DM=175.0, width=4 bins)
    inject_dispersed(2, 4.5, 175.0, 2.4f, 4);

    std::vector<DispersedCandidateEvent> hits;
    for (std::size_t fr = 0; fr < total_frames; ++fr) {
        auto evs = det.push_frame(dyn.data() + fr * bins_per_frame * n_freq * max_beams,
                                  bins_per_frame, max_beams, 1798280000ULL * 1000000000ULL);
        hits.insert(hits.end(), evs.begin(), evs.end());
    }

    bool got_b2 = false;
    bool false_b0 = false, false_b135 = false, false_b4 = false;
    for (const auto& h : hits) {
        std::printf("  HIT beam=%u dm=%.1f snr=%.2f w=%u\n", h.beam_id, h.dm, h.snr, h.width_bins);
        if (h.beam_id == 2 && std::abs(h.dm - 175.0) < 1.0) got_b2 = true;
        if (h.beam_id == 0) false_b0 = true;
        if (h.beam_id == 1 || h.beam_id == 3 || h.beam_id == 5) false_b135 = true;
        if (h.beam_id == 4) false_b4 = true;
    }
    REQUIRE(got_b2, "Real broadband FRB on beam 2 must be detected");
    REQUIRE(!false_b0, "Single-channel +500 sigma RFI on beam 0 must be rejected");
    REQUIRE(!false_b135, "3-beam simultaneous RFI (missed by veto null) must be rejected");
    REQUIRE(!false_b4, "Slow w=16 red-noise ripple on beam 4 must be suppressed");
    std::printf("  [PASS] Test 5\n");
}

} // namespace

int main(int argc, char** argv) {
    bool run_bench = false;
    for (int i = 1; i < argc; ++i) {
        if (std::string(argv[i]) == "--benchmark") {
            run_bench = true;
        }
    }
    test_wmma_256ant_and_filterbank();
    test_multiformat_trigger_and_veto_beam();
    test_dispersed_sweep_detector();
    test_transient_trigger_h2_regressions();
    test_dispersed_rfi_clamp_rednoise_and_multibeam_veto();
    if (run_bench) {
        run_roofline_benchmark();
    }
    std::printf("\nALL MULTIBEAM / 256-ANT / TRANSIENT TESTS PASSED!\n");
    return 0;
}
