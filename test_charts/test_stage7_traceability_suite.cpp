#include "chartsConstants.hpp"
#include "chartsFastSlowBridge.hpp"
#include "cudaDirectBeamTracker.hpp"
#include "cudaUtils.hpp"

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cuda_runtime.h>
#include <random>
#include <vector>

namespace {

bool test_fast_slow_bridge_stage7_slots() {
    std::printf("[Test 1/2] FastSlowBridge Stage 7 RFI & BeamWeightNorms snapshots...\n");
    auto& bridge = kotekan::charts_fast_slow::FastSlowBridge::instance();

    auto rfi1 = std::make_shared<kotekan::charts_fast_slow::RfiSummarySnapshot>();
    rfi1->frame_id = 42;
    rfi1->freq_start_hz = 300.0e6;
    rfi1->num_freq = 4;
    rfi1->flagged_channels = 1;
    rfi1->overall_flagged_fraction = 0.25f;
    rfi1->channel_flagged_fraction = {0.0f, 1.0f, 0.0f, 0.0f};
    bridge.publish_rfi_summary(300.0e6, 4, rfi1);

    auto got_rfi = bridge.get_rfi_summary(300.0e6 + 50.0, 4);
    if (!got_rfi || got_rfi->generation != 1 || got_rfi->frame_id != 42
        || std::abs(got_rfi->overall_flagged_fraction - 0.25f) > 1e-6f) {
        std::printf("  FAIL: first RFI summary snapshot mismatch\n");
        return false;
    }
    if (bridge.get_rfi_summary(400.8e6, 4) != nullptr) {
        std::printf("  FAIL: unexpected RFI summary hit on mismatched subband\n");
        return false;
    }

    auto rfi2 = std::make_shared<kotekan::charts_fast_slow::RfiSummarySnapshot>(*rfi1);
    rfi2->frame_id = 43;
    bridge.publish_rfi_summary(300.0e6, 4, rfi2);
    got_rfi = bridge.get_rfi_summary(300.0e6, 4);
    if (!got_rfi || got_rfi->generation != 2 || got_rfi->frame_id != 43) {
        std::printf("  FAIL: second RFI summary generation increment failed\n");
        return false;
    }

    auto wn1 = std::make_shared<kotekan::charts_fast_slow::BeamWeightNormsSnapshot>();
    wn1->gains_generation = 7;
    wn1->spatial_filter_generation = 3;
    wn1->num_beams = 2;
    wn1->num_freq = 4;
    wn1->weight_norms = {1.0f, 1.1f, 1.2f, 1.0f, 0.9f, 1.3f, 1.0f, 0.8f};
    bridge.publish_beam_weight_norms("/stage7_test", 400.8e6, 4, wn1);

    auto got_wn = bridge.get_beam_weight_norms("/stage7_test", 400.8e6, 4);
    if (!got_wn || got_wn->generation != 1 || got_wn->gains_generation != 7
        || got_wn->spatial_filter_generation != 3 || got_wn->weight_norms.size() != 8) {
        std::printf("  FAIL: BeamWeightNormsSnapshot round-trip mismatch\n");
        return false;
    }

    std::printf("  PASS\n");
    return true;
}

bool test_host_vs_gpu_beam_weight_norms() {
    std::printf("[Test 2/2] Host compute_beam_channel_weight_norm vs GPU KLT weight kernels...\n");
    constexpr std::size_t kNumElem = 64;
    constexpr std::size_t kNumFreq = 3;
    constexpr std::size_t kNumBeams = 2;
    constexpr float kMaxWng = 4.0f;

    std::mt19937 rng(20261206U);
    std::uniform_real_distribution<float> amp_dist(0.6f, 1.6f);
    std::uniform_real_distribution<float> ph_dist(-3.14159f, 3.14159f);

    std::vector<float3> h_pos(kNumElem);
    std::vector<float> h_pos_xyz(kNumElem * 3U);
    std::vector<float> h_taper(kNumElem, 0.0f);
    double sum_t2 = 0.0;
    for (std::size_t e = 0; e < kNumElem; ++e) {
        const std::size_t phys = (kNumElem - 1U) - e;
        const std::size_t col = phys % 8U;
        const std::size_t row = phys / 8U;
        const float x = -static_cast<float>(col) * 0.6f;
        const float y = static_cast<float>(row) * 0.6f;
        h_pos[e] = make_float3(x, y, 0.0f);
        h_pos_xyz[3U * e + 0U] = x;
        h_pos_xyz[3U * e + 1U] = y;
        h_pos_xyz[3U * e + 2U] = 0.0f;
        // Leave 8 elements masked out to verify taper zeros match
        if ((phys % 8U) != 7U) {
            h_taper[e] = 1.0f;
            sum_t2 += 1.0;
        }
    }
    const float inv_norm = static_cast<float>(1.0 / std::sqrt(sum_t2));
    for (float& t : h_taper) {
        t *= inv_norm;
    }

    std::vector<double> h_wavenum(kNumFreq);
    for (std::size_t f = 0; f < kNumFreq; ++f) {
        const double freq_hz = 400.8e6 + static_cast<double>(f) * 3.0e5;
        h_wavenum[f] = kotekan::charts::constants::two_pi * freq_hz
                       / kotekan::charts::constants::speed_of_light_m_per_s;
    }

    std::vector<kotekan::DirectDirection3D> h_dirs(kNumBeams);
    h_dirs[0] = kotekan::DirectDirection3D{0.0f, 0.0f, 1.0f};
    h_dirs[1] = kotekan::DirectDirection3D{0.20f, -0.15f, std::sqrt(1.0f - 0.04f - 0.0225f)};

    // Non-unit complex calibration gains on [freq][elem]
    std::vector<float2> h_cal(kNumFreq * kNumElem);
    for (std::size_t i = 0; i < h_cal.size(); ++i) {
        const float a = amp_dist(rng);
        const float p = ph_dist(rng);
        h_cal[i] = make_float2(a * std::cos(p), a * std::sin(p));
    }

    // Spatial filter K(f): ch 0 inactive, ch 1 well-conditioned off-zenith null, ch 2 zenith-crushing WNG fail
    std::vector<std::uint8_t> h_sp_active = {0, 1, 1};
    std::vector<float2> h_sp_ops(kNumFreq * kNumElem * kNumElem, make_float2(0.0f, 0.0f));
    auto fill_projector = [&](std::size_t f, const std::vector<float2>& u_unit) {
        const std::size_t base = f * kNumElem * kNumElem;
        for (std::size_t r = 0; r < kNumElem; ++r) {
            for (std::size_t c = 0; c < kNumElem; ++c) {
                const float re = (r == c ? 1.0f : 0.0f)
                                 - (u_unit[r].x * u_unit[c].x + u_unit[r].y * u_unit[c].y);
                const float im = -(u_unit[r].y * u_unit[c].x - u_unit[r].x * u_unit[c].y);
                h_sp_ops[base + r * kNumElem + c] = make_float2(re, im);
            }
        }
    };

    // Ch 1: unit interference direction at (l=0.45, m=0.35) -> moderate WNG, active null
    std::vector<float2> u1(kNumElem);
    for (std::size_t e = 0; e < kNumElem; ++e) {
        const double d = h_pos[e].x * 0.45 + h_pos[e].y * 0.35;
        const double ph = -h_wavenum[1] * d;
        u1[e] = make_float2(static_cast<float>(std::cos(ph)) * inv_norm,
                            static_cast<float>(std::sin(ph)) * inv_norm);
        if (h_taper[e] == 0.0f) {
            u1[e] = make_float2(0.0f, 0.0f);
        }
    }
    fill_projector(1, u1);

    // Ch 2: projector kills zenith steering vector -> WNG rejects and falls back to base DAS weights
    std::vector<float2> u2(kNumElem, make_float2(0.0f, 0.0f));
    for (std::size_t e = 0; e < kNumElem; ++e) {
        if (h_taper[e] > 0.0f) {
            u2[e] = make_float2(inv_norm, 0.0f);
        }
    }
    fill_projector(2, u2);

    // Allocate device arrays
    const std::size_t w_count = kNumBeams * kNumFreq * kNumElem;
    float2* d_weights = nullptr;
    kotekan::DirectDirection3D* d_dirs = nullptr;
    double* d_wn = nullptr;
    float3* d_pos = nullptr;
    float* d_taper = nullptr;
    float2* d_cal = nullptr;
    float2* d_sp_ops = nullptr;
    std::uint8_t* d_sp_act = nullptr;

    cudaMalloc(&d_weights, w_count * sizeof(float2));
    cudaMalloc(&d_dirs, kNumBeams * sizeof(kotekan::DirectDirection3D));
    cudaMalloc(&d_wn, kNumFreq * sizeof(double));
    cudaMalloc(&d_pos, kNumElem * sizeof(float3));
    cudaMalloc(&d_taper, kNumElem * sizeof(float));
    cudaMalloc(&d_cal, kNumFreq * kNumElem * sizeof(float2));
    cudaMalloc(&d_sp_ops, h_sp_ops.size() * sizeof(float2));
    cudaMalloc(&d_sp_act, kNumFreq * sizeof(std::uint8_t));

    cudaMemcpy(d_dirs, h_dirs.data(), kNumBeams * sizeof(kotekan::DirectDirection3D),
               cudaMemcpyHostToDevice);
    cudaMemcpy(d_wn, h_wavenum.data(), kNumFreq * sizeof(double), cudaMemcpyHostToDevice);
    cudaMemcpy(d_pos, h_pos.data(), kNumElem * sizeof(float3), cudaMemcpyHostToDevice);
    cudaMemcpy(d_taper, h_taper.data(), kNumElem * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_cal, h_cal.data(), kNumFreq * kNumElem * sizeof(float2), cudaMemcpyHostToDevice);
    cudaMemcpy(d_sp_ops, h_sp_ops.data(), h_sp_ops.size() * sizeof(float2), cudaMemcpyHostToDevice);
    cudaMemcpy(d_sp_act, h_sp_active.data(), kNumFreq * sizeof(std::uint8_t),
               cudaMemcpyHostToDevice);

    // Beam 0 calibrated (bit 0 = 1), Beam 1 uncalibrated (bit 1 = 0)
    constexpr std::uint64_t kBeamCalMask = 0x1ULL;
    kotekan::launch_generate_steering_weights_tapered(
        d_weights, nullptr, d_dirs, nullptr, d_wn, d_pos, d_taper, d_cal, kNumBeams, kNumFreq,
        kNumElem, 0, false, 0.0f, nullptr, kBeamCalMask);
    kotekan::launch_apply_klt_spatial_filter_weights(
        d_weights, d_dirs, d_wn, d_pos, d_taper, d_cal, d_sp_ops, d_sp_act, kNumBeams, kNumFreq,
        kNumElem, kMaxWng, nullptr, kBeamCalMask);
    cudaDeviceSynchronize();

    std::vector<float2> h_gpu_w(w_count);
    cudaMemcpy(h_gpu_w.data(), d_weights, w_count * sizeof(float2), cudaMemcpyDeviceToHost);

    double max_rel_err = 0.0;
    for (std::size_t b = 0; b < kNumBeams; ++b) {
        const std::array<float, 3> dir = {h_dirs[b].x, h_dirs[b].y, h_dirs[b].z};
        const bool cal = ((kBeamCalMask >> b) & 1ULL) != 0ULL;
        for (std::size_t f = 0; f < kNumFreq; ++f) {
            double gpu_norm_sq = 0.0;
            for (std::size_t e = 0; e < kNumElem; ++e) {
                const float2 w = h_gpu_w[(b * kNumFreq + f) * kNumElem + e];
                gpu_norm_sq += static_cast<double>(w.x) * w.x + static_cast<double>(w.y) * w.y;
            }
            const float gpu_norm = static_cast<float>(std::sqrt(gpu_norm_sq));
            const float* cal_ptr =
                cal ? reinterpret_cast<const float*>(&h_cal[f * kNumElem]) : nullptr;
            const float* klt_ptr =
                (h_sp_active[f] != 0U)
                    ? reinterpret_cast<const float*>(&h_sp_ops[f * kNumElem * kNumElem])
                    : nullptr;
            const float host_norm = kotekan::charts_fast_slow::compute_beam_channel_weight_norm(
                dir, h_wavenum[f], h_pos_xyz.data(), h_taper.data(), cal_ptr, klt_ptr, kMaxWng,
                kNumElem);

            const double rel_err = std::abs(host_norm - gpu_norm) / std::max(1e-6f, gpu_norm);
            max_rel_err = std::max(max_rel_err, rel_err);
            std::printf("  (b=%zu, f=%zu, cal=%d, klt=%u): gpu_norm=%.6f, host_norm=%.6f, rel_err=%.2e\n",
                        b, f, cal ? 1 : 0, h_sp_active[f], gpu_norm, host_norm, rel_err);
        }
    }

    cudaFree(d_weights);
    cudaFree(d_dirs);
    cudaFree(d_wn);
    cudaFree(d_pos);
    cudaFree(d_taper);
    cudaFree(d_cal);
    cudaFree(d_sp_ops);
    cudaFree(d_sp_act);

    if (max_rel_err >= 1.0e-4) {
        std::printf("  FAIL: max_rel_err=%.3e >= 1e-4\n", max_rel_err);
        return false;
    }
    std::printf("  PASS (max_rel_err=%.3e)\n", max_rel_err);
    return true;
}

} // namespace

int main() {
    if (!test_fast_slow_bridge_stage7_slots())
        return 1;
    if (!test_host_vs_gpu_beam_weight_norms())
        return 1;
    std::printf("ALL STAGE 7 TRACEABILITY TESTS PASSED\n");
    return 0;
}
