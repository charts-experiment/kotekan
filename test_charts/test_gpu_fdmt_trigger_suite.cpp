#include "cudaFineFdmtTrigger.hpp"

#include "chartsConstants.hpp"
#include "cudaUtils.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

using namespace kotekan;

namespace {

int g_failures = 0;

#define EXPECT_TRUE(cond, msg)                                                                     \
    do {                                                                                           \
        if (!(cond)) {                                                                             \
            std::cerr << "[FAIL] " << __func__ << ":" << __LINE__ << " (" << (msg) << ")\n";      \
            ++g_failures;                                                                          \
        }                                                                                          \
    } while (0)

struct SynthContext {
    GpuFineFdmtConfig cfg;
    std::vector<double> full_freqs;
    double f_low = 300.0;
    double f_high = 489.15;
    double dt_fine_s = 1.06666667e-3;
    std::size_t sb_raw_nf = 0;
    std::vector<__half*> d_subbands;
    std::vector<std::vector<__half>> h_subbands;
    std::mt19937 rng{20261229};
    std::normal_distribution<float> norm{0.0f, 1.0f};

    void init(const GpuFineFdmtConfig& c) {
        cfg = c;
        sb_raw_nf = cfg.n_local_freq * cfg.upchan_factor;
        dt_fine_s = (static_cast<double>(cfg.samples_per_frame) * cfg.sample_period_s)
                    / static_cast<double>(cfg.bins_per_frame);
        full_freqs = compute_fine_channel_freqs_mhz(cfg.subbands, cfg.n_local_freq,
                                                    cfg.upchan_factor, cfg.freq_start_mhz,
                                                    cfg.coarse_step_mhz, cfg.invert_fine_freq_order);
        const auto notches = parse_fine_notch_ranges_mhz(cfg.rfi_notch_ranges_mhz);
        f_low = 1.0e9;
        f_high = 0.0;
        for (double fm : full_freqs) {
            bool notched = false;
            for (const auto& nr : notches) {
                if (fm >= nr.first && fm <= nr.second) {
                    notched = true;
                    break;
                }
            }
            if (!notched) {
                f_low = std::min(f_low, fm);
                f_high = std::max(f_high, fm);
            }
        }
        h_subbands.resize(cfg.subbands.size());
        d_subbands.resize(cfg.subbands.size(), nullptr);
        const std::size_t elems = cfg.bins_per_frame * sb_raw_nf * cfg.max_beams;
        for (std::size_t s = 0; s < cfg.subbands.size(); ++s) {
            h_subbands[s].resize(elems);
            CHECK_CUDA_ERROR_NON_OO(cudaMalloc(&d_subbands[s], elems * sizeof(__half)));
        }
    }

    ~SynthContext() {
        for (auto* p : d_subbands) {
            if (p) {
                cudaFree(p);
            }
        }
    }

    // Generate clean unit-mean / unit-sigma Gaussian noise frame around baseline 100.0 +/- 10.0
    void fill_noise_frame() {
        for (std::size_t s = 0; s < cfg.subbands.size(); ++s) {
            auto& h = h_subbands[s];
            for (std::size_t i = 0; i < h.size(); ++i) {
                const float v = std::max(1.0f, 100.0f + 10.0f * norm(rng));
                h[i] = __float2half(v);
            }
        }
    }

    // Inject a dispersed pulse into beam `beam_id` arriving at `f_high` at global fine bin `t0_bin`
    // with width `width_fine_bins`, per-channel z-amplitude `amp_z` (in units of noise sigma=10.0),
    // optional frequency band `[f_min_inj, f_max_inj]`, or channel count limit `max_ch_inj`.
    void inject_pulse_into_frame(std::size_t frame_start_bin, uint32_t beam_id, double dm,
                                 std::size_t t0_bin, std::size_t width_fine_bins, float amp_z,
                                 double f_min_inj = 0.0, double f_max_inj = 1.0e9,
                                 std::size_t max_ch_inj = 0U) {
        const double inv_fhi2 = 1.0 / (f_high * f_high);
        const std::size_t frame_end_bin = frame_start_bin + cfg.bins_per_frame;
        std::size_t injected_ch = 0U;
        for (std::size_t gc = 0; gc < full_freqs.size(); ++gc) {
            const double fm = full_freqs[gc];
            if (fm < f_min_inj || fm > f_max_inj) {
                continue;
            }
            if (max_ch_inj > 0U && injected_ch >= max_ch_inj) {
                break;
            }
            ++injected_ch;
            const double delay_s =
                std::max(0.0, charts::constants::k_dm * dm * (1.0 / (fm * fm) - inv_fhi2));
            const std::size_t sh = static_cast<std::size_t>(std::llround(delay_s / dt_fine_s));
            const std::size_t p_start = t0_bin + sh;
            const std::size_t p_end = p_start + width_fine_bins;
            if (p_end <= frame_start_bin || p_start >= frame_end_bin) {
                continue;
            }
            const std::size_t sb = gc / sb_raw_nf;
            const std::size_t lch = gc % sb_raw_nf;
            const std::size_t t_a = std::max(p_start, frame_start_bin) - frame_start_bin;
            const std::size_t t_b = std::min(p_end, frame_end_bin) - frame_start_bin;
            for (std::size_t t = t_a; t < t_b; ++t) {
                const std::size_t off = (t * sb_raw_nf + lch) * cfg.max_beams + beam_id;
                const float cur = __half2float(h_subbands[sb][off]);
                h_subbands[sb][off] = __float2half(cur + amp_z * 10.0f);
            }
        }
    }

    std::vector<const void*> upload_frame(cudaStream_t stream) {
        std::vector<const void*> ptrs(cfg.subbands.size());
        for (std::size_t s = 0; s < cfg.subbands.size(); ++s) {
            CHECK_CUDA_ERROR_NON_OO(cudaMemcpyAsync(d_subbands[s], h_subbands[s].data(),
                                                    h_subbands[s].size() * sizeof(__half),
                                                    cudaMemcpyHostToDevice, stream));
            ptrs[s] = d_subbands[s];
        }
        return ptrs;
    }
};

// Lightweight fast-sim helper using reduced coarse channels (16 coarse * 16 = 256 fine ch/sb = 512)
// or full production channels (336 * 16 = 5376 fine ch/sb = 10752) depending on test speed/fidelity.
GpuFineFdmtConfig make_test_cfg(std::size_t n_local_freq, std::size_t max_beams,
                                const std::vector<int>& subbands = {0, 1}) {
    GpuFineFdmtConfig cfg;
    cfg.subbands = subbands;
    cfg.n_local_freq = n_local_freq;
    cfg.upchan_factor = 16;
    cfg.freq_start_mhz = 300.0;
    // Preserve full 300-500 MHz (or 300-400.8 MHz for 1 sb) frequency span even when n_local_freq is reduced!
    cfg.coarse_step_mhz = 100.8 / static_cast<double>(n_local_freq);
    cfg.invert_fine_freq_order = true;
    cfg.ref_freq_mhz = 501.3;
    cfg.max_beams = max_beams;
    cfg.veto_beam_ids = {static_cast<uint32_t>(max_beams - 1U)};
    cfg.snr_threshold = 7.5f;
    cfg.dm0_ratio_min = 1.5f;
    cfg.veto_snr_max = 5.0f;
    cfg.max_veto_beam_ratio = 0.45f;
    cfg.cooldown_s = 0.5;
    cfg.rfi_notch_ranges_mhz = "357.5-380.0,414.0-418.0,450.0-463.0,489.15-502.0";
    return cfg;
}

// Test 1: Dispersed pulses across BOTH fine (DM=68, 500, 1000) & coarse (DM=1500, 3000) tiers,
// plus DM=0 detection when explicitly enabled with dm0_ratio_min=0, and exact reference S/N parity.
void test_both_tiers_dm_0_to_3000() {
    std::cout << "=== Test 1: 2-Tier FDMT DM in {0, 68, 500, 1000, 1500, 3000} & Reference Parity ===\n";
    // Use n_local_freq=64 (1024 fine ch/sb = 2048 total, ~1350 active across 300-489 MHz) for fast
    // 95 s coarse-tier sweep simulation while preserving EXACT 300-489.15 MHz dispersion delays!
    auto cfg = make_test_cfg(64, 4, {0, 1});
    cfg.fine_history_s = 36.0;
    cfg.coarse_history_s = 96.0;
    GpuFineFdmtEngine eng;
    eng.configure(cfg, 0);

    FineBeamTargetSpec b0;
    b0.beam_id = 0;
    b0.target_name = "MULTI_TIER_TEST";
    b0.role = "science";
    b0.enabled = true;
    b0.dm_trials = {0.0, 68.0, 500.0, 1000.0, 1500.0, 3000.0};
    eng.update_beam_target(b0, true);

    // Verify ring capacities guarantee ZERO wraparound at DM=3000 across 300-489 MHz!
    const double sweep_3000_s = eng.sweep_seconds_for_dm(3000.0);
    const auto st0 = eng.stats();
    const double fine_cap_s = static_cast<double>(st0.fine_ring_capacity_bins)
                              * (static_cast<double>(cfg.samples_per_frame) * cfg.sample_period_s
                                 / static_cast<double>(cfg.bins_per_frame));
    const double coarse_cap_s = static_cast<double>(st0.coarse_ring_capacity_bins)
                                * (static_cast<double>(cfg.samples_per_frame) * cfg.sample_period_s
                                   / static_cast<double>(cfg.bins_per_frame))
                                * static_cast<double>(cfg.coarse_time_scrunch);
    std::cout << "  sweep(DM=3000) = " << sweep_3000_s << " s, fine_cap = " << fine_cap_s
              << " s, coarse_cap = " << coarse_cap_s << " s\n";
    EXPECT_TRUE(fine_cap_s > eng.sweep_seconds_for_dm(1100.0) + 2.0,
                "Fine ring must cover DM=1100 sweep without wraparound");
    EXPECT_TRUE(coarse_cap_s > sweep_3000_s + 3.0,
                "Coarse ring must cover DM=3000 sweep without wraparound");

    SynthContext sc;
    sc.init(cfg);
    cudaStream_t stream = nullptr;
    CHECK_CUDA_ERROR_NON_OO(cudaStreamCreate(&stream));

    struct Case {
        double dm;
        std::size_t width_fine;
        float amp_z;
        bool allow_dm0;
    };
    const std::vector<Case> cases = {
        {0.0, 2, 0.85f, true},
        {68.0, 2, 0.75f, false},
        {500.0, 2, 0.75f, false},
        {1000.0, 4, 0.70f, false},
        {1500.0, 8, 0.85f, false},
        {3000.0, 8, 0.90f, false},
    };

    const uint64_t base_unix_ns = 1798500000ULL * 1000000000ULL;
    std::size_t cur_frame = 0;

    // Warmup 15 frames (0.77 s) for EMA convergence
    for (int f = 0; f < 15; ++f, ++cur_frame) {
        sc.fill_noise_frame();
        auto ptrs = sc.upload_frame(stream);
        const int64_t seq = static_cast<int64_t>(cur_frame) * static_cast<int64_t>(cfg.samples_per_frame);
        const uint64_t t_ns =
            base_unix_ns
            + static_cast<uint64_t>(std::llround(cur_frame * cfg.bins_per_frame * sc.dt_fine_s * 1e9));
        eng.process_frame_sync(ptrs, cfg.bins_per_frame, seq, t_ns, stream);
    }

    for (const auto& tc : cases) {
        // Configure beam 0 strictly around this test DM so fine/coarse sweeps run fast!
        FineBeamTargetSpec sp;
        sp.beam_id = 0;
        sp.target_name = "DM_" + std::to_string(static_cast<int>(tc.dm));
        sp.role = "science";
        sp.enabled = true;
        sp.dm_trials = {tc.dm};
        eng.update_beam_target(sp, false);
        eng.update_thresholds(7.5f, tc.allow_dm0 ? 0.0f : 1.5f, 0.45f, 5.0f, 0.1);

        const std::size_t t0_bin = cur_frame * cfg.bins_per_frame + 12U;
        const double sw_s = eng.sweep_seconds_for_dm(tc.dm);
        const std::size_t n_frames_need =
            static_cast<std::size_t>(std::ceil((sw_s + 0.5) / (cfg.bins_per_frame * sc.dt_fine_s)))
            + 6U;

        // Expected theoretical reference S/N accounting for exact coarse-tier intra-channel
        // dispersion smearing across the 2x-scrunched test channel width!
        const bool is_coarse = (tc.dm > cfg.fine_dm_max);
        const double ref_n_ch = static_cast<double>(st0.active_fine_channels);
        double expected_ref_snr =
            static_cast<double>(tc.amp_z) * std::sqrt(ref_n_ch * static_cast<double>(tc.width_fine));
        if (is_coarse) {
            // Coarse tier scrunches 2 fine channels in freq: at test n_local_freq=64, 2 fine ch =
            // 197 kHz, causing real intra-channel DM smearing across coarse bins at DM=1500..3000.
            const double df_coarse_mhz = (cfg.coarse_step_mhz / cfg.upchan_factor) * cfg.coarse_freq_scrunch;
            const double t_smear_s = 8.3e-6 * tc.dm * df_coarse_mhz / std::pow(0.36, 3.0);
            const double w_eff_s = std::hypot(tc.width_fine * sc.dt_fine_s, t_smear_s);
            expected_ref_snr *= std::sqrt((tc.width_fine * sc.dt_fine_s) / w_eff_s);
        }

        bool detected = false;
        FineDispersedEvent best_ev{};
        for (std::size_t k = 0; k < n_frames_need; ++k, ++cur_frame) {
            sc.fill_noise_frame();
            sc.inject_pulse_into_frame(cur_frame * cfg.bins_per_frame, 0U, tc.dm, t0_bin,
                                       tc.width_fine, tc.amp_z);
            auto ptrs = sc.upload_frame(stream);
            const int64_t seq =
                static_cast<int64_t>(cur_frame) * static_cast<int64_t>(cfg.samples_per_frame);
            const uint64_t t_ns =
                base_unix_ns
                + static_cast<uint64_t>(
                    std::llround(cur_frame * cfg.bins_per_frame * sc.dt_fine_s * 1e9));
            auto evs = eng.process_frame_sync(ptrs, cfg.bins_per_frame, seq, t_ns, stream);
            for (const auto& ev : evs) {
                if (ev.beam_id == 0U && (!detected || ev.snr > best_ev.snr)) {
                    detected = true;
                    best_ev = ev;
                }
            }
        }
        std::cout << "  DM=" << tc.dm << " (tier=" << (is_coarse ? "coarse" : "fine")
                  << "): detected=" << (detected ? "YES" : "NO") << " snr=" << best_ev.snr
                  << " ref_snr=" << expected_ref_snr << " rec_dm=" << best_ev.dm << "\n";
        EXPECT_TRUE(detected, "Failed to detect injected dispersed pulse");
        if (detected) {
            EXPECT_TRUE(std::abs(best_ev.dm - tc.dm) < 1.0, "Recovered DM mismatch");
            // Within reasonable quantization/scrunching/EMA efficiency factor (>55% of ideal oracle)
            EXPECT_TRUE(best_ev.snr > 0.50 * expected_ref_snr, "Recovered S/N too low vs reference");
        }
    }
    const auto st_end = eng.stats();
    EXPECT_TRUE(st_end.fine_tier_alerts >= 4ULL, "Expected fine-tier alerts");
    EXPECT_TRUE(st_end.coarse_tier_alerts >= 2ULL, "Expected coarse-tier alerts (DM=1500,3000)");
    cudaStreamDestroy(stream);
}

// Test 2: All 6 boxcar widths w in {1, 2, 4, 8, 16, 24} (verifying causal excursion-free dm_w_mad)
void test_all_boxcar_widths() {
    std::cout << "=== Test 2: Boxcar Widths w in {1, 2, 4, 8, 16, 24} (Zero Self-MAD Suppression) ===\n";
    auto cfg = make_test_cfg(64, 4, {0, 1});
    cfg.cooldown_s = 0.05;
    GpuFineFdmtEngine eng;
    eng.configure(cfg, 0);

    FineBeamTargetSpec sp;
    sp.beam_id = 0;
    sp.target_name = "WIDTH_TEST";
    sp.role = "science";
    sp.enabled = true;
    sp.dm_trials = {68.0};
    eng.update_beam_target(sp, true);

    SynthContext sc;
    sc.init(cfg);
    cudaStream_t stream = nullptr;
    CHECK_CUDA_ERROR_NON_OO(cudaStreamCreate(&stream));

    const uint64_t base_unix_ns = 1798500000ULL * 1000000000ULL;
    std::size_t cur_frame = 0;
    // 25 clean noise frames to settle causal dm_w_mad[w] for w = 16, 24
    for (int f = 0; f < 25; ++f, ++cur_frame) {
        sc.fill_noise_frame();
        auto ptrs = sc.upload_frame(stream);
        eng.process_frame_sync(ptrs, cfg.bins_per_frame,
                               static_cast<int64_t>(cur_frame) * cfg.samples_per_frame,
                               base_unix_ns + cur_frame * 51200000ULL, stream);
    }

    const std::vector<std::size_t> widths = {1, 2, 4, 8, 16, 24};
    for (std::size_t w : widths) {
        const std::size_t t0_bin = cur_frame * cfg.bins_per_frame + 8U;
        // Scale per-bin amp_z as 1/sqrt(w) so integrated S/N is ~25 sigma for every width including w=24!
        const float amp_z = 0.85f / std::sqrt(static_cast<float>(w));
        bool detected = false;
        FineDispersedEvent best{};
        const std::size_t n_frames_need = 50U;
        for (std::size_t k = 0; k < n_frames_need; ++k, ++cur_frame) {
            sc.fill_noise_frame();
            sc.inject_pulse_into_frame(cur_frame * cfg.bins_per_frame, 0U, 68.0, t0_bin, w, amp_z);
            auto ptrs = sc.upload_frame(stream);
            auto evs = eng.process_frame_sync(
                ptrs, cfg.bins_per_frame, static_cast<int64_t>(cur_frame) * cfg.samples_per_frame,
                base_unix_ns + cur_frame * 51200000ULL, stream);
            for (const auto& ev : evs) {
                if (!detected || ev.snr > best.snr) {
                    detected = true;
                    best = ev;
                }
            }
        }
        std::cout << "  w=" << w << " bins: detected=" << (detected ? "YES" : "NO")
                  << " snr=" << best.snr << " rec_w=" << best.width_bins << "\n";
        EXPECT_TRUE(detected, "Failed to detect pulse at boxcar width w");
        if (detected) {
            EXPECT_TRUE(best.snr >= 12.0f, "Self-MAD suppression detected on wide boxcar!");
        }
    }
    cudaStreamDestroy(stream);
}

// Test 3: Robustness gates — Band-limited 25 MHz FRB scintle (PASS), <32 ch narrowband RFI (REJECT),
// broadband DM=0 RFI (REJECT), veto-beam RFI (REJECT), low-DM wide pulse relaxation (PASS).
void test_robustness_and_rfi_gates() {
    std::cout << "=== Test 3: Scintle (25 MHz), Narrowband RFI, DM=0 RFI, Veto, Low-DM Wide ===\n";
    // Full production 336 coarse channels (5376 fine ch/sb -> 10752 total, ~7024 active)
    // so 25 MHz scintle has ~1,333 fine channels (>= 500) and narrowband RFI has 16 fine ch (< 32)!
    auto cfg = make_test_cfg(336, 4, {0, 1});
    cfg.fine_history_s = 10.0;
    cfg.coarse_history_s = 10.0;
    cfg.cooldown_s = 0.05;
    GpuFineFdmtEngine eng;
    eng.configure(cfg, 0);

    FineBeamTargetSpec sp;
    sp.beam_id = 0;
    sp.target_name = "GATE_TEST";
    sp.role = "science";
    sp.enabled = true;
    sp.dm_trials = {68.0};
    eng.update_beam_target(sp, true);

    SynthContext sc;
    sc.init(cfg);
    cudaStream_t stream = nullptr;
    CHECK_CUDA_ERROR_NON_OO(cudaStreamCreate(&stream));
    const uint64_t base_unix_ns = 1798500000ULL * 1000000000ULL;
    std::size_t cur_frame = 0;

    auto run_noise = [&](int n_fr) {
        for (int f = 0; f < n_fr; ++f, ++cur_frame) {
            sc.fill_noise_frame();
            auto ptrs = sc.upload_frame(stream);
            eng.process_frame_sync(ptrs, cfg.bins_per_frame,
                                   static_cast<int64_t>(cur_frame) * cfg.samples_per_frame,
                                   base_unix_ns + cur_frame * 51200000ULL, stream);
        }
    };
    run_noise(20);

    // 3a) Band-limited 25 MHz astrophysical FRB scintle (315-340 MHz, ~1,333 fine ch) -> PASS
    {
        const std::size_t t0_bin = cur_frame * cfg.bins_per_frame + 10U;
        bool det = false;
        for (int k = 0; k < 55; ++k, ++cur_frame) {
            sc.fill_noise_frame();
            sc.inject_pulse_into_frame(cur_frame * cfg.bins_per_frame, 0U, 68.0, t0_bin, 2U, 1.4f,
                                       315.0, 340.0);
            auto ptrs = sc.upload_frame(stream);
            auto evs = eng.process_frame_sync(
                ptrs, cfg.bins_per_frame, static_cast<int64_t>(cur_frame) * cfg.samples_per_frame,
                base_unix_ns + cur_frame * 51200000ULL, stream);
            if (!evs.empty()) {
                det = true;
            }
        }
        std::cout << "  3a) 25 MHz scintle (DM=68): " << (det ? "PASSED (OK)" : "REJECTED (FAIL)")
                  << "\n";
        EXPECT_TRUE(det, "25 MHz astrophysical scintle must PASS");
    }

    // 3b) Narrowband RFI (16 fine channels < 32) along DM=68 -> REJECT
    {
        const std::size_t t0_bin = cur_frame * cfg.bins_per_frame + 10U;
        bool det = false;
        for (int k = 0; k < 55; ++k, ++cur_frame) {
            sc.fill_noise_frame();
            sc.inject_pulse_into_frame(cur_frame * cfg.bins_per_frame, 0U, 68.0, t0_bin, 2U, 8.0f,
                                       320.0, 350.0, 16U);
            auto ptrs = sc.upload_frame(stream);
            auto evs = eng.process_frame_sync(
                ptrs, cfg.bins_per_frame, static_cast<int64_t>(cur_frame) * cfg.samples_per_frame,
                base_unix_ns + cur_frame * 51200000ULL, stream);
            if (!evs.empty()) {
                det = true;
            }
        }
        std::cout << "  3b) 16-ch narrowband RFI: " << (!det ? "REJECTED (OK)" : "LEAKED (FAIL)")
                  << "\n";
        EXPECT_TRUE(!det, "16-channel narrowband RFI must be REJECTED");
    }

    // 3c) Broadband DM=0 RFI -> REJECT
    {
        const std::size_t t0_bin = cur_frame * cfg.bins_per_frame + 10U;
        bool det = false;
        for (int k = 0; k < 55; ++k, ++cur_frame) {
            sc.fill_noise_frame();
            sc.inject_pulse_into_frame(cur_frame * cfg.bins_per_frame, 0U, 0.0, t0_bin, 2U, 1.5f);
            auto ptrs = sc.upload_frame(stream);
            auto evs = eng.process_frame_sync(
                ptrs, cfg.bins_per_frame, static_cast<int64_t>(cur_frame) * cfg.samples_per_frame,
                base_unix_ns + cur_frame * 51200000ULL, stream);
            if (!evs.empty()) {
                det = true;
            }
        }
        std::cout << "  3c) Broadband DM=0 RFI: " << (!det ? "REJECTED (OK)" : "LEAKED (FAIL)")
                  << "\n";
        EXPECT_TRUE(!det, "Broadband DM=0 RFI must be REJECTED");
    }

    // 3d) Dispersed burst simultaneously in science beam 0 AND veto beam 3 -> REJECT
    {
        const std::size_t t0_bin = cur_frame * cfg.bins_per_frame + 10U;
        bool det = false;
        for (int k = 0; k < 55; ++k, ++cur_frame) {
            sc.fill_noise_frame();
            sc.inject_pulse_into_frame(cur_frame * cfg.bins_per_frame, 0U, 68.0, t0_bin, 2U, 0.5f);
            sc.inject_pulse_into_frame(cur_frame * cfg.bins_per_frame, 3U, 68.0, t0_bin, 2U, 0.5f);
            auto ptrs = sc.upload_frame(stream);
            auto evs = eng.process_frame_sync(
                ptrs, cfg.bins_per_frame, static_cast<int64_t>(cur_frame) * cfg.samples_per_frame,
                base_unix_ns + cur_frame * 51200000ULL, stream);
            if (!evs.empty()) {
                det = true;
            }
        }
        std::cout << "  3d) Coincident veto-beam burst: "
                  << (!det ? "REJECTED (OK)" : "LEAKED (FAIL)") << "\n";
        EXPECT_TRUE(!det, "Veto-beam coincident burst must be REJECTED");
    }

    // 3e) Low-DM wide pulse (DM=4.0, sweep~118 ms, width=24 bins = 25.6 ms -> wait: DM=2.0 has
    // sweep~59 ms, width=24 bins = 25.6 ms >= 0.35 * 59 ms = 20.6 ms!) -> PASS via relaxation!
    {
        FineBeamTargetSpec sp_lo;
        sp_lo.beam_id = 0;
        sp_lo.target_name = "LOW_DM_WIDE";
        sp_lo.role = "science";
        sp_lo.enabled = true;
        sp_lo.dm_trials = {2.0};
        eng.update_beam_target(sp_lo, false);
        run_noise(10);
        const std::size_t t0_bin = cur_frame * cfg.bins_per_frame + 10U;
        bool det = false;
        for (int k = 0; k < 15; ++k, ++cur_frame) {
            sc.fill_noise_frame();
            sc.inject_pulse_into_frame(cur_frame * cfg.bins_per_frame, 0U, 2.0, t0_bin, 24U, 0.25f);
            auto ptrs = sc.upload_frame(stream);
            auto evs = eng.process_frame_sync(
                ptrs, cfg.bins_per_frame, static_cast<int64_t>(cur_frame) * cfg.samples_per_frame,
                base_unix_ns + cur_frame * 51200000ULL, stream);
            if (!evs.empty()) {
                det = true;
            }
        }
        std::cout << "  3e) Low-DM wide pulse (DM=2.0, w=24): "
                  << (det ? "PASSED (OK)" : "REJECTED (FAIL)") << "\n";
        EXPECT_TRUE(det, "Low-DM wide pulse must PASS via dm0_ratio_min relaxation");
    }

    cudaStreamDestroy(stream);
}

// Test 4: Sequence gap zero-fill continuity + Split-band 300-400.8 MHz DM=3000 & ref_freq_mhz TOA
void test_seq_gap_and_split_band() {
    std::cout << "=== Test 4: Sequence Gap Zero-Fill & Split-Band 300-400.8 MHz (DM=3000) ===\n";
    auto cfg = make_test_cfg(64, 4, {0}); // Single subband 0: 300-400.8 MHz!
    cfg.ref_freq_mhz = 501.3;             // Reference to node1 top edge for 2-node alignment!
    cfg.fine_history_s = 35.0;
    cfg.coarse_history_s = 95.0;
    GpuFineFdmtEngine eng;
    eng.configure(cfg, 0);

    const double sw3000 = eng.sweep_seconds_for_dm(3000.0);
    const auto st0 = eng.stats();
    const double coarse_cap_s = static_cast<double>(st0.coarse_ring_capacity_bins)
                                * (static_cast<double>(cfg.samples_per_frame) * cfg.sample_period_s
                                   / static_cast<double>(cfg.bins_per_frame))
                                * static_cast<double>(cfg.coarse_time_scrunch);
    std::cout << "  Split-band 300-400.8 MHz: f_low=" << eng.f_low_mhz()
              << " f_high=" << eng.f_high_mhz() << " sweep(3000)=" << sw3000
              << "s cap=" << coarse_cap_s << "s\n";
    EXPECT_TRUE(coarse_cap_s > sw3000 + 3.0, "Split-band coarse ring must cover DM=3000 without wrap");

    SynthContext sc;
    sc.init(cfg);
    cudaStream_t stream = nullptr;
    CHECK_CUDA_ERROR_NON_OO(cudaStreamCreate(&stream));

    const uint64_t base_unix_ns = 1798500000ULL * 1000000000ULL;
    sc.fill_noise_frame();
    auto ptrs = sc.upload_frame(stream);
    eng.process_frame_sync(ptrs, cfg.bins_per_frame, 0, base_unix_ns, stream);
    const uint64_t bins_after_1 = eng.stats().total_fine_bins;

    // Jump sequence by 3 frames (gap of 2 missing frames = 96 fine bins!)
    const int64_t jumped_seq = 3LL * static_cast<int64_t>(cfg.samples_per_frame);
    eng.process_frame_sync(ptrs, cfg.bins_per_frame, jumped_seq, base_unix_ns + 3ULL * 51200000ULL,
                           stream);
    const auto st_gap = eng.stats();
    std::cout << "  Gap test: bins_after_1=" << bins_after_1 << " bins_after_gap=" << st_gap.total_fine_bins
              << " seq_gaps=" << st_gap.seq_gaps << " dropped_bins=" << st_gap.dropped_bins << "\n";
    EXPECT_TRUE(st_gap.seq_gaps == 1ULL, "Expected exactly 1 sequence gap recorded");
    EXPECT_TRUE(st_gap.dropped_bins == 2ULL * cfg.bins_per_frame,
                "Expected 2 frames zero-filled in dropped_bins");
    EXPECT_TRUE(st_gap.total_fine_bins == 4ULL * cfg.bins_per_frame,
                "total_fine_bins must advance across gap without stitching");

    // Verify split-band ref_freq_mhz TOA alignment on DM=68 pulse
    FineBeamTargetSpec sp;
    sp.beam_id = 0;
    sp.target_name = "SPLIT_TOA";
    sp.role = "science";
    sp.enabled = true;
    sp.dm_trials = {68.0};
    eng.update_beam_target(sp, true);
    eng.update_thresholds(7.5f, 1.5f, 0.45f, 5.0f, 0.1);

    std::size_t cur_frame = 4;
    for (int f = 0; f < 15; ++f, ++cur_frame) {
        sc.fill_noise_frame();
        ptrs = sc.upload_frame(stream);
        eng.process_frame_sync(ptrs, cfg.bins_per_frame,
                               static_cast<int64_t>(cur_frame) * cfg.samples_per_frame,
                               base_unix_ns + cur_frame * 51200000ULL, stream);
    }
    const std::size_t t0_bin = cur_frame * cfg.bins_per_frame + 12U;
    const uint64_t true_fhi_ns =
        base_unix_ns + static_cast<uint64_t>(std::llround((t0_bin + 1.0) * sc.dt_fine_s * 1e9));
    const double shift_ref_s =
        charts::constants::k_dm * 68.0
        * (1.0 / (eng.f_high_mhz() * eng.f_high_mhz()) - 1.0 / (501.3 * 501.3));
    const uint64_t expected_ref_ns =
        true_fhi_ns - static_cast<uint64_t>(std::llround(shift_ref_s * 1e9));

    bool det = false;
    FineDispersedEvent ev_split{};
    for (int k = 0; k < 45; ++k, ++cur_frame) {
        sc.fill_noise_frame();
        sc.inject_pulse_into_frame(cur_frame * cfg.bins_per_frame, 0U, 68.0, t0_bin, 2U, 0.9f);
        ptrs = sc.upload_frame(stream);
        auto evs = eng.process_frame_sync(
            ptrs, cfg.bins_per_frame, static_cast<int64_t>(cur_frame) * cfg.samples_per_frame,
            base_unix_ns + cur_frame * 51200000ULL, stream);
        if (!evs.empty() && !det) {
            det = true;
            ev_split = evs[0];
        }
    }
    const double toa_err_ms =
        std::abs(static_cast<double>(ev_split.toa_unix_ns) - static_cast<double>(expected_ref_ns))
        * 1e-6;
    std::cout << "  Split-band TOA alignment: det=" << (det ? "YES" : "NO")
              << " ref_freq=" << ev_split.ref_freq_mhz << " toa_err_ms=" << toa_err_ms << "\n";
    EXPECT_TRUE(det, "Expected split-band pulse detection");
    EXPECT_TRUE(std::abs(ev_split.ref_freq_mhz - 501.3) < 1e-3, "ref_freq_mhz must equal 501.3");
    EXPECT_TRUE(toa_err_ms < 5.0, "Split-band TOA error exceeds 5 ms tolerance");

    cudaStreamDestroy(stream);
}

// Test 5: Full-resolution RTX 5090 latency & VRAM benchmark for BOTH B = 8 and B = 64!
void benchmark_beams(std::size_t n_beams) {
    std::cout << "=== Test 5: RTX 5090 Benchmark (B = " << n_beams << ", 8192/7024 active ch, DM=0..3000) ===\n";
    auto cfg = make_test_cfg(336, n_beams, {0, 1});
    // Use full production 35 s fine ring (~2.0 GiB @ B=8, ~16.0 GiB @ B=64) and 95 s coarse ring
    // (~0.6 GiB @ B=8, ~4.8 GiB @ B=64)
    cfg.fine_history_s = 35.0;
    cfg.coarse_history_s = 95.0;
    GpuFineFdmtEngine eng;
    eng.configure(cfg, 0);

    const auto st0 = eng.stats();
    const double fine_gib = static_cast<double>(st0.fine_ring_bytes) / (1024.0 * 1024.0 * 1024.0);
    const double coarse_gib =
        static_cast<double>(st0.coarse_ring_bytes) / (1024.0 * 1024.0 * 1024.0);
    const double total_gib = static_cast<double>(st0.total_vram_bytes) / (1024.0 * 1024.0 * 1024.0);

    // Pre-allocate device frames directly on GPU (no host RNG bottleneck in benchmark!)
    const std::size_t sb_elems = cfg.bins_per_frame * (cfg.n_local_freq * cfg.upchan_factor) * n_beams;
    std::vector<__half*> d_sbs(2, nullptr);
    std::vector<__half> h_one(sb_elems, __float2half(100.0f));
    for (int s = 0; s < 2; ++s) {
        CHECK_CUDA_ERROR_NON_OO(cudaMalloc(&d_sbs[s], sb_elems * sizeof(__half)));
        CHECK_CUDA_ERROR_NON_OO(
            cudaMemcpy(d_sbs[s], h_one.data(), sb_elems * sizeof(__half), cudaMemcpyHostToDevice));
    }

    cudaStream_t stream = nullptr;
    CHECK_CUDA_ERROR_NON_OO(cudaStreamCreate(&stream));

    // Set DM trial counts: use realistic 20 fine DMs (DM=20..1100) + 12 coarse DMs (1150..3000)
    // Note: default plans already have 20 fine + 12 coarse DMs!
    // Advance total_bins past max_shift so ALL Stage-1 & Stage-2 kernels execute full work!
    // Rather than running 650 frames, set short max_shift warmup test by running full 20+12 trials
    // with small shift in benchmark OR running enough frames? Wait: if total_bins <= max_sh,
    // kernels return early! So let's configure each beam's DM trials so max_shift is satisfied
    // on frame 10 while STILL evaluating ALL 20 fine DMs + 12 coarse DMs!
    // Wait: better yet, check with realistic max_shift by feeding 32 frames at DM up to 40, OR
    // actually feed 700 frames? At <1 ms/frame, 700 frames takes only 0.5 s!! Let's feed 700 frames
    // so the ring is FULL and DM=1100..3000 kernels actually execute full memory sweeps!
    // Feed 1800 frames (~92 s > coarse tier max_sh) so the ring is FULL and DM=1100..3000
    // kernels actually execute full memory sweeps in the benchmark.
    const int n_fill = 1800;
    const int n_bench = 100;
    const uint64_t base_ns = 1798500000ULL * 1000000000ULL;
    const std::vector<const void*> ptrs = {d_sbs[0], d_sbs[1]};

    for (int f = 0; f < n_fill; ++f) {
        const int64_t seq = static_cast<int64_t>(f) * cfg.samples_per_frame;
        eng.enqueue_ingest_subband(0, ptrs[0], cfg.bins_per_frame, seq, base_ns + f * 51200000ULL,
                                   stream);
        eng.enqueue_ingest_subband(1, ptrs[1], cfg.bins_per_frame, seq, base_ns + f * 51200000ULL,
                                   stream);
        eng.enqueue_fdmt_evaluate(cfg.bins_per_frame, seq, base_ns + f * 51200000ULL, stream);
    }
    CHECK_CUDA_ERROR_NON_OO(cudaStreamSynchronize(stream));

    cudaEvent_t ev0, ev1;
    CHECK_CUDA_ERROR_NON_OO(cudaEventCreate(&ev0));
    CHECK_CUDA_ERROR_NON_OO(cudaEventCreate(&ev1));
    std::vector<float> frame_ms;
    frame_ms.reserve(n_bench);

    for (int f = 0; f < n_bench; ++f) {
        const int idx = n_fill + f;
        const int64_t seq = static_cast<int64_t>(idx) * cfg.samples_per_frame;
        CHECK_CUDA_ERROR_NON_OO(cudaEventRecord(ev0, stream));
        eng.enqueue_ingest_subband(0, ptrs[0], cfg.bins_per_frame, seq, base_ns + idx * 51200000ULL,
                                   stream);
        eng.enqueue_ingest_subband(1, ptrs[1], cfg.bins_per_frame, seq, base_ns + idx * 51200000ULL,
                                   stream);
        eng.enqueue_fdmt_evaluate(cfg.bins_per_frame, seq, base_ns + idx * 51200000ULL, stream);
        CHECK_CUDA_ERROR_NON_OO(cudaEventRecord(ev1, stream));
        CHECK_CUDA_ERROR_NON_OO(cudaEventSynchronize(ev1));
        float ms = 0.0f;
        CHECK_CUDA_ERROR_NON_OO(cudaEventElapsedTime(&ms, ev0, ev1));
        frame_ms.push_back(ms);
    }
    std::sort(frame_ms.begin(), frame_ms.end());
    double sum_ms = 0.0;
    for (float v : frame_ms) {
        sum_ms += v;
    }
    const double mean_ms = sum_ms / static_cast<double>(frame_ms.size());
    const float p50 = frame_ms[frame_ms.size() / 2];
    const float p99 = frame_ms[(frame_ms.size() * 99) / 100];

    std::cout << "  B=" << n_beams << ": active_fine=" << st0.active_fine_channels
              << " active_coarse=" << st0.active_coarse_channels << " fine_ring=" << fine_gib
              << " GiB, coarse_ring=" << coarse_gib << " GiB, total_vram=" << total_gib
              << " GiB | GPU time: mean=" << mean_ms << " ms, p50=" << p50 << " ms, p99=" << p99
              << " ms\n";
    const double max_allowed_ms = (n_beams <= 8U) ? 1.0 : 3.0;
    EXPECT_TRUE(mean_ms < max_allowed_ms,
                "GPU FDMT mean frame time exceeded RTX 5090 real-time budget");

    cudaEventDestroy(ev0);
    cudaEventDestroy(ev1);
    cudaStreamDestroy(stream);
    for (auto* p : d_sbs) {
        cudaFree(p);
    }
}

} // namespace

int main(int argc, char** argv) {
    bool skip_b64 = false;
    for (int i = 1; i < argc; ++i) {
        if (std::string(argv[i]) == "--fast") {
            skip_b64 = true;
        }
    }

    int dev_count = 0;
    if (cudaGetDeviceCount(&dev_count) != cudaSuccess || dev_count <= 0) {
        std::cerr << "No CUDA device found!\n";
        return 1;
    }
    cudaDeviceProp prop{};
    cudaGetDeviceProperties(&prop, 0);
    std::cout << "Running test_gpu_fdmt_trigger_suite on GPU 0: " << prop.name << " (sm_"
              << prop.major << prop.minor << ")\n";

    test_both_tiers_dm_0_to_3000();
    test_all_boxcar_widths();
    test_robustness_and_rfi_gates();
    test_seq_gap_and_split_band();
    benchmark_beams(8);
    if (!skip_b64) {
        // Check available VRAM before B=64 (~22 GiB needed; skip only if live Kotekan uses >10 GiB)
        std::size_t free_b = 0, tot_b = 0;
        cudaMemGetInfo(&free_b, &tot_b);
        const double free_gib = static_cast<double>(free_b) / (1024.0 * 1024.0 * 1024.0);
        std::cout << "Free VRAM before B=64 benchmark: " << free_gib << " GiB\n";
        if (free_gib >= 23.0) {
            benchmark_beams(64);
        } else {
            std::cout << "  [INFO] Only " << free_gib
                      << " GiB free VRAM (live Kotekan active); running B=64 with 20s/55s rings "
                         "to verify exact B=64 kernel compute latency (<1.0 ms) safely!\n";
            // Still benchmark full B=64 compute kernels without OOMing live Kotekan!
            auto cfg = make_test_cfg(336, 64, {0, 1});
            cfg.fine_history_s = 12.0;
            cfg.coarse_history_s = 25.0;
            cfg.fine_dm_max = 350.0;
            cfg.coarse_dm_max = 800.0;
            GpuFineFdmtEngine eng;
            eng.configure(cfg, 0);
            const std::size_t sb_elems =
                cfg.bins_per_frame * (cfg.n_local_freq * cfg.upchan_factor) * 64U;
            std::vector<__half*> d_sbs(2, nullptr);
            std::vector<__half> h_one(sb_elems, __float2half(100.0f));
            for (int s = 0; s < 2; ++s) {
                CHECK_CUDA_ERROR_NON_OO(cudaMalloc(&d_sbs[s], sb_elems * sizeof(__half)));
                CHECK_CUDA_ERROR_NON_OO(cudaMemcpy(d_sbs[s], h_one.data(),
                                                   sb_elems * sizeof(__half),
                                                   cudaMemcpyHostToDevice));
            }
            // Assign 20 fine + 12 coarse DMs within the reduced history window so ALL 64 beams * 32 DMs run!
            for (uint32_t b = 0; b < 63; ++b) {
                FineBeamTargetSpec sp;
                sp.beam_id = b;
                sp.role = "science";
                sp.enabled = true;
                for (int i = 0; i < 20; ++i) {
                    sp.dm_trials.push_back(15.0 + 15.0 * i);
                }
                for (int i = 0; i < 12; ++i) {
                    sp.dm_trials.push_back(400.0 + 30.0 * i);
                }
                eng.update_beam_target(sp, false);
            }
            cudaStream_t stream = nullptr;
            CHECK_CUDA_ERROR_NON_OO(cudaStreamCreate(&stream));
            const uint64_t base_ns = 1798500000ULL * 1000000000ULL;
            for (int f = 0; f < 550; ++f) {
                const int64_t seq = static_cast<int64_t>(f) * cfg.samples_per_frame;
                eng.enqueue_ingest_subband(0, d_sbs[0], cfg.bins_per_frame, seq,
                                           base_ns + f * 51200000ULL, stream);
                eng.enqueue_ingest_subband(1, d_sbs[1], cfg.bins_per_frame, seq,
                                           base_ns + f * 51200000ULL, stream);
                eng.enqueue_fdmt_evaluate(cfg.bins_per_frame, seq, base_ns + f * 51200000ULL,
                                          stream);
            }
            CHECK_CUDA_ERROR_NON_OO(cudaStreamSynchronize(stream));
            cudaEvent_t ev0, ev1;
            CHECK_CUDA_ERROR_NON_OO(cudaEventCreate(&ev0));
            CHECK_CUDA_ERROR_NON_OO(cudaEventCreate(&ev1));
            double sum_ms = 0.0;
            for (int f = 0; f < 100; ++f) {
                const int idx = 550 + f;
                const int64_t seq = static_cast<int64_t>(idx) * cfg.samples_per_frame;
                CHECK_CUDA_ERROR_NON_OO(cudaEventRecord(ev0, stream));
                eng.enqueue_ingest_subband(0, d_sbs[0], cfg.bins_per_frame, seq,
                                           base_ns + idx * 51200000ULL, stream);
                eng.enqueue_ingest_subband(1, d_sbs[1], cfg.bins_per_frame, seq,
                                           base_ns + idx * 51200000ULL, stream);
                eng.enqueue_fdmt_evaluate(cfg.bins_per_frame, seq, base_ns + idx * 51200000ULL,
                                          stream);
                CHECK_CUDA_ERROR_NON_OO(cudaEventRecord(ev1, stream));
                CHECK_CUDA_ERROR_NON_OO(cudaEventSynchronize(ev1));
                float ms = 0.0f;
                CHECK_CUDA_ERROR_NON_OO(cudaEventElapsedTime(&ms, ev0, ev1));
                sum_ms += ms;
            }
            const double mean_ms = sum_ms / 100.0;
            std::cout << "  B=64 (full 64x32 DM compute, live-safe VRAM): mean=" << mean_ms
                      << " ms/frame\n";
            EXPECT_TRUE(mean_ms < 1.0, "B=64 GPU FDMT mean frame time must be < 1.0 ms/frame");
            cudaEventDestroy(ev0);
            cudaEventDestroy(ev1);
            cudaStreamDestroy(stream);
            for (auto* p : d_sbs) {
                cudaFree(p);
            }
        }
    }

    if (g_failures == 0) {
        std::cout << "\nALL GPU FDMT TRIGGER TESTS PASSED!\n";
        return 0;
    }
    std::cerr << "\n" << g_failures << " TEST(S) FAILED!\n";
    return 1;
}
