#ifndef CUDA_FINE_FDMT_TRIGGER_HPP
#define CUDA_FINE_FDMT_TRIGGER_HPP

#include "chartsConstants.hpp"
#include "../stages/chartsFineDispersedTrigger.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <cuda_runtime.h>
#include <mutex>
#include <string>
#include <vector>

namespace kotekan {

/// Configuration for the GPU-resident 2-tier rolling int8 ring + 2-stage sub-band FDMT trigger.
struct GpuFineFdmtConfig {
    std::vector<int> subbands = {0, 1};
    std::size_t n_local_freq = 336;
    std::size_t upchan_factor = 16;
    bool invert_fine_freq_order = true;
    double freq_start_mhz = 300.0;
    double coarse_step_mhz = 0.3;
    double ref_freq_mhz = charts::constants::charts_frequency_end_hz * 1.0e-6; // 501.3 MHz
    double sample_period_s = charts::constants::fpga_time_resolution_s;
    std::size_t samples_per_frame = 15360;
    std::size_t bins_per_frame = 48;          ///< Fine-tier bins per 51.2 ms frame (1.067 ms)
    std::size_t coarse_time_scrunch = 4;      ///< 4x time scrunch -> 4.267 ms coarse tier
    std::size_t coarse_freq_scrunch = 2;      ///< 2x freq scrunch -> ~4048 ch (~0.6 GiB @ B=8)
    std::size_t max_beams = 8;
    bool filterbank_is_fp16 = true;
    double fine_history_s = 35.0;             ///< Covers DM=0..1100 across 300-500 MHz without wrap
    double coarse_history_s = 95.0;           ///< Covers DM=1100..3000 across 300-500 MHz without wrap
    double fine_dm_max = 1100.0;
    double coarse_dm_max = 3000.0;
    std::size_t num_subbands_stage1 = 64;     ///< Equal-Delta(nu^-2) sub-bands for 2-stage FDMT
    std::vector<uint32_t> veto_beam_ids = {7};
    float snr_threshold = 7.5f;
    float dm0_ratio_min = 1.5f;
    float max_veto_beam_ratio = 0.45f;
    float veto_snr_max = 5.0f;
    float rfi_ch_sigma = 5.0f;
    double cooldown_s = 30.0;
    std::string rfi_notch_ranges_mhz = "357.5-380.0,414.0-418.0,450.0-463.0,489.15-502.0";
    /// Default blind DM grid spanning 0..1100 (fine tier) and 1100..3000 (coarse tier).
    std::vector<double> default_fine_dm_trials = {
        20.0,  35.0,  55.0,  68.0,  90.0,  120.0, 160.0, 210.0, 270.0, 333.0,
        400.0, 461.0, 528.0, 610.0, 710.0, 820.0, 830.0, 910.0, 1000.0, 1100.0};
    std::vector<double> default_coarse_dm_trials = {
        1150.0, 1250.0, 1375.0, 1500.0, 1650.0, 1800.0, 1975.0, 2150.0,
        2350.0, 2550.0, 2775.0, 3000.0};
};

struct GpuFineFdmtStats {
    uint64_t frames_processed = 0;
    uint64_t total_fine_bins = 0;
    uint64_t total_coarse_bins = 0;
    uint64_t alerts_emitted = 0;
    uint64_t fine_tier_alerts = 0;
    uint64_t coarse_tier_alerts = 0;
    uint64_t rejected_dm0 = 0;
    uint64_t rejected_veto = 0;
    uint64_t rejected_subband = 0;
    uint64_t rejected_cross_beam = 0;
    uint64_t rejected_cooldown = 0;
    uint64_t dropped_bins = 0;
    uint64_t seq_gaps = 0;
    double last_frame_ms = 0.0;
    double ema_frame_ms = 0.0;
    std::size_t active_fine_channels = 0;
    std::size_t active_coarse_channels = 0;
    std::size_t total_fine_channels = 0;
    std::size_t fine_ring_capacity_bins = 0;
    std::size_t coarse_ring_capacity_bins = 0;
    std::size_t fine_ring_bytes = 0;
    std::size_t coarse_ring_bytes = 0;
    std::size_t total_vram_bytes = 0;
};

/// Compact per-beam candidate emitted by the GPU 2-stage FDMT kernel (D2H pinned descriptor).
struct GpuFdmtBeamCandidate {
    uint32_t valid;
    uint32_t tier;       ///< 0 = fine (1.067 ms, DM<=1100), 1 = coarse (4.267 ms, DM<=3000)
    uint32_t beam_id;
    uint32_t dm_idx;
    uint32_t width_idx;
    uint32_t width_bins;
    int64_t abs_bin;     ///< Absolute bin index in the respective tier
    float snr;
    float dm0_snr;
    float veto_snr;
    float ts_med;
    float ts_scale;
    float w_scale;
    float dm_value;
};

/**
 * @class GpuFineFdmtEngine
 * @brief Fused RTX 5090 2-tier GPU rolling int8 z-score ring + 2-stage sub-band tree / FDMT
 *        real-time dispersed transient trigger engine spanning DM = 0..3000 pc cm^-3.
 *
 * Architecture:
 *   1. Per-subband GPU ingest kernel reads ``fine_filterbank`` directly in VRAM, maintains causal
 *      per-(beam, active_ch) EMA baseline + dynamic narrowband RFI flagging, zero-fills any
 *      ``frame_start_seq`` gap, and writes quantized ``int8`` z-scores into both:
 *        - Fine ring:   1.067 ms native resolution (~35 s, DM = 0..1100, ~2.0 GiB @ B=8)
 *        - Coarse ring: 4.267 ms 4x-time / 2x-freq scrunched (~95 s, DM = 1100..3000, ~0.6 GiB @ B=8)
 *   2. Stage-1 GPU kernel performs intra-subband dedispersion across N_sb = 64 equal-Delta(nu^-2)
 *      sub-bands using fp32 accumulators -> fp16 sub-band outputs (zero int8 overflow across 8,192
 *      channels).
 *   3. Stage-2 GPU kernel combines the 64 sub-bands in fp32 across all active beams simultaneously
 *      (B = 8 live; scalable to B = 64 in < 1.0 ms/frame on RTX 5090), applies causal excursion-free
 *      running ``dm_med``, ``dm_mad``, and per-width ``dm_w_mad`` for w in {1, 2, 4, 8, 16, 24},
 *      matched-width ``dm0_w_mad`` & ``veto_w_mad``, and writes a tiny pinned candidate descriptor.
 *   4. On rare threshold crossings, extracts per-channel z-scores along nu^-2 to apply the exact
 *      spectral breadth gate (passes broadband + >= 25 MHz / >= 500 fine-channel scintles & scattered
 *      low-band Vela pulses, rejects < 32 fine-channel narrowband RFI) and cross-beam veto.
 */
class GpuFineFdmtEngine {
public:
    static constexpr std::size_t kRingPad = 96U;
    static constexpr float kZQuantScale = 10.0f;
    static constexpr std::array<uint32_t, 6> kBoxcarWidths = {1U, 2U, 4U, 8U, 16U, 24U};
    static constexpr std::size_t kNumWidths = 6U;
    static constexpr uint32_t kMaxBoxcarW = 24U;
    static constexpr std::size_t kMaxFineDmTrials = 64U;
    static constexpr std::size_t kMaxCoarseDmTrials = 32U;

    GpuFineFdmtEngine();
    ~GpuFineFdmtEngine();

    GpuFineFdmtEngine(const GpuFineFdmtEngine&) = delete;
    GpuFineFdmtEngine& operator=(const GpuFineFdmtEngine&) = delete;

    void configure(const GpuFineFdmtConfig& cfg, int gpu_id = 0);
    void release();

    void update_beam_target(const FineBeamTargetSpec& spec, bool reset_ema = true);
    void update_thresholds(float snr_threshold, float dm0_ratio_min, float max_veto_beam_ratio,
                           float veto_snr_max, double cooldown_s);
    void set_enabled(bool enabled);
    bool enabled() const;

    /// Ingest one subband's device fine_filterbank frame into the GPU 2-tier ring on ``stream``.
    /// Non-blocking on host (enqueues CUDA kernels only).
    void enqueue_ingest_subband(std::size_t subband_slot, const void* d_fine_fb,
                                std::size_t n_bins_in, int64_t frame_start_seq,
                                uint64_t frame_start_unix_ns, cudaStream_t stream);

    /// Launch 2-stage GPU FDMT search across BOTH fine (DM<=1100) and coarse (DM<=3000) tiers
    /// on ``stream``, copying only compact candidate descriptors D2H asynchronously.
    /// Call after all configured subband slots have ingested ``frame_start_seq``.
    void enqueue_fdmt_evaluate(std::size_t n_bins_in, int64_t frame_start_seq,
                               uint64_t frame_start_unix_ns, cudaStream_t stream);

    /// Finalize candidate verification after ``stream`` completes (applies exact spectral-breadth,
    /// low-DM wide-pulse relaxation, and cross-beam anti-coincidence gates).
    /// Returns validated ``FineDispersedEvent`` list ready for ``chartsBasebandTrigger``.
    std::vector<FineDispersedEvent> collect_candidates(cudaStream_t stream);

    /// Convenience synchronous one-shot for tests & benchmarks (all subbands already on device).
    std::vector<FineDispersedEvent> process_frame_sync(
        const std::vector<const void*>& d_subband_ptrs, std::size_t n_bins_in,
        int64_t frame_start_seq, uint64_t frame_start_unix_ns, cudaStream_t stream = nullptr);

    GpuFineFdmtStats stats() const;
    GpuFineFdmtConfig config() const;
    std::vector<FineBeamTargetSpec> beam_targets() const;
    double f_low_mhz() const {
        return _f_low_mhz;
    }
    double f_high_mhz() const {
        return _f_high_mhz;
    }
    double sweep_seconds_for_dm(double dm) const;

private:
    struct BeamPlan {
        FineBeamTargetSpec spec;
        std::vector<double> fine_dms;
        std::vector<double> coarse_dms;
        uint32_t fine_max_shift = 0;
        uint32_t coarse_max_shift = 0;
    };

    void rebuild_device_dm_tables_locked(cudaStream_t stream);
    bool verify_candidate_spectral_breadth_locked(const GpuFdmtBeamCandidate& cand,
                                                  FineDispersedEvent& ev_out,
                                                  cudaStream_t stream);

    mutable std::mutex _mutex;
    bool _configured = false;
    bool _enabled = true;
    int _gpu_id = 0;
    GpuFineFdmtConfig _cfg;
    GpuFineFdmtStats _stats;

    double _dt_fine_s = 1.06666667e-3;
    double _dt_coarse_s = 4.26666667e-3;
    double _f_low_mhz = 300.0;
    double _f_high_mhz = 489.15;

    std::size_t _n_total_fine_ch = 0;
    std::size_t _n_active_fine_ch = 0;
    std::size_t _n_active_coarse_ch = 0;
    std::size_t _fine_cap_bins = 0;
    std::size_t _fine_row_stride = 0;
    std::size_t _coarse_cap_bins = 0;
    std::size_t _coarse_row_stride = 0;

    std::vector<uint32_t> _active_fine_ch_global;
    std::vector<double> _active_fine_freqs_mhz;
    std::vector<double> _active_coarse_freqs_mhz;
    std::vector<double> _fine_dm_to_bins;
    std::vector<double> _coarse_dm_to_bins;

    // Equal-Delta(nu^-2) Stage-1 sub-band partition boundaries [0..N_sb]
    std::size_t _n_sb_fine = 64;
    std::size_t _n_sb_coarse = 64;
    std::vector<uint32_t> _fine_sb_starts;   // len _n_sb_fine + 1
    std::vector<uint32_t> _coarse_sb_starts; // len _n_sb_coarse + 1

    // Per-subband active channel index mappings for GPU ingest
    std::vector<std::vector<uint32_t>> _sb_local_src_ch;
    std::vector<std::vector<uint32_t>> _sb_global_act_ch;
    std::vector<uint32_t*> _d_sb_local_src_ch;
    std::vector<uint32_t*> _d_sb_global_act_ch;

    // Host sequence/time tracking rings (preserve exact seq continuity across gaps)
    bool _has_expected_seq = false;
    int64_t _expected_next_seq = 0;
    uint64_t _last_frame_end_unix_ns = 0;
    int64_t _last_ingested_seq = -1;
    std::size_t _pending_fine_bins = 0;
    std::size_t _pending_coarse_bins = 0;
    std::vector<int64_t> _fine_bin_seq_map;
    std::vector<uint64_t> _fine_bin_unix_ns_map;
    std::vector<int64_t> _coarse_bin_seq_map;
    std::vector<uint64_t> _coarse_bin_unix_ns_map;

    std::vector<uint8_t> _is_veto;
    std::vector<uint32_t> _veto_beams;
    std::vector<BeamPlan> _beam_plans;
    std::vector<uint64_t> _beam_cooldown_until_fine_bin;
    std::vector<uint64_t> _beam_warmup_until_fine_bin;
    uint64_t _cooldown_fine_bins = 0;
    bool _dm_tables_dirty = true;

    // GPU Device Allocations
    int8_t* _d_fine_ring = nullptr;       // [B][N_fine_act][fine_row_stride]
    int8_t* _d_coarse_ring = nullptr;     // [B][N_coarse_act][coarse_row_stride]
    float* _d_ema_mean = nullptr;         // [B][N_fine_act]
    float* _d_ema_var = nullptr;          // [B][N_fine_act]
    uint8_t* _d_ema_init = nullptr;       // [B][N_fine_act]
    uint32_t* _d_ema_stale = nullptr;     // [B][N_fine_act]
    float* _d_ch_log_var = nullptr;       // [B][N_fine_act]
    float* _d_ch_hi_frac = nullptr;       // [B][N_fine_act]

    // Stage-1 equal-Delta(nu^-2) sub-band boundaries & fp16 workspace
    uint32_t* _d_fine_sb_starts = nullptr;
    uint32_t* _d_coarse_sb_starts = nullptr;
    uint16_t* _d_fine_stage1_fp16 = nullptr;   // [B][max_fine_dm][N_sb_fine][fine_eval_ext]
    uint16_t* _d_coarse_stage1_fp16 = nullptr; // [B][max_coarse_dm][N_sb_coarse][coarse_eval_ext]

    // Per-beam DM shift tables & causal running stats (fine + coarse + dm0 + veto)
    uint32_t* _d_fine_shifts = nullptr;        // [B][kMaxFineDmTrials][N_fine_act]
    uint32_t* _d_coarse_shifts = nullptr;      // [B][kMaxCoarseDmTrials][N_coarse_act]
    float* _d_fine_dm_vals = nullptr;          // [B][kMaxFineDmTrials]
    float* _d_coarse_dm_vals = nullptr;        // [B][kMaxCoarseDmTrials]
    uint32_t* _d_beam_n_fine_dm = nullptr;     // [B]
    uint32_t* _d_beam_n_coarse_dm = nullptr;   // [B]
    uint32_t* _d_beam_fine_max_sh = nullptr;   // [B]
    uint32_t* _d_beam_coarse_max_sh = nullptr; // [B]
    uint8_t* _d_beam_enabled = nullptr;        // [B]
    uint8_t* _d_beam_is_veto = nullptr;        // [B]
    uint32_t* _d_veto_beam_id = nullptr;       // [1] primary veto beam

    // Causal excursion-free baseline stats on GPU:
    // fine: [B][kMaxFineDmTrials], coarse: [B][kMaxCoarseDmTrials]
    float* _d_fine_dm_med = nullptr;
    float* _d_fine_dm_mad = nullptr;
    uint8_t* _d_fine_dm_init = nullptr;
    uint32_t* _d_fine_dm_stale = nullptr;
    float* _d_fine_dm_w_mad = nullptr;   // [B][kMaxFineDmTrials][kNumWidths]
    uint8_t* _d_fine_dm_w_init = nullptr;

    float* _d_coarse_dm_med = nullptr;
    float* _d_coarse_dm_mad = nullptr;
    uint8_t* _d_coarse_dm_init = nullptr;
    uint32_t* _d_coarse_dm_stale = nullptr;
    float* _d_coarse_dm_w_mad = nullptr; // [B][kMaxCoarseDmTrials][kNumWidths]
    uint8_t* _d_coarse_dm_w_init = nullptr;

    // DM=0 and veto-beam causal stats (fine & coarse)
    float* _d_dm0_fine_med = nullptr;
    float* _d_dm0_fine_mad = nullptr;
    uint8_t* _d_dm0_fine_init = nullptr;
    uint32_t* _d_dm0_fine_stale = nullptr;
    float* _d_dm0_fine_w_mad = nullptr;  // [B][kNumWidths]
    uint8_t* _d_dm0_fine_w_init = nullptr;

    float* _d_dm0_coarse_med = nullptr;
    float* _d_dm0_coarse_mad = nullptr;
    uint8_t* _d_dm0_coarse_init = nullptr;
    uint32_t* _d_dm0_coarse_stale = nullptr;
    float* _d_dm0_coarse_w_mad = nullptr; // [B][kNumWidths]
    uint8_t* _d_dm0_coarse_w_init = nullptr;

    // DM=0 and veto scratch time series per frame: [B][eval_ext]
    float* _d_beam_rfi_thresh = nullptr;   // [B]
    float* _d_dm0_fine_stage1 = nullptr;   // [B][N_sb_fine][fine_ext]
    float* _d_dm0_coarse_stage1 = nullptr; // [B][N_sb_coarse][coarse_ext]
    float* _d_dm0_fine_ts = nullptr;
    float* _d_dm0_coarse_ts = nullptr;
    float* _d_dm0_fine_box = nullptr;    // [B][kNumWidths] max boxcar SNR
    float* _d_dm0_coarse_box = nullptr;  // [B][kNumWidths]

    // Candidate descriptors (GPU + pinned host) and on-demand per-channel z extraction buffer
    GpuFdmtBeamCandidate* _d_fine_cand_grid = nullptr;   // [B * kMaxFineDmTrials] (race-free)
    GpuFdmtBeamCandidate* _d_coarse_cand_grid = nullptr; // [B * kMaxCoarseDmTrials] (race-free)
    GpuFdmtBeamCandidate* _d_candidates = nullptr;       // [2 * B] (reduced fine + coarse per beam)
    GpuFdmtBeamCandidate* _h_candidates_pinned = nullptr;
    float* _d_cand_ch_z = nullptr;                 // [N_fine_act]
    float* _h_cand_ch_z_pinned = nullptr;
    float* _d_veto_check_out = nullptr;            // [2] (dm0_veto_snr, disp_veto_snr)
    float* _h_veto_check_pinned = nullptr;

    // Timing events for exact GPU kernel latency profiling
    cudaEvent_t _ev_start = nullptr;
    cudaEvent_t _ev_stop = nullptr;
};

} // namespace kotekan

#endif // CUDA_FINE_FDMT_TRIGGER_HPP
