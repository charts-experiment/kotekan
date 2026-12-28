#ifndef CUDA_DIRECT_BEAM_TRACKER_COMMAND_HPP
#define CUDA_DIRECT_BEAM_TRACKER_COMMAND_HPP

#include "Config.hpp"
#include "bufferContainer.hpp"
#include "chartsConstants.hpp"
#include "chartsFastSlowBridge.hpp"
#include "chartsMvdr.hpp"
#include "cudaCommand.hpp"
#include "cudaDeviceInterface.hpp"
#include "cudaDirectBeamTracker.hpp"
#include "driver_types.h"

#include <atomic>
#include <chrono>
#include <cstdint>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

class StatTracker;

namespace kotekan {

class cudaDirectBeamTrackerCommand;

struct TrackerGroup {
    std::string rest_prefix;
    std::mutex group_mutex;
    DirectBeamTrackerConfig config;
    std::vector<cudaDirectBeamTrackerCommand*> instances;
    bool endpoints_registered = false;
    std::string gains_file;
    std::string sefd_weights_file;
    charts_mvdr::GainWeightMode gain_weight_mode = charts_mvdr::GainWeightMode::inverse;
    float min_gain_amp = 0.0f;
    bool gain_params_initialized = false;
    std::uint64_t gains_generation = 1;
    double gains_reload_timestamp_s = 0.0;
    bool gains_reloaded_via_rest = false; // set true by POST /reload_gains
};

class cudaDirectBeamTrackerCommand : public cudaCommand {
public:
    cudaDirectBeamTrackerCommand(Config& config, const std::string& unique_name,
                                 bufferContainer& host_buffers, cudaDeviceInterface& device,
                                 int inst);
    ~cudaDirectBeamTrackerCommand() override;

    cudaEvent_t execute(cudaPipelineState& pipestate,
                        const std::vector<cudaEvent_t>& pre_events) override;

    void finalize_frame() override;

    static void set_shared_antenna_mask(const std::array<std::uint8_t, MAX_DIRECT_ANTENNAS>& mask,
                                        int n_active = -1);
    static void set_shared_antenna_mask(
        const std::array<std::uint8_t, charts::constants::charts_total_antennas>& mask,
        int n_active = -1);
    static std::array<std::uint8_t, MAX_DIRECT_ANTENNAS> get_shared_antenna_mask();
    static DirectBeamTrackerConfig get_shared_config();

    // Accessors for group subband stitching
    std::string get_rest_prefix() const {
        return _rest_prefix;
    }
    double get_freq_start_hz() const {
        return _freq_start_hz;
    }
    double get_freq_step_hz() const {
        return _freq_step_hz;
    }
    int32_t get_num_local_freq() const {
        return _num_local_freq;
    }
    int32_t get_max_beams() const {
        return _max_beams;
    }
    const float* get_host_beam_power() const {
        return _h_beam_power;
    }
    std::vector<float> get_last_beam_power() const {
        std::lock_guard<std::mutex> lk(_beam_power_mutex);
        return _last_beam_power;
    }
    std::uint64_t get_last_frame_id() const {
        return _last_frame_id.load(std::memory_order_relaxed);
    }
    double get_last_timestamp_utc() const {
        return _last_timestamp_utc.load(std::memory_order_relaxed);
    }
    int32_t get_gains_first_channel() const {
        return _gains_first_channel;
    }
    int32_t get_num_antennas() const {
        return _num_antennas;
    }
    const std::vector<int>& get_gains_antennas() const {
        return _gains_antennas;
    }
    bool get_conjugate_gains() const {
        return _conjugate_gains;
    }
    charts_mvdr::GainWeightMode get_gain_weight_mode() const {
        return _gain_weight_mode;
    }
    float get_min_gain_amp() const {
        return _min_gain_amp;
    }
    bool is_klt_spatial_filter_enabled() const {
        return _enable_klt_spatial_filter;
    }
    std::uint64_t get_applied_spatial_generation() const {
        return _applied_spatial_generation;
    }
    std::size_t get_spatial_active_count() const {
        return _spatial_active_count;
    }

private:
    void allocate_device_buffers();
    void free_device_buffers();
    void invalidate_cuda_graphs();
    bool poll_and_upload_spatial_filter(cudaStream_t stream);
    void publish_tracked_beams_if_needed(const DirectBeamTrackerConfig& cfg);
    void publish_beam_weight_norms_if_needed(const DirectBeamTrackerConfig& cfg,
                                             std::size_t active_beams,
                                             std::uint64_t beam_cal_mask);
    void update_weights_if_needed(const DirectBeamTrackerConfig& cfg, cudaStream_t stream,
                                   double frame_timestamp_utc = -1.0,
                                   bool* out_has_motion = nullptr, bool force_update = false);
    void upload_calibration_gains(const DirectBeamTrackerConfig& cfg,
                                  cudaStream_t stream = nullptr,
                                  std::uint64_t gains_gen = 1);
    void apply_per_channel_weight_normalization(const DirectBeamTrackerConfig& cfg,
                                                cudaStream_t stream = nullptr);
    void upload_wavenumbers(cudaStream_t stream = nullptr);

    std::string _rest_prefix = "/direct_tracker";
    double _freq_start_hz = 300.0e6;
    double _freq_step_hz = 300.0e3;

    int32_t _num_elements = 64;
    int32_t _num_antennas = 64;
    int32_t _num_pols = 1;
    DirectPolLayout _pol_layout = DirectPolLayout::INTERLEAVED;
    int32_t _grid_cols = 8;

    int32_t _num_local_freq = 1;
    int32_t _samples_per_data_set = 15360;
    float _spacing_m = 0.6f;
    int32_t _buffer_depth = 3;
    int32_t _max_beams = 2;
    std::size_t _time_chunk_size = 256;
    std::size_t _time_unroll = 4;
    std::size_t _beam_tile_size = 4;
    std::string _antenna_order = "descending";

    // Timing and frame tracking
    std::atomic<std::uint64_t> _last_frame_id{0};
    std::atomic<double> _last_timestamp_utc{0.0};
    double _initial_utc_start_time = -1.0;
    double _sample_period_s = charts::constants::fpga_time_resolution_s;
    std::uint64_t _frame_counter = 0;

    // Kotekan StatTrackers for live REST telemetry (/trackers)
    std::shared_ptr<StatTracker> _tracker_kernel_time;
    std::shared_ptr<StatTracker> _tracker_realtime_budget;
    std::shared_ptr<StatTracker> _tracker_active_beams;
    std::shared_ptr<StatTracker> _tracker_vram_mb;

    // Per-instance generation trackers for multi-stream synchronization
    std::uint64_t _applied_config_generation = 0;
    std::uint64_t _applied_mask_generation = 0;
    std::uint64_t _applied_gains_generation = 0;
    std::uint64_t _applied_beam_calibration_mask = ~0ULL;

    // CUDA Graph state
    bool _enable_cuda_graph = false;
    std::size_t _last_graph_beams = 0;
    bool _last_graph_interp = false;
    std::vector<cudaGraph_t> _cuda_graphs;
    std::vector<cudaGraphExec_t> _cuda_graph_execs;

    std::string _gpu_mem_voltage;
    std::string _gpu_mem_formed_beams;
    std::string _gpu_mem_beam_power;
    std::string _gpu_mem_beam_filterbank;
    std::string _gpu_mem_rfi_mask;
    std::size_t _filterbank_presum_samples = 96;
    float _subframe_interp_phase_threshold_rad = 0.02f;

    std::vector<double> _frequencies_hz;
    std::vector<double> _h_wavenumbers;
    double _loaded_freq_start_hz = -1.0;

    // Persistent GPU buffers
    float2* _d_weights = nullptr;
    float2* _d_step_weights = nullptr;
    DirectDirection3D* _d_directions = nullptr;
    DirectDirection3D* _d_directions_end = nullptr;
    double* _d_wavenumbers = nullptr;
    float3* _d_antenna_positions = nullptr;
    float* _d_norm_taper = nullptr;
    float2* _d_calibration_gains = nullptr;
    float2* _d_klt_correctors = nullptr; // plain 1/g correctors used by the KLT beamformer path

    // Complex antenna gains (charts-utils format-2 voltage-domain v_obs = g v by default;
    // set conjugate_gains = true for legacy format-1 conj(g_v) files); empty: none
    std::string _gains_file;
    std::string _sefd_weights_file;
    int32_t _gains_first_channel = 0;
    int32_t _loaded_gains_first_channel = -1;
    std::vector<int> _gains_antennas;
    std::vector<float2> _h_base_correctors; // pre-SEFD calibration correctors
    std::vector<float2> _h_calibration_gains;
    std::vector<double> _h_sefd;            // SEFD weights [freq][ant] when SEFD file loaded
    std::vector<int> _h_elem_to_ant;        // raw element -> physical antenna map
    std::vector<double> _h_elem_sigma2;     // SEFD * |g|^2 per (freq, elem) when SEFD file loaded
    std::vector<float2> _h_klt_correctors; // plain 1/g correctors for the KLT beamformer path
    bool _conjugate_gains = false;
    charts_mvdr::GainWeightMode _gain_weight_mode = charts_mvdr::GainWeightMode::inverse;
    float _min_gain_amp = 0.0f;
    float _constant_rms_target_lsb = 2.05f; // <= 0 disables constant-RMS normalization for INT4X2
    float _constant_rms_min_scale = 0.25f;
    float _constant_rms_max_scale = 4.0f;
    std::uint64_t _applied_gains_taper_mask_gen = 0;
    bool _gains_reloaded = false; // set when upload_calibration_gains ran; forces re-upload
    bool _int4x2_real_high_nibble = false;

    // Power reduction buffers
    float* _d_beam_power = nullptr;
    float* _h_beam_power = nullptr;
    mutable std::mutex _beam_power_mutex;
    std::vector<float> _last_beam_power;
    bool _last_frame_copied_power = false;

    // Optional compressed voltage output mode (fp16=4B, int8x2=2B, int4x2=1B/sample)
    bool _output_fp16 = false;
    DirectOutputFormat _output_format = DirectOutputFormat::COMPLEX64;
    float _output_scale = 1.0f;
    float2* _d_voltages_fp32 = nullptr;

    // Stage 4 async KLT + Protected Subspace spatial filter (Fast/Slow Bridge)
    bool _enable_klt_spatial_filter = false;
    float2* _d_spatial_operators = nullptr;
    std::uint8_t* _d_spatial_active = nullptr;
    std::size_t _spatial_alloc_elems = 0;
    std::uint64_t _applied_spatial_generation = 0;
    bool _spatial_has_active_channels = false;
    float _spatial_max_wng_linear = 4.0f;
    std::size_t _spatial_active_count = 0;
    std::uint64_t _published_beams_generation = 0;
    std::vector<charts_fast_slow::TrackedBeamDirection> _published_beam_dirs;
    std::shared_ptr<const charts_fast_slow::SpatialFilterSnapshot> _spatial_snap;
    std::chrono::steady_clock::time_point _last_klt_gains_warn; // throttled KLT gains-mismatch WARN

    // Sky grid support
    bool _grid_mode_enabled = false;
    bool _compute_power_inline_only = false;
    bool _enable_tensor_core = true;
    DirectBeamformerMode _beamformer_mode = DirectBeamformerMode::DIRECT;
    std::size_t _fft_2d_size = 16;
    bool _applied_grid_apply_cal = true;
    float _grid_step = 0.02f;
    std::size_t _num_grid_points = 0;
    SkyGridIndex _sky_grid_index;
    std::vector<float2> _h_grid_lms;
    std::vector<DirectDirection3D> _h_directions_scratch;
    float2* _d_grid_weights = nullptr;
    float2* _d_grid_lms = nullptr;

    // Static TrackerGroup registry keyed by rest_prefix
    static std::mutex _registry_mutex;
    static std::map<std::string, std::shared_ptr<TrackerGroup>> _tracker_groups;
    static DirectBeamTrackerConfig _default_shared_config;
};

} // namespace kotekan

#endif // CUDA_DIRECT_BEAM_TRACKER_COMMAND_HPP
