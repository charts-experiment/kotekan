#include "cudaDirectBeamTrackerCommand.hpp"

#include "buffer.hpp"
#include "bufferContainer.hpp"
#include "chartsConstants.hpp"
#include "chartsMetadata.hpp"
#include "chartsMvdr.hpp"
#include "chartsPrometheusMetrics.hpp"
#include "chordMetadata.hpp"
#include "cudaDirectBeamTracker.cuh"
#include "cudaDirectBeamTracker.hpp"
#include "cudaUtils.hpp"
#include "gpuCommand.hpp"
#include "kotekanLogging.hpp"
#include "kotekanTrackers.hpp"
#include "restServer.hpp"
#include "visUtil.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <stdexcept>
#include <tuple>
#include <vector>

using kotekan::bufferContainer;
using kotekan::Config;
using kotekan::connectionInstance;
using kotekan::cudaDirectBeamTrackerCommand;
using kotekan::HTTP_RESPONSE;
using kotekan::restServer;

REGISTER_CUDA_COMMAND(cudaDirectBeamTrackerCommand);

namespace kotekan {

std::mutex cudaDirectBeamTrackerCommand::_registry_mutex;
std::map<std::string, std::shared_ptr<TrackerGroup>> cudaDirectBeamTrackerCommand::_tracker_groups;
DirectBeamTrackerConfig cudaDirectBeamTrackerCommand::_default_shared_config;

void cudaDirectBeamTrackerCommand::set_shared_antenna_mask(
    const std::array<std::uint8_t, MAX_DIRECT_ANTENNAS>& mask, int /*n_active*/) {
    std::lock_guard<std::mutex> lock(_registry_mutex);
    std::array<std::uint8_t, MAX_DIRECT_ANTENNAS> masked_def = mask;
    for (std::size_t i = 0; i < MAX_DIRECT_ANTENNAS; ++i) {
        if (_default_shared_config.calibration_valid_mask[i] == 0)
            masked_def[i] = 0;
    }
    if (_default_shared_config.antenna_mask != masked_def) {
        _default_shared_config.antenna_mask = masked_def;
        _default_shared_config.recompute_normalized_taper();
        _default_shared_config.mask_generation++;
        _default_shared_config.config_generation++;
    }

    for (auto& [prefix, group] : _tracker_groups) {
        std::lock_guard<std::mutex> glock(group->group_mutex);
        std::array<std::uint8_t, MAX_DIRECT_ANTENNAS> masked_grp = mask;
        for (std::size_t i = 0; i < MAX_DIRECT_ANTENNAS; ++i) {
            if (group->config.calibration_valid_mask[i] == 0)
                masked_grp[i] = 0;
        }
        if (group->config.antenna_mask != masked_grp) {
            group->config.antenna_mask = masked_grp;
            group->config.recompute_normalized_taper();
            group->config.mask_generation++;
            group->config.config_generation++;
        }
    }
}

void cudaDirectBeamTrackerCommand::set_shared_antenna_mask(
    const std::array<std::uint8_t, charts::constants::charts_total_antennas>& mask,
    int /*n_active*/) {
    std::lock_guard<std::mutex> lock(_registry_mutex);
    const std::size_t n_elem =
        std::min(_default_shared_config.total_elements(), MAX_DIRECT_ANTENNAS);
    std::array<std::uint8_t, MAX_DIRECT_ANTENNAS> new_mask = _default_shared_config.antenna_mask;
    for (std::size_t i = 0; i < n_elem; ++i) {
        const std::size_t phys_ant = _default_shared_config.raw_elem_to_physical_ant(i);
        const std::uint8_t m =
            (phys_ant < charts::constants::charts_total_antennas) ? mask[phys_ant] : 0;
        new_mask[i] = (_default_shared_config.calibration_valid_mask[i] != 0) ? m : 0;
    }
    if (_default_shared_config.antenna_mask != new_mask) {
        _default_shared_config.antenna_mask = new_mask;
        _default_shared_config.recompute_normalized_taper();
        _default_shared_config.mask_generation++;
        _default_shared_config.config_generation++;
    }

    for (auto& [prefix, group] : _tracker_groups) {
        std::lock_guard<std::mutex> glock(group->group_mutex);
        const std::size_t gn_elem = std::min(group->config.total_elements(), MAX_DIRECT_ANTENNAS);
        std::array<std::uint8_t, MAX_DIRECT_ANTENNAS> gnew_mask = group->config.antenna_mask;
        for (std::size_t i = 0; i < gn_elem; ++i) {
            const std::size_t phys_ant = group->config.raw_elem_to_physical_ant(i);
            const std::uint8_t gm =
                (phys_ant < charts::constants::charts_total_antennas) ? mask[phys_ant] : 0;
            gnew_mask[i] = (group->config.calibration_valid_mask[i] != 0) ? gm : 0;
        }
        if (group->config.antenna_mask != gnew_mask) {
            group->config.antenna_mask = gnew_mask;
            group->config.recompute_normalized_taper();
            group->config.mask_generation++;
            group->config.config_generation++;
        }
    }
}

std::array<std::uint8_t, MAX_DIRECT_ANTENNAS>
cudaDirectBeamTrackerCommand::get_shared_antenna_mask() {
    return get_shared_config().antenna_mask;
}

DirectBeamTrackerConfig cudaDirectBeamTrackerCommand::get_shared_config() {
    std::lock_guard<std::mutex> lock(_registry_mutex);
    auto it = _tracker_groups.find("/direct_tracker");
    if (it != _tracker_groups.end()) {
        std::lock_guard<std::mutex> glock(it->second->group_mutex);
        return it->second->config;
    }
    if (!_tracker_groups.empty()) {
        std::lock_guard<std::mutex> glock(_tracker_groups.begin()->second->group_mutex);
        return _tracker_groups.begin()->second->config;
    }
    return _default_shared_config;
}

cudaDirectBeamTrackerCommand::cudaDirectBeamTrackerCommand(Config& config,
                                                           const std::string& unique_name,
                                                           bufferContainer& host_buffers,
                                                           cudaDeviceInterface& device, int inst) :
    cudaCommand(config, unique_name, host_buffers, device, inst, no_cuda_command_state,
                "cudaDirectBeamTrackerCommand") {

    _num_pols = config.get_default<int>(unique_name, "num_pols", 1);
    if (config.exists(unique_name, "num_antennas")) {
        _num_antennas = config.get<int>(unique_name, "num_antennas");
        _num_elements =
            config.get_default<int>(unique_name, "num_elements", _num_antennas * _num_pols);
    } else {
        _num_elements = config.get<int>(unique_name, "num_elements");
        _num_antennas = _num_elements / std::max(1, _num_pols);
    }

    const std::string pol_layout_str =
        config.get_default<std::string>(unique_name, "pol_layout", "interleaved");
    _pol_layout =
        (pol_layout_str == "planar") ? DirectPolLayout::PLANAR : DirectPolLayout::INTERLEAVED;
    _grid_cols = config.get_default<int>(unique_name, "grid_cols", 0);

    _num_local_freq = config.get<int>(unique_name, "num_local_freq");
    _samples_per_data_set = config.get<int>(unique_name, "samples_per_data_set");
    _buffer_depth = config.get<int>(unique_name, "buffer_depth");

    _max_beams = std::max(1, config.get_default<int>(unique_name, "max_beams", 1));
    _spacing_m = config.get_default<float>(unique_name, "spacing_m",
                                           charts::constants::charts_default_spacing_m);
    _time_chunk_size =
        static_cast<std::size_t>(config.get_default<int>(unique_name, "time_chunk_size", 256));
    _time_unroll = static_cast<std::size_t>(config.get_default<int>(unique_name, "time_unroll", 4));
    _beam_tile_size =
        static_cast<std::size_t>(config.get_default<int>(unique_name, "beam_tile_size", 4));
    _enable_cuda_graph = config.get_default<bool>(unique_name, "enable_cuda_graph", false);

    const std::size_t ring_slots =
        static_cast<std::size_t>(std::max(_buffer_depth, _gpu_buffer_depth));
    _cuda_graphs.resize(ring_slots, nullptr);
    _cuda_graph_execs.resize(ring_slots, nullptr);

    _grid_mode_enabled = config.get_default<bool>(unique_name, "enable_grid_mode", false);
    _compute_power_inline_only =
        config.get_default<bool>(unique_name, "compute_power_inline_only", false);
    _enable_tensor_core = config.get_default<bool>(unique_name, "enable_tensor_core", true);
    _beamformer_mode = parse_beamformer_mode(
        config.get_default<std::string>(unique_name, "beamformer_mode", "direct"));
    _fft_2d_size =
        static_cast<std::size_t>(config.get_default<int>(unique_name, "fft_2d_size", 16));
    if (_beamformer_mode == DirectBeamformerMode::FFT_2D_ALLSKY) {
        if (_fft_2d_size != 8 && _fft_2d_size != 16) {
            FATAL_ERROR("cudaDirectBeamTrackerCommand: fft_2d_size must be 8 or 16 (got {:d})",
                        _fft_2d_size);
        }
        if (static_cast<std::size_t>(_max_beams) < _fft_2d_size * _fft_2d_size) {
            FATAL_ERROR("cudaDirectBeamTrackerCommand: max_beams ({:d}) must be >= fft_2d_size^2 ({:d}) for fft_2d_allsky mode",
                        _max_beams, _fft_2d_size * _fft_2d_size);
        }
    }
    _grid_step = config.get_default<float>(unique_name, "grid_step", 0.02f);
    const bool enable_subframe_interp =
        config.get_default<bool>(unique_name, "enable_subframe_interpolation", true);

    const std::string taper_str =
        config.get_default<std::string>(unique_name, "taper_type", "none");
    const float taper_pedestal = config.get_default<float>(unique_name, "taper_pedestal", 0.25f);
    const bool enable_weight_bislc =
        config.get_default<bool>(unique_name, "enable_weight_bislc", false);
    const float bislc_diag =
        config.get_default<float>(unique_name, "bislc_diagonal_loading", 1.0e-4f);
    const bool coherent_gain_normalization =
        config.get_default<bool>(unique_name, "coherent_gain_normalization", false);
    const bool normalize_weights =
        config.get_default<bool>(unique_name, "normalize_weights", true);

    _gpu_mem_voltage = config.get_default<std::string>(unique_name, "gpu_mem_voltage", "voltage");
    _gpu_mem_formed_beams =
        config.get_default<std::string>(unique_name, "gpu_mem_formed_beams", "formed_beams");
    _gpu_mem_beam_power =
        config.get_default<std::string>(unique_name, "gpu_mem_beam_power", "");
    _gpu_mem_beam_filterbank =
        config.get_default<std::string>(unique_name, "gpu_mem_beam_filterbank", "");
    _filterbank_presum_samples = static_cast<std::size_t>(
        std::max<int>(1, config.get_default<int>(unique_name, "filterbank_presum_samples", 96)));
    _subframe_interp_phase_threshold_rad =
        config.get_default<float>(unique_name, "subframe_interp_phase_threshold_rad", 0.02f);
    if (!std::isfinite(_subframe_interp_phase_threshold_rad)
        || _subframe_interp_phase_threshold_rad < 0.0f) {
        throw std::invalid_argument(fmt::format(
            "{:s}: subframe_interp_phase_threshold_rad must be finite and >= 0 (got {:g})",
            unique_name, _subframe_interp_phase_threshold_rad));
    }
    _gpu_mem_rfi_mask =
        config.get_default<std::string>(unique_name, "gpu_mem_rfi_mask", "");
    _output_fp16 = config.get_default<bool>(unique_name, "output_fp16", false);
    const std::string output_format_str =
        config.get_default<std::string>(unique_name, "output_format", "");
    if (!output_format_str.empty()) {
        _output_format = parse_output_format(output_format_str);
        if (_output_fp16 && _output_format != DirectOutputFormat::FP16) {
            FATAL_ERROR(
                "{:s}: conflicting output_fp16=true and output_format='{:s}'. Use only output_format.",
                unique_name, output_format_str);
        }
    } else {
        _output_format =
            _output_fp16 ? DirectOutputFormat::FP16 : DirectOutputFormat::COMPLEX64;
    }
    _output_scale = config.get_default<float>(unique_name, "output_scale",
                                              default_output_scale(_output_format));
    if (!std::isfinite(_output_scale) || _output_scale <= 0.0f) {
        FATAL_ERROR("{:s}: output_scale must be finite and > 0 (got {:g})", unique_name,
                    _output_scale);
    }
    _enable_klt_spatial_filter =
        config.get_default<bool>(unique_name, "enable_klt_spatial_filter", false);

    const double site_lat_deg = config.get_default<double>(unique_name, "site_lat_deg",
                                                           charts::constants::charts_caren_lat_deg);
    const double site_lon_deg = config.get_default<double>(unique_name, "site_lon_deg",
                                                           charts::constants::charts_caren_lon_deg);
    const double site_alt_m = config.get_default<double>(unique_name, "site_alt_m",
                                                         charts::constants::charts_caren_alt_m);

    _antenna_order = config.get_default<std::string>(unique_name, "antenna_order", "descending");

    _rest_prefix = config.get_default<std::string>(
        unique_name, "rest_prefix", _grid_mode_enabled ? "/grid_tracker" : "/direct_tracker");
    _freq_start_hz = config.get_default<double>(
        unique_name, "freq_start_hz", charts::constants::subband0_freq_start_hz);
    _freq_step_hz = config.get_default<double>(
        unique_name, "freq_step_hz", charts::constants::coarse_channel_bw_hz);

    // Calibration: gains file indexed (channel, physical antenna), row 0 at 300 MHz in steps of
    // freq_step_hz unless gains_first_channel is given (sharded nodes slice the full band).
    _gains_file = config.get_default<std::string>(unique_name, "gains_file", "");
    _sefd_weights_file = config.get_default<std::string>(unique_name, "sefd_weights_file", "");
    _gains_first_channel = config.get_default<int>(
        unique_name, "gains_first_channel",
        static_cast<int>(std::lround(
            (_freq_start_hz - charts::constants::subband0_freq_start_hz) / _freq_step_hz)));
    _gains_antennas = config.get_default<std::vector<int>>(unique_name, "gains_antennas", {});
    _conjugate_gains = config.get_default<bool>(unique_name, "conjugate_gains", false);
    const std::string gain_weight_mode_str =
        config.get_default<std::string>(unique_name, "gain_weight_mode", "phase_only");
    _gain_weight_mode = charts_mvdr::parse_gain_weight_mode(gain_weight_mode_str);
    _min_gain_amp = config.get_default<float>(unique_name, "min_gain_amp", 0.0f);
    if (!std::isfinite(_min_gain_amp) || _min_gain_amp < 0.0f) {
        throw std::invalid_argument(fmt::format(
            "{:s}: min_gain_amp must be finite and >= 0 (got {:g})", unique_name, _min_gain_amp));
    }
    const float default_rms_lsb =
        (_output_format == DirectOutputFormat::INT8X2) ? 16.0f : 2.05f;
    _constant_rms_target_lsb =
        config.get_default<float>(unique_name, "constant_rms_target_lsb", default_rms_lsb);
    _constant_rms_min_scale =
        config.get_default<float>(unique_name, "constant_rms_min_scale", 0.25f);
    _constant_rms_max_scale =
        config.get_default<float>(unique_name, "constant_rms_max_scale", 4.0f);
    if (!std::isfinite(_constant_rms_target_lsb) || _constant_rms_target_lsb < 0.0f
        || !std::isfinite(_constant_rms_min_scale) || _constant_rms_min_scale <= 0.0f
        || !std::isfinite(_constant_rms_max_scale)
        || _constant_rms_max_scale < _constant_rms_min_scale) {
        throw std::invalid_argument(fmt::format(
            "{:s}: invalid constant_rms_* config (target_lsb={:g}, min_scale={:g}, max_scale={:g})",
            unique_name, _constant_rms_target_lsb, _constant_rms_min_scale,
            _constant_rms_max_scale));
    }
    _int4x2_real_high_nibble =
        config.get_default<bool>(unique_name, "int4x2_real_high_nibble", false);
    if (_int4x2_real_high_nibble) {
        throw std::invalid_argument(fmt::format(
            "{:s}: int4x2_real_high_nibble=true is rejected because reading real from the high "
            "nibble produces x instead of i*v and mirrors formed beams under CHARTS sign "
            "convention; omit it or set int4x2_real_high_nibble: false",
            unique_name));
    }
    const bool apply_calibration_gains =
        config.get_default<bool>(unique_name, "apply_calibration_gains", true);
    const auto uncalibrated_beams =
        config.get_default<std::vector<int>>(unique_name, "uncalibrated_beams", {});

    std::shared_ptr<TrackerGroup> group;
    {
        std::lock_guard<std::mutex> reg_lock(_registry_mutex);
        auto it = _tracker_groups.find(_rest_prefix);
        if (it == _tracker_groups.end()) {
            group = std::make_shared<TrackerGroup>();
            group->rest_prefix = _rest_prefix;
            _tracker_groups[_rest_prefix] = group;
        } else {
            group = it->second;
        }
        group->instances.push_back(this);
    }

    try {
        auto& trackers = KotekanTrackers::instance();
        _tracker_kernel_time = trackers.add_tracker(unique_name, "direct_tracker_exec_time", "ms");
        _tracker_realtime_budget = trackers.add_tracker(unique_name, "direct_tracker_rtf_pct", "%");
        _tracker_active_beams = trackers.add_tracker(unique_name, "direct_tracker_active_beams", "count");
        _tracker_vram_mb = trackers.add_tracker(unique_name, "direct_tracker_vram_mb", "MB");
    } catch (...) {
        // Safe fallback if trackers not yet initialized
    }

    {
        std::lock_guard<std::mutex> lock(group->group_mutex);
        if (group->gains_file.empty() && !_gains_file.empty()) {
            group->gains_file = _gains_file;
        }
        if (group->gains_reload_timestamp_s <= 0.0 && !group->gains_file.empty()) {
            using namespace std::chrono;
            group->gains_reload_timestamp_s =
                duration_cast<duration<double>>(system_clock::now().time_since_epoch()).count();
        }
        if (group->sefd_weights_file.empty() && !_sefd_weights_file.empty()) {
            group->sefd_weights_file = _sefd_weights_file;
        }
        if (!group->gain_params_initialized
            || _gain_weight_mode != charts_mvdr::GainWeightMode::phase_only
            || _min_gain_amp > 0.0f) {
            group->gain_weight_mode = _gain_weight_mode;
            group->min_gain_amp = _min_gain_amp;
            group->gain_params_initialized = true;
        }
        group->config.ensure_beam_capacity(static_cast<std::size_t>(_max_beams));
        group->config.site = DirectSiteLocation{site_lat_deg, site_lon_deg, site_alt_m};

        const std::size_t init_beams = static_cast<std::size_t>(
            std::max(0, config.get_default<int>(unique_name, "initial_active_beams", 1)));
        group->config.num_active_beams = std::min(init_beams, group->config.max_beams);

        group->config.enable_grid_mode = _grid_mode_enabled;
        group->config.compute_power_inline_only = _compute_power_inline_only;
        group->config.enable_tensor_core = _enable_tensor_core;
        group->config.beamformer_mode = _beamformer_mode;
        group->config.fft_2d_size = _fft_2d_size;
        group->config.grid_step = _grid_step;
        group->config.enable_cuda_graph = _enable_cuda_graph;
        group->config.enable_subframe_interpolation = enable_subframe_interp;
        group->config.taper_type = parse_taper_type(taper_str);
        group->config.taper_pedestal = taper_pedestal;
        group->config.enable_weight_bislc = enable_weight_bislc;
        group->config.bislc_diagonal_loading = bislc_diag;
        group->config.coherent_gain_normalization = coherent_gain_normalization;
        group->config.normalize_weights = normalize_weights;
        group->config.apply_calibration_gains = apply_calibration_gains;
        group->config.spacing_m = _spacing_m;
        group->config.time_chunk_size = _time_chunk_size;
        group->config.time_unroll = _time_unroll;
        group->config.beam_tile_size = _beam_tile_size;
        group->config.samples_per_data_set = static_cast<std::size_t>(_samples_per_data_set);
        group->config.num_local_freq = static_cast<std::size_t>(_num_local_freq);

        for (std::size_t b = 0; b < group->config.max_beams; ++b) {
            std::string l0_key = (b == 0) ? "source_l0" : fmt::format("source_l0_{:d}", b);
            std::string m0_key = (b == 0) ? "source_m0" : fmt::format("source_m0_{:d}", b);

            const float b_l0 = config.get_default<float>(unique_name, l0_key, 0.0f);
            const float b_m0 = config.get_default<float>(unique_name, m0_key, 0.0f);
            const float b_trans_sq = b_l0 * b_l0 + b_m0 * b_m0;
            const float b_n0 = (b_trans_sq <= 1.0f) ? std::sqrt(1.0f - b_trans_sq) : 0.0f;

            group->config.targets[b].direction = DirectDirection3D{b_l0, b_m0, b_n0};
            group->config.targets[b].direction_end = DirectDirection3D{b_l0, b_m0, b_n0};

            std::string ra_key = (b == 0) ? "source_ra_deg" : fmt::format("source_ra_deg_{:d}", b);
            std::string dec_key =
                (b == 0) ? "source_dec_deg" : fmt::format("source_dec_deg_{:d}", b);
            std::string lst_key =
                (b == 0) ? "initial_lst_hours" : fmt::format("initial_lst_hours_{:d}", b);

            if (config.exists(unique_name, ra_key) && config.exists(unique_name, dec_key)) {
                const double ra_deg = config.get<double>(unique_name, ra_key);
                const double dec_deg = config.get<double>(unique_name, dec_key);
                double lst_hours = config.get_default<double>(unique_name, lst_key, -1.0);
                if (lst_hours < 0.0) {
                    using namespace std::chrono;
                    const double unix_s =
                        duration_cast<duration<double>>(system_clock::now().time_since_epoch())
                            .count();
                    lst_hours = charts::constants::lst_hours_from_unix(unix_s, site_lon_deg);
                }
                compute_celestial_direction(ra_deg, dec_deg, lst_hours, site_lat_deg,
                                            group->config.targets[b].direction);
                group->config.targets[b].celestial.ra_deg = ra_deg;
                group->config.targets[b].celestial.dec_deg = dec_deg;
                group->config.targets[b].celestial.is_set = true;
            }
            group->config.targets[b].calibrated = true;
        }
        for (int beam_idx : uncalibrated_beams) {
            if (beam_idx >= 0 && static_cast<std::size_t>(beam_idx) < group->config.max_beams) {
                group->config.targets[static_cast<std::size_t>(beam_idx)].calibrated = false;
            }
        }

        group->config.antenna_mask.fill(1);
        group->config.set_antenna_grid(static_cast<std::size_t>(_num_antennas),
                                       static_cast<std::size_t>(_num_pols), _spacing_m, _pol_layout,
                                       (_antenna_order == "descending"),
                                       static_cast<std::size_t>(std::max(0, _grid_cols)));

        auto set_phys_ant_mask = [&](int phys_ant, std::uint8_t state) {
            if (phys_ant < 0 || phys_ant >= _num_antennas)
                return;
            for (int r = 0; r < _num_elements && r < static_cast<int>(MAX_DIRECT_ANTENNAS); ++r) {
                if (static_cast<int>(group->config.raw_elem_to_physical_ant(r)) == phys_ant) {
                    group->config.antenna_mask[r] = state;
                }
            }
        };

        auto bad_antennas = config.get_default<std::vector<int>>(unique_name, "bad_antennas", {});
        for (int ant : bad_antennas)
            set_phys_ant_mask(ant, 0);

        auto bad_elements = config.get_default<std::vector<int>>(unique_name, "bad_elements", {});
        for (int elem : bad_elements) {
            if (elem >= 0 && elem < _num_elements && elem < static_cast<int>(MAX_DIRECT_ANTENNAS)) {
                group->config.antenna_mask[elem] = 0;
            }
        }

        auto active_antennas =
            config.get_default<std::vector<int>>(unique_name, "active_antennas", {});
        if (!active_antennas.empty()) {
            group->config.antenna_mask.fill(0);
            for (int ant : active_antennas)
                set_phys_ant_mask(ant, 1);
        }

        auto active_raw =
            config.get_default<std::vector<int>>(unique_name, "active_raw_elements", {});
        if (!active_raw.empty()) {
            group->config.antenna_mask.fill(0);
            for (int r : active_raw) {
                if (r >= 0 && r < _num_elements && r < static_cast<int>(MAX_DIRECT_ANTENNAS)) {
                    group->config.antenna_mask[r] = 1;
                }
            }
        }

        if (config.exists(unique_name, "custom_antenna_positions")) {
            auto custom_pos = config.get<std::vector<std::vector<float>>>(
                unique_name, "custom_antenna_positions");
            for (int r = 0; r < _num_elements && r < static_cast<int>(MAX_DIRECT_ANTENNAS); ++r) {
                const std::size_t idx =
                    (custom_pos.size() == static_cast<std::size_t>(_num_antennas))
                        ? group->config.raw_elem_to_physical_ant(r)
                        : static_cast<std::size_t>(r);
                if (idx < custom_pos.size() && custom_pos[idx].size() >= 2) {
                    const float z = (custom_pos[idx].size() >= 3) ? custom_pos[idx][2] : 0.0f;
                    group->config.antenna_positions[r] =
                        make_float3(custom_pos[idx][0], custom_pos[idx][1], z);
                }
            }
        } else if (_gains_antennas == std::vector<int>{0, 5, 32, 37}) {
            // Automatic fallback to 1D physical baseline coordinates for calibrated solar transit array
            for (int r = 0; r < _num_elements && r < static_cast<int>(MAX_DIRECT_ANTENNAS); ++r) {
                const std::size_t phys_ant = group->config.raw_elem_to_physical_ant(r);
                float x = 0.0f;
                if (phys_ant == 0) {
                    x = kotekan::charts::constants::calibrated_antenna_positions_x[0];
                } else if (phys_ant == 5) {
                    x = kotekan::charts::constants::calibrated_antenna_positions_x[1];
                } else if (phys_ant == 32) {
                    x = kotekan::charts::constants::calibrated_antenna_positions_x[2];
                } else if (phys_ant == 37) {
                    x = kotekan::charts::constants::calibrated_antenna_positions_x[3];
                }
                group->config.antenna_positions[r] = make_float3(x, 0.0f, 0.0f);
            }
        }

        group->config.recompute_normalized_taper();
        group->config.config_generation++;
        group->config.mask_generation++;

        if (_rest_prefix == "/direct_tracker") {
            _default_shared_config = group->config;
        }

        if (!group->endpoints_registered) {
            auto& rest = restServer::instance();

            // 1. Direct Target Steering (l0, m0)
            auto set_target_cb = [group](connectionInstance& conn, nlohmann::json& j) {
                try {
                    std::lock_guard<std::mutex> lk(group->group_mutex);
                    std::size_t beam_id = j.value("beam_id", 0);
                    if (beam_id >= group->config.max_beams) {
                        conn.send_error("beam_id exceeds configured max_beams",
                                        HTTP_RESPONSE::BAD_REQUEST);
                        return;
                    }

                    float lx = group->config.targets[beam_id].direction.x;
                    float my = group->config.targets[beam_id].direction.y;

                    const auto& src = (j.contains("target") && j["target"].is_object()) ? j["target"] : j;

                    if (src.contains("l0"))
                        lx = src["l0"];
                    else if (src.contains("l"))
                        lx = src["l"];

                    if (src.contains("m0"))
                        my = src["m0"];
                    else if (src.contains("m"))
                        my = src["m"];

                    float lx1 = lx;
                    float my1 = my;
                    if (src.contains("l1"))
                        lx1 = src["l1"];
                    if (src.contains("m1"))
                        my1 = src["m1"];
                    if (src.contains("dl")) {
                        lx1 = lx + static_cast<float>(src["dl"]) * group->config.samples_per_data_set;
                    }
                    if (src.contains("dm")) {
                        my1 = my + static_cast<float>(src["dm"]) * group->config.samples_per_data_set;
                    }

                    const float tsq = lx * lx + my * my;
                    const float nz = (tsq <= 1.0f) ? std::sqrt(1.0f - tsq) : 0.0f;
                    const float tsq1 = lx1 * lx1 + my1 * my1;
                    const float nz1 = (tsq1 <= 1.0f) ? std::sqrt(1.0f - tsq1) : 0.0f;

                    group->config.targets[beam_id].direction = DirectDirection3D{lx, my, nz};
                    group->config.targets[beam_id].direction_end = DirectDirection3D{lx1, my1, nz1};
                    group->config.targets[beam_id].celestial.is_set = false;
                    group->config.targets[beam_id].grid_index = -1;
                    if (src.contains("calibrated")) {
                        group->config.targets[beam_id].calibrated = src["calibrated"].get<bool>();
                    }
                    group->config.config_generation++;
                    charts_prom::DirectTrackerPromMetrics::instance().last_group_refresh_ms.store(
                        0, std::memory_order_release);

                    conn.send_text_reply(fmt::format("Target updated for beam {:d}\n", beam_id));
                } catch (const std::exception& e) {
                    conn.send_error(e.what(), HTTP_RESPONSE::BAD_REQUEST);
                }
            };
            rest.register_post_callback(group->rest_prefix + "/set_target", set_target_cb);
            if (group->rest_prefix == "/direct_tracker") {
                rest.register_post_callback("/beam_tracker/set_trajectory", set_target_cb);
                rest.register_post_callback("/beam_tracker/set_target", set_target_cb);
            }

            // 2. Direct Celestial Target (RA, Dec)
            auto set_celestial_cb = [group](connectionInstance& conn, nlohmann::json& j) {
                try {
                    std::lock_guard<std::mutex> lk(group->group_mutex);
                    std::size_t beam_id = j.value("beam_id", 0);
                    if (beam_id >= group->config.max_beams) {
                        conn.send_error("beam_id exceeds configured max_beams",
                                        HTTP_RESPONSE::BAD_REQUEST);
                        return;
                    }
                    if (!j.contains("ra_deg") || !j.contains("dec_deg")) {
                        conn.send_error("Missing ra_deg or dec_deg", HTTP_RESPONSE::BAD_REQUEST);
                        return;
                    }

                    const double ra_deg = j["ra_deg"];
                    const double dec_deg = j["dec_deg"];
                    double lst_hours = 0.0;
                    if (j.contains("lst_hours")) {
                        lst_hours = j["lst_hours"];
                    } else {
                        double unix_s = 0.0;
                        if (j.contains("unix_timestamp_s")) {
                            unix_s = j["unix_timestamp_s"];
                        } else {
                            using namespace std::chrono;
                            unix_s = duration_cast<duration<double>>(
                                         system_clock::now().time_since_epoch())
                                         .count();
                        }
                        lst_hours = charts::constants::lst_hours_from_unix(
                            unix_s, group->config.site.lon_deg);
                    }

                    const double frame_duration_s =
                        static_cast<double>(group->config.samples_per_data_set)
                        * charts::constants::fpga_time_resolution_s;
                    const double lst_end_hours = std::fmod(
                        lst_hours + (frame_duration_s / 3600.0) * (24.0 / 23.9344696), 24.0);

                    compute_celestial_direction(ra_deg, dec_deg, lst_hours,
                                                group->config.site.lat_deg,
                                                group->config.targets[beam_id].direction);
                    compute_celestial_direction(ra_deg, dec_deg, lst_end_hours,
                                                group->config.site.lat_deg,
                                                group->config.targets[beam_id].direction_end);
                    group->config.targets[beam_id].celestial.ra_deg = ra_deg;
                    group->config.targets[beam_id].celestial.dec_deg = dec_deg;
                    group->config.targets[beam_id].celestial.is_set = true;
                    group->config.targets[beam_id].grid_index = -1;
                    group->config.config_generation++;
                    charts_prom::DirectTrackerPromMetrics::instance().last_group_refresh_ms.store(
                        0, std::memory_order_release);

                    conn.send_text_reply(
                        fmt::format("Celestial target set for beam {:d}\n", beam_id));
                } catch (const std::exception& e) {
                    conn.send_error(e.what(), HTTP_RESPONSE::BAD_REQUEST);
                }
            };
            rest.register_post_callback(group->rest_prefix + "/set_celestial_target",
                                        set_celestial_cb);
            if (group->rest_prefix == "/direct_tracker") {
                rest.register_post_callback("/beam_tracker/set_celestial_target", set_celestial_cb);
            }

            // 2b. Non-sidereal LEO / SGP4-TLE Frame Trajectory Target
            auto set_tle_cb = [group](connectionInstance& conn, nlohmann::json& j) {
                try {
                    std::lock_guard<std::mutex> lk(group->group_mutex);
                    const std::size_t beam_id = j.value("beam_id", std::size_t{0});
                    if (beam_id >= group->config.max_beams) {
                        conn.send_error("beam_id exceeds configured max_beams",
                                        HTTP_RESPONSE::BAD_REQUEST);
                        return;
                    }
                    if (!j.contains("l0") || !j.contains("m0")) {
                        conn.send_error("Missing l0 or m0 for set_tle_target",
                                        HTTP_RESPONSE::BAD_REQUEST);
                        return;
                    }
                    const float l0 = j["l0"].get<float>();
                    const float m0 = j["m0"].get<float>();
                    const double frame_dur_s = j.value(
                        "frame_duration_s",
                        static_cast<double>(group->config.samples_per_data_set)
                            * charts::constants::fpga_time_resolution_s);

                    float l1 = l0;
                    float m1 = m0;
                    if (j.contains("l1") || j.contains("m1")) {
                        l1 = j.value("l1", l0);
                        m1 = j.value("m1", m0);
                    } else if (j.contains("dl_dt") || j.contains("dm_dt")) {
                        l1 = l0 + static_cast<float>(j.value("dl_dt", 0.0) * frame_dur_s);
                        m1 = m0 + static_cast<float>(j.value("dm_dt", 0.0) * frame_dur_s);
                    }

                    const float r0_sq = l0 * l0 + m0 * m0;
                    const float r1_sq = l1 * l1 + m1 * m1;
                    if (r0_sq > 1.0001f || r1_sq > 1.0001f) {
                        conn.send_error("TLE direction cosines exceed horizon (l^2 + m^2 > 1)",
                                        HTTP_RESPONSE::BAD_REQUEST);
                        return;
                    }
                    const float n0 = std::sqrt(std::max(0.0f, 1.0f - r0_sq));
                    const float n1 = std::sqrt(std::max(0.0f, 1.0f - r1_sq));

                    auto& tgt = group->config.targets[beam_id];
                    tgt.direction = DirectDirection3D{l0, m0, n0};
                    tgt.direction_end = DirectDirection3D{l1, m1, n1};
                    tgt.celestial.is_set = false;
                    tgt.grid_index = -1;
                    tgt.tle_name = j.value("tle_name", std::string{});
                    tgt.norad_id = j.value("norad_id", 0);
                    if (j.contains("calibrated")) {
                        tgt.calibrated = j["calibrated"].get<bool>();
                    }
                    group->config.config_generation++;
                    charts_prom::DirectTrackerPromMetrics::instance().last_group_refresh_ms.store(
                        0, std::memory_order_release);

                    conn.send_text_reply(fmt::format("TLE target set for beam {:d}\n", beam_id));
                } catch (const std::exception& e) {
                    conn.send_error(e.what(), HTTP_RESPONSE::BAD_REQUEST);
                }
            };
            rest.register_post_callback(group->rest_prefix + "/set_tle_target", set_tle_cb);
            if (group->rest_prefix == "/direct_tracker") {
                rest.register_post_callback("/beam_tracker/set_tle_target", set_tle_cb);
            }

            // 3. Enable Beams
            auto enable_beams_cb = [group](connectionInstance& conn, nlohmann::json& j) {
                try {
                    std::size_t count = j.value("num_active_beams", 1);
                    std::lock_guard<std::mutex> lk(group->group_mutex);
                    group->config.num_active_beams = std::min(count, group->config.max_beams);
                    group->config.config_generation++;
                    charts_prom::DirectTrackerPromMetrics::instance().last_group_refresh_ms.store(
                        0, std::memory_order_release);
                    conn.send_text_reply(
                        fmt::format("Active beams set to {:d}\n", group->config.num_active_beams));
                } catch (const std::exception& e) {
                    conn.send_error(e.what(), HTTP_RESPONSE::BAD_REQUEST);
                }
            };
            rest.register_post_callback(group->rest_prefix + "/enable_beam", enable_beams_cb);
            if (group->rest_prefix == "/direct_tracker") {
                rest.register_post_callback("/beam_tracker/enable_beam", enable_beams_cb);
            }

            // 4. Mask Antenna / Raw Element
            auto mask_ant_cb = [group](connectionInstance& conn, nlohmann::json& j) {
                try {
                    std::lock_guard<std::mutex> lk(group->group_mutex);
                    const std::size_t n_elem =
                        std::min(group->config.total_elements(), MAX_DIRECT_ANTENNAS);
                    bool is_raw = j.value("is_raw", false);
                    bool enabled = j.value("enabled", false);

                    if (j.contains("raw_id") || (j.contains("antenna_id") && is_raw)) {
                        std::size_t raw_id = j.contains("raw_id") ? j["raw_id"] : j["antenna_id"];
                        if (raw_id >= n_elem) {
                            conn.send_error("raw_id exceeds total configured elements",
                                            HTTP_RESPONSE::BAD_REQUEST);
                            return;
                        }
                        group->config.antenna_mask[raw_id] = enabled ? 1 : 0;
                    } else if (j.contains("physical_id") || j.contains("antenna_id")) {
                        std::size_t phys_id =
                            j.contains("physical_id") ? j["physical_id"] : j["antenna_id"];
                        if (phys_id >= group->config.num_antennas) {
                            conn.send_error("physical_id exceeds num_antennas",
                                            HTTP_RESPONSE::BAD_REQUEST);
                            return;
                        }
                        for (std::size_t r = 0; r < n_elem; ++r) {
                            if (group->config.raw_elem_to_physical_ant(r) == phys_id) {
                                group->config.antenna_mask[r] = enabled ? 1 : 0;
                            }
                        }
                    } else {
                        conn.send_error("Missing antenna_id, physical_id, or raw_id",
                                        HTTP_RESPONSE::BAD_REQUEST);
                        return;
                    }

                    group->config.recompute_normalized_taper();
                    group->config.mask_generation++;
                    group->config.config_generation++;
                    charts_prom::DirectTrackerPromMetrics::instance().last_group_refresh_ms.store(
                        0, std::memory_order_release);

                    conn.send_text_reply(fmt::format("Mask updated: {:d}/{:d} active elements\n",
                                                     group->config.num_active_antennas, n_elem));
                } catch (const std::exception& e) {
                    conn.send_error(e.what(), HTTP_RESPONSE::BAD_REQUEST);
                }
            };
            rest.register_post_callback(group->rest_prefix + "/mask_antenna", mask_ant_cb);
            if (group->rest_prefix == "/direct_tracker") {
                rest.register_post_callback("/beam_tracker/mask_antenna", mask_ant_cb);
            }

            // 5. Subframe Phase Interpolation Toggle
            auto set_interp_cb = [group](connectionInstance& conn, nlohmann::json& j) {
                try {
                    bool enabled = j.value("enabled", true);
                    std::lock_guard<std::mutex> lk(group->group_mutex);
                    group->config.enable_subframe_interpolation = enabled;
                    group->config.config_generation++;
                    conn.send_text_reply(fmt::format("Subframe phase interpolation set to {:s}\n",
                                                     enabled ? "ENABLED" : "DISABLED"));
                } catch (const std::exception& e) {
                    conn.send_error(e.what(), HTTP_RESPONSE::BAD_REQUEST);
                }
            };
            rest.register_post_callback(group->rest_prefix + "/set_interpolation", set_interp_cb);
            if (group->rest_prefix == "/direct_tracker") {
                rest.register_post_callback("/beam_tracker/set_interpolation", set_interp_cb);
            }

            // 6. Live Spatial Taper & Fused Weight-BiSLC Control
            auto set_taper_cb = [group](connectionInstance& conn, nlohmann::json& j) {
                try {
                    std::lock_guard<std::mutex> lk(group->group_mutex);
                    if (j.contains("taper_type")) {
                        group->config.taper_type =
                            parse_taper_type(j["taper_type"].get<std::string>());
                    }
                    if (j.contains("taper_pedestal")) {
                        group->config.taper_pedestal = j["taper_pedestal"];
                    }
                    if (j.contains("enable_weight_bislc")) {
                        group->config.enable_weight_bislc = j["enable_weight_bislc"];
                    }
                    if (j.contains("bislc_diagonal_loading")) {
                        group->config.bislc_diagonal_loading = j["bislc_diagonal_loading"];
                    }
                    if (j.contains("normalize_weights")) {
                        group->config.normalize_weights = j["normalize_weights"];
                    }
                    group->config.recompute_normalized_taper();
                    group->config.mask_generation++;
                    group->config.config_generation++;
                    conn.send_text_reply(fmt::format(
                        "Taper updated: type={:s}, pedestal={:.2f}, weight_bislc={:s}\n",
                        taper_type_to_string(group->config.taper_type),
                        group->config.taper_pedestal,
                        group->config.enable_weight_bislc ? "ENABLED" : "DISABLED"));
                } catch (const std::exception& e) {
                    conn.send_error(e.what(), HTTP_RESPONSE::BAD_REQUEST);
                }
            };
            rest.register_post_callback(group->rest_prefix + "/set_taper", set_taper_cb);
            if (group->rest_prefix == "/direct_tracker") {
                rest.register_post_callback("/beam_tracker/set_taper", set_taper_cb);
            }

            // 6b. Live Calibration Toggle (global or per-beam for A/B comparison)
            auto set_cal_cb = [group](connectionInstance& conn, nlohmann::json& j) {
                try {
                    std::lock_guard<std::mutex> lk(group->group_mutex);
                    if (j.contains("beam_id")) {
                        const std::size_t beam_id = j["beam_id"].get<std::size_t>();
                        if (beam_id >= group->config.max_beams) {
                            conn.send_error("beam_id exceeds configured max_beams",
                                            HTTP_RESPONSE::BAD_REQUEST);
                            return;
                        }
                        const bool enabled = j.value("enabled", true);
                        group->config.targets[beam_id].calibrated = enabled;
                        group->config.config_generation++;
                        conn.send_text_reply(fmt::format("Calibration for beam {:d} set to {:s}\n",
                                                         beam_id,
                                                         enabled ? "ENABLED" : "DISABLED"));
                        return;
                    }
                    const bool enabled = j.value("enabled", true);
                    group->config.apply_calibration_gains = enabled;
                    group->config.config_generation++;
                    conn.send_text_reply(fmt::format("Calibration gains set to {:s}\n",
                                                     enabled ? "ENABLED" : "DISABLED"));
                } catch (const std::exception& e) {
                    conn.send_error(e.what(), HTTP_RESPONSE::BAD_REQUEST);
                }
            };
            rest.register_post_callback(group->rest_prefix + "/set_calibration", set_cal_cb);
            if (group->rest_prefix == "/direct_tracker") {
                rest.register_post_callback("/beam_tracker/set_calibration", set_cal_cb);
            }

            // 7. Status Telemetry
            auto status_cb = [group](connectionInstance& conn) {
                nlohmann::json reply;
                std::lock_guard<std::mutex> lk(group->group_mutex);

                reply["version"] =
                    "Direct Beam Tracker v2.5 (Blackwell Fused 2D Taper + Weight-BiSLC)";
                reply["rest_prefix"] = group->rest_prefix;
                reply["num_active_beams"] = group->config.num_active_beams;
                reply["max_beams"] = group->config.max_beams;
                reply["max_beams_capacity"] = group->config.max_beams;
                reply["num_antennas"] = group->config.num_antennas;
                reply["num_pols"] = group->config.num_pols;
                reply["pol_layout"] = (group->config.pol_layout == DirectPolLayout::PLANAR)
                                          ? "planar"
                                          : "interleaved";
                reply["num_elements"] = group->config.total_elements();
                reply["total_elements"] = group->config.total_elements();
                reply["antenna_order"] = group->config.antenna_order;
                reply["num_local_freq"] = group->config.num_local_freq;
                reply["samples_per_data_set"] = group->config.samples_per_data_set;
                reply["subframe_interpolation_enabled"] =
                    group->config.enable_subframe_interpolation;
                reply["taper_type"] = taper_type_to_string(group->config.taper_type);
                reply["taper_pedestal"] = group->config.taper_pedestal;
                reply["enable_weight_bislc"] = group->config.enable_weight_bislc;
                reply["bislc_diagonal_loading"] = group->config.bislc_diagonal_loading;
                reply["normalize_weights"] = group->config.normalize_weights;
                reply["coherent_gain_normalization"] = group->config.coherent_gain_normalization;
                reply["apply_calibration_gains"] = group->config.apply_calibration_gains;
                {
                    std::vector<float> tw;
                    for (std::size_t i = 0; i < std::min<std::size_t>(8, group->config.total_elements()); ++i) {
                        tw.push_back(group->config.normalized_taper_weights[i]);
                    }
                    reply["taper_weights_sample"] = tw;
                }
                reply["grid_mode_enabled"] = group->config.enable_grid_mode;
                reply["grid_points"] = group->config.num_grid_points;
                reply["compute_power_inline_only"] = group->config.compute_power_inline_only;
                reply["enable_tensor_core"] = group->config.enable_tensor_core;
                reply["beamformer_mode"] = beamformer_mode_to_string(group->config.beamformer_mode);
                reply["fft_2d_size"] = group->config.fft_2d_size;
                reply["spacing_m"] = group->config.spacing_m;
                reply["active_elements"] = group->config.num_active_antennas;
                reply["active_antennas"] = group->config.num_active_antennas;
                reply["gains_file"] = group->gains_file;
                reply["sefd_weights_file"] = group->sefd_weights_file;
                reply["gain_weight_mode"] =
                    charts_mvdr::gain_weight_mode_to_string(group->gain_weight_mode);
                reply["min_gain_amp"] = group->min_gain_amp;
                reply["gains_generation"] = group->gains_generation;
                {
                    bool klt_enabled = false;
                    std::uint64_t klt_gen = 0;
                    std::size_t klt_active_ch = 0;
                    for (const auto* inst : group->instances) {
                        klt_enabled = klt_enabled || inst->is_klt_spatial_filter_enabled();
                        klt_gen = std::max(klt_gen, inst->get_applied_spatial_generation());
                        klt_active_ch += inst->get_spatial_active_count();
                    }
                    reply["spatial_filter_enabled"] = klt_enabled;
                    reply["spatial_filter_generation"] = klt_gen;
                    reply["spatial_filter_active_channels"] = klt_active_ch;
                }

                reply["site"] = {{"lat_deg", group->config.site.lat_deg},
                                 {"lon_deg", group->config.site.lon_deg},
                                 {"alt_m", group->config.site.alt_m}};

                using namespace std::chrono;
                double unix_s =
                    duration_cast<duration<double>>(system_clock::now().time_since_epoch()).count();
                double cur_lst =
                    charts::constants::lst_hours_from_unix(unix_s, group->config.site.lon_deg);
                reply["current_utc_timestamp"] = unix_s;
                reply["current_lst_hours"] = cur_lst;

                const std::size_t n_elem =
                    std::min(group->config.total_elements(), MAX_DIRECT_ANTENNAS);
                nlohmann::json active_raw = nlohmann::json::array();
                nlohmann::json active_phys = nlohmann::json::array();
                nlohmann::json active_pos = nlohmann::json::array();
                nlohmann::json bad_elems = nlohmann::json::array();

                for (std::size_t a = 0; a < n_elem; ++a) {
                    if (group->config.antenna_mask[a] != 0) {
                        const std::size_t phys = group->config.raw_elem_to_physical_ant(a);
                        const float3& p = group->config.antenna_positions[a];
                        active_raw.push_back(a);
                        active_phys.push_back(phys);
                        active_pos.push_back({{"physical_antenna", phys},
                                              {"raw_element", a},
                                              {"x_m", p.x},
                                              {"y_m", p.y},
                                              {"z_m", p.z}});
                    } else {
                        bad_elems.push_back(a);
                    }
                }
                reply["masked_antennas"] = n_elem - group->config.num_active_antennas;
                reply["active_raw_elements"] = active_raw;
                reply["active_physical_antennas"] = active_phys;
                reply["active_antenna_positions"] = active_pos;
                reply["bad_elements"] = bad_elems;

                reply["beams"] = nlohmann::json::array();
                for (std::size_t b = 0; b < group->config.num_active_beams; ++b) {
                    nlohmann::json b_info;
                    b_info["beam_id"] = b;
                    b_info["l0"] = group->config.targets[b].direction.x;
                    b_info["m0"] = group->config.targets[b].direction.y;
                    b_info["n0"] = group->config.targets[b].direction.z;
                    b_info["l1"] = group->config.targets[b].direction_end.x;
                    b_info["m1"] = group->config.targets[b].direction_end.y;
                    b_info["dl"] =
                        (group->config.samples_per_data_set > 0)
                            ? static_cast<double>(group->config.targets[b].direction_end.x
                                                  - group->config.targets[b].direction.x)
                                  / group->config.samples_per_data_set
                            : 0.0;
                    b_info["dm"] =
                        (group->config.samples_per_data_set > 0)
                            ? static_cast<double>(group->config.targets[b].direction_end.y
                                                  - group->config.targets[b].direction.y)
                                  / group->config.samples_per_data_set
                            : 0.0;
                    b_info["grid_index"] = group->config.targets[b].grid_index;
                    b_info["calibrated"] = group->config.apply_calibration_gains
                                           && group->config.targets[b].calibrated;
                    if (group->config.targets[b].celestial.is_set) {
                        b_info["celestial_target"] = {
                            {"is_set", true},
                            {"ra_deg", group->config.targets[b].celestial.ra_deg},
                            {"dec_deg", group->config.targets[b].celestial.dec_deg}};
                    } else {
                        b_info["celestial_target"] = {{"is_set", false}};
                    }
                    reply["beams"].push_back(b_info);
                }
                reply["trajectories"] = reply["beams"];
                conn.send_json_reply(reply);
            };
            rest.register_get_callback(group->rest_prefix + "/status", status_cb);
            if (group->rest_prefix == "/direct_tracker") {
                rest.register_get_callback("/beam_tracker/status", status_cb);
            }

            // 8. Unified Stitched Beam Power Telemetry (Locked Contract 1)
            auto beam_power_cb = [group](connectionInstance& conn) {
                nlohmann::json reply;
                std::lock_guard<std::mutex> lk(group->group_mutex);

                std::vector<cudaDirectBeamTrackerCommand*> sorted_insts;
                {
                    std::map<double, cudaDirectBeamTrackerCommand*> freq_map;
                    for (auto* inst : group->instances) {
                        auto it = freq_map.find(inst->get_freq_start_hz());
                        if (it == freq_map.end() || inst->get_last_frame_id() > it->second->get_last_frame_id()) {
                            freq_map[inst->get_freq_start_hz()] = inst;
                        }
                    }
                    for (auto& [freq, inst] : freq_map) {
                        sorted_insts.push_back(inst);
                    }
                }

                const int max_b = static_cast<int>(group->config.max_beams);
                const int active_b = static_cast<int>(group->config.num_active_beams);
                const int num_sub = static_cast<int>(sorted_insts.size());

                int total_channels = 0;
                double freq_start = 300.0e6;
                double freq_step = 300.0e3;
                std::uint64_t latest_frame = 0;
                double latest_timestamp = 0.0;

                if (!sorted_insts.empty()) {
                    freq_start = sorted_insts[0]->get_freq_start_hz();
                    freq_step = sorted_insts[0]->get_freq_step_hz();
                    for (auto* inst : sorted_insts) {
                        total_channels += inst->get_num_local_freq();
                        latest_frame = std::max(latest_frame, inst->get_last_frame_id());
                        latest_timestamp =
                            std::max(latest_timestamp, inst->get_last_timestamp_utc());
                    }
                } else {
                    total_channels = static_cast<int>(group->config.num_local_freq);
                }

                if (latest_timestamp <= 0.0) {
                    using namespace std::chrono;
                    latest_timestamp =
                        duration_cast<duration<double>>(system_clock::now().time_since_epoch())
                            .count();
                }

                reply["rest_prefix"] = group->rest_prefix;
                reply["enable_grid_mode"] = group->config.enable_grid_mode;
                reply["max_beams"] = max_b;
                reply["active_beams"] = active_b;
                reply["num_subbands"] = (num_sub > 0) ? num_sub : 1;
                reply["total_freq_channels"] = total_channels;
                reply["freq_start_hz"] = freq_start;
                reply["freq_step_hz"] = freq_step;
                reply["grid_step_rad"] = group->config.grid_step;
                reply["frame_id"] = latest_frame;
                reply["timestamp_utc"] = latest_timestamp;

                nlohmann::json beam_power_array = nlohmann::json::array();
                for (int b = 0; b < max_b; ++b) {
                    std::vector<float> spectrum;
                    spectrum.reserve(total_channels);
                    for (auto* inst : sorted_insts) {
                        const auto snap = inst->get_last_beam_power();
                        const int n_f = inst->get_num_local_freq();
                        const std::size_t off =
                            static_cast<std::size_t>(b) * static_cast<std::size_t>(n_f);
                        if (!snap.empty() && b < active_b
                            && off + static_cast<std::size_t>(n_f) <= snap.size()) {
                            spectrum.insert(spectrum.end(), snap.begin() + off,
                                            snap.begin() + off + n_f);
                        } else {
                            spectrum.insert(spectrum.end(), n_f, 0.0f);
                        }
                    }
                    if (sorted_insts.empty()) {
                        spectrum.resize(total_channels, 0.0f);
                    }
                    beam_power_array.push_back(spectrum);
                }
                reply["beam_power"] = beam_power_array;

                conn.send_json_reply(reply);
            };
            rest.register_get_callback(group->rest_prefix + "/beam_power", beam_power_cb);
            if (group->rest_prefix == "/direct_tracker") {
                rest.register_get_callback("/beam_tracker/beam_power", beam_power_cb);
            }

            // 9. Structured Live Telemetry for Viewer Integration
            auto telemetry_cb = [group](connectionInstance& conn) {
                nlohmann::json reply;
                std::lock_guard<std::mutex> lk(group->group_mutex);

                reply["rest_prefix"] = group->rest_prefix;
                reply["active_beams"] = group->config.num_active_beams;
                reply["max_beams"] = group->config.max_beams;
                reply["num_antennas"] = group->config.num_antennas;
                reply["total_elements"] = group->config.total_elements();
                reply["active_elements"] = group->config.num_active_antennas;
                reply["masked_elements"] = group->config.total_elements() - group->config.num_active_antennas;
                reply["subframe_interpolation"] = group->config.enable_subframe_interpolation;
                reply["taper_type"] = taper_type_to_string(group->config.taper_type);
                reply["weight_bislc"] = group->config.enable_weight_bislc;
                reply["normalize_weights"] = group->config.normalize_weights;

                std::uint64_t latest_frame = 0;
                double latest_timestamp = 0.0;
                bool klt_enabled = false;
                std::uint64_t klt_gen = 0;
                std::size_t klt_active_ch = 0;
                for (auto* inst : group->instances) {
                    latest_frame = std::max(latest_frame, inst->get_last_frame_id());
                    latest_timestamp = std::max(latest_timestamp, inst->get_last_timestamp_utc());
                    klt_enabled = klt_enabled || inst->is_klt_spatial_filter_enabled();
                    klt_gen = std::max(klt_gen, inst->get_applied_spatial_generation());
                    klt_active_ch += inst->get_spatial_active_count();
                }
                reply["frame_id"] = latest_frame;
                reply["timestamp_utc"] = latest_timestamp;
                reply["spatial_filter_enabled"] = klt_enabled;
                reply["spatial_filter_generation"] = klt_gen;
                reply["spatial_filter_active_channels"] = klt_active_ch;

                nlohmann::json targets = nlohmann::json::array();
                for (std::size_t b = 0; b < group->config.num_active_beams; ++b) {
                    nlohmann::json t;
                    t["beam_id"] = b;
                    t["l0"] = group->config.targets[b].direction.x;
                    t["m0"] = group->config.targets[b].direction.y;
                    t["n0"] = group->config.targets[b].direction.z;
                    t["l1"] = group->config.targets[b].direction_end.x;
                    t["m1"] = group->config.targets[b].direction_end.y;
                    t["n1"] = group->config.targets[b].direction_end.z;
                    t["is_celestial"] = group->config.targets[b].celestial.is_set;
                    if (group->config.targets[b].celestial.is_set) {
                        t["ra_deg"] = group->config.targets[b].celestial.ra_deg;
                        t["dec_deg"] = group->config.targets[b].celestial.dec_deg;
                    }
                    if (!group->config.targets[b].tle_name.empty()) {
                        t["tle_name"] = group->config.targets[b].tle_name;
                    }
                    if (group->config.targets[b].norad_id > 0) {
                        t["norad_id"] = group->config.targets[b].norad_id;
                    }
                    targets.push_back(t);
                }
                reply["targets"] = targets;
                conn.send_json_reply(reply);
            };
            rest.register_get_callback(group->rest_prefix + "/telemetry", telemetry_cb);
            rest.register_get_callback("/direct_beam_tracker/telemetry", telemetry_cb);

            // 10. Dedicated Beam Targets Endpoint
            auto targets_cb = [group](connectionInstance& conn) {
                nlohmann::json reply;
                std::lock_guard<std::mutex> lk(group->group_mutex);
                reply["max_beams"] = group->config.max_beams;
                reply["active_beams"] = group->config.num_active_beams;
                nlohmann::json targets = nlohmann::json::array();
                for (std::size_t b = 0; b < group->config.num_active_beams; ++b) {
                    nlohmann::json t;
                    t["beam_id"] = b;
                    t["l0"] = group->config.targets[b].direction.x;
                    t["m0"] = group->config.targets[b].direction.y;
                    t["n0"] = group->config.targets[b].direction.z;
                    t["l1"] = group->config.targets[b].direction_end.x;
                    t["m1"] = group->config.targets[b].direction_end.y;
                    t["n1"] = group->config.targets[b].direction_end.z;
                    t["is_celestial"] = group->config.targets[b].celestial.is_set;
                    if (group->config.targets[b].celestial.is_set) {
                        t["ra_deg"] = group->config.targets[b].celestial.ra_deg;
                        t["dec_deg"] = group->config.targets[b].celestial.dec_deg;
                    }
                    if (!group->config.targets[b].tle_name.empty()) {
                        t["tle_name"] = group->config.targets[b].tle_name;
                    }
                    if (group->config.targets[b].norad_id > 0) {
                        t["norad_id"] = group->config.targets[b].norad_id;
                    }
                    targets.push_back(t);
                }
                reply["targets"] = targets;
                conn.send_json_reply(reply);
            };
            rest.register_get_callback(group->rest_prefix + "/targets", targets_cb);
            rest.register_get_callback("/beam_tracker/targets", targets_cb);

            // 11. Hot-reload Calibration Gains Endpoint
            auto reload_gains_cb = [group](connectionInstance& conn, nlohmann::json& j) {
                try {
                    struct GainsCheckSpec {
                        int32_t first_chan;
                        int32_t n_freq;
                        int32_t n_ant;
                        std::vector<int> subset;
                        bool conj;
                    };
                    std::string target_file;
                    std::string target_sefd;
                    charts_mvdr::GainWeightMode target_mode = charts_mvdr::GainWeightMode::inverse;
                    float target_min_amp = 0.0f;
                    std::vector<GainsCheckSpec> specs;
                    {
                        std::lock_guard<std::mutex> lk(group->group_mutex);
                        target_file = (j.contains("gains_file") && j["gains_file"].is_string())
                                          ? j["gains_file"].get<std::string>()
                                          : group->gains_file;
                        target_sefd =
                            (j.contains("sefd_weights_file") && j["sefd_weights_file"].is_string())
                                ? j["sefd_weights_file"].get<std::string>()
                                : group->sefd_weights_file;
                        target_mode = (j.contains("gain_weight_mode")
                                       && j["gain_weight_mode"].is_string())
                                          ? charts_mvdr::parse_gain_weight_mode(
                                                j["gain_weight_mode"].get<std::string>())
                                          : group->gain_weight_mode;
                        target_min_amp =
                            (j.contains("min_gain_amp") && j["min_gain_amp"].is_number())
                                ? j["min_gain_amp"].get<float>()
                                : group->min_gain_amp;
                        if (!std::isfinite(target_min_amp) || target_min_amp < 0.0f) {
                            conn.send_error("min_gain_amp must be finite and >= 0\n",
                                            HTTP_RESPONSE::BAD_REQUEST);
                            return;
                        }
                        for (auto* inst : group->instances) {
                            specs.push_back({inst->get_gains_first_channel(),
                                             inst->get_num_local_freq(), inst->get_num_antennas(),
                                             inst->get_gains_antennas(),
                                             inst->get_conjugate_gains()});
                        }
                    }

                    if (target_file.empty()) {
                        conn.send_error("No gains_file configured or supplied\n",
                                        HTTP_RESPONSE::BAD_REQUEST);
                        return;
                    }

                    // Validate path, shape, and slice coverage off-lock before advancing generation
                    for (const auto& s : specs) {
                        const auto chk_gains = charts_mvdr::load_gains_npy(
                            target_file, s.first_chan, s.n_freq, s.n_ant, s.subset, s.conj);
                        const auto elem_to_ant = charts_mvdr::element_to_antenna(s.n_ant, "descending");
                        (void)charts_mvdr::calibration_correctors(
                            chk_gains, s.n_freq, s.n_ant, elem_to_ant, nullptr, target_mode,
                            target_min_amp);
                        if (!target_sefd.empty()) {
                            (void)charts_mvdr::load_sefd_weights_npy(
                                target_sefd, s.first_chan, s.n_freq, s.n_ant, s.subset);
                        }
                    }

                    std::uint64_t new_gen = 0;
                    std::size_t n_inst = 0;
                    bool any_klt = false;
                    {
                        std::lock_guard<std::mutex> lk(group->group_mutex);
                        group->gains_file = target_file;
                        group->sefd_weights_file = target_sefd;
                        group->gain_weight_mode = target_mode;
                        group->min_gain_amp = target_min_amp;
                        group->gain_params_initialized = true;
                        group->gains_generation++;
                        group->gains_reload_timestamp_s =
                            std::chrono::duration_cast<std::chrono::duration<double>>(
                                std::chrono::system_clock::now().time_since_epoch())
                                .count();
                        group->gains_reloaded_via_rest = true;
                        charts_prom::DirectTrackerPromMetrics::instance()
                            .last_group_refresh_ms.store(0, std::memory_order_release);
                        new_gen = group->gains_generation;
                        n_inst = group->instances.size();
                        for (auto* inst : group->instances) {
                            if (inst->is_klt_spatial_filter_enabled()) {
                                any_klt = true;
                            }
                        }
                    }

                    // reload_gains updates tracker gains only; it does not propagate to
                    // chartsKltSpatialFilter. Warn if KLT is active so the operator knows
                    // KLT nulls may degrade if the new gains differ from KLT's loaded gains.
                    if (any_klt) {
                        WARN_NON_OO("reload_gains updated tracker gains only (rest_prefix={:s}); "
                                    "it does not propagate to chartsKltSpatialFilter. If the new "
                                    "gains differ from KLT's loaded gains, KLT nulls may degrade.",
                                    group->rest_prefix);
                    }
                    if (!target_sefd.empty()
                        && target_mode != charts_mvdr::GainWeightMode::inverse) {
                        WARN_NON_OO("reload_gains set sefd_weights_file={:s} with "
                                    "gain_weight_mode={:s} (rest_prefix={:s}); optimal "
                                    "inverse-SEFD SNR weighting requires gain_weight_mode=inverse "
                                    "(phase_only omits 1/|g|, matched double-counts |g|^2).",
                                    target_sefd,
                                    charts_mvdr::gain_weight_mode_to_string(target_mode),
                                    group->rest_prefix);
                    }

                    nlohmann::json reply;
                    reply["status"] = "ok";
                    reply["gains_file"] = target_file;
                    reply["sefd_weights_file"] = target_sefd;
                    reply["gain_weight_mode"] =
                        charts_mvdr::gain_weight_mode_to_string(target_mode);
                    reply["min_gain_amp"] = target_min_amp;
                    reply["gains_generation"] = new_gen;
                    reply["instances"] = n_inst;
                    conn.send_json_reply(reply);
                } catch (const std::exception& e) {
                    conn.send_error(fmt::format("Failed to reload gains: {:s}\n", e.what()),
                                    HTTP_RESPONSE::BAD_REQUEST);
                }
            };
            rest.register_post_callback(group->rest_prefix + "/reload_gains", reload_gains_cb);
            if (group->rest_prefix == "/direct_tracker") {
                rest.register_post_callback("/beam_tracker/reload_gains", reload_gains_cb);
            }

            group->endpoints_registered = true;
        }
        if (group->rest_prefix == "/direct_tracker") {
            using namespace std::chrono;
            const double now_s =
                duration_cast<duration<double>>(system_clock::now().time_since_epoch()).count();
            charts_prom::publish_direct_tracker_group_metrics(
                group->config, now_s, group->gains_generation, group->gains_reload_timestamp_s);
        }
    }

    _frequencies_hz.resize(static_cast<std::size_t>(_num_local_freq));
    for (int f = 0; f < _num_local_freq; ++f) {
        _frequencies_hz[f] = _freq_start_hz + f * _freq_step_hz;
    }

    set_command_type(gpuCommandType::KERNEL);
    set_name("cudaDirectBeamTrackerCommand");

    gpu_buffers_used.push_back(std::make_tuple(_gpu_mem_voltage, true, false, true));
    if (!_compute_power_inline_only) {
        const auto& host_map = host_buffers.get_buffer_map();
        auto hb_it = host_map.find("host_formed_beams");
        if (hb_it != host_map.end()) {
            auto* host_buf = dynamic_cast<Buffer*>(hb_it->second);
            const std::size_t sample_bytes = output_format_sample_bytes(_output_format);
            const std::size_t expected_bytes =
                static_cast<std::size_t>(_num_local_freq)
                * static_cast<std::size_t>(_samples_per_data_set)
                * static_cast<std::size_t>(_max_beams) * static_cast<std::size_t>(_num_pols)
                * sample_bytes;
            if (host_buf != nullptr && host_buf->frame_size > 0
                && host_buf->frame_size != expected_bytes) {
                FATAL_ERROR(
                    "{:s}: host_formed_beams frame_size ({:d} bytes) mismatches output_format={:s} "
                    "({:d} bytes expected = {:d} freq * {:d} samples * {:d} beams * {:d} pol * "
                    "{:d} B/sample).",
                    unique_name, host_buf->frame_size, output_format_to_string(_output_format),
                    expected_bytes, _num_local_freq, _samples_per_data_set, _max_beams, _num_pols,
                    sample_bytes);
            }
        }
        gpu_buffers_used.push_back(std::make_tuple(_gpu_mem_formed_beams, false, true, true));
        device.register_gpu_memory_name(_gpu_mem_formed_beams);
    }
    if (!_gpu_mem_beam_power.empty()) {
        gpu_buffers_used.push_back(std::make_tuple(_gpu_mem_beam_power, false, true, true));
        device.register_gpu_memory_name(_gpu_mem_beam_power);
    }
    if (!_gpu_mem_beam_filterbank.empty()) {
        if (_samples_per_data_set % static_cast<int32_t>(_filterbank_presum_samples) != 0) {
            FATAL_ERROR(
                "{:s}: samples_per_data_set ({:d}) must be divisible by filterbank_presum_samples ({:d})",
                unique_name, _samples_per_data_set, _filterbank_presum_samples);
        }
        gpu_buffers_used.push_back(std::make_tuple(_gpu_mem_beam_filterbank, false, true, true));
        device.register_gpu_memory_name(_gpu_mem_beam_filterbank);
    }
    if (!_gpu_mem_rfi_mask.empty()) {
        gpu_buffers_used.push_back(std::make_tuple(_gpu_mem_rfi_mask, true, false, true));
    }

    allocate_device_buffers();
}

cudaDirectBeamTrackerCommand::~cudaDirectBeamTrackerCommand() {
    {
        std::lock_guard<std::mutex> reg_lock(_registry_mutex);
        auto it = _tracker_groups.find(_rest_prefix);
        if (it != _tracker_groups.end()) {
            std::lock_guard<std::mutex> glock(it->second->group_mutex);
            auto& insts = it->second->instances;
            insts.erase(std::remove(insts.begin(), insts.end(), this), insts.end());
        }
    }
    invalidate_cuda_graphs();
    free_device_buffers();
}

void cudaDirectBeamTrackerCommand::invalidate_cuda_graphs() {
    for (auto& exec : _cuda_graph_execs) {
        if (exec != nullptr) {
            cudaGraphExecDestroy(exec);
            exec = nullptr;
        }
    }
    for (auto& graph : _cuda_graphs) {
        if (graph != nullptr) {
            cudaGraphDestroy(graph);
            graph = nullptr;
        }
    }
}

void cudaDirectBeamTrackerCommand::upload_wavenumbers(cudaStream_t stream) {
    _frequencies_hz.resize(static_cast<std::size_t>(_num_local_freq));
    _h_wavenumbers.resize(static_cast<std::size_t>(_num_local_freq));
    for (int f = 0; f < _num_local_freq; ++f) {
        _frequencies_hz[f] = _freq_start_hz + f * _freq_step_hz;
        _h_wavenumbers[f] = charts::constants::two_pi * _frequencies_hz[f]
                            / charts::constants::speed_of_light_m_per_s;
    }
    if (stream != nullptr) {
        CHECK_CUDA_ERROR_NON_OO(cudaMemcpyAsync(_d_wavenumbers, _h_wavenumbers.data(),
                                                _num_local_freq * sizeof(double),
                                                cudaMemcpyHostToDevice, stream));
    } else {
        CHECK_CUDA_ERROR_NON_OO(cudaMemcpy(_d_wavenumbers, _h_wavenumbers.data(),
                                           _num_local_freq * sizeof(double),
                                           cudaMemcpyHostToDevice));
    }
    _loaded_freq_start_hz = _freq_start_hz;
}

void cudaDirectBeamTrackerCommand::apply_per_channel_weight_normalization(
    const DirectBeamTrackerConfig& cfg, cudaStream_t stream) {
    if (_h_base_correctors.empty()) {
        return;
    }
    const std::size_t n_elem = static_cast<std::size_t>(_num_elements);
    const std::size_t n_freq = static_cast<std::size_t>(_num_local_freq);
    const std::size_t np = std::max<std::size_t>(1, static_cast<std::size_t>(_num_pols));
    const bool planar_pol = (_pol_layout == DirectPolLayout::PLANAR);
    const bool has_sefd = !_h_sefd.empty();

    std::vector<std::complex<float>> corr_work(_h_base_correctors.size());
    for (std::size_t i = 0; i < _h_base_correctors.size(); ++i) {
        corr_work[i] = std::complex<float>(_h_base_correctors[i].x, _h_base_correctors[i].y);
    }

    const std::size_t elem_limit = std::min(n_elem, MAX_DIRECT_ANTENNAS);
    std::vector<float> taper(n_elem, 0.0f);
    std::vector<std::uint8_t> active_mask(n_elem, 0U);
    for (std::size_t r = 0; r < elem_limit; ++r) {
        taper[r] = cfg.normalized_taper_weights[r];
        active_mask[r] = (cfg.antenna_mask[r] != 0 && cfg.calibration_valid_mask[r] != 0) ? 1U : 0U;
    }

    // Apply inverse-SEFD weights after zeroing masked elements so a masked antenna with a tiny
    // SEFD cannot dominate max_inv_s and pull surviving weights down.
    if (has_sefd) {
        for (std::size_t f = 0; f < n_freq; ++f) {
            for (std::size_t r = 0; r < n_elem; ++r) {
                if (active_mask[r] == 0U) {
                    corr_work[f * n_elem + r] = std::complex<float>(0.0f, 0.0f);
                }
            }
        }
        charts_mvdr::apply_inverse_sefd_weights(corr_work, _h_sefd, static_cast<int>(n_freq),
                                                _num_antennas, _h_elem_to_ant, static_cast<int>(np),
                                                planar_pol);
    }

    // Rescale per (channel, pol) when normalize_weights is active so per-channel gain/SEFD drops
    // or matched weighting preserve the active-element norm.
    if (cfg.normalize_weights) {
        charts_mvdr::renormalize_correctors_for_mask(
            corr_work, taper, active_mask, static_cast<int>(n_freq), static_cast<int>(np),
            planar_pol, _gain_weight_mode, cfg.coherent_gain_normalization);

        if ((_output_format == DirectOutputFormat::INT4X2
             || _output_format == DirectOutputFormat::INT8X2)
            && has_sefd && !_h_elem_sigma2.empty() && _constant_rms_target_lsb > 0.0f) {
            const double target_rms =
                static_cast<double>(_constant_rms_target_lsb) * static_cast<double>(_output_scale);
            const auto stats = charts_mvdr::normalize_correctors_constant_rms(
                corr_work, _h_elem_sigma2, taper, active_mask, static_cast<int>(n_freq),
                static_cast<int>(np), planar_pol, target_rms,
                static_cast<double>(_constant_rms_min_scale),
                static_cast<double>(_constant_rms_max_scale));
            if (stats.channels_scaled > 0) {
                INFO_NON_OO("Direct Beam Tracker: constant-RMS {:s} normalization "
                            "(target={:.2f} LSB at output_scale={:.3f}, scaled={:d} ch/pol, "
                            "scale min/med/max={:.3f}/{:.3f}/{:.3f}, clamped lo/hi={:d}/{:d})",
                            output_format_to_string(_output_format), _constant_rms_target_lsb,
                            _output_scale, stats.channels_scaled, stats.min_scale,
                            stats.median_scale, stats.max_scale, stats.channels_clamped_low,
                            stats.channels_clamped_high);
            }
        }
    }

    _h_calibration_gains.resize(corr_work.size());
    for (std::size_t i = 0; i < corr_work.size(); ++i) {
        _h_calibration_gains[i] = make_float2(corr_work[i].real(), corr_work[i].imag());
    }

    if (_d_calibration_gains == nullptr) {
        CHECK_CUDA_ERROR_NON_OO(
            cudaMalloc(&_d_calibration_gains, _h_calibration_gains.size() * sizeof(float2)));
    }
    if (stream != nullptr) {
        CHECK_CUDA_ERROR_NON_OO(cudaMemcpyAsync(_d_calibration_gains, _h_calibration_gains.data(),
                                                _h_calibration_gains.size() * sizeof(float2),
                                                cudaMemcpyHostToDevice, stream));
    } else {
        CHECK_CUDA_ERROR_NON_OO(cudaMemcpy(_d_calibration_gains, _h_calibration_gains.data(),
                                           _h_calibration_gains.size() * sizeof(float2),
                                           cudaMemcpyHostToDevice));
    }

    // Upload plain 1/g correctors for the KLT beamformer path.
    if (!_h_klt_correctors.empty()) {
        if (_d_klt_correctors == nullptr) {
            CHECK_CUDA_ERROR_NON_OO(
                cudaMalloc(&_d_klt_correctors, _h_klt_correctors.size() * sizeof(float2)));
        }
        if (stream != nullptr) {
            CHECK_CUDA_ERROR_NON_OO(cudaMemcpyAsync(_d_klt_correctors,
                                                    _h_klt_correctors.data(),
                                                    _h_klt_correctors.size() * sizeof(float2),
                                                    cudaMemcpyHostToDevice, stream));
        } else {
            CHECK_CUDA_ERROR_NON_OO(cudaMemcpy(_d_klt_correctors, _h_klt_correctors.data(),
                                               _h_klt_correctors.size() * sizeof(float2),
                                               cudaMemcpyHostToDevice));
        }
    }
    _applied_gains_taper_mask_gen = cfg.mask_generation;
}

void cudaDirectBeamTrackerCommand::upload_calibration_gains(const DirectBeamTrackerConfig& cfg,
                                                            cudaStream_t stream,
                                                            std::uint64_t gains_gen) {
    // The weight kernels multiply each weight by calibration_gains[freq][elem] and form
    // y = sum_e w_e v_e, so they need the corrector (1/g_v, conj(g_v)/|g_v|, or conj(g_v))
    // of each element (v_obs = g_v v). Non-finite, <= 1e-12, or < min_gain_amp gains are dropped.
    const auto gains = charts_mvdr::load_gains_npy(_gains_file, _gains_first_channel,
                                                   _num_local_freq, _num_antennas,
                                                   _gains_antennas, _conjugate_gains);
    _h_elem_to_ant.resize(static_cast<std::size_t>(_num_elements));
    for (int r = 0; r < _num_elements; ++r)
        _h_elem_to_ant[r] = static_cast<int>(cfg.raw_elem_to_physical_ant(r));
    int dropped = 0;
    auto corr = charts_mvdr::calibration_correctors(
        gains, _num_local_freq, _num_antennas, _h_elem_to_ant, &dropped, _gain_weight_mode,
        _min_gain_amp);
    _h_base_correctors.resize(corr.size());
    for (std::size_t i = 0; i < corr.size(); ++i)
        _h_base_correctors[i] = make_float2(corr[i].real(), corr[i].imag());

    _h_sefd.clear();
    _h_elem_sigma2.clear();
    if (!_sefd_weights_file.empty()) {
        if (_gain_weight_mode != charts_mvdr::GainWeightMode::inverse) {
            WARN_NON_OO("Direct Beam Tracker: sefd_weights_file={:s} is active with "
                        "gain_weight_mode={:s}; optimal inverse-SEFD SNR weighting requires "
                        "gain_weight_mode=inverse (phase_only omits 1/|g|, matched "
                        "double-counts |g|^2).",
                        _sefd_weights_file,
                        charts_mvdr::gain_weight_mode_to_string(_gain_weight_mode));
        }
        _h_sefd = charts_mvdr::load_sefd_weights_npy(
            _sefd_weights_file, _gains_first_channel, _num_local_freq, _num_antennas,
            _gains_antennas);
        // charts-utils defines SEFD[f,a] = sigma^2[f,a] / |g_v[f,a]|^2, so recover raw input
        // variance sigma^2[f,e] before apply_inverse_sefd_weights rescales correctors.
        _h_elem_sigma2.assign(static_cast<std::size_t>(_num_local_freq) * _num_elements, 0.0);
        for (int f = 0; f < _num_local_freq; ++f) {
            for (int r = 0; r < _num_elements; ++r) {
                const int ant = _h_elem_to_ant[static_cast<std::size_t>(r)];
                if (ant < 0 || ant >= _num_antennas)
                    continue;
                const double s = _h_sefd[static_cast<std::size_t>(f) * _num_antennas + ant];
                const auto gv = gains[static_cast<std::size_t>(f) * _num_antennas + ant];
                const double g2 = gv.real() * gv.real() + gv.imag() * gv.imag();
                if (std::isfinite(s) && s > 0.0 && std::isfinite(g2) && g2 > 0.0) {
                    _h_elem_sigma2[static_cast<std::size_t>(f) * _num_elements + r] = s * g2;
                }
            }
        }
        charts_mvdr::apply_inverse_sefd_weights(
            corr, _h_sefd, _num_local_freq, _num_antennas, _h_elem_to_ant, _num_pols,
            _pol_layout == DirectPolLayout::PLANAR);
    }

    // Plain 1/g correctors for the KLT beamformer path: no phase_only/matched amplitude
    // modification and no inverse-SEFD weighting. KLT builds K in the 1/g-calibrated domain,
    // so applying weighted correctors here would destroy KLT nulls.
    int klt_dropped = 0;
    auto klt_corr = charts_mvdr::calibration_correctors(
        gains, _num_local_freq, _num_antennas, _h_elem_to_ant, &klt_dropped,
        charts_mvdr::GainWeightMode::inverse, _min_gain_amp);
    _h_klt_correctors.resize(klt_corr.size());
    for (std::size_t i = 0; i < klt_corr.size(); ++i)
        _h_klt_correctors[i] = make_float2(klt_corr[i].real(), klt_corr[i].imag());
    _loaded_gains_first_channel = _gains_first_channel;
    _gains_reloaded = true;

    // Lock out any element that has zero calibration gain across all channels so a flickering
    // floating port can never dilute recompute_normalized_taper() (e.g. dividing by sqrt(5)
    // instead of sqrt(4)). Merge across subband instances so an uncalibrated subband does not
    // clear valid elements from another subband sharing the same TrackerGroup.
    std::array<std::uint8_t, MAX_DIRECT_ANTENNAS> cal_valid;
    cal_valid.fill(0);
    bool any_channel_valid = false;
    for (int r = 0; r < _num_elements && r < static_cast<int>(MAX_DIRECT_ANTENNAS); ++r) {
        bool any_nonzero = false;
        for (int f = 0; f < _num_local_freq; ++f) {
            const auto c = corr[static_cast<std::size_t>(f) * _num_elements + r];
            if (c.real() * c.real() + c.imag() * c.imag() > 0.0f) {
                any_nonzero = true;
                break;
            }
        }
        if (any_nonzero) {
            cal_valid[static_cast<std::size_t>(r)] = 1;
            any_channel_valid = true;
        }
    }

    DirectBeamTrackerConfig norm_cfg = cfg;
    {
        std::lock_guard<std::mutex> reg_lock(_registry_mutex);
        auto apply_cal_mask = [&](DirectBeamTrackerConfig& target_cfg) {
            if (!any_channel_valid)
                return;
            if (!target_cfg.calibration_mask_initialized
                || target_cfg.calibration_mask_generation != gains_gen) {
                target_cfg.calibration_valid_mask = cal_valid;
                target_cfg.calibration_mask_initialized = true;
                target_cfg.calibration_mask_generation = gains_gen;
            } else {
                for (std::size_t r = 0; r < MAX_DIRECT_ANTENNAS; ++r) {
                    target_cfg.calibration_valid_mask[r] |= cal_valid[r];
                }
            }
            for (std::size_t r = 0; r < MAX_DIRECT_ANTENNAS; ++r) {
                if (target_cfg.calibration_valid_mask[r] == 0)
                    target_cfg.antenna_mask[r] = 0;
            }
            target_cfg.recompute_normalized_taper();
        };

        apply_cal_mask(_default_shared_config);
        norm_cfg = _default_shared_config;

        auto it = _tracker_groups.find(_rest_prefix);
        if (it != _tracker_groups.end()) {
            std::lock_guard<std::mutex> glock(it->second->group_mutex);
            apply_cal_mask(it->second->config);
            it->second->config.mask_generation++;
            it->second->config.config_generation++;
            norm_cfg = it->second->config;
            if (stream != nullptr) {
                CHECK_CUDA_ERROR_NON_OO(cudaMemcpyAsync(
                    _d_norm_taper, it->second->config.normalized_taper_weights.data(),
                    _num_elements * sizeof(float), cudaMemcpyHostToDevice, stream));
            } else {
                CHECK_CUDA_ERROR_NON_OO(
                    cudaMemcpy(_d_norm_taper, it->second->config.normalized_taper_weights.data(),
                               _num_elements * sizeof(float), cudaMemcpyHostToDevice));
            }
        }
    }
    apply_per_channel_weight_normalization(norm_cfg, stream);

    INFO_NON_OO("Direct Beam Tracker: calibration gains from {:s} (rows {:d}-{:d}, "
                "mode={:s}, min_amp={:.3f}, conjugate={}, {:d} (channel, element) pairs dropped)",
                _gains_file, _gains_first_channel, _gains_first_channel + _num_local_freq - 1,
                charts_mvdr::gain_weight_mode_to_string(_gain_weight_mode), _min_gain_amp,
                _conjugate_gains, dropped);
}

void cudaDirectBeamTrackerCommand::allocate_device_buffers() {
    const std::size_t weights_elems = static_cast<std::size_t>(_max_beams)
                                      * static_cast<std::size_t>(_num_local_freq)
                                      * static_cast<std::size_t>(_num_elements);
    const std::size_t weights_bytes = weights_elems * sizeof(float2);

    std::size_t free_bytes = 0, total_bytes = 0;
    if (cudaMemGetInfo(&free_bytes, &total_bytes) == cudaSuccess) {
        const std::size_t input_frame_bytes =
            static_cast<std::size_t>(_num_elements) * static_cast<std::size_t>(_num_local_freq)
            * static_cast<std::size_t>(_samples_per_data_set) * sizeof(int4x2_t);
        const std::size_t output_elems =
            static_cast<std::size_t>(_num_local_freq)
            * static_cast<std::size_t>(_samples_per_data_set)
            * static_cast<std::size_t>(_max_beams) * static_cast<std::size_t>(_num_pols);
        const std::size_t output_sample_bytes = output_format_sample_bytes(_output_format);
        const std::size_t output_frame_bytes =
            _compute_power_inline_only ? 0 : output_elems * output_sample_bytes;
        const bool alloc_fp32_scratch =
            (_output_format != DirectOutputFormat::COMPLEX64 && !_compute_power_inline_only
             && _beamformer_mode != DirectBeamformerMode::DIRECT);
        const std::size_t fp32_scratch_bytes =
            alloc_fp32_scratch ? output_elems * sizeof(float2) : 0;

        const std::size_t needed_bytes =
            static_cast<std::size_t>(_gpu_buffer_depth) * (input_frame_bytes + output_frame_bytes)
            + 2 * weights_bytes + fp32_scratch_bytes;

        if (needed_bytes > free_bytes) {
            std::size_t safe_depth = free_bytes / (input_frame_bytes + output_frame_bytes + 1);
            if (safe_depth >= 2 && safe_depth < static_cast<std::size_t>(_gpu_buffer_depth)) {
                WARN_NON_OO(
                    "Direct Beam Tracker: VRAM constrained (requires {:.1f} MB with depth {:d}, but only {:.1f} MB free). Down-scaling buffer_depth to {:d}.",
                    static_cast<double>(needed_bytes) / (1024.0 * 1024.0), _gpu_buffer_depth,
                    static_cast<double>(free_bytes) / (1024.0 * 1024.0), safe_depth);
                _gpu_buffer_depth = static_cast<int32_t>(safe_depth);
            } else {
                FATAL_ERROR(
                    "OUT_OF_VRAM: Direct Beam Tracker requires {:.1f} MB VRAM (antennas={:d}, beams={:d}, depth={:d}) but device only has {:.1f} MB free out of {:.1f} MB total.",
                    static_cast<double>(needed_bytes) / (1024.0 * 1024.0), _num_antennas, _max_beams,
                    _gpu_buffer_depth, static_cast<double>(free_bytes) / (1024.0 * 1024.0),
                    static_cast<double>(total_bytes) / (1024.0 * 1024.0));
            }
        }
    }

    // Single contiguous allocation for _d_weights + _d_step_weights in Blackwell L2 cache
    CHECK_CUDA_ERROR_NON_OO(cudaMalloc(&_d_weights, 2 * weights_bytes));
    _d_step_weights = _d_weights + weights_elems;

    CHECK_CUDA_ERROR_NON_OO(cudaMalloc(&_d_directions, _max_beams * sizeof(DirectDirection3D)));
    CHECK_CUDA_ERROR_NON_OO(cudaMalloc(&_d_directions_end, _max_beams * sizeof(DirectDirection3D)));
    CHECK_CUDA_ERROR_NON_OO(cudaMalloc(&_d_wavenumbers, _num_local_freq * sizeof(double)));
    CHECK_CUDA_ERROR_NON_OO(cudaMalloc(&_d_antenna_positions, _num_elements * sizeof(float3)));
    CHECK_CUDA_ERROR_NON_OO(cudaMalloc(&_d_norm_taper, _num_elements * sizeof(float)));

    if (_output_format != DirectOutputFormat::COMPLEX64 && !_compute_power_inline_only
        && _beamformer_mode != DirectBeamformerMode::DIRECT) {
        const std::size_t scratch_bytes =
            static_cast<std::size_t>(_num_local_freq)
            * static_cast<std::size_t>(_samples_per_data_set)
            * static_cast<std::size_t>(_max_beams) * static_cast<std::size_t>(_num_pols)
            * sizeof(float2);
        CHECK_CUDA_ERROR_NON_OO(cudaMalloc(&_d_voltages_fp32, scratch_bytes));
    }

    // Allocate device and pinned host buffers for beam power reduction
    const std::size_t power_bytes = static_cast<std::size_t>(_max_beams)
                                    * static_cast<std::size_t>(_num_local_freq) * sizeof(float);
    CHECK_CUDA_ERROR_NON_OO(cudaMalloc(&_d_beam_power, power_bytes));
    CHECK_CUDA_ERROR_NON_OO(cudaMemset(_d_beam_power, 0, power_bytes));
    CHECK_CUDA_ERROR_NON_OO(cudaMallocHost(&_h_beam_power, power_bytes));
    std::memset(_h_beam_power, 0, power_bytes);
    {
        std::lock_guard<std::mutex> blk(_beam_power_mutex);
        _last_beam_power.assign(
            static_cast<std::size_t>(_max_beams) * static_cast<std::size_t>(_num_local_freq), 0.0f);
    }

    cudaStream_t stream = device.getStream(cuda_stream_id);
    set_l2_persisting_weights_policy(stream, _d_weights, 2 * weights_bytes);

    upload_wavenumbers(nullptr);

    DirectBeamTrackerConfig cfg;
    std::uint64_t init_gains_gen = 1;
    {
        std::lock_guard<std::mutex> reg_lock(_registry_mutex);
        auto it = _tracker_groups.find(_rest_prefix);
        if (it != _tracker_groups.end()) {
            std::lock_guard<std::mutex> glock(it->second->group_mutex);
            cfg = it->second->config;
            init_gains_gen = it->second->gains_generation;
        } else {
            cfg = get_shared_config();
        }
    }

    CHECK_CUDA_ERROR_NON_OO(cudaMemcpy(_d_antenna_positions, cfg.antenna_positions.data(),
                                       _num_elements * sizeof(float3), cudaMemcpyHostToDevice));
    CHECK_CUDA_ERROR_NON_OO(cudaMemcpy(_d_norm_taper, cfg.normalized_taper_weights.data(),
                                       _num_elements * sizeof(float), cudaMemcpyHostToDevice));

    if (!_gains_file.empty()) {
        upload_calibration_gains(cfg, nullptr, init_gains_gen);
        _applied_gains_generation = init_gains_gen;
    }

    if (_grid_mode_enabled) {
        _sky_grid_index = build_sky_grid_index(_grid_step);
        _h_grid_lms = _sky_grid_index.directions;
        _num_grid_points = _h_grid_lms.size();
        _applied_grid_apply_cal = cfg.apply_calibration_gains;

        {
            std::lock_guard<std::mutex> reg_lock(_registry_mutex);
            auto it = _tracker_groups.find(_rest_prefix);
            if (it != _tracker_groups.end()) {
                std::lock_guard<std::mutex> glock(it->second->group_mutex);
                it->second->config.num_grid_points = _num_grid_points;
            }
        }

        const std::size_t grid_bytes =
            _num_grid_points * _num_local_freq * _num_elements * sizeof(float2);
        CHECK_CUDA_ERROR_NON_OO(cudaMalloc(&_d_grid_lms, _num_grid_points * sizeof(float2)));
        CHECK_CUDA_ERROR_NON_OO(cudaMalloc(&_d_grid_weights, grid_bytes));

        CHECK_CUDA_ERROR_NON_OO(cudaMemcpy(_d_grid_lms, _h_grid_lms.data(),
                                           _num_grid_points * sizeof(float2),
                                           cudaMemcpyHostToDevice));

        launch_precompute_sky_grid_tapered(
            _d_grid_weights, _d_grid_lms, _d_wavenumbers, _d_antenna_positions, _d_norm_taper,
            _d_calibration_gains, _num_grid_points, _num_local_freq, _num_elements, stream);

        CHECK_CUDA_ERROR_NON_OO(cudaStreamSynchronize(stream));
        INFO_NON_OO(
            "Direct Beam Tracker: Precomputed Sky Grid with {:d} directions ({:.2f} MB VRAM)",
            _num_grid_points, grid_bytes / (1024.0 * 1024.0));
    }
}

void cudaDirectBeamTrackerCommand::free_device_buffers() {
    if (_d_voltages_fp32) {
        cudaFree(_d_voltages_fp32);
        _d_voltages_fp32 = nullptr;
    }
    if (_d_beam_power) {
        cudaFree(_d_beam_power);
        _d_beam_power = nullptr;
    }
    if (_h_beam_power) {
        cudaFreeHost(_h_beam_power);
        _h_beam_power = nullptr;
    }
    if (_d_weights) {
        cudaFree(_d_weights);
        _d_weights = nullptr;
        _d_step_weights = nullptr;
    }
    if (_d_directions) {
        cudaFree(_d_directions);
        _d_directions = nullptr;
    }
    if (_d_directions_end) {
        cudaFree(_d_directions_end);
        _d_directions_end = nullptr;
    }
    if (_d_wavenumbers) {
        cudaFree(_d_wavenumbers);
        _d_wavenumbers = nullptr;
    }
    if (_d_antenna_positions) {
        cudaFree(_d_antenna_positions);
        _d_antenna_positions = nullptr;
    }
    if (_d_norm_taper) {
        cudaFree(_d_norm_taper);
        _d_norm_taper = nullptr;
    }
    if (_d_calibration_gains) {
        cudaFree(_d_calibration_gains);
        _d_calibration_gains = nullptr;
    }
    if (_d_klt_correctors) {
        cudaFree(_d_klt_correctors);
        _d_klt_correctors = nullptr;
    }
    if (_d_grid_weights) {
        cudaFree(_d_grid_weights);
        _d_grid_weights = nullptr;
    }
    if (_d_grid_lms) {
        cudaFree(_d_grid_lms);
        _d_grid_lms = nullptr;
    }
    if (_d_spatial_operators) {
        cudaFree(_d_spatial_operators);
        _d_spatial_operators = nullptr;
    }
    if (_d_spatial_active) {
        cudaFree(_d_spatial_active);
        _d_spatial_active = nullptr;
    }
    _spatial_alloc_elems = 0;
}

bool cudaDirectBeamTrackerCommand::poll_and_upload_spatial_filter(cudaStream_t stream) {
    if (!_enable_klt_spatial_filter) {
        return false;
    }

    auto& bridge = charts_fast_slow::FastSlowBridge::instance();
    const std::uint64_t latest_gen =
        bridge.latest_spatial_filter_generation(_rest_prefix, _freq_start_hz, _num_local_freq);
    if (latest_gen == 0 || latest_gen == _applied_spatial_generation) {
        return false;
    }

    auto snap = bridge.get_spatial_filter(_rest_prefix, _freq_start_hz, _num_local_freq);
    if (!snap || snap->generation == 0 || snap->generation == _applied_spatial_generation) {
        return false;
    }

    if (snap->num_freq != _num_local_freq || snap->num_elements != _num_elements) {
        return false;
    }

    const std::size_t n_freq = static_cast<std::size_t>(_num_local_freq);
    const std::size_t n_elem = static_cast<std::size_t>(_num_elements);
    const std::size_t expected_elems = n_freq * n_elem * n_elem;
    if (snap->operators_re_im.size() != expected_elems * 2U
        || snap->channel_active.size() != n_freq) {
        return false;
    }

    // Gains mismatch guard: warn (throttled) if KLT gains config diverges from the
    // tracker's active gains config. Mismatched gains destroy KLT nulls.
    {
        const bool tracker_gains_loaded = !_gains_file.empty();
        // Treat live-reloaded tracker gains as a divergence from KLT's startup gains even
        // if the file path string is unchanged: the gain values may have changed.
        bool tracker_gains_reloaded = false;
        {
            std::lock_guard<std::mutex> reg_lock(_registry_mutex);
            auto it = _tracker_groups.find(_rest_prefix);
            if (it != _tracker_groups.end()) {
                std::lock_guard<std::mutex> glock(it->second->group_mutex);
                tracker_gains_reloaded = it->second->gains_reloaded_via_rest;
            }
        }
        const bool gains_mismatch =
            (snap->gains_loaded != tracker_gains_loaded)
            || (snap->gains_loaded
                && (snap->gains_file != _gains_file
                    || snap->conjugate_gains != _conjugate_gains
                    || snap->gains_first_channel != _gains_first_channel
                    || tracker_gains_reloaded));
        if (gains_mismatch) {
            const auto now = std::chrono::steady_clock::now();
            if (_last_klt_gains_warn == std::chrono::steady_clock::time_point()
                || now - _last_klt_gains_warn >= std::chrono::seconds(60)) {
                WARN("chartsKltSpatialFilter gains diverge from tracker gains (rest_prefix={:s}): "
                     "klt gains_file={:s}, conjugate_gains={:d}, gains_first_channel={:d}, "
                     "gains_loaded={:d}; tracker gains_file={:s}, conjugate_gains={:d}, "
                     "gains_first_channel={:d}, gains_loaded={:d}, tracker_reloaded={:d}. "
                     "KLT nulls may degrade.",
                     _rest_prefix, snap->gains_file, (int)snap->conjugate_gains,
                     snap->gains_first_channel, (int)snap->gains_loaded, _gains_file,
                     (int)_conjugate_gains, _gains_first_channel, (int)tracker_gains_loaded,
                     (int)tracker_gains_reloaded);
                _last_klt_gains_warn = now;
            }
        }
    }

    if (_d_spatial_operators == nullptr || _spatial_alloc_elems != expected_elems) {
        if (_d_spatial_operators) {
            cudaFree(_d_spatial_operators);
            _d_spatial_operators = nullptr;
        }
        if (_d_spatial_active) {
            cudaFree(_d_spatial_active);
            _d_spatial_active = nullptr;
        }
        CHECK_CUDA_ERROR_NON_OO(cudaMalloc(&_d_spatial_operators, expected_elems * sizeof(float2)));
        CHECK_CUDA_ERROR_NON_OO(
            cudaMalloc(&_d_spatial_active, n_freq * sizeof(std::uint8_t)));
        _spatial_alloc_elems = expected_elems;
    }

    CHECK_CUDA_ERROR_NON_OO(cudaMemcpyAsync(_d_spatial_operators, snap->operators_re_im.data(),
                                            expected_elems * sizeof(float2),
                                            cudaMemcpyHostToDevice, stream));
    CHECK_CUDA_ERROR_NON_OO(cudaMemcpyAsync(_d_spatial_active, snap->channel_active.data(),
                                            n_freq * sizeof(std::uint8_t), cudaMemcpyHostToDevice,
                                            stream));

    std::size_t active_cnt = 0;
    for (std::uint8_t act : snap->channel_active) {
        if (act != 0) {
            ++active_cnt;
        }
    }

    _spatial_active_count = active_cnt;
    _spatial_has_active_channels = (active_cnt > 0);
    _spatial_max_wng_linear = snap->max_wng_linear;
    _spatial_snap = snap;
    _applied_spatial_generation = snap->generation;
    return true;
}

void cudaDirectBeamTrackerCommand::publish_tracked_beams_if_needed(
    const DirectBeamTrackerConfig& cfg) {
    const std::size_t active_beams =
        std::min(cfg.num_active_beams, static_cast<std::size_t>(_max_beams));
    bool changed = (_published_beams_generation == 0)
                   || (_published_beams_generation != cfg.config_generation)
                   || (_published_beam_dirs.size() != active_beams);
    if (!changed) {
        for (std::size_t b = 0; b < active_beams; ++b) {
            const auto& d = cfg.targets[b].direction;
            const auto& prev = _published_beam_dirs[b];
            if (prev.calibrated != cfg.targets[b].calibrated
                || std::abs(d.x - prev.l) > 1.0e-3f
                || std::abs(d.y - prev.m) > 1.0e-3f
                || std::abs(d.z - prev.n) > 1.0e-3f) {
                changed = true;
                break;
            }
        }
    }
    if (!changed) {
        return;
    }

    std::vector<charts_fast_slow::TrackedBeamDirection> dirs;
    dirs.reserve(active_beams);
    for (std::size_t b = 0; b < active_beams; ++b) {
        const auto& d = cfg.targets[b].direction;
        dirs.push_back(charts_fast_slow::TrackedBeamDirection{d.x, d.y, d.z,
                                                              cfg.targets[b].calibrated});
    }
    _published_beam_dirs = dirs;
    charts_fast_slow::FastSlowBridge::instance().publish_tracked_beams(_rest_prefix,
                                                                       std::move(dirs));
    _published_beams_generation = cfg.config_generation;
}

void cudaDirectBeamTrackerCommand::publish_beam_weight_norms_if_needed(
    const DirectBeamTrackerConfig& cfg, std::size_t active_beams, std::uint64_t beam_cal_mask) {
    if (_num_elements <= 0 || _num_local_freq <= 0
        || _h_wavenumbers.size() < static_cast<std::size_t>(_num_local_freq)) {
        return;
    }

    const std::size_t n_elem = static_cast<std::size_t>(_num_elements);
    const std::size_t n_freq = static_cast<std::size_t>(_num_local_freq);

    std::vector<float> ant_pos_xyz(n_elem * 3U, 0.0f);
    std::vector<float> norm_taper(n_elem, 1.0f);
    for (std::size_t e = 0; e < n_elem && e < MAX_DIRECT_ANTENNAS; ++e) {
        ant_pos_xyz[3U * e + 0U] = cfg.antenna_positions[e].x;
        ant_pos_xyz[3U * e + 1U] = cfg.antenna_positions[e].y;
        ant_pos_xyz[3U * e + 2U] = cfg.antenna_positions[e].z;
        norm_taper[e] = cfg.normalized_taper_weights[e];
    }

    auto snap = std::make_shared<charts_fast_slow::BeamWeightNormsSnapshot>();
    snap->gains_generation = _applied_gains_generation;
    snap->spatial_filter_generation = _applied_spatial_generation;
    snap->num_beams = static_cast<int>(active_beams);
    snap->num_freq = _num_local_freq;
    snap->weight_norms.resize(active_beams * n_freq, 0.0f);

    const bool has_cal_buf =
        (_h_calibration_gains.size() >= n_freq * n_elem);
    const bool use_klt =
        _enable_klt_spatial_filter && _spatial_has_active_channels && _spatial_snap
        && _spatial_snap->num_elements == _num_elements
        && _spatial_snap->num_freq == _num_local_freq
        && _spatial_snap->operators_re_im.size() >= n_freq * n_elem * n_elem * 2U;

    for (std::size_t b = 0; b < active_beams; ++b) {
        const auto& d = cfg.targets[b].direction;
        const std::array<float, 3> dir = {d.x, d.y, d.z};
        const bool apply_cal =
            has_cal_buf && (b >= 64U || ((beam_cal_mask >> b) & 1ULL) != 0ULL);

        for (std::size_t f = 0; f < n_freq; ++f) {
            const float* cal_ptr =
                apply_cal ? reinterpret_cast<const float*>(&_h_calibration_gains[f * n_elem])
                          : nullptr;
            const float* klt_ptr =
                (use_klt && _spatial_snap->channel_active[f] != 0U)
                    ? &_spatial_snap->operators_re_im[f * n_elem * n_elem * 2U]
                    : nullptr;
            snap->weight_norms[b * n_freq + f] =
                charts_fast_slow::compute_beam_channel_weight_norm(
                    dir, _h_wavenumbers[f], ant_pos_xyz.data(), norm_taper.data(), cal_ptr, klt_ptr,
                    _spatial_max_wng_linear, n_elem);
        }
    }

    charts_fast_slow::FastSlowBridge::instance().publish_beam_weight_norms(
        _rest_prefix, _freq_start_hz, _num_local_freq, snap);
}

void cudaDirectBeamTrackerCommand::update_weights_if_needed(const DirectBeamTrackerConfig& in_cfg,
                                                            cudaStream_t stream,
                                                            double frame_timestamp_utc,
                                                            bool* out_has_motion,
                                                            bool force_update) {
    std::shared_ptr<TrackerGroup> group;
    {
        std::lock_guard<std::mutex> reg_lock(_registry_mutex);
        auto it = _tracker_groups.find(_rest_prefix);
        if (it != _tracker_groups.end()) {
            group = it->second;
        }
    }

    DirectBeamTrackerConfig cfg = in_cfg;
    bool needs_update = false;
    bool mask_changed = false;

    {
        std::unique_lock<std::mutex> lk(group ? group->group_mutex : _registry_mutex);
        DirectBeamTrackerConfig& grp_cfg = group ? group->config : _default_shared_config;

        const std::size_t active_beams =
            std::min(grp_cfg.num_active_beams, static_cast<std::size_t>(_max_beams));
        bool has_celestial = false;
        for (std::size_t b = 0; b < active_beams; ++b) {
            if (grp_cfg.targets[b].celestial.is_set) {
                has_celestial = true;
                break;
            }
        }

        if (has_celestial) {
            double unix_s = (frame_timestamp_utc > 0.0)
                                ? frame_timestamp_utc
                                : std::chrono::duration_cast<std::chrono::duration<double>>(
                                      std::chrono::system_clock::now().time_since_epoch())
                                      .count();
            const double frame_duration_s =
                static_cast<double>(_samples_per_data_set) * charts::constants::fpga_time_resolution_s;
            const double unix_s_end = unix_s + frame_duration_s;

            const double lst_start =
                charts::constants::lst_hours_from_unix(unix_s, grp_cfg.site.lon_deg);
            const double lst_end =
                charts::constants::lst_hours_from_unix(unix_s_end, grp_cfg.site.lon_deg);

            for (std::size_t b = 0; b < active_beams; ++b) {
                if (grp_cfg.targets[b].celestial.is_set) {
                    DirectDirection3D dir_start, dir_end;
                    compute_celestial_direction(grp_cfg.targets[b].celestial.ra_deg,
                                                grp_cfg.targets[b].celestial.dec_deg, lst_start,
                                                grp_cfg.site.lat_deg, dir_start);
                    compute_celestial_direction(grp_cfg.targets[b].celestial.ra_deg,
                                                grp_cfg.targets[b].celestial.dec_deg, lst_end,
                                                grp_cfg.site.lat_deg, dir_end);

                    if (std::abs(dir_start.x - grp_cfg.targets[b].direction.x) > 1.0e-6f
                        || std::abs(dir_start.y - grp_cfg.targets[b].direction.y) > 1.0e-6f
                        || std::abs(dir_end.x - grp_cfg.targets[b].direction_end.x) > 1.0e-6f
                        || std::abs(dir_end.y - grp_cfg.targets[b].direction_end.y) > 1.0e-6f) {
                        grp_cfg.targets[b].direction = dir_start;
                        grp_cfg.targets[b].direction_end = dir_end;
                        grp_cfg.config_generation++;
                    }
                }
            }
        }

        // Evaluate whether inter-frame beam motion induces a significant aperture phase drift.
        // Sidereal tracking over 51.2 ms drifts < 4e-4 rad even on a 256-ant (9.6 m) array, so
        // evaluating stationary midpoint weights unlocks Tensor Core WMMA with >99.99999% coherence
        // while fast LEO/TLE trajectories automatically retain per-sample phase interpolation.
        double max_aperture_phase_drift_rad = 0.0;
        {
            float min_x = 1e30f, max_x = -1e30f;
            float min_y = 1e30f, max_y = -1e30f;
            float min_z = 1e30f, max_z = -1e30f;
            const std::size_t n_e = std::min(grp_cfg.total_elements(), MAX_DIRECT_ANTENNAS);
            for (std::size_t r = 0; r < n_e; ++r) {
                if (grp_cfg.antenna_mask[r] == 0) continue;
                min_x = std::min(min_x, grp_cfg.antenna_positions[r].x);
                max_x = std::max(max_x, grp_cfg.antenna_positions[r].x);
                min_y = std::min(min_y, grp_cfg.antenna_positions[r].y);
                max_y = std::max(max_y, grp_cfg.antenna_positions[r].y);
                min_z = std::min(min_z, grp_cfg.antenna_positions[r].z);
                max_z = std::max(max_z, grp_cfg.antenna_positions[r].z);
            }
            const double aperture_m =
                (max_x >= min_x)
                    ? std::sqrt(double(max_x - min_x) * double(max_x - min_x)
                                + double(max_y - min_y) * double(max_y - min_y)
                                + double(max_z - min_z) * double(max_z - min_z))
                    : 0.0;
            const double k_band_max = charts::constants::two_pi
                                      * charts::constants::charts_frequency_end_hz
                                      / charts::constants::speed_of_light_m_per_s;
            const double k_local_max =
                !_h_wavenumbers.empty()
                    ? std::max(_h_wavenumbers.front(), _h_wavenumbers.back())
                    : k_band_max;
            const double k_max = std::max(k_local_max, k_band_max);
            double max_dvec = 0.0;
            for (std::size_t b = 0; b < active_beams; ++b) {
                const auto& d0 = grp_cfg.targets[b].direction;
                const auto& d1 = grp_cfg.targets[b].direction_end;
                const double dv = std::sqrt(double(d1.x - d0.x) * (d1.x - d0.x)
                                            + double(d1.y - d0.y) * (d1.y - d0.y)
                                            + double(d1.z - d0.z) * (d1.z - d0.z));
                max_dvec = std::max(max_dvec, dv);
            }
            max_aperture_phase_drift_rad = k_max * aperture_m * max_dvec;
        }
        const bool motion_above_threshold =
            (max_aperture_phase_drift_rad > static_cast<double>(_subframe_interp_phase_threshold_rad));
        if (out_has_motion != nullptr) {
            bool moving = false;
            if (motion_above_threshold) {
                for (std::size_t b = 0; b < active_beams; ++b) {
                    const auto& d0 = grp_cfg.targets[b].direction;
                    const auto& d1 = grp_cfg.targets[b].direction_end;
                    if (std::abs(d1.x - d0.x) > 1.0e-7f || std::abs(d1.y - d0.y) > 1.0e-7f
                        || std::abs(d1.z - d0.z) > 1.0e-7f) {
                        moving = true;
                        break;
                    }
                }
            }
            *out_has_motion = moving;
        }

        if (force_update || _applied_config_generation != grp_cfg.config_generation) {
            needs_update = true;
            mask_changed = (_applied_mask_generation != grp_cfg.mask_generation);
            _applied_config_generation = grp_cfg.config_generation;
            _applied_mask_generation = grp_cfg.mask_generation;
            cfg = grp_cfg;
            if (!motion_above_threshold) {
                // Center stationary frame weights on exact midpoint direction for sub-0.01 deg accuracy
                for (std::size_t b = 0; b < active_beams; ++b) {
                    const auto& d0 = cfg.targets[b].direction;
                    const auto& d1 = cfg.targets[b].direction_end;
                    const float lx = 0.5f * (d0.x + d1.x);
                    const float my = 0.5f * (d0.y + d1.y);
                    const float tsq = lx * lx + my * my;
                    const float nz = (tsq <= 1.0f) ? std::sqrt(1.0f - tsq) : 0.0f;
                    cfg.targets[b].direction = DirectDirection3D{lx, my, nz};
                    cfg.targets[b].direction_end = DirectDirection3D{lx, my, nz};
                }
            }
        }
    }

    if (!needs_update)
        return;

    if (!_h_base_correctors.empty() &&
        (cfg.mask_generation != _applied_gains_taper_mask_gen || _gains_reloaded)) {
        apply_per_channel_weight_normalization(cfg, stream);
        _gains_reloaded = false;
    }

    publish_tracked_beams_if_needed(cfg);
    publish_beam_weight_norms_if_needed(cfg,
                                        std::min(cfg.num_active_beams,
                                                 static_cast<std::size_t>(_max_beams)),
                                        (_d_calibration_gains != nullptr)
                                            ? cfg.effective_beam_calibration_mask()
                                            : 0ULL);

    const std::size_t active_beams =
        std::min(cfg.num_active_beams, static_cast<std::size_t>(_max_beams));
    const std::uint64_t beam_cal_mask =
        (_d_calibration_gains != nullptr) ? cfg.effective_beam_calibration_mask() : 0ULL;
    const bool cal_changed = (_applied_beam_calibration_mask != beam_cal_mask)
                             || (_applied_grid_apply_cal != cfg.apply_calibration_gains);
    _applied_beam_calibration_mask = beam_cal_mask;
    _applied_grid_apply_cal = cfg.apply_calibration_gains;

    // Only copy antenna taper weights to device when the mask / taper generation actually changed
    if (mask_changed) {
        CHECK_CUDA_ERROR_NON_OO(cudaMemcpyAsync(_d_norm_taper, cfg.normalized_taper_weights.data(),
                                                _num_elements * sizeof(float),
                                                cudaMemcpyHostToDevice, stream));
    }
    const bool grid_has_cal = (cfg.apply_calibration_gains && _d_calibration_gains != nullptr);
    if ((mask_changed || cal_changed) && _grid_mode_enabled && _d_grid_weights != nullptr) {
        const float2* grid_cal_ptr = grid_has_cal ? _d_calibration_gains : nullptr;
        launch_precompute_sky_grid_tapered(
            _d_grid_weights, _d_grid_lms, _d_wavenumbers, _d_antenna_positions, _d_norm_taper,
            grid_cal_ptr, _num_grid_points, _num_local_freq, _num_elements, stream);
    }

    if (_grid_mode_enabled && !_h_grid_lms.empty()) {
        const std::size_t beam_stride = static_cast<std::size_t>(_num_local_freq) * _num_elements;
        _h_directions_scratch.resize(active_beams);
        for (std::size_t b = 0; b < active_beams; ++b) {
            int g_idx = cfg.targets[b].grid_index;
            if (g_idx < 0 || g_idx >= static_cast<int>(_num_grid_points)) {
                g_idx = lookup_nearest_sky_grid_o1(cfg.targets[b].direction.x,
                                                   cfg.targets[b].direction.y, _sky_grid_index);
            }
            const bool beam_wants_cal = (b >= 64) || (((beam_cal_mask >> b) & 1ULL) != 0ULL);
            if (!grid_has_cal || beam_wants_cal) {
                CHECK_CUDA_ERROR_NON_OO(cudaMemcpyAsync(
                    _d_weights + b * beam_stride, _d_grid_weights + g_idx * beam_stride,
                    beam_stride * sizeof(float2), cudaMemcpyDeviceToDevice, stream));
            } else {
                const float2 lm = _h_grid_lms[static_cast<std::size_t>(g_idx)];
                const float tsq = lm.x * lm.x + lm.y * lm.y;
                const float nz = (tsq <= 1.0f) ? std::sqrt(1.0f - tsq) : 0.0f;
                _h_directions_scratch[b] = DirectDirection3D{lm.x, lm.y, nz};
                CHECK_CUDA_ERROR_NON_OO(cudaMemcpyAsync(
                    _d_directions + b, &_h_directions_scratch[b], sizeof(DirectDirection3D),
                    cudaMemcpyHostToDevice, stream));
                launch_generate_steering_weights_tapered(
                    _d_weights + b * beam_stride, nullptr, _d_directions + b, nullptr,
                    _d_wavenumbers, _d_antenna_positions, _d_norm_taper, nullptr, 1,
                    _num_local_freq, _num_elements, 0, false, 0.0f, stream, 0ULL);
            }
        }
    } else if (active_beams > 0) {
        std::vector<DirectDirection3D> h_dirs(active_beams);
        std::vector<DirectDirection3D> h_dirs_end(active_beams);
        for (std::size_t b = 0; b < active_beams; ++b) {
            h_dirs[b] = cfg.targets[b].direction;
            h_dirs_end[b] = cfg.targets[b].direction_end;
        }

        CHECK_CUDA_ERROR_NON_OO(cudaMemcpyAsync(_d_directions, h_dirs.data(),
                                                active_beams * sizeof(DirectDirection3D),
                                                cudaMemcpyHostToDevice, stream));
        CHECK_CUDA_ERROR_NON_OO(cudaMemcpyAsync(_d_directions_end, h_dirs_end.data(),
                                                active_beams * sizeof(DirectDirection3D),
                                                cudaMemcpyHostToDevice, stream));

        launch_generate_steering_weights_tapered(
            _d_weights, _d_step_weights, _d_directions, _d_directions_end, _d_wavenumbers,
            _d_antenna_positions, _d_norm_taper, _d_calibration_gains, active_beams,
            _num_local_freq, _num_elements, static_cast<std::size_t>(_samples_per_data_set),
            cfg.enable_weight_bislc, cfg.bislc_diagonal_loading, stream, beam_cal_mask);

        if (_enable_klt_spatial_filter && _spatial_has_active_channels
            && _d_spatial_operators != nullptr && _d_spatial_active != nullptr) {
            // KLT uses plain 1/g correctors (no phase_only/matched amplitude modification,
            // no inverse-SEFD weighting) so KLT nulls are not destroyed. Respect
            // cfg.apply_calibration_gains and effective_beam_calibration_mask().
            const std::uint64_t klt_beam_cal_mask =
                (_d_klt_correctors != nullptr && cfg.apply_calibration_gains)
                    ? cfg.effective_beam_calibration_mask()
                    : 0ULL;
            launch_apply_klt_spatial_filter_weights(
                _d_weights, _d_directions, _d_wavenumbers, _d_antenna_positions, _d_norm_taper,
                _d_klt_correctors, _d_spatial_operators, _d_spatial_active, active_beams,
                static_cast<std::size_t>(_num_local_freq),
                static_cast<std::size_t>(_num_elements), _spatial_max_wng_linear, stream,
                klt_beam_cal_mask);
        }
    }
}

cudaEvent_t cudaDirectBeamTrackerCommand::execute(cudaPipelineState& /*pipestate*/,
                                                  const std::vector<cudaEvent_t>&) {
    pre_execute();
    _last_frame_copied_power = false;

    std::shared_ptr<TrackerGroup> group;
    {
        std::lock_guard<std::mutex> reg_lock(_registry_mutex);
        auto it = _tracker_groups.find(_rest_prefix);
        if (it != _tracker_groups.end()) {
            group = it->second;
        }
    }

    DirectBeamTrackerConfig current_config;
    std::string group_gains_file = _gains_file;
    std::string group_sefd_file = _sefd_weights_file;
    charts_mvdr::GainWeightMode group_gain_weight_mode = _gain_weight_mode;
    float group_min_gain_amp = _min_gain_amp;
    std::uint64_t group_gains_gen = _applied_gains_generation;
    if (group) {
        std::lock_guard<std::mutex> glock(group->group_mutex);
        current_config = group->config;
        if (!group->gains_file.empty()) {
            group_gains_file = group->gains_file;
        }
        if (!group->sefd_weights_file.empty() || _applied_gains_generation != group->gains_generation) {
            group_sefd_file = group->sefd_weights_file;
        }
        if (group->gain_params_initialized) {
            group_gain_weight_mode = group->gain_weight_mode;
            group_min_gain_amp = group->min_gain_amp;
        }
        group_gains_gen = group->gains_generation;
    } else {
        current_config = get_shared_config();
    }

    const std::size_t active_beams =
        std::min(current_config.num_active_beams, static_cast<std::size_t>(_max_beams));

    if (active_beams == 0) {
        return record_end_event();
    }

    const std::size_t input_bytes =
        static_cast<std::size_t>(_num_elements) * static_cast<std::size_t>(_num_local_freq)
        * static_cast<std::size_t>(_samples_per_data_set) * sizeof(int4x2_t);
    void* input_memory =
        device.get_gpu_memory_array(_gpu_mem_voltage, gpu_frame_id, _gpu_buffer_depth, input_bytes);

    const std::size_t output_elems =
        static_cast<std::size_t>(_num_local_freq)
        * static_cast<std::size_t>(_samples_per_data_set)
        * static_cast<std::size_t>(_max_beams) * static_cast<std::size_t>(_num_pols);
    const std::size_t output_bytes =
        _compute_power_inline_only ? 0 : output_elems * output_format_sample_bytes(_output_format);
    void* output_memory =
        _compute_power_inline_only
            ? nullptr
            : device.get_gpu_memory_array(_gpu_mem_formed_beams, gpu_frame_id, _gpu_buffer_depth,
                                          output_bytes);
    if (!input_memory || (!_compute_power_inline_only && !output_memory)) {
        return record_end_event();
    }
    const bool direct_fused_formatted =
        (_beamformer_mode == DirectBeamformerMode::DIRECT
         && _output_format != DirectOutputFormat::COMPLEX64 && !_compute_power_inline_only);
    float2* beamformer_out_ptr =
        (_compute_power_inline_only || direct_fused_formatted)
            ? nullptr
            : (_output_format != DirectOutputFormat::COMPLEX64
                   ? _d_voltages_fp32
                   : reinterpret_cast<float2*>(output_memory));

    // Metadata & Safe Fallback Timestamp Computation
    std::int64_t current_frame = static_cast<std::int64_t>(_frame_counter++);
    double frame_timestamp_utc = 0.0;

    std::shared_ptr<metadataObject> meta =
        device.get_gpu_memory_array_metadata(_gpu_mem_voltage, gpu_frame_id);
    if (meta && !_compute_power_inline_only) {
        device.claim_gpu_memory_array_metadata(_gpu_mem_formed_beams, gpu_frame_id, meta);
    }
    auto charts_meta = meta ? std::dynamic_pointer_cast<chartsMetadata>(meta) : nullptr;
    if (charts_meta) {
        if (charts_meta->has_coarse_freq()) {
            const auto cf = charts_meta->get_coarse_freq();
            if (!cf.empty()) {
                _gains_first_channel = cf.front();
                _freq_start_hz = charts::constants::charts_frequency_start_hz
                                 + static_cast<double>(cf.front()) * _freq_step_hz;
            }
        }
        if (charts_meta->has_frame_counter()) {
                current_frame = charts_meta->get_frame_counter();
            } else if (charts_meta->has_fpga_seq_num()) {
                current_frame = charts_meta->get_fpga_seq_num() / _samples_per_data_set;
            }
            if (charts_meta->has_time0_fpga() && charts_meta->has_fpga_seq_num()) {
                const std::int64_t t0_raw = charts_meta->get_time0_fpga();
                if (t0_raw > 1000000000000LL) {
                    frame_timestamp_utc = static_cast<double>(t0_raw) * 1.0e-6;
                } else if (!charts_meta->has_first_packet_recv_time()) {
                    frame_timestamp_utc =
                        static_cast<double>(t0_raw)
                        + static_cast<double>(charts_meta->get_fpga_seq_num()) * _sample_period_s;
                }
            }
            if (frame_timestamp_utc <= 0.0 && charts_meta->has_first_packet_recv_time()) {
                timeval tv = charts_meta->get_first_packet_recv_time();
                double t_pkt = static_cast<double>(tv.tv_sec) + static_cast<double>(tv.tv_usec) * 1e-6;
                if (_initial_utc_start_time <= 0.0) _initial_utc_start_time = t_pkt;
                frame_timestamp_utc = t_pkt;
            }
        }

    if (_initial_utc_start_time <= 0.0) {
        using namespace std::chrono;
        _initial_utc_start_time =
            duration_cast<duration<double>>(system_clock::now().time_since_epoch()).count();
    }

    if (frame_timestamp_utc <= 0.0) {
        frame_timestamp_utc = _initial_utc_start_time
                              + static_cast<double>(current_frame)
                                    * static_cast<double>(_samples_per_data_set) * _sample_period_s;
    }

    _last_frame_id.store(static_cast<std::uint64_t>(current_frame), std::memory_order_relaxed);
    _last_timestamp_utc.store(frame_timestamp_utc, std::memory_order_relaxed);

    record_start_event();

    cudaStream_t stream = device.getStream(cuda_stream_id);
    bool subband_reloaded = false;
    if (_loaded_freq_start_hz < 0.0 || std::abs(_freq_start_hz - _loaded_freq_start_hz) > 1.0) {
        upload_wavenumbers(stream);
        subband_reloaded = true;
    }
    if (!group_gains_file.empty()
        && (_applied_gains_generation != group_gains_gen
            || _loaded_gains_first_channel != _gains_first_channel
            || _sefd_weights_file != group_sefd_file
            || _gain_weight_mode != group_gain_weight_mode
            || _min_gain_amp != group_min_gain_amp)) {
        _gains_file = group_gains_file;
        _sefd_weights_file = group_sefd_file;
        _gain_weight_mode = group_gain_weight_mode;
        _min_gain_amp = group_min_gain_amp;
        upload_calibration_gains(current_config, stream, group_gains_gen);
        _applied_gains_generation = group_gains_gen;
        subband_reloaded = true;
    }
    if (subband_reloaded) {
        _applied_config_generation = 0;
        _applied_mask_generation = 0;
        invalidate_cuda_graphs();
    }
    bool has_subframe_motion = false;
    const bool spatial_updated = poll_and_upload_spatial_filter(stream);
    update_weights_if_needed(current_config, stream, frame_timestamp_utc, &has_subframe_motion,
                             spatial_updated);

    DirectInputFormat input_format =
        _int4x2_real_high_nibble ? DirectInputFormat::INT4X2_SWAPPED : DirectInputFormat::INT4X2;
    if (charts_meta && charts_meta->type == kotekan::int4x2_swapped_withoffset) {
        input_format = DirectInputFormat::INT4X2_SWAPPED_WITHOFFSET;
    } else if (auto ch_meta = std::dynamic_pointer_cast<chordMetadata>(meta)) {
        if (ch_meta->type == kotekan::int4x2_swapped_withoffset) {
            input_format = DirectInputFormat::INT4X2_SWAPPED_WITHOFFSET;
        }
    }

    const bool use_interp =
        current_config.enable_subframe_interpolation && !_grid_mode_enabled && has_subframe_motion;
    const float2* step_weights_ptr = use_interp ? _d_step_weights : nullptr;

    // Invalidate CUDA graphs if either active beam count or interpolation mode changed
    if (_last_graph_beams != active_beams || _last_graph_interp != use_interp) {
        invalidate_cuda_graphs();
        _last_graph_beams = active_beams;
        _last_graph_interp = use_interp;
    }

    const std::uint8_t* d_mask_ptr = nullptr;
    if (!_gpu_mem_rfi_mask.empty()) {
        const std::size_t n_chunks =
            (_samples_per_data_set + _time_chunk_size - 1) / _time_chunk_size;
        const std::size_t mask_bytes =
            n_chunks * static_cast<std::size_t>(_num_local_freq) * sizeof(std::uint8_t);
        void* mask_mem = device.get_gpu_memory_array(_gpu_mem_rfi_mask, gpu_frame_id,
                                                     _gpu_buffer_depth, mask_bytes);
        if (mask_mem) {
            d_mask_ptr = reinterpret_cast<const std::uint8_t*>(mask_mem);
        }
    }

    auto launch_beamformer_pass = [&]() {
        if (_beamformer_mode == DirectBeamformerMode::FFT_2D_ALLSKY) {
            const float2* cal_ptr =
                current_config.apply_calibration_gains ? _d_calibration_gains : nullptr;
            launch_factorized_2d_fft_beamformer(
                reinterpret_cast<const int4x2_t*>(input_memory),
                beamformer_out_ptr,
                _d_beam_power, cal_ptr, _d_norm_taper, d_mask_ptr,
                static_cast<std::size_t>(_samples_per_data_set),
                static_cast<std::size_t>(_num_local_freq), _fft_2d_size,
                static_cast<std::size_t>(_max_beams), _time_chunk_size,
                (_antenna_order != "ascending"), stream, input_format);
            if (_output_format != DirectOutputFormat::COMPLEX64 && !_compute_power_inline_only) {
                launch_convert_complex64_to_output_format(_d_voltages_fp32, output_memory,
                                                          output_elems, _output_format,
                                                          _output_scale, stream);
            }
        } else if (_compute_power_inline_only) {
            launch_direct_beamformer_power_only(
                reinterpret_cast<const int4x2_t*>(input_memory), _d_weights, step_weights_ptr,
                _d_beam_power, static_cast<std::size_t>(_samples_per_data_set),
                static_cast<std::size_t>(_num_local_freq), static_cast<std::size_t>(_num_antennas),
                active_beams, static_cast<std::size_t>(_max_beams), _time_chunk_size, _time_unroll,
                _beam_tile_size, stream, static_cast<std::size_t>(_num_pols), _pol_layout,
                input_format, d_mask_ptr);
        } else {
            launch_direct_beamformer_formatted(
                reinterpret_cast<const int4x2_t*>(input_memory), _d_weights, step_weights_ptr,
                direct_fused_formatted ? output_memory : static_cast<void*>(beamformer_out_ptr),
                static_cast<std::size_t>(_samples_per_data_set),
                static_cast<std::size_t>(_num_local_freq),
                static_cast<std::size_t>(_num_antennas), active_beams,
                static_cast<std::size_t>(_max_beams), _time_chunk_size, _time_unroll,
                _beam_tile_size, stream, static_cast<std::size_t>(_num_pols), _pol_layout,
                input_format, _enable_tensor_core, _output_format, _output_scale, d_mask_ptr);
        }
    };

    if (_enable_cuda_graph) {
        const std::size_t slot = static_cast<std::size_t>(gpu_frame_id) % _cuda_graph_execs.size();
        if (_cuda_graph_execs[slot] == nullptr) {
            if (_cuda_graphs[slot] != nullptr) {
                cudaGraphDestroy(_cuda_graphs[slot]);
                _cuda_graphs[slot] = nullptr;
            }
            CHECK_CUDA_ERROR_NON_OO(
                cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
            launch_beamformer_pass();
            CHECK_CUDA_ERROR_NON_OO(cudaStreamEndCapture(stream, &_cuda_graphs[slot]));
            CHECK_CUDA_ERROR_NON_OO(cudaGraphInstantiate(&_cuda_graph_execs[slot],
                                                         _cuda_graphs[slot], nullptr, nullptr, 0));
        }
        CHECK_CUDA_ERROR_NON_OO(cudaGraphLaunch(_cuda_graph_execs[slot], stream));
    } else {
        launch_beamformer_pass();
    }

    if (_tracker_active_beams) {
        _tracker_active_beams->add_sample(static_cast<double>(active_beams));
    }
    if (_tracker_vram_mb) {
        const double vram_mb = static_cast<double>(input_bytes + output_bytes) / (1024.0 * 1024.0);
        _tracker_vram_mb->add_sample(vram_mb);
    }

    // Launch reduction kernel (unless already reduced inline) & copy to pinned host buffer
    if (_d_beam_power && _h_beam_power) {
        if (!_compute_power_inline_only
            && _beamformer_mode != DirectBeamformerMode::FFT_2D_ALLSKY) {
            launch_reduce_beam_power_formatted(
                direct_fused_formatted ? output_memory : static_cast<const void*>(beamformer_out_ptr),
                _d_beam_power, static_cast<std::size_t>(_samples_per_data_set),
                static_cast<std::size_t>(_num_local_freq), active_beams,
                static_cast<std::size_t>(_max_beams), stream,
                static_cast<std::size_t>(_num_pols), d_mask_ptr, _time_chunk_size,
                _output_format, _output_scale);
        }

        CHECK_CUDA_ERROR_NON_OO(cudaMemcpyAsync(_h_beam_power, _d_beam_power,
                                                static_cast<std::size_t>(_max_beams)
                                                    * static_cast<std::size_t>(_num_local_freq)
                                                    * sizeof(float),
                                                cudaMemcpyDeviceToHost, stream));
        _last_frame_copied_power = true;
    }

    if (!_gpu_mem_beam_power.empty()) {
        const std::size_t power_bytes = static_cast<std::size_t>(_max_beams)
                                        * static_cast<std::size_t>(_num_local_freq) * sizeof(float);
        void* power_memory = device.get_gpu_memory_array(_gpu_mem_beam_power, gpu_frame_id,
                                                         _gpu_buffer_depth, power_bytes);
        if (power_memory) {
            CHECK_CUDA_ERROR_NON_OO(cudaMemcpyAsync(power_memory, _d_beam_power, power_bytes,
                                                    cudaMemcpyDeviceToDevice, stream));
            std::shared_ptr<metadataObject> meta =
                device.get_gpu_memory_array_metadata(_gpu_mem_voltage, gpu_frame_id);
            if (meta) {
                device.claim_gpu_memory_array_metadata(_gpu_mem_beam_power, gpu_frame_id, meta);
            }
        }
    }

    if (!_gpu_mem_beam_filterbank.empty() && !_compute_power_inline_only) {
        const std::size_t n_bins =
            static_cast<std::size_t>(_samples_per_data_set) / _filterbank_presum_samples;
        const std::size_t fb_bytes = n_bins * static_cast<std::size_t>(_num_local_freq)
                                     * static_cast<std::size_t>(_max_beams) * sizeof(float);
        void* fb_memory = device.get_gpu_memory_array(_gpu_mem_beam_filterbank, gpu_frame_id,
                                                      _gpu_buffer_depth, fb_bytes);
        if (fb_memory) {
            launch_reduce_beam_filterbank_formatted(
                direct_fused_formatted ? output_memory : static_cast<const void*>(beamformer_out_ptr),
                reinterpret_cast<float*>(fb_memory),
                static_cast<std::size_t>(_samples_per_data_set),
                static_cast<std::size_t>(_num_local_freq), active_beams,
                static_cast<std::size_t>(_max_beams), _filterbank_presum_samples, stream,
                static_cast<std::size_t>(_num_pols), d_mask_ptr, _time_chunk_size,
                _output_format, _output_scale);
            std::shared_ptr<metadataObject> meta =
                device.get_gpu_memory_array_metadata(_gpu_mem_voltage, gpu_frame_id);
            if (meta) {
                device.claim_gpu_memory_array_metadata(_gpu_mem_beam_filterbank, gpu_frame_id,
                                                       meta);
            }
        }
    }

    return record_end_event();
}

void cudaDirectBeamTrackerCommand::finalize_frame() {
    cudaCommand::finalize_frame();
    if (_last_frame_copied_power && _h_beam_power) {
        const std::size_t n_floats =
            static_cast<std::size_t>(_max_beams) * static_cast<std::size_t>(_num_local_freq);
        std::lock_guard<std::mutex> blk(_beam_power_mutex);
        _last_beam_power.assign(_h_beam_power, _h_beam_power + n_floats);
    }
    const double exec_s = get_last_gpu_execution_time();
    const double frame_s = static_cast<double>(_samples_per_data_set) * _sample_period_s;
    if (_tracker_kernel_time && exec_s > 0.0) {
        _tracker_kernel_time->add_sample(exec_s * 1e3);
    }
    if (_tracker_realtime_budget && exec_s > 0.0) {
        const double frame_ms = frame_s * 1e3;
        if (frame_ms > 0.0) {
            _tracker_realtime_budget->add_sample((exec_s * 1e3 / frame_ms) * 100.0);
        }
    }

    if (_rest_prefix == "/direct_tracker") {
        auto& pm = charts_prom::DirectTrackerPromMetrics::instance();
        const int sb =
            charts_prom::resolve_subband_index(_freq_start_hz, _num_local_freq, _freq_step_hz);
        const std::string sb_lbl = std::to_string(sb);
        pm.frames_processed_total.labels({sb_lbl}).inc();

        const std::size_t sb_slot = static_cast<std::size_t>(sb) % pm.last_subband_refresh_ms.size();
        if (charts_prom::should_refresh_now(pm.last_subband_refresh_ms[sb_slot], 1000)) {
            pm.kernel_exec_seconds.labels({sb_lbl}).set(exec_s);
            pm.realtime_budget_ratio.labels({sb_lbl})
                .set((frame_s > 0.0) ? (exec_s / frame_s) : 0.0);
        }

        if (charts_prom::should_refresh_now(pm.last_group_refresh_ms, 1000)) {
            std::shared_ptr<TrackerGroup> group;
            {
                std::lock_guard<std::mutex> reg_lock(_registry_mutex);
                auto it = _tracker_groups.find(_rest_prefix);
                if (it != _tracker_groups.end()) {
                    group = it->second;
                }
            }
            if (group) {
                DirectBeamTrackerConfig snap_cfg;
                std::uint64_t snap_gains_gen = 1;
                double snap_gains_ts = 0.0;
                {
                    std::lock_guard<std::mutex> glock(group->group_mutex);
                    snap_cfg = group->config;
                    snap_gains_gen = group->gains_generation;
                    snap_gains_ts = group->gains_reload_timestamp_s;
                }
                double ts_utc = _last_timestamp_utc.load(std::memory_order_relaxed);
                if (ts_utc <= 0.0) {
                    using namespace std::chrono;
                    ts_utc =
                        duration_cast<duration<double>>(system_clock::now().time_since_epoch())
                            .count();
                }
                charts_prom::publish_direct_tracker_group_metrics(snap_cfg, ts_utc, snap_gains_gen,
                                                                  snap_gains_ts);
            }
        }
    }
}

} // namespace kotekan
