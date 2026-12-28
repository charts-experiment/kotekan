#include "cudaRfiMitigationCommand.hpp"

#include "chartsConstants.hpp"
#include "chartsFastSlowBridge.hpp"
#include "chartsMetadata.hpp"
#include "chartsPrometheusMetrics.hpp"
#include "chordMetadata.hpp"
#include "cudaAntennaMaskCommand.hpp"
#include "cudaDirectBeamTrackerCommand.hpp"
#include "cudaUtils.hpp"
#include "gpuCommand.hpp"
#include "kotekanLogging.hpp"
#include "restServer.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fmt/format.h>
#include <map>

using kotekan::bufferContainer;
using kotekan::Config;
using kotekan::connectionInstance;
using kotekan::cudaRfiMitigationCommand;
using kotekan::HTTP_RESPONSE;
using kotekan::restServer;

REGISTER_CUDA_COMMAND(cudaRfiMitigationCommand);

namespace kotekan {

std::mutex cudaRfiMitigationCommand::_global_mutex;
RfiMitigationConfig cudaRfiMitigationCommand::_shared_config;
std::uint64_t cudaRfiMitigationCommand::_config_generation = 1;
std::uint64_t cudaRfiMitigationCommand::_ema_reset_generation = 1;
std::vector<std::pair<double, double>> cudaRfiMitigationCommand::_solar_exempt_ranges_mhz;
std::uint64_t cudaRfiMitigationCommand::_solar_exempt_generation = 1;
std::vector<cudaRfiMitigationCommand*> cudaRfiMitigationCommand::_instances;
bool cudaRfiMitigationCommand::_endpoints_registered = false;

cudaRfiMitigationCommand::cudaRfiMitigationCommand(Config& config, const std::string& unique_name,
                                                   bufferContainer& host_buffers,
                                                   cudaDeviceInterface& device, int inst) :
    cudaCommand(config, unique_name, host_buffers, device, inst, no_cuda_command_state,
                "cudaRfiMitigationCommand") {

    _num_elements = config.get_default<int32_t>(unique_name, "num_elements", 64);
    _num_local_freq = config.get_default<int32_t>(unique_name, "num_local_freq", 336);
    _samples_per_data_set = config.get_default<int32_t>(unique_name, "samples_per_data_set", 15360);
    _buffer_depth = config.get_default<int32_t>(unique_name, "buffer_depth", 3);

    _gpu_mem_voltage = config.get_default<std::string>(unique_name, "gpu_mem_voltage", "voltage_0");
    _gpu_mem_rfi_mask = config.get_default<std::string>(unique_name, "gpu_mem_rfi_mask", "");
    _gpu_mem_valid_counts =
        config.get_default<std::string>(unique_name, "gpu_mem_valid_counts", "");
    _antenna_order = config.get_default<std::string>(unique_name, "antenna_order", "descending");
    _int4x2_real_high_nibble =
        config.get_default<bool>(unique_name, "int4x2_real_high_nibble", false);

    const bool is_subband_1 = (_gpu_mem_voltage.find("_1") != std::string::npos);
    const double default_f0 =
        is_subband_1 ? (charts::constants::charts_frequency_start_hz
                        + 336.0 * charts::constants::charts_channel_width_hz)
                     : charts::constants::charts_frequency_start_hz;
    _freq_start_hz = config.get_default<double>(unique_name, "freq_start_hz", default_f0);
    _freq_step_hz = config.get_default<double>(unique_name, "freq_step_hz",
                                               charts::constants::charts_channel_width_hz);

    const bool desc = (_antenna_order == "descending");
    auto active_ants = config.get_default<std::vector<int>>(unique_name, "active_antennas", {});
    if (!active_ants.empty()) {
        for (int phys : active_ants) {
            if (phys >= 0 && phys < _num_elements) {
                int raw = desc ? ((_num_elements - 1) - phys) : phys;
                _configured_active_raw.push_back(raw);
            }
        }
    } else {
        for (int r = 0; r < _num_elements; ++r) {
            _configured_active_raw.push_back(r);
        }
    }
    _current_active_raw = _configured_active_raw;

    _excision_exempt_freq_ids = config.get_default<std::vector<int>>(
        unique_name, "rfi_first_stage_excision_exempt_freq_ids", {});
    if (_excision_exempt_freq_ids.empty()) {
        _excision_exempt_freq_ids = config.get_default<std::vector<int>>(
            unique_name, "rfi_excision_exempt_freq_ids", {});
    }
    auto exempt_chans = config.get_default<std::vector<int>>(
        unique_name, "rfi_excision_exempt_local_freqs", {});
    _h_exempt_channels.assign(static_cast<std::size_t>(_num_local_freq), 0);
    for (int ch : exempt_chans) {
        if (ch >= 0 && ch < _num_local_freq) {
            _h_exempt_channels[ch] = 1;
        }
    }
    _h_base_exempt_channels = _h_exempt_channels;

    RfiMitigationConfig init_cfg;
    init_cfg.enabled = config.get_default<bool>(unique_name, "enabled", true);
    init_cfg.blank_voltages_enabled =
        config.get_default<bool>(unique_name, "blank_voltages_enabled", true);
    init_cfg.publish_rfi_mask_when_unblanked =
        config.get_default<bool>(unique_name, "publish_rfi_mask_when_unblanked", false);
    init_cfg.excision_mode = parse_rfi_excision_mode(
        config.get_default<std::string>(unique_name, "excision_mode", "zero_blank"));
    init_cfg.time_chunk_size = static_cast<std::size_t>(
        std::max<int32_t>(16, config.get_default<int32_t>(unique_name, "time_chunk_size", 256)));
    init_cfg.sample_stride = static_cast<std::size_t>(
        std::max<int32_t>(1, config.get_default<int32_t>(unique_name, "sample_stride", 1)));

    init_cfg.enable_sk_check = config.get_default<bool>(unique_name, "enable_sk_check", true);
    init_cfg.sk_sigma_threshold =
        config.get_default<float>(unique_name, "sk_sigma_threshold", 4.5f);

    init_cfg.enable_multidepth_sk =
        config.get_default<bool>(unique_name, "enable_multidepth_sk", true);
    init_cfg.multidepth_sk_sigma_threshold =
        config.get_default<float>(unique_name, "multidepth_sk_sigma_threshold", 5.0f);

    init_cfg.enable_time_burst_check =
        config.get_default<bool>(unique_name, "enable_time_burst_check", true);
    init_cfg.burst_sigma_threshold =
        config.get_default<float>(unique_name, "burst_sigma_threshold", 5.0f);

    init_cfg.enable_array_burst_detector =
        config.get_default<bool>(unique_name, "enable_array_burst_detector", true);
    init_cfg.array_burst_sigma_threshold =
        config.get_default<float>(unique_name, "array_burst_sigma_threshold", 5.0f);
    init_cfg.array_burst_min_occupancy = std::min<float>(
        1.0f, std::max<float>(0.1f, config.get_default<float>(unique_name,
                                                               "array_burst_min_occupancy", 0.90f)));
    init_cfg.array_burst_ema_alpha = std::min<float>(
        1.0f, std::max<float>(1.0e-5f, config.get_default<float>(unique_name,
                                                                 "array_burst_ema_alpha", 0.0017f)));

    init_cfg.enable_freq_mad_check =
        config.get_default<bool>(unique_name, "enable_freq_mad_check", true);
    init_cfg.freq_window_half_width =
        std::max<int>(2, config.get_default<int>(unique_name, "freq_window_half_width", 8));
    init_cfg.mad_sigma_threshold =
        config.get_default<float>(unique_name, "mad_sigma_threshold", 6.0f);

    init_cfg.enable_saturation_check =
        config.get_default<bool>(unique_name, "enable_saturation_check", true);
    init_cfg.saturation_fraction_threshold =
        config.get_default<float>(unique_name, "saturation_fraction_threshold", 0.02f);
    init_cfg.enable_morphology_sir =
        config.get_default<bool>(unique_name, "enable_morphology_sir", true);
    init_cfg.enable_freq_shoulder_check =
        config.get_default<bool>(unique_name, "enable_freq_shoulder_check", true);
    init_cfg.freq_shoulder_half_width = std::max<int>(
        0, std::min<int>(8, config.get_default<int>(unique_name, "freq_shoulder_half_width", 2)));
    init_cfg.shoulder_sigma_threshold =
        std::max<float>(0.5f, config.get_default<float>(unique_name, "shoulder_sigma_threshold", 2.5f));
    init_cfg.edge_channels_to_ignore = std::max<int>(
        0, config.get_default<int>(unique_name, "edge_channels_to_ignore", 0));
    init_cfg.enable_persistent_ema =
        config.get_default<bool>(unique_name, "enable_persistent_ema", true);
    init_cfg.enable_ema_freq_prewhite =
        config.get_default<bool>(unique_name, "enable_ema_freq_prewhite", true);
    init_cfg.ema_alpha = std::min<float>(
        1.0f, std::max<float>(1.0e-4f, config.get_default<float>(unique_name, "ema_alpha", 0.02f)));

    init_cfg.enable_persistence_lock =
        config.get_default<bool>(unique_name, "enable_persistence_lock", true);
    init_cfg.persistence_trigger_frames = static_cast<std::uint16_t>(
        std::max<int>(1, config.get_default<int>(unique_name, "persistence_trigger_frames", 3)));
    init_cfg.persistence_hold_frames = static_cast<std::uint16_t>(
        std::max<int>(0, config.get_default<int>(unique_name, "persistence_hold_frames", 5)));
    init_cfg.persistence_trigger_fraction = std::min<float>(
        1.0f, std::max<float>(0.05f, config.get_default<float>(unique_name,
                                                               "persistence_trigger_fraction", 0.50f)));

    auto notch_flat =
        config.get_default<std::vector<double>>(unique_name, "static_notch_bands_mhz", {});
    for (std::size_t i = 0; i + 1 < notch_flat.size(); i += 2) {
        init_cfg.static_notch_bands_mhz.emplace_back(notch_flat[i], notch_flat[i + 1]);
    }
    auto spatial_flat =
        config.get_default<std::vector<double>>(unique_name, "spatial_managed_bands_mhz", {});
    for (std::size_t i = 0; i + 1 < spatial_flat.size(); i += 2) {
        init_cfg.spatial_managed_bands_mhz.emplace_back(spatial_flat[i], spatial_flat[i + 1]);
    }
    init_cfg.accept_dynamic_spatial_managed =
        config.get_default<bool>(unique_name, "accept_dynamic_spatial_managed", true);

    _num_chunks =
        (static_cast<std::size_t>(_samples_per_data_set) + init_cfg.time_chunk_size - 1)
        / init_cfg.time_chunk_size;
    _last_channel_stats.resize(static_cast<std::size_t>(_num_local_freq));
    _h_static_notch.assign(static_cast<std::size_t>(_num_local_freq), 0);
    _h_spatial_managed.assign(static_cast<std::size_t>(_num_local_freq), 0);
    _h_dynamic_spatial_managed.assign(static_cast<std::size_t>(_num_local_freq), 0);
    _pending_channel_gains.assign(static_cast<std::size_t>(_num_local_freq), 1.0f);
    _exec_channel_gains.assign(static_cast<std::size_t>(_num_local_freq), 1.0f);

    {
        std::lock_guard<std::mutex> lk(_global_mutex);
        _shared_config = init_cfg;
        _config_generation++;
        _instances.push_back(this);
        {
            auto& pm = charts_prom::RfiMitigationPromMetrics::instance();
            const int sb =
                charts_prom::resolve_subband_index(_freq_start_hz, _num_local_freq, _freq_step_hz);
            const std::string sb_lbl = std::to_string(sb);
            pm.enabled.set(init_cfg.enabled ? 1.0 : 0.0);
            pm.flagged_fraction.labels({sb_lbl}).set(0.0);
            pm.flagged_channels.labels({sb_lbl}).set(0.0);
        }

        if (!_endpoints_registered) {
            restServer& rest = restServer::instance();

            rest.register_get_callback("/rfi_mitigation/status", [](connectionInstance& conn) {
                nlohmann::json reply;
                RfiMitigationConfig cfg;
                std::vector<cudaRfiMitigationCommand*> sorted_insts;
                {
                    std::lock_guard<std::mutex> glk(_global_mutex);
                    cfg = _shared_config;
                    std::map<double, cudaRfiMitigationCommand*> freq_map;
                    for (auto* ptr : _instances) {
                        auto it = freq_map.find(ptr->get_freq_start_hz());
                        if (it == freq_map.end()
                            || ptr->get_frame_counter() > it->second->get_frame_counter()) {
                            freq_map[ptr->get_freq_start_hz()] = ptr;
                        }
                    }
                    for (auto& [f0, ptr] : freq_map) {
                        sorted_insts.push_back(ptr);
                    }
                }

                reply["enabled"] = cfg.enabled;
                reply["blank_voltages_enabled"] = cfg.blank_voltages_enabled;
                reply["excision_mode"] = rfi_excision_mode_to_string(cfg.excision_mode);
                reply["time_chunk_size"] = cfg.time_chunk_size;
                reply["sample_stride"] = cfg.sample_stride;
                reply["enable_sk_check"] = cfg.enable_sk_check;
                reply["sk_sigma_threshold"] = cfg.sk_sigma_threshold;
                reply["enable_multidepth_sk"] = cfg.enable_multidepth_sk;
                reply["multidepth_sk_sigma_threshold"] = cfg.multidepth_sk_sigma_threshold;
                reply["enable_time_burst_check"] = cfg.enable_time_burst_check;
                reply["burst_sigma_threshold"] = cfg.burst_sigma_threshold;
                reply["enable_array_burst_detector"] = cfg.enable_array_burst_detector;
                reply["array_burst_sigma_threshold"] = cfg.array_burst_sigma_threshold;
                reply["array_burst_min_occupancy"] = cfg.array_burst_min_occupancy;
                reply["array_burst_ema_alpha"] = cfg.array_burst_ema_alpha;
                reply["enable_freq_mad_check"] = cfg.enable_freq_mad_check;
                reply["freq_window_half_width"] = cfg.freq_window_half_width;
                reply["mad_sigma_threshold"] = cfg.mad_sigma_threshold;
                reply["enable_saturation_check"] = cfg.enable_saturation_check;
                reply["saturation_fraction_threshold"] = cfg.saturation_fraction_threshold;
                reply["enable_morphology_sir"] = cfg.enable_morphology_sir;
                reply["enable_freq_shoulder_check"] = cfg.enable_freq_shoulder_check;
                reply["freq_shoulder_half_width"] = cfg.freq_shoulder_half_width;
                reply["shoulder_sigma_threshold"] = cfg.shoulder_sigma_threshold;
                reply["edge_channels_to_ignore"] = cfg.edge_channels_to_ignore;
                reply["enable_persistent_ema"] = cfg.enable_persistent_ema;
                reply["enable_ema_freq_prewhite"] = cfg.enable_ema_freq_prewhite;
                reply["ema_alpha"] = cfg.ema_alpha;
                reply["enable_persistence_lock"] = cfg.enable_persistence_lock;
                reply["persistence_trigger_frames"] = cfg.persistence_trigger_frames;
                reply["persistence_hold_frames"] = cfg.persistence_hold_frames;
                reply["persistence_trigger_fraction"] = cfg.persistence_trigger_fraction;
                reply["accept_dynamic_spatial_managed"] = cfg.accept_dynamic_spatial_managed;
                nlohmann::json notch_arr = nlohmann::json::array();
                for (const auto& [lo_mhz, hi_mhz] : cfg.static_notch_bands_mhz) {
                    notch_arr.push_back({lo_mhz, hi_mhz});
                }
                reply["static_notch_bands_mhz"] = notch_arr;
                nlohmann::json spatial_arr = nlohmann::json::array();
                for (const auto& [lo_mhz, hi_mhz] : cfg.spatial_managed_bands_mhz) {
                    spatial_arr.push_back({lo_mhz, hi_mhz});
                }
                reply["spatial_managed_bands_mhz"] = spatial_arr;

                int total_channels = 0;
                int flagged_channels = 0;
                double sum_flagged_frac = 0.0;
                nlohmann::json top_rfi = nlohmann::json::array();

                struct ChanEntry {
                    double freq_mhz;
                    RfiChannelStats st;
                };
                std::vector<ChanEntry> flagged_list;

                for (auto* inst_ptr : sorted_insts) {
                    const auto stats = inst_ptr->get_last_channel_stats();
                    const double f_start = inst_ptr->get_freq_start_hz();
                    const double f_step = inst_ptr->get_freq_step_hz();
                    for (std::size_t f = 0; f < stats.size(); ++f) {
                        total_channels++;
                        sum_flagged_frac += stats[f].flagged_chunk_fraction;
                        if (stats[f].flag_bits != 0) {
                            flagged_channels++;
                            flagged_list.push_back(
                                {(f_start + static_cast<double>(f) * f_step) * 1.0e-6, stats[f]});
                        }
                    }
                }

                std::sort(flagged_list.begin(), flagged_list.end(),
                          [](const ChanEntry& a, const ChanEntry& b) {
                              if (a.st.flagged_chunk_fraction != b.st.flagged_chunk_fraction)
                                  return a.st.flagged_chunk_fraction > b.st.flagged_chunk_fraction;
                              return a.st.max_sk > b.st.max_sk;
                          });

                const std::size_t n_top = std::min<std::size_t>(20, flagged_list.size());
                for (std::size_t i = 0; i < n_top; ++i) {
                    nlohmann::json item;
                    item["freq_mhz"] = flagged_list[i].freq_mhz;
                    item["mean_power"] = flagged_list[i].st.mean_power;
                    item["mean_sk"] = flagged_list[i].st.mean_sk;
                    item["max_sk"] = flagged_list[i].st.max_sk;
                    item["freq_mad_z"] = flagged_list[i].st.freq_mad_z;
                    item["flagged_chunk_fraction"] = flagged_list[i].st.flagged_chunk_fraction;
                    item["flag_bits"] = flagged_list[i].st.flag_bits;
                    top_rfi.push_back(item);
                }

                reply["total_channels"] = total_channels;
                reply["flagged_channels"] = flagged_channels;
                reply["overall_flagged_chunk_fraction"] =
                    (total_channels > 0) ? (sum_flagged_frac / total_channels) : 0.0;
                reply["top_rfi_channels"] = top_rfi;
                conn.send_json_reply(reply);
            });

            rest.register_get_callback("/rfi_mitigation/channels", [](connectionInstance& conn) {
                struct InstSnapshot {
                    cudaRfiMitigationCommand* inst;
                    std::vector<float> gains;
                };
                std::vector<InstSnapshot> sorted_insts;
                {
                    std::lock_guard<std::mutex> glk(_global_mutex);
                    std::map<double, cudaRfiMitigationCommand*> freq_map;
                    for (auto* ptr : _instances) {
                        auto it = freq_map.find(ptr->get_freq_start_hz());
                        if (it == freq_map.end()
                            || ptr->get_frame_counter() > it->second->get_frame_counter()) {
                            freq_map[ptr->get_freq_start_hz()] = ptr;
                        }
                    }
                    for (auto& [f0, ptr] : freq_map) {
                        sorted_insts.push_back({ptr, ptr->_pending_channel_gains});
                    }
                }

                nlohmann::json channels = nlohmann::json::array();
                for (std::size_t sb = 0; sb < sorted_insts.size(); ++sb) {
                    auto* inst_ptr = sorted_insts[sb].inst;
                    const auto& gains = sorted_insts[sb].gains;
                    const auto stats = inst_ptr->get_last_channel_stats();
                    const double f_start = inst_ptr->get_freq_start_hz();
                    const double f_step = inst_ptr->get_freq_step_hz();
                    for (std::size_t f = 0; f < stats.size(); ++f) {
                        nlohmann::json item;
                        item["freq_mhz"] = (f_start + static_cast<double>(f) * f_step) * 1.0e-6;
                        item["subband"] = static_cast<int>(sb);
                        item["local_channel"] = static_cast<int>(f);
                        item["mean_power"] = stats[f].mean_power;
                        item["mean_sk"] = stats[f].mean_sk;
                        item["max_sk"] = stats[f].max_sk;
                        item["freq_mad_z"] = stats[f].freq_mad_z;
                        item["flagged_chunk_fraction"] = stats[f].flagged_chunk_fraction;
                        item["flag_bits"] = stats[f].flag_bits;
                        item["gain"] = (f < gains.size()) ? gains[f] : 1.0f;
                        channels.push_back(std::move(item));
                    }
                }

                nlohmann::json reply;
                reply["total_channels"] = static_cast<int>(channels.size());
                reply["channels"] = std::move(channels);
                conn.send_json_reply(reply);
            });

            rest.register_post_callback(
                "/rfi_mitigation/configure", [](connectionInstance& conn, nlohmann::json& j) {
                    try {
                        std::lock_guard<std::mutex> glk(_global_mutex);
                        if (j.contains("enabled"))
                            _shared_config.enabled = j["enabled"].get<bool>();
                        if (j.contains("blank_voltages_enabled"))
                            _shared_config.blank_voltages_enabled =
                                j["blank_voltages_enabled"].get<bool>();
                        if (j.contains("excision_mode"))
                            _shared_config.excision_mode =
                                parse_rfi_excision_mode(j["excision_mode"].get<std::string>());
                        if (j.contains("enable_sk_check"))
                            _shared_config.enable_sk_check = j["enable_sk_check"].get<bool>();
                        if (j.contains("sk_sigma_threshold"))
                            _shared_config.sk_sigma_threshold = j["sk_sigma_threshold"].get<float>();
                        if (j.contains("enable_multidepth_sk"))
                            _shared_config.enable_multidepth_sk =
                                j["enable_multidepth_sk"].get<bool>();
                        if (j.contains("multidepth_sk_sigma_threshold"))
                            _shared_config.multidepth_sk_sigma_threshold =
                                j["multidepth_sk_sigma_threshold"].get<float>();
                        if (j.contains("enable_time_burst_check"))
                            _shared_config.enable_time_burst_check =
                                j["enable_time_burst_check"].get<bool>();
                        if (j.contains("burst_sigma_threshold"))
                            _shared_config.burst_sigma_threshold =
                                j["burst_sigma_threshold"].get<float>();
                        if (j.contains("enable_array_burst_detector"))
                            _shared_config.enable_array_burst_detector =
                                j["enable_array_burst_detector"].get<bool>();
                        if (j.contains("array_burst_sigma_threshold"))
                            _shared_config.array_burst_sigma_threshold =
                                j["array_burst_sigma_threshold"].get<float>();
                        if (j.contains("array_burst_min_occupancy"))
                            _shared_config.array_burst_min_occupancy = std::min<float>(
                                1.0f,
                                std::max<float>(0.1f, j["array_burst_min_occupancy"].get<float>()));
                        if (j.contains("array_burst_ema_alpha"))
                            _shared_config.array_burst_ema_alpha = std::min<float>(
                                1.0f,
                                std::max<float>(1.0e-5f, j["array_burst_ema_alpha"].get<float>()));
                        if (j.contains("enable_persistence_lock"))
                            _shared_config.enable_persistence_lock =
                                j["enable_persistence_lock"].get<bool>();
                        if (j.contains("persistence_trigger_frames"))
                            _shared_config.persistence_trigger_frames = static_cast<std::uint16_t>(
                                std::max<int>(1, j["persistence_trigger_frames"].get<int>()));
                        if (j.contains("persistence_hold_frames"))
                            _shared_config.persistence_hold_frames = static_cast<std::uint16_t>(
                                std::max<int>(0, j["persistence_hold_frames"].get<int>()));
                        if (j.contains("persistence_trigger_fraction"))
                            _shared_config.persistence_trigger_fraction = std::min<float>(
                                1.0f, std::max<float>(
                                          0.05f, j["persistence_trigger_fraction"].get<float>()));
                        if (j.contains("accept_dynamic_spatial_managed"))
                            _shared_config.accept_dynamic_spatial_managed =
                                j["accept_dynamic_spatial_managed"].get<bool>();
                        if (j.contains("enable_freq_mad_check"))
                            _shared_config.enable_freq_mad_check =
                                j["enable_freq_mad_check"].get<bool>();
                        if (j.contains("freq_window_half_width"))
                            _shared_config.freq_window_half_width =
                                std::max<int>(2, j["freq_window_half_width"].get<int>());
                        if (j.contains("mad_sigma_threshold"))
                            _shared_config.mad_sigma_threshold =
                                j["mad_sigma_threshold"].get<float>();
                        if (j.contains("enable_saturation_check"))
                            _shared_config.enable_saturation_check =
                                j["enable_saturation_check"].get<bool>();
                        if (j.contains("saturation_fraction_threshold"))
                            _shared_config.saturation_fraction_threshold =
                                j["saturation_fraction_threshold"].get<float>();
                        if (j.contains("enable_morphology_sir"))
                            _shared_config.enable_morphology_sir =
                                j["enable_morphology_sir"].get<bool>();
                        if (j.contains("enable_freq_shoulder_check"))
                            _shared_config.enable_freq_shoulder_check =
                                j["enable_freq_shoulder_check"].get<bool>();
                        if (j.contains("freq_shoulder_half_width"))
                            _shared_config.freq_shoulder_half_width = std::max<int>(
                                0, std::min<int>(8, j["freq_shoulder_half_width"].get<int>()));
                        if (j.contains("shoulder_sigma_threshold"))
                            _shared_config.shoulder_sigma_threshold = std::max<float>(
                                0.5f, j["shoulder_sigma_threshold"].get<float>());
                        if (j.contains("edge_channels_to_ignore"))
                            _shared_config.edge_channels_to_ignore =
                                std::max<int>(0, j["edge_channels_to_ignore"].get<int>());
                        if (j.contains("enable_persistent_ema"))
                            _shared_config.enable_persistent_ema =
                                j["enable_persistent_ema"].get<bool>();
                        if (j.contains("enable_ema_freq_prewhite"))
                            _shared_config.enable_ema_freq_prewhite =
                                j["enable_ema_freq_prewhite"].get<bool>();
                        if (j.contains("ema_alpha"))
                            _shared_config.ema_alpha = std::min<float>(
                                1.0f, std::max<float>(1.0e-4f, j["ema_alpha"].get<float>()));
                        if (j.contains("static_notch_bands_mhz")
                            && j["static_notch_bands_mhz"].is_array()) {
                            std::vector<std::pair<double, double>> new_notches;
                            const auto& arr = j["static_notch_bands_mhz"];
                            if (!arr.empty() && arr.front().is_array()) {
                                for (const auto& pair_item : arr) {
                                    if (pair_item.is_array() && pair_item.size() >= 2) {
                                        new_notches.emplace_back(pair_item[0].get<double>(),
                                                                 pair_item[1].get<double>());
                                    }
                                }
                            } else {
                                for (std::size_t k = 0; k + 1 < arr.size(); k += 2) {
                                    new_notches.emplace_back(arr[k].get<double>(),
                                                             arr[k + 1].get<double>());
                                }
                            }
                            _shared_config.static_notch_bands_mhz = std::move(new_notches);
                        }
                        if (j.contains("spatial_managed_bands_mhz")
                            && j["spatial_managed_bands_mhz"].is_array()) {
                            std::vector<std::pair<double, double>> new_spatial;
                            const auto& arr = j["spatial_managed_bands_mhz"];
                            if (!arr.empty() && arr.front().is_array()) {
                                for (const auto& pair_item : arr) {
                                    if (pair_item.is_array() && pair_item.size() >= 2) {
                                        new_spatial.emplace_back(pair_item[0].get<double>(),
                                                                 pair_item[1].get<double>());
                                    }
                                }
                            } else {
                                for (std::size_t k = 0; k + 1 < arr.size(); k += 2) {
                                    new_spatial.emplace_back(arr[k].get<double>(),
                                                             arr[k + 1].get<double>());
                                }
                            }
                            _shared_config.spatial_managed_bands_mhz = std::move(new_spatial);
                        }
                        if (j.contains("reset_ema") && j["reset_ema"].get<bool>()) {
                            _ema_reset_generation++;
                        }

                        _config_generation++;

                        conn.send_text_reply(fmt::format(
                            "RFI mitigation updated: enabled={:s}, blank={:s}, sk_sigma={:.2f}, "
                            "burst_sigma={:.2f}, mad_sigma={:.2f}, sat_check={:s}\n",
                            _shared_config.enabled ? "true" : "false",
                            _shared_config.blank_voltages_enabled ? "true" : "false",
                            _shared_config.sk_sigma_threshold, _shared_config.burst_sigma_threshold,
                            _shared_config.mad_sigma_threshold,
                            _shared_config.enable_saturation_check ? "true" : "false"));
                    } catch (const std::exception& e) {
                        conn.send_error(
                            fmt::format("Error configuring RFI mitigation: {:s}\n", e.what()),
                            HTTP_RESPONSE::BAD_REQUEST);
                    }
                });

            rest.register_post_callback(
                "/rfi_mitigation/set_gains", [](connectionInstance& conn, nlohmann::json& j) {
                    try {
                        if (!j.contains("freq_start_hz") || !j.contains("gains")) {
                            conn.send_error("Missing freq_start_hz or gains in JSON\n",
                                            HTTP_RESPONSE::BAD_REQUEST);
                            return;
                        }
                        const double f0 = j["freq_start_hz"].get<double>();
                        const auto gains = j["gains"].get<std::vector<float>>();
                        const bool ok = set_channel_gains_by_freq(f0, gains);
                        if (ok) {
                            conn.send_text_reply(fmt::format(
                                "Updated {:d} digital calibration gains for subband f0={:.1f} MHz\n",
                                static_cast<int>(gains.size()), f0 * 1.0e-6));
                        } else {
                            conn.send_error(fmt::format(
                                "No active RFI instance matching freq_start_hz={:.1f} MHz\n",
                                f0 * 1.0e-6),
                                HTTP_RESPONSE::NOT_FOUND);
                        }
                    } catch (const std::exception& e) {
                        conn.send_error(fmt::format("Error setting gains: {:s}\n", e.what()),
                                        HTTP_RESPONSE::BAD_REQUEST);
                    }
                });

            rest.register_post_callback(
                "/rfi_mitigation/reset_ema", [](connectionInstance& conn, nlohmann::json& j) {
                    try {
                        std::vector<double> freqs_mhz;
                        if (j.is_object() && j.contains("freq_mhz") && j["freq_mhz"].is_array()) {
                            freqs_mhz = j["freq_mhz"].get<std::vector<double>>();
                        }
                        if (freqs_mhz.empty()
                            || (j.is_object() && j.contains("all") && j["all"].get<bool>())) {
                            std::lock_guard<std::mutex> glk(_global_mutex);
                            _ema_reset_generation++;
                            nlohmann::json reply;
                            reply["status"] = "ok";
                            reply["mode"] = "all";
                            reply["instances_updated"] = static_cast<int>(_instances.size());
                            conn.send_json_reply(reply);
                            return;
                        }
                        const auto [matched, insts] = reset_ema_channels_by_freq_mhz(freqs_mhz);
                        nlohmann::json reply;
                        reply["status"] = "ok";
                        reply["mode"] = "selective";
                        reply["matched_channels"] = matched;
                        reply["instances_updated"] = insts;
                        conn.send_json_reply(reply);
                    } catch (const std::exception& e) {
                        conn.send_error(fmt::format("Error resetting EMA: {:s}\n", e.what()),
                                        HTTP_RESPONSE::BAD_REQUEST);
                    }
                });

            rest.register_post_callback(
                "/rfi_mitigation/solar_burst_exempt",
                [](connectionInstance& conn, nlohmann::json& j) {
                    try {
                        std::vector<std::pair<double, double>> parsed_ranges;
                        if (j.is_object() && j.contains("ranges_mhz") && j["ranges_mhz"].is_array()) {
                            for (const auto& item : j["ranges_mhz"]) {
                                if (item.is_array() && item.size() >= 2) {
                                    double lo = item[0].get<double>();
                                    double hi = item[1].get<double>();
                                    if (lo > hi) {
                                        std::swap(lo, hi);
                                    }
                                    parsed_ranges.emplace_back(lo, hi);
                                }
                            }
                        }
                        std::lock_guard<std::mutex> glk(_global_mutex);
                        _solar_exempt_ranges_mhz = std::move(parsed_ranges);
                        _solar_exempt_generation++;
                        nlohmann::json reply;
                        reply["status"] = "ok";
                        reply["solar_exempt_ranges_count"] = _solar_exempt_ranges_mhz.size();
                        reply["solar_exempt_generation"] = _solar_exempt_generation;
                        conn.send_json_reply(reply);
                    } catch (const std::exception& e) {
                        conn.send_error(
                            fmt::format("Error updating solar burst exempt ranges: {:s}\n",
                                        e.what()),
                            HTTP_RESPONSE::BAD_REQUEST);
                    }
                });

            _endpoints_registered = true;
        }
    }

    set_command_type(gpuCommandType::KERNEL);
    set_name("cudaRfiMitigationCommand");
    gpu_buffers_used.push_back(std::make_tuple(_gpu_mem_voltage, true, true, true));
    if (!_gpu_mem_rfi_mask.empty()) {
        gpu_buffers_used.push_back(std::make_tuple(_gpu_mem_rfi_mask, false, true, true));
        device.register_gpu_memory_name(_gpu_mem_rfi_mask);
    }
    if (!_gpu_mem_valid_counts.empty()) {
        gpu_buffers_used.push_back(std::make_tuple(_gpu_mem_valid_counts, false, true, true));
        device.register_gpu_memory_name(_gpu_mem_valid_counts);
    }

    allocate_device_buffers();
}

cudaRfiMitigationCommand::~cudaRfiMitigationCommand() {
    {
        std::lock_guard<std::mutex> lk(_global_mutex);
        _instances.erase(std::remove(_instances.begin(), _instances.end(), this), _instances.end());
    }
    free_device_buffers();
}

void cudaRfiMitigationCommand::allocate_device_buffers() {
    device.set_thread_device();
    const std::size_t n_cells = _num_chunks * static_cast<std::size_t>(_num_local_freq);
    CHECK_CUDA_ERROR_NON_OO(cudaMalloc(&_d_active_antennas, _num_elements * sizeof(int)));
    CHECK_CUDA_ERROR_NON_OO(cudaMalloc(&_d_chunk_power, n_cells * sizeof(float)));
    CHECK_CUDA_ERROR_NON_OO(cudaMalloc(&_d_chunk_sk, n_cells * sizeof(float)));
    CHECK_CUDA_ERROR_NON_OO(cudaMalloc(&_d_chunk_sat_frac, n_cells * sizeof(float)));
    CHECK_CUDA_ERROR_NON_OO(cudaMalloc(&_d_chunk_arr_s1, n_cells * sizeof(float)));
    CHECK_CUDA_ERROR_NON_OO(cudaMalloc(&_d_chunk_arr_s2, n_cells * sizeof(float)));
    CHECK_CUDA_ERROR_NON_OO(cudaMalloc(&_d_chunk_neff, n_cells * sizeof(float)));
    CHECK_CUDA_ERROR_NON_OO(cudaMalloc(&_d_static_notch, _num_local_freq * sizeof(std::uint8_t)));
    CHECK_CUDA_ERROR_NON_OO(cudaMalloc(&_d_spatial_managed, _num_local_freq * sizeof(std::uint8_t)));
    CHECK_CUDA_ERROR_NON_OO(cudaMalloc(&_d_channel_gains, _num_local_freq * sizeof(float)));
    CHECK_CUDA_ERROR_NON_OO(cudaMalloc(&_d_chunk_rfi_mask, n_cells * sizeof(std::uint8_t)));
    CHECK_CUDA_ERROR_NON_OO(cudaMalloc(&_d_channel_stats, _num_local_freq * sizeof(RfiChannelStats)));
    CHECK_CUDA_ERROR_NON_OO(cudaMalloc(&_d_exempt_channels, _num_local_freq * sizeof(std::uint8_t)));
    CHECK_CUDA_ERROR_NON_OO(cudaMalloc(&_d_ema_power, _num_local_freq * sizeof(float)));
    CHECK_CUDA_ERROR_NON_OO(cudaMalloc(&_d_ema_mad, _num_local_freq * sizeof(float)));
    CHECK_CUDA_ERROR_NON_OO(cudaMalloc(&_d_array_burst_ema_mean, sizeof(float)));
    CHECK_CUDA_ERROR_NON_OO(cudaMalloc(&_d_array_burst_ema_mad, sizeof(float)));
    CHECK_CUDA_ERROR_NON_OO(
        cudaMalloc(&_d_persist_hit_count, _num_local_freq * sizeof(std::uint16_t)));
    CHECK_CUDA_ERROR_NON_OO(
        cudaMalloc(&_d_persist_hold_rem, _num_local_freq * sizeof(std::uint16_t)));
    CHECK_CUDA_ERROR_NON_OO(
        cudaMalloc(&_d_persist_reason, _num_local_freq * sizeof(std::uint8_t)));
    CHECK_CUDA_ERROR_NON_OO(
        cudaMalloc(&_d_valid_counts, _num_local_freq * sizeof(std::uint32_t)));
    CHECK_CUDA_ERROR_NON_OO(
        cudaMallocHost(&_h_channel_stats, _num_local_freq * sizeof(RfiChannelStats)));
    CHECK_CUDA_ERROR_NON_OO(
        cudaMallocHost(&_h_full_valid_counts, _num_local_freq * sizeof(std::uint32_t)));
    for (int f = 0; f < _num_local_freq; ++f) {
        _h_full_valid_counts[f] = static_cast<std::uint32_t>(_samples_per_data_set);
    }

    CHECK_CUDA_ERROR_NON_OO(cudaMemset(_d_chunk_power, 0, n_cells * sizeof(float)));
    CHECK_CUDA_ERROR_NON_OO(cudaMemset(_d_chunk_sk, 0, n_cells * sizeof(float)));
    CHECK_CUDA_ERROR_NON_OO(cudaMemset(_d_chunk_sat_frac, 0, n_cells * sizeof(float)));
    CHECK_CUDA_ERROR_NON_OO(cudaMemset(_d_chunk_arr_s1, 0, n_cells * sizeof(float)));
    CHECK_CUDA_ERROR_NON_OO(cudaMemset(_d_chunk_arr_s2, 0, n_cells * sizeof(float)));
    CHECK_CUDA_ERROR_NON_OO(cudaMemset(_d_chunk_neff, 0, n_cells * sizeof(float)));
    CHECK_CUDA_ERROR_NON_OO(cudaMemset(_d_spatial_managed, 0, _num_local_freq * sizeof(std::uint8_t)));
    CHECK_CUDA_ERROR_NON_OO(cudaMemset(_d_channel_gains, 0, _num_local_freq * sizeof(float)));
    CHECK_CUDA_ERROR_NON_OO(cudaMemset(_d_chunk_rfi_mask, 0, n_cells * sizeof(std::uint8_t)));
    CHECK_CUDA_ERROR_NON_OO(cudaMemset(_d_ema_power, 0, _num_local_freq * sizeof(float)));
    CHECK_CUDA_ERROR_NON_OO(cudaMemset(_d_ema_mad, 0, _num_local_freq * sizeof(float)));
    CHECK_CUDA_ERROR_NON_OO(cudaMemset(_d_array_burst_ema_mean, 0, sizeof(float)));
    CHECK_CUDA_ERROR_NON_OO(cudaMemset(_d_array_burst_ema_mad, 0, sizeof(float)));
    CHECK_CUDA_ERROR_NON_OO(
        cudaMemset(_d_persist_hit_count, 0, _num_local_freq * sizeof(std::uint16_t)));
    CHECK_CUDA_ERROR_NON_OO(
        cudaMemset(_d_persist_hold_rem, 0, _num_local_freq * sizeof(std::uint16_t)));
    CHECK_CUDA_ERROR_NON_OO(
        cudaMemset(_d_persist_reason, 0, _num_local_freq * sizeof(std::uint8_t)));
    CHECK_CUDA_ERROR_NON_OO(
        cudaMemset(_d_valid_counts, 0, _num_local_freq * sizeof(std::uint32_t)));
    CHECK_CUDA_ERROR_NON_OO(cudaMemcpy(_d_exempt_channels, _h_exempt_channels.data(),
                                       _num_local_freq * sizeof(std::uint8_t),
                                       cudaMemcpyHostToDevice));
    CHECK_CUDA_ERROR_NON_OO(
        cudaMemset(_d_channel_stats, 0, _num_local_freq * sizeof(RfiChannelStats)));
    for (int f = 0; f < _num_local_freq; ++f) {
        _h_channel_stats[f] = RfiChannelStats{};
    }

    if (!_current_active_raw.empty()) {
        CHECK_CUDA_ERROR_NON_OO(cudaMemcpy(_d_active_antennas, _current_active_raw.data(),
                                           _current_active_raw.size() * sizeof(int),
                                           cudaMemcpyHostToDevice));
    }

    rebuild_static_notch_mask(get_config());
    rebuild_spatial_managed_mask(get_config());
}

void cudaRfiMitigationCommand::free_device_buffers() {
    device.set_thread_device();
    if (_d_active_antennas) {
        cudaFree(_d_active_antennas);
        _d_active_antennas = nullptr;
    }
    if (_d_chunk_power) {
        cudaFree(_d_chunk_power);
        _d_chunk_power = nullptr;
    }
    if (_d_chunk_sk) {
        cudaFree(_d_chunk_sk);
        _d_chunk_sk = nullptr;
    }
    if (_d_chunk_sat_frac) {
        cudaFree(_d_chunk_sat_frac);
        _d_chunk_sat_frac = nullptr;
    }
    if (_d_chunk_arr_s1) {
        cudaFree(_d_chunk_arr_s1);
        _d_chunk_arr_s1 = nullptr;
    }
    if (_d_chunk_arr_s2) {
        cudaFree(_d_chunk_arr_s2);
        _d_chunk_arr_s2 = nullptr;
    }
    if (_d_chunk_neff) {
        cudaFree(_d_chunk_neff);
        _d_chunk_neff = nullptr;
    }
    if (_d_static_notch) {
        cudaFree(_d_static_notch);
        _d_static_notch = nullptr;
    }
    if (_d_spatial_managed) {
        cudaFree(_d_spatial_managed);
        _d_spatial_managed = nullptr;
    }
    if (_d_channel_gains) {
        cudaFree(_d_channel_gains);
        _d_channel_gains = nullptr;
    }
    if (_d_chunk_rfi_mask) {
        cudaFree(_d_chunk_rfi_mask);
        _d_chunk_rfi_mask = nullptr;
    }
    if (_d_exempt_channels) {
        cudaFree(_d_exempt_channels);
        _d_exempt_channels = nullptr;
    }
    if (_d_ema_power) {
        cudaFree(_d_ema_power);
        _d_ema_power = nullptr;
    }
    if (_d_ema_mad) {
        cudaFree(_d_ema_mad);
        _d_ema_mad = nullptr;
    }
    if (_d_array_burst_ema_mean) {
        cudaFree(_d_array_burst_ema_mean);
        _d_array_burst_ema_mean = nullptr;
    }
    if (_d_array_burst_ema_mad) {
        cudaFree(_d_array_burst_ema_mad);
        _d_array_burst_ema_mad = nullptr;
    }
    if (_d_persist_hit_count) {
        cudaFree(_d_persist_hit_count);
        _d_persist_hit_count = nullptr;
    }
    if (_d_persist_hold_rem) {
        cudaFree(_d_persist_hold_rem);
        _d_persist_hold_rem = nullptr;
    }
    if (_d_persist_reason) {
        cudaFree(_d_persist_reason);
        _d_persist_reason = nullptr;
    }
    if (_d_valid_counts) {
        cudaFree(_d_valid_counts);
        _d_valid_counts = nullptr;
    }
    if (_d_channel_stats) {
        cudaFree(_d_channel_stats);
        _d_channel_stats = nullptr;
    }
    if (_h_channel_stats) {
        cudaFreeHost(_h_channel_stats);
        _h_channel_stats = nullptr;
    }
    if (_h_full_valid_counts) {
        cudaFreeHost(_h_full_valid_counts);
        _h_full_valid_counts = nullptr;
    }
}

void cudaRfiMitigationCommand::rebuild_spatial_managed_mask(const RfiMitigationConfig& cfg,
                                                            cudaStream_t stream) {
    _h_spatial_managed.assign(static_cast<std::size_t>(_num_local_freq), 0);
    for (int f = 0; f < _num_local_freq; ++f) {
        const double f_mhz = (_freq_start_hz + static_cast<double>(f) * _freq_step_hz) * 1.0e-6;
        bool managed = false;
        for (const auto& [lo_mhz, hi_mhz] : cfg.spatial_managed_bands_mhz) {
            if (f_mhz >= lo_mhz && f_mhz <= hi_mhz) {
                managed = true;
                break;
            }
        }
        if (!managed && cfg.accept_dynamic_spatial_managed
            && f < static_cast<int>(_h_dynamic_spatial_managed.size())
            && _h_dynamic_spatial_managed[static_cast<std::size_t>(f)] != 0) {
            managed = true;
        }
        _h_spatial_managed[static_cast<std::size_t>(f)] = managed ? 1 : 0;
    }
    if (_d_spatial_managed == nullptr)
        return;
    if (stream != nullptr) {
        CHECK_CUDA_ERROR_NON_OO(cudaMemcpyAsync(_d_spatial_managed, _h_spatial_managed.data(),
                                                _num_local_freq * sizeof(std::uint8_t),
                                                cudaMemcpyHostToDevice, stream));
    } else {
        CHECK_CUDA_ERROR_NON_OO(cudaMemcpy(_d_spatial_managed, _h_spatial_managed.data(),
                                           _num_local_freq * sizeof(std::uint8_t),
                                           cudaMemcpyHostToDevice));
    }
}

void cudaRfiMitigationCommand::rebuild_static_notch_mask(const RfiMitigationConfig& cfg,
                                                         cudaStream_t stream) {
    _h_static_notch.assign(static_cast<std::size_t>(_num_local_freq), 0);
    for (int f = 0; f < _num_local_freq; ++f) {
        const double f_mhz = (_freq_start_hz + static_cast<double>(f) * _freq_step_hz) * 1.0e-6;
        for (const auto& [lo_mhz, hi_mhz] : cfg.static_notch_bands_mhz) {
            if (f_mhz >= lo_mhz && f_mhz <= hi_mhz) {
                _h_static_notch[static_cast<std::size_t>(f)] = 1;
                break;
            }
        }
    }
    if (stream != nullptr) {
        CHECK_CUDA_ERROR_NON_OO(cudaMemcpyAsync(_d_static_notch, _h_static_notch.data(),
                                                _num_local_freq * sizeof(std::uint8_t),
                                                cudaMemcpyHostToDevice, stream));
    } else {
        CHECK_CUDA_ERROR_NON_OO(cudaMemcpy(_d_static_notch, _h_static_notch.data(),
                                           _num_local_freq * sizeof(std::uint8_t),
                                           cudaMemcpyHostToDevice));
    }
}

std::vector<float> cudaRfiMitigationCommand::get_pending_channel_gains() const {
    std::lock_guard<std::mutex> lk(_global_mutex);
    return _pending_channel_gains;
}

void cudaRfiMitigationCommand::set_local_channel_gains(const std::vector<float>& gains) {
    // Caller must hold _global_mutex (or run single-threaded before execute()).
    _pending_channel_gains.assign(static_cast<std::size_t>(_num_local_freq), 1.0f);
    const std::size_t n =
        std::min<std::size_t>(gains.size(), static_cast<std::size_t>(_num_local_freq));
    for (std::size_t i = 0; i < n; ++i) {
        if (std::isfinite(gains[i]) && gains[i] > 0.0f) {
            _pending_channel_gains[i] = gains[i];
        }
    }
    _pending_gains_dirty = true;
}

void cudaRfiMitigationCommand::queue_ema_reset_channel(int local_channel) {
    // Caller must hold _global_mutex.
    if (local_channel >= 0 && local_channel < _num_local_freq) {
        if (std::find(_pending_ema_reset_indices.begin(), _pending_ema_reset_indices.end(),
                      local_channel)
            == _pending_ema_reset_indices.end()) {
            _pending_ema_reset_indices.push_back(local_channel);
        }
    }
}

bool cudaRfiMitigationCommand::set_channel_gains_by_freq(double freq_start_hz,
                                                         const std::vector<float>& gains) {
    std::lock_guard<std::mutex> lk(_global_mutex);
    bool found = false;
    for (auto* ptr : _instances) {
        if (std::abs(ptr->get_freq_start_hz() - freq_start_hz) < 1.0e5) {
            ptr->set_local_channel_gains(gains);
            found = true;
        }
    }
    return found;
}

std::pair<int, int> cudaRfiMitigationCommand::reset_ema_channels_by_freq_mhz(
    const std::vector<double>& freqs_mhz) {
    std::lock_guard<std::mutex> lk(_global_mutex);
    int matched = 0;
    int insts_updated = 0;
    for (auto* ptr : _instances) {
        const double f0_hz = ptr->get_freq_start_hz();
        const double step_hz = ptr->get_freq_step_hz();
        const int n_freq = ptr->get_num_local_freq();
        if (step_hz <= 0.0 || n_freq <= 0) {
            continue;
        }
        bool inst_touched = false;
        for (double f_mhz : freqs_mhz) {
            const double df_idx = (f_mhz * 1.0e6 - f0_hz) / step_hz;
            const int idx = static_cast<int>(std::llround(df_idx));
            if (idx >= 0 && idx < n_freq && std::abs(df_idx - static_cast<double>(idx)) <= 0.49) {
                ptr->queue_ema_reset_channel(idx);
                matched++;
                inst_touched = true;
            }
        }
        if (inst_touched) {
            insts_updated++;
        }
    }
    return {matched, insts_updated};
}

RfiMitigationConfig cudaRfiMitigationCommand::get_config() {
    std::lock_guard<std::mutex> lk(_global_mutex);
    return _shared_config;
}

void cudaRfiMitigationCommand::update_config(const RfiMitigationConfig& cfg) {
    std::lock_guard<std::mutex> lk(_global_mutex);
    _shared_config = cfg;
    _config_generation++;
}

cudaEvent_t cudaRfiMitigationCommand::execute(cudaPipelineState& /*pipestate*/,
                                              const std::vector<cudaEvent_t>& pre_events) {
    pre_execute();
    _last_frame_enabled = false;

    const std::size_t frame_bytes = static_cast<std::size_t>(_samples_per_data_set)
                                    * static_cast<std::size_t>(_num_local_freq)
                                    * static_cast<std::size_t>(_num_elements)
                                    * sizeof(int4x2_t);

    auto* d_voltages = reinterpret_cast<int4x2_t*>(
        device.get_gpu_memory_array(_gpu_mem_voltage, gpu_frame_id, _gpu_buffer_depth, frame_bytes));
    if (!d_voltages) {
        return record_end_event();
    }

    if (pre_events[cuda_stream_id]) {
        CHECK_CUDA_ERROR(
            cudaStreamWaitEvent(device.getStream(cuda_stream_id), pre_events[cuda_stream_id], 0));
    }

    record_start_event();
    cudaStream_t stream = device.getStream(cuda_stream_id);

    bool is_swapped_withoffset = false;
    auto meta =
        device.get_gpu_memory_array_metadata(_gpu_mem_voltage, gpu_frame_id);
    if (auto c_meta = std::dynamic_pointer_cast<chartsMetadata>(meta)) {
        if (c_meta->type == kotekan::int4x2_swapped_withoffset) {
            is_swapped_withoffset = true;
        }
        if (c_meta->has_coarse_freq()) {
            const auto cf = c_meta->get_coarse_freq();
            if (!cf.empty()) {
                _freq_start_hz = charts::constants::charts_frequency_start_hz
                                 + static_cast<double>(cf.front()) * _freq_step_hz;
                if (!_excision_exempt_freq_ids.empty() && !_exempt_resolved && _d_exempt_channels != nullptr) {
                    for (int f = 0; f < _num_local_freq && f < static_cast<int>(cf.size()); ++f) {
                        if (std::find(_excision_exempt_freq_ids.begin(), _excision_exempt_freq_ids.end(), cf[f])
                            != _excision_exempt_freq_ids.end()) {
                            _h_base_exempt_channels[f] = 1;
                            _h_exempt_channels[f] = 1;
                        }
                    }
                    _applied_solar_exempt_gen = 0; // trigger unified upload below
                    _exempt_resolved = true;
                }
            }
        }
    } else if (auto ch_meta = std::dynamic_pointer_cast<chordMetadata>(meta)) {
        if (ch_meta->type == kotekan::int4x2_swapped_withoffset) {
            is_swapped_withoffset = true;
        }
    }

    RfiMitigationConfig cfg;
    std::uint64_t cfg_gen = 0;
    std::uint64_t ema_reset_gen = 0;
    std::uint64_t solar_gen = 0;
    std::vector<std::pair<double, double>> solar_ranges;
    bool upload_gains_now = false;
    std::vector<int> ema_reset_chans;
    {
        std::lock_guard<std::mutex> lk(_global_mutex);
        cfg = _shared_config;
        cfg_gen = _config_generation;
        ema_reset_gen = _ema_reset_generation;
        solar_gen = _solar_exempt_generation;
        if (_applied_solar_exempt_gen != solar_gen) {
            solar_ranges = _solar_exempt_ranges_mhz;
        }
        if (_pending_gains_dirty) {
            _exec_channel_gains = _pending_channel_gains;
            _pending_gains_dirty = false;
            upload_gains_now = true;
        }
        if (!_pending_ema_reset_indices.empty()) {
            ema_reset_chans.swap(_pending_ema_reset_indices);
        }
    }

    if (_applied_solar_exempt_gen != solar_gen && _d_exempt_channels != nullptr) {
        _h_exempt_channels = _h_base_exempt_channels;
        if (!solar_ranges.empty()) {
            for (int f = 0; f < _num_local_freq; ++f) {
                const double f_mhz = (_freq_start_hz + static_cast<double>(f) * _freq_step_hz) * 1.0e-6;
                for (const auto& rng : solar_ranges) {
                    if (f_mhz >= rng.first && f_mhz <= rng.second) {
                        _h_exempt_channels[f] = 1;
                        break;
                    }
                }
            }
        }
        CHECK_CUDA_ERROR_NON_OO(cudaMemcpyAsync(_d_exempt_channels, _h_exempt_channels.data(),
                                                _num_local_freq * sizeof(std::uint8_t),
                                                cudaMemcpyHostToDevice, stream));
        _applied_solar_exempt_gen = solar_gen;
    }

    bool cfg_changed = (_applied_rfi_cfg_gen != cfg_gen);
    if (cfg_changed) {
        rebuild_static_notch_mask(cfg, stream);
        _applied_rfi_cfg_gen = cfg_gen;
    }

    auto& bridge = charts_fast_slow::FastSlowBridge::instance();
    const std::uint64_t dyn_sp_gen =
        cfg.accept_dynamic_spatial_managed
            ? bridge.latest_spatial_managed_generation(_freq_start_hz, _num_local_freq)
            : 0ULL;
    if (cfg_changed || dyn_sp_gen != _applied_spatial_managed_gen) {
        if (cfg.accept_dynamic_spatial_managed && dyn_sp_gen > 0ULL) {
            if (auto snap = bridge.get_spatial_managed_channels(_freq_start_hz, _num_local_freq)) {
                _h_dynamic_spatial_managed = snap->managed_channels;
            }
        } else if (!cfg.accept_dynamic_spatial_managed) {
            std::fill(_h_dynamic_spatial_managed.begin(), _h_dynamic_spatial_managed.end(), 0);
        }
        rebuild_spatial_managed_mask(cfg, stream);
        _applied_spatial_managed_gen = dyn_sp_gen;
    }
    if (upload_gains_now && _d_channel_gains != nullptr) {
        CHECK_CUDA_ERROR_NON_OO(cudaMemcpyAsync(_d_channel_gains, _exec_channel_gains.data(),
                                                _num_local_freq * sizeof(float),
                                                cudaMemcpyHostToDevice, stream));
    }

    // Sync active antenna mask from cudaAntennaMaskCommand and tracker calibration mask
    const auto mask_cfg = cudaAntennaMaskCommand::get_config();
    const auto tracker_cfg = cudaDirectBeamTrackerCommand::get_shared_config();
    const bool mask_changed = !_mask_synced || _applied_ant_mask_gen != mask_cfg.mask_generation
                              || _applied_tracker_mask_gen != tracker_cfg.mask_generation
                              || _applied_tracker_cal_init
                                     != tracker_cfg.calibration_mask_initialized;
    bool reset_ema_now = (_applied_ema_reset_gen != ema_reset_gen);
    if (mask_changed) {
        const auto ant_mask = cudaAntennaMaskCommand::get_current_mask();
        const auto tracker_mask = cudaDirectBeamTrackerCommand::get_shared_antenna_mask();
        std::vector<int> alive;
        for (int r = 0; r < _num_elements && r < static_cast<int>(MAX_RFI_ANTENNAS); ++r) {
            bool is_alive = (ant_mask[static_cast<std::size_t>(r)] != 0);
            if (tracker_cfg.calibration_mask_initialized) {
                is_alive = is_alive && (tracker_mask[static_cast<std::size_t>(r)] != 0);
            }
            if (is_alive) {
                alive.push_back(r);
            }
        }
        if (alive.empty()) {
            alive = _configured_active_raw;
        }
        if (alive != _current_active_raw) {
            reset_ema_now = true;
        }
        _current_active_raw = alive;
        CHECK_CUDA_ERROR_NON_OO(cudaMemcpyAsync(_d_active_antennas, _current_active_raw.data(),
                                                _current_active_raw.size() * sizeof(int),
                                                cudaMemcpyHostToDevice, stream));
        _applied_ant_mask_gen = mask_cfg.mask_generation;
        _applied_tracker_mask_gen = tracker_cfg.mask_generation;
        _applied_tracker_cal_init = tracker_cfg.calibration_mask_initialized;
        _mask_synced = true;
    }
    if (reset_ema_now) {
        if (_d_ema_power) {
            CHECK_CUDA_ERROR_NON_OO(
                cudaMemsetAsync(_d_ema_power, 0, _num_local_freq * sizeof(float), stream));
        }
        if (_d_ema_mad) {
            CHECK_CUDA_ERROR_NON_OO(
                cudaMemsetAsync(_d_ema_mad, 0, _num_local_freq * sizeof(float), stream));
        }
        if (_d_array_burst_ema_mean) {
            CHECK_CUDA_ERROR_NON_OO(cudaMemsetAsync(_d_array_burst_ema_mean, 0, sizeof(float), stream));
        }
        if (_d_array_burst_ema_mad) {
            CHECK_CUDA_ERROR_NON_OO(cudaMemsetAsync(_d_array_burst_ema_mad, 0, sizeof(float), stream));
        }
        if (_d_persist_hit_count) {
            CHECK_CUDA_ERROR_NON_OO(cudaMemsetAsync(
                _d_persist_hit_count, 0, _num_local_freq * sizeof(std::uint16_t), stream));
        }
        if (_d_persist_hold_rem) {
            CHECK_CUDA_ERROR_NON_OO(cudaMemsetAsync(
                _d_persist_hold_rem, 0, _num_local_freq * sizeof(std::uint16_t), stream));
        }
        if (_d_persist_reason) {
            CHECK_CUDA_ERROR_NON_OO(cudaMemsetAsync(
                _d_persist_reason, 0, _num_local_freq * sizeof(std::uint8_t), stream));
        }
        _applied_ema_reset_gen = ema_reset_gen;
    } else if (!ema_reset_chans.empty()) {
        for (int f_idx : ema_reset_chans) {
            if (f_idx >= 0 && f_idx < _num_local_freq) {
                if (_d_ema_power) {
                    CHECK_CUDA_ERROR_NON_OO(
                        cudaMemsetAsync(_d_ema_power + f_idx, 0, sizeof(float), stream));
                }
                if (_d_ema_mad) {
                    CHECK_CUDA_ERROR_NON_OO(
                        cudaMemsetAsync(_d_ema_mad + f_idx, 0, sizeof(float), stream));
                }
                if (_d_persist_hit_count) {
                    CHECK_CUDA_ERROR_NON_OO(cudaMemsetAsync(_d_persist_hit_count + f_idx, 0,
                                                            sizeof(std::uint16_t), stream));
                }
                if (_d_persist_hold_rem) {
                    CHECK_CUDA_ERROR_NON_OO(cudaMemsetAsync(_d_persist_hold_rem + f_idx, 0,
                                                            sizeof(std::uint16_t), stream));
                }
            }
        }
    }

    const DirectInputFormat input_format =
        is_swapped_withoffset
            ? DirectInputFormat::INT4X2_SWAPPED_WITHOFFSET
            : (_int4x2_real_high_nibble ? DirectInputFormat::INT4X2_SWAPPED
                                        : DirectInputFormat::INT4X2);

    std::uint32_t* d_out_vc_ptr = _d_valid_counts;
    void* d_ring_vc = nullptr;
    if (!_gpu_mem_valid_counts.empty()) {
        const std::size_t vc_bytes =
            static_cast<std::size_t>(_num_local_freq) * sizeof(std::uint32_t);
        d_ring_vc = device.get_gpu_memory_array(_gpu_mem_valid_counts, gpu_frame_id,
                                                _gpu_buffer_depth, vc_bytes);
        if (d_ring_vc) {
            d_out_vc_ptr = reinterpret_cast<std::uint32_t*>(d_ring_vc);
            if (meta) {
                device.claim_gpu_memory_array_metadata(_gpu_mem_valid_counts, gpu_frame_id, meta);
            }
        }
    }

    if (cfg.enabled && !_current_active_raw.empty()) {
        const int num_active = static_cast<int>(_current_active_raw.size());
        const std::size_t stride = std::max<std::size_t>(1, cfg.sample_stride);
        const std::size_t eff_m = (cfg.time_chunk_size + stride - 1) / stride;

        RfiPersistentState persist_state;
        persist_state.d_ema_power = _d_ema_power;
        persist_state.d_ema_mad = _d_ema_mad;
        persist_state.d_array_burst_ema_mean = _d_array_burst_ema_mean;
        persist_state.d_array_burst_ema_mad = _d_array_burst_ema_mad;
        persist_state.d_persist_hit_count = _d_persist_hit_count;
        persist_state.d_persist_hold_rem = _d_persist_hold_rem;
        persist_state.d_persist_reason = _d_persist_reason;

        // Pass 1: Coalesced SK, mean power, saturation & array autocorrelation moments
        launch_inspect_rfi_chunks_v2(
            d_voltages, _d_active_antennas, num_active, _d_chunk_power, _d_chunk_sk,
            _d_chunk_sat_frac, _d_chunk_arr_s1, _d_chunk_arr_s2, _d_chunk_neff,
            static_cast<std::size_t>(_samples_per_data_set),
            static_cast<std::size_t>(_num_local_freq), static_cast<std::size_t>(_num_elements),
            cfg.time_chunk_size, stride, stream, input_format);

        // Pass 2: Multi-depth SK, array-burst EMA, persistence lock, spatial-managed handoff
        launch_evaluate_rfi_flags_v2(
            _d_chunk_power, _d_chunk_sk, _d_chunk_sat_frac, _d_chunk_arr_s1, _d_chunk_arr_s2,
            _d_chunk_neff, _d_static_notch, _d_spatial_managed, _d_channel_gains,
            _d_chunk_rfi_mask, _d_channel_stats, d_out_vc_ptr,
            static_cast<std::size_t>(_samples_per_data_set), cfg.time_chunk_size, _num_chunks,
            static_cast<std::size_t>(_num_local_freq), num_active, eff_m, cfg, stream,
            _d_exempt_channels, persist_state);

        // Pass 3: Optional in-place voltage excision (zero-blank or independent Gaussian noise)
        if (cfg.blank_voltages_enabled) {
            launch_excise_rfi_chunks(
                d_voltages, _d_chunk_rfi_mask, _d_ema_power, _d_chunk_power,
                static_cast<std::size_t>(_samples_per_data_set),
                static_cast<std::size_t>(_num_local_freq), static_cast<std::size_t>(_num_elements),
                cfg.time_chunk_size, cfg.excision_mode, input_format, _frame_counter, stream);
        }

        // Copy lightweight per-channel summary (336 * 24B = 8 KB) to pinned host for REST telemetry;
        // consume _h_channel_stats only in finalize_frame() after the stream completes.
        CHECK_CUDA_ERROR_NON_OO(cudaMemcpyAsync(_h_channel_stats, _d_channel_stats,
                                                _num_local_freq * sizeof(RfiChannelStats),
                                                cudaMemcpyDeviceToHost, stream));
        _last_frame_enabled = true;
    } else if (d_ring_vc != nullptr && _h_full_valid_counts != nullptr) {
        CHECK_CUDA_ERROR_NON_OO(cudaMemcpyAsync(d_ring_vc, _h_full_valid_counts,
                                                static_cast<std::size_t>(_num_local_freq)
                                                    * sizeof(std::uint32_t),
                                                cudaMemcpyHostToDevice, stream));
    }

    if (!_gpu_mem_rfi_mask.empty()) {
        const std::size_t mask_bytes =
            _num_chunks * static_cast<std::size_t>(_num_local_freq) * sizeof(std::uint8_t);
        void* d_out_mask = device.get_gpu_memory_array(_gpu_mem_rfi_mask, gpu_frame_id,
                                                       _gpu_buffer_depth, mask_bytes);
        if (d_out_mask) {
            if (cfg.enabled && !_current_active_raw.empty()
                && (cfg.blank_voltages_enabled || cfg.publish_rfi_mask_when_unblanked)) {
                CHECK_CUDA_ERROR_NON_OO(cudaMemcpyAsync(d_out_mask, _d_chunk_rfi_mask, mask_bytes,
                                                        cudaMemcpyDeviceToDevice, stream));
            } else {
                // Zero stale ring-buffer flags when RFI excision is disabled or monitor-only
                // so downstream power reduction averages all unblanked samples uniformly.
                CHECK_CUDA_ERROR_NON_OO(cudaMemsetAsync(d_out_mask, 0, mask_bytes, stream));
            }
            if (meta) {
                device.claim_gpu_memory_array_metadata(_gpu_mem_rfi_mask, gpu_frame_id, meta);
            }
        }
    }

    _frame_counter++;
    return record_end_event();
}

void cudaRfiMitigationCommand::finalize_frame() {
    cudaCommand::finalize_frame();
    auto& pm = charts_prom::RfiMitigationPromMetrics::instance();
    const int sb =
        charts_prom::resolve_subband_index(_freq_start_hz, _num_local_freq, _freq_step_hz);
    const std::string sb_lbl = std::to_string(sb);
    const std::size_t sb_slot = static_cast<std::size_t>(sb) % pm.last_subband_refresh_ms.size();

    if (!_last_frame_enabled || !_h_channel_stats) {
        if (charts_prom::should_refresh_now(pm.last_enabled_refresh_ms, 1000)) {
            pm.enabled.set(0.0);
        }
        if (charts_prom::should_refresh_now(pm.last_subband_refresh_ms[sb_slot], 1000)) {
            pm.flagged_fraction.labels({sb_lbl}).set(0.0);
            pm.flagged_channels.labels({sb_lbl}).set(0.0);
        }
        return;
    }

    auto rfi_snap = std::make_shared<charts_fast_slow::RfiSummarySnapshot>();
    rfi_snap->frame_id = (_frame_counter > 0) ? (_frame_counter - 1ULL) : 0ULL;
    rfi_snap->freq_start_hz = _freq_start_hz;
    rfi_snap->num_freq = _num_local_freq;
    rfi_snap->channel_flagged_fraction.resize(static_cast<std::size_t>(_num_local_freq), 0.0f);

    double sum_frac = 0.0;
    int flagged_ch = 0;
    {
        std::lock_guard<std::mutex> lk(_stats_mutex);
        for (int f = 0; f < _num_local_freq; ++f) {
            const auto& st = _h_channel_stats[f];
            _last_channel_stats[static_cast<std::size_t>(f)] = st;
            rfi_snap->channel_flagged_fraction[static_cast<std::size_t>(f)] =
                st.flagged_chunk_fraction;
            sum_frac += static_cast<double>(st.flagged_chunk_fraction);
            if (st.flag_bits != 0U || st.flagged_chunk_fraction > 0.0f) {
                flagged_ch++;
            }
        }
    }
    rfi_snap->flagged_channels = flagged_ch;
    rfi_snap->overall_flagged_fraction =
        (_num_local_freq > 0) ? static_cast<float>(sum_frac / _num_local_freq) : 0.0f;

    charts_fast_slow::FastSlowBridge::instance().publish_rfi_summary(_freq_start_hz,
                                                                     _num_local_freq, rfi_snap);

    if (charts_prom::should_refresh_now(pm.last_enabled_refresh_ms, 1000)) {
        pm.enabled.set(1.0);
    }
    if (charts_prom::should_refresh_now(pm.last_subband_refresh_ms[sb_slot], 1000)) {
        pm.flagged_fraction.labels({sb_lbl})
            .set(static_cast<double>(rfi_snap->overall_flagged_fraction));
        pm.flagged_channels.labels({sb_lbl}).set(static_cast<double>(flagged_ch));
    }
}

} // namespace kotekan
