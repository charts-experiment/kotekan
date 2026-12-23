#include "chartsKltSpatialFilterStage.hpp"

#include "StageFactory.hpp"
#include "chartsConstants.hpp"
#include "chartsMetadata.hpp"
#include "chartsMvdr.hpp"
#include "kotekanLogging.hpp"
#include "restServer.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <fmt/format.h>
#include <functional>
#include <map>
#include <stdexcept>

using kotekan::bufferContainer;
using kotekan::Config;
using kotekan::connectionInstance;
using kotekan::HTTP_RESPONSE;
using kotekan::restServer;
using kotekan::Stage;

REGISTER_KOTEKAN_STAGE(chartsKltSpatialFilter);

std::mutex chartsKltSpatialFilter::_global_mutex;
chartsKltSpatialFilter::SharedConfig chartsKltSpatialFilter::_shared_cfg;
std::vector<chartsKltSpatialFilter*> chartsKltSpatialFilter::_instances;
bool chartsKltSpatialFilter::_endpoints_registered = false;

chartsKltSpatialFilter::chartsKltSpatialFilter(Config& config, const std::string& unique_name,
                                               bufferContainer& buffer_container) :
    Stage(config, unique_name, buffer_container,
          std::bind(&chartsKltSpatialFilter::main_thread, this)),
    in_buf(get_buffer("in_buf")) {

    if (!in_buf) {
        throw std::invalid_argument("chartsKltSpatialFilter requires in_buf");
    }
    if (config.exists(unique_name, "valid_counts_buf")) {
        valid_counts_buf = get_buffer("valid_counts_buf");
        if (!valid_counts_buf) {
            throw std::invalid_argument(
                "chartsKltSpatialFilter: valid_counts_buf configured but not found");
        }
        if (valid_counts_buf == in_buf) {
            throw std::invalid_argument(
                "chartsKltSpatialFilter: valid_counts_buf must differ from in_buf");
        }
    }

    _num_elements = config.get_default<int>(unique_name, "num_elements", 64);
    _num_local_freq = config.get_default<int>(unique_name, "num_local_freq", 336);
    _block_size = config.get_default<int>(unique_name, "block_size", 2);
    _samples_per_frame = config.get_default<int>(unique_name, "samples_per_data_set", 15360);
    if (config.exists(unique_name, "samples_per_frame")) {
        _samples_per_frame = config.get<int>(unique_name, "samples_per_frame");
    }
    _integration_frames =
        std::max(1, config.get_default<int>(unique_name, "integration_frames", 40));
    _update_period_frames = std::max(
        1, config.get_default<int>(unique_name, "update_period_frames", _integration_frames));

    const double default_f0 = kotekan::charts::constants::subband0_freq_start_hz;
    if (config.exists(unique_name, "freq_start_mhz")) {
        _freq_start_hz = config.get<double>(unique_name, "freq_start_mhz") * 1.0e6;
    } else {
        _freq_start_hz = config.get_default<double>(unique_name, "freq_start_hz", default_f0);
    }
    if (config.exists(unique_name, "delta_freq_mhz")) {
        _delta_freq_hz = config.get<double>(unique_name, "delta_freq_mhz") * 1.0e6;
    } else {
        _delta_freq_hz = config.get_default<double>(
            unique_name, "freq_step_hz", kotekan::charts::constants::coarse_channel_bw_hz);
    }

    _antenna_order = config.get_default<std::string>(unique_name, "antenna_order", "descending");
    _tracker_rest_prefix =
        config.get_default<std::string>(unique_name, "tracker_rest_prefix", "/direct_tracker");

    charts_klt::KltSpatialFilterParams params;
    params.num_elements = _num_elements;
    params.num_freq = _num_local_freq;
    params.block_size = _block_size;
    params.samples_per_frame = static_cast<double>(_samples_per_frame);
    params.freqs_hz.resize(static_cast<std::size_t>(_num_local_freq));
    for (int f = 0; f < _num_local_freq; ++f) {
        params.freqs_hz[static_cast<std::size_t>(f)] =
            _freq_start_hz + static_cast<double>(f) * _delta_freq_hz;
    }

    const double spacing_m = config.get_default<double>(
        unique_name, "spacing_m",
        static_cast<double>(kotekan::charts::constants::charts_default_spacing_m));
    const int grid_cols =
        config.get_default<int>(unique_name, "grid_cols", (_num_elements <= 64) ? 8 : 16);
    const bool descending = (_antenna_order == "descending");

    params.pos_x_m.assign(static_cast<std::size_t>(_num_elements), 0.0);
    params.pos_y_m.assign(static_cast<std::size_t>(_num_elements), 0.0);
    params.pos_z_m.assign(static_cast<std::size_t>(_num_elements), 0.0);

    for (int r = 0; r < _num_elements; ++r) {
        const int phys = descending ? (_num_elements - 1 - r) : r;
        const int col = phys % std::max(1, grid_cols);
        const int row = phys / std::max(1, grid_cols);
        params.pos_x_m[static_cast<std::size_t>(r)] = -static_cast<double>(col) * spacing_m;
        params.pos_y_m[static_cast<std::size_t>(r)] = static_cast<double>(row) * spacing_m;
    }

    if (config.exists(unique_name, "custom_antenna_positions")) {
        const auto custom_pos =
            config.get<std::vector<std::vector<double>>>(unique_name, "custom_antenna_positions");
        for (int r = 0; r < _num_elements; ++r) {
            const std::size_t idx = (custom_pos.size() == static_cast<std::size_t>(_num_elements))
                                        ? static_cast<std::size_t>(descending ? (_num_elements - 1 - r)
                                                                              : r)
                                        : static_cast<std::size_t>(r);
            if (idx < custom_pos.size() && custom_pos[idx].size() >= 2) {
                params.pos_x_m[static_cast<std::size_t>(r)] = custom_pos[idx][0];
                params.pos_y_m[static_cast<std::size_t>(r)] = custom_pos[idx][1];
                params.pos_z_m[static_cast<std::size_t>(r)] =
                    (custom_pos[idx].size() >= 3) ? custom_pos[idx][2] : 0.0;
            }
        }
    }

    const std::string gains_file = config.get_default<std::string>(unique_name, "gains_file", "");
    _klt_gains_file = gains_file;
    _klt_gains_loaded = !gains_file.empty();
    const int default_first = static_cast<int>(std::lround(
        (_freq_start_hz - kotekan::charts::constants::subband0_freq_start_hz)
        / _delta_freq_hz));
    _klt_gains_first_channel =
        config.get_default<int>(unique_name, "gains_first_channel", default_first);
    _klt_conjugate_gains =
        config.get_default<bool>(unique_name, "conjugate_gains", false);
    if (!gains_file.empty()) {
        const auto gains_antennas =
            config.get_default<std::vector<int>>(unique_name, "gains_antennas", {});
        const auto raw_gains = charts_mvdr::load_gains_npy(
            gains_file, _klt_gains_first_channel, _num_local_freq, _num_elements, gains_antennas,
            _klt_conjugate_gains);
        params.gains = charts_mvdr::gains_to_elements(
            raw_gains, _num_local_freq,
            charts_mvdr::element_to_antenna(_num_elements, _antenna_order));
    }

    _base_active_mask.assign(static_cast<std::size_t>(_num_elements), 1);
    const auto active_ants =
        config.get_default<std::vector<int>>(unique_name, "active_antennas", {});
    if (!active_ants.empty()) {
        std::fill(_base_active_mask.begin(), _base_active_mask.end(), 0);
        for (int phys : active_ants) {
            if (phys >= 0 && phys < _num_elements) {
                const int r = descending ? (_num_elements - 1 - phys) : phys;
                _base_active_mask[static_cast<std::size_t>(r)] = 1;
            }
        }
    }
    const auto bad_ants = config.get_default<std::vector<int>>(unique_name, "bad_antennas", {});
    for (int phys : bad_ants) {
        if (phys >= 0 && phys < _num_elements) {
            const int r = descending ? (_num_elements - 1 - phys) : phys;
            _base_active_mask[static_cast<std::size_t>(r)] = 0;
        }
    }

    params.site_lat_deg = config.get_default<double>(
        unique_name, "site_lat_deg", kotekan::charts::constants::charts_caren_lat_deg);
    params.site_lon_deg = config.get_default<double>(
        unique_name, "site_lon_deg", kotekan::charts::constants::charts_caren_lon_deg);

    const bool enabled = config.get_default<bool>(unique_name, "enabled", true);
    params.mode = charts_klt::parse_spatial_filter_mode(
        config.get_default<std::string>(unique_name, "filter_mode", "klt_protected"));
    params.hard_null_rfi_modes =
        config.get_default<bool>(unique_name, "hard_null_rfi_modes", true);
    params.rfi_eigenvalue_ratio_threshold =
        config.get_default<double>(unique_name, "rfi_eigenvalue_ratio_threshold", 10.0);
    params.mode_eigenvalue_ratio_threshold =
        config.get_default<double>(unique_name, "mode_eigenvalue_ratio_threshold", 6.0);
    params.max_null_modes =
        std::max(1, config.get_default<int>(unique_name, "max_null_modes", 4));
    params.diagonal_loading =
        std::max(1.0e-6, config.get_default<double>(unique_name, "diagonal_loading", 0.05));
    params.max_wng_db = config.get_default<double>(unique_name, "max_wng_db", 6.0);
    params.min_valid_sample_fraction =
        config.get_default<double>(unique_name, "min_valid_sample_fraction", 0.10);
    params.protect_sun = config.get_default<bool>(unique_name, "protect_sun", true);
    params.protect_tracked_beams =
        config.get_default<bool>(unique_name, "protect_tracked_beams", true);
    _auto_manage_rfi_channels =
        config.get_default<bool>(unique_name, "auto_manage_rfi_channels", true);

    if (config.exists(unique_name, "protected_dirs_lm")) {
        const auto dirs =
            config.get<std::vector<std::vector<double>>>(unique_name, "protected_dirs_lm");
        for (const auto& lm : dirs) {
            if (lm.size() >= 2) {
                params.protected_dirs_lm.emplace_back(lm[0], lm[1]);
            }
        }
    }
    if (config.exists(unique_name, "protected_celestial_sources")) {
        const auto srcs = config.get<std::vector<std::vector<double>>>(
            unique_name, "protected_celestial_sources");
        for (const auto& rd : srcs) {
            if (rd.size() >= 2) {
                params.protected_celestial_ra_dec_deg.emplace_back(rd[0], rd[1]);
            }
        }
    }

    _engine = std::make_unique<charts_klt::KltSpatialFilterEngine>(params);

    const std::size_t expected_in_bytes = _engine->vis_elements_per_frame() * sizeof(int32_t);
    if (in_buf->frame_size != expected_in_bytes) {
        throw std::invalid_argument(fmt::format(
            "chartsKltSpatialFilter: in_buf frame_size ({:d}) != expected Astron layout ({:d})",
            in_buf->frame_size, expected_in_bytes));
    }
    if (valid_counts_buf) {
        const std::size_t expected_vc_bytes =
            static_cast<std::size_t>(_num_local_freq) * sizeof(std::uint32_t);
        if (valid_counts_buf->frame_size != expected_vc_bytes) {
            throw std::invalid_argument(fmt::format(
                "chartsKltSpatialFilter: valid_counts_buf frame_size ({:d}) != expected ({:d})",
                valid_counts_buf->frame_size, expected_vc_bytes));
        }
    }

    in_buf->register_consumer(unique_name);
    if (valid_counts_buf) {
        valid_counts_buf->register_consumer(unique_name);
    }

    {
        std::lock_guard<std::mutex> lk(_status_mutex);
        _status.freq_start_hz = _freq_start_hz;
        _status.delta_freq_hz = _delta_freq_hz;
        _status.num_local_freq = _num_local_freq;
    }

    {
        std::lock_guard<std::mutex> glk(_global_mutex);
        _shared_cfg.enabled = enabled;
        _shared_cfg.mode = params.mode;
        _shared_cfg.hard_null_rfi_modes = params.hard_null_rfi_modes;
        _shared_cfg.rfi_eigenvalue_ratio_threshold = params.rfi_eigenvalue_ratio_threshold;
        _shared_cfg.mode_eigenvalue_ratio_threshold = params.mode_eigenvalue_ratio_threshold;
        _shared_cfg.max_null_modes = params.max_null_modes;
        _shared_cfg.diagonal_loading = params.diagonal_loading;
        _shared_cfg.max_wng_db = params.max_wng_db;
        _shared_cfg.protect_sun = params.protect_sun;
        _shared_cfg.protect_tracked_beams = params.protect_tracked_beams;
        _shared_cfg.auto_manage_rfi_channels = _auto_manage_rfi_channels;
        _shared_cfg.generation++;
        _instances.push_back(this);

        if (!_endpoints_registered) {
            restServer& rest = restServer::instance();

            rest.register_get_callback("/klt_spatial_filter/status", [](connectionInstance& conn) {
                SharedConfig cfg;
                std::vector<chartsKltSpatialFilter*> insts;
                {
                    std::lock_guard<std::mutex> lk(_global_mutex);
                    cfg = _shared_cfg;
                    insts = _instances;
                }
                std::sort(insts.begin(), insts.end(),
                          [](const chartsKltSpatialFilter* a, const chartsKltSpatialFilter* b) {
                              return a->get_status_snapshot().freq_start_hz
                                     < b->get_status_snapshot().freq_start_hz;
                          });

                nlohmann::json reply;
                reply["enabled"] = cfg.enabled;
                reply["filter_mode"] = charts_klt::spatial_filter_mode_to_string(cfg.mode);
                reply["hard_null_rfi_modes"] = cfg.hard_null_rfi_modes;
                reply["rfi_eigenvalue_ratio_threshold"] = cfg.rfi_eigenvalue_ratio_threshold;
                reply["mode_eigenvalue_ratio_threshold"] = cfg.mode_eigenvalue_ratio_threshold;
                reply["max_null_modes"] = cfg.max_null_modes;
                reply["diagonal_loading"] = cfg.diagonal_loading;
                reply["max_wng_db"] = cfg.max_wng_db;
                reply["protect_sun"] = cfg.protect_sun;
                reply["protect_tracked_beams"] = cfg.protect_tracked_beams;
                reply["auto_manage_rfi_channels"] = cfg.auto_manage_rfi_channels;

                int total_active = 0;
                nlohmann::json subbands = nlohmann::json::array();
                for (auto* ptr : insts) {
                    const auto st = ptr->get_status_snapshot();
                    total_active += st.diag.num_active_channels;
                    nlohmann::json sb;
                    sb["freq_start_hz"] = st.freq_start_hz;
                    sb["num_local_freq"] = st.num_local_freq;
                    sb["tracker_rest_prefix"] = ptr->get_tracker_rest_prefix();
                    sb["update_count"] = st.update_count;
                    sb["last_solve_ms"] = st.last_solve_ms;
                    sb["active_rfi_channels"] = st.diag.num_active_channels;
                    sb["max_nulled_modes"] = st.diag.max_nulled_modes;
                    sb["max_eig_ratio"] = st.diag.max_eig_ratio;
                    sb["sun_above_horizon"] = st.diag.sun_above_horizon;
                    sb["num_protected_sources"] = st.diag.num_protected_sources;

                    nlohmann::json active_list = nlohmann::json::array();
                    for (std::size_t f = 0; f < st.channel_active.size(); ++f) {
                        if (st.channel_active[f] != 0) {
                            active_list.push_back(
                                {{"local_channel", static_cast<int>(f)},
                                 {"freq_mhz",
                                  (st.freq_start_hz + static_cast<double>(f) * st.delta_freq_hz)
                                      * 1.0e-6},
                                 {"nulled_modes", static_cast<int>(st.channel_nulled_modes[f])},
                                 {"eig_ratio", st.channel_eig_ratio[f]}});
                        }
                    }
                    sb["active_channels"] = std::move(active_list);
                    subbands.push_back(std::move(sb));
                }
                reply["total_active_rfi_channels"] = total_active;
                reply["subbands"] = std::move(subbands);
                conn.send_json_reply(reply);
            });

            rest.register_post_callback(
                "/klt_spatial_filter/configure", [](connectionInstance& conn, nlohmann::json& j) {
                    try {
                        std::lock_guard<std::mutex> lk(_global_mutex);
                        if (j.contains("enabled"))
                            _shared_cfg.enabled = j["enabled"].get<bool>();
                        if (j.contains("filter_mode"))
                            _shared_cfg.mode = charts_klt::parse_spatial_filter_mode(
                                j["filter_mode"].get<std::string>());
                        if (j.contains("hard_null_rfi_modes"))
                            _shared_cfg.hard_null_rfi_modes =
                                j["hard_null_rfi_modes"].get<bool>();
                        if (j.contains("rfi_eigenvalue_ratio_threshold"))
                            _shared_cfg.rfi_eigenvalue_ratio_threshold =
                                j["rfi_eigenvalue_ratio_threshold"].get<double>();
                        if (j.contains("mode_eigenvalue_ratio_threshold"))
                            _shared_cfg.mode_eigenvalue_ratio_threshold =
                                j["mode_eigenvalue_ratio_threshold"].get<double>();
                        if (j.contains("max_null_modes"))
                            _shared_cfg.max_null_modes =
                                std::max(1, j["max_null_modes"].get<int>());
                        if (j.contains("diagonal_loading"))
                            _shared_cfg.diagonal_loading =
                                std::max(1.0e-6, j["diagonal_loading"].get<double>());
                        if (j.contains("max_wng_db"))
                            _shared_cfg.max_wng_db = j["max_wng_db"].get<double>();
                        if (j.contains("protect_sun"))
                            _shared_cfg.protect_sun = j["protect_sun"].get<bool>();
                        if (j.contains("protect_tracked_beams"))
                            _shared_cfg.protect_tracked_beams =
                                j["protect_tracked_beams"].get<bool>();
                        if (j.contains("auto_manage_rfi_channels"))
                            _shared_cfg.auto_manage_rfi_channels =
                                j["auto_manage_rfi_channels"].get<bool>();
                        _shared_cfg.generation++;

                        conn.send_text_reply(fmt::format(
                            "KLT spatial filter updated: enabled={:s}, mode={:s}, eig_thresh={:.2f}, "
                            "max_null={:d}, diag_load={:.4f}\n",
                            _shared_cfg.enabled ? "true" : "false",
                            charts_klt::spatial_filter_mode_to_string(_shared_cfg.mode),
                            _shared_cfg.rfi_eigenvalue_ratio_threshold, _shared_cfg.max_null_modes,
                            _shared_cfg.diagonal_loading));
                    } catch (const std::exception& e) {
                        conn.send_error(
                            fmt::format("Error configuring KLT spatial filter: {:s}\n", e.what()),
                            HTTP_RESPONSE::BAD_REQUEST);
                    }
                });

            _endpoints_registered = true;
        }
    }
}

chartsKltSpatialFilter::~chartsKltSpatialFilter() {
    std::lock_guard<std::mutex> lk(_global_mutex);
    _instances.erase(std::remove(_instances.begin(), _instances.end(), this), _instances.end());
}

chartsKltSpatialFilter::StatusSnapshot chartsKltSpatialFilter::get_status_snapshot() const {
    std::lock_guard<std::mutex> lk(_status_mutex);
    return _status;
}

void chartsKltSpatialFilter::main_thread() {
    const std::size_t vis_elems = _engine->vis_elements_per_frame();
    std::vector<int64_t> vis_sum(vis_elems, 0);
    std::vector<uint64_t> valid_samples(static_cast<std::size_t>(_num_local_freq), 0ULL);

    int in_frame_id = 0;
    int vc_frame_id = 0;
    int frames_accumulated = 0;
    int frames_since_solve = 0;
    std::uint64_t applied_cfg_gen = 0;
    std::uint64_t update_count = 0;
    bool was_enabled = true;

    auto& bridge = kotekan::charts_fast_slow::FastSlowBridge::instance();

    while (!stop_thread) {
        uint8_t* in_frame = in_buf->wait_for_full_frame(unique_name, in_frame_id);
        if (in_frame == nullptr) {
            break;
        }

        uint8_t* vc_frame = nullptr;
        if (valid_counts_buf) {
            vc_frame = valid_counts_buf->wait_for_full_frame(unique_name, vc_frame_id);
            if (vc_frame == nullptr) {
                in_buf->mark_frame_empty(unique_name, in_frame_id);
                break;
            }
        }

        double utc_unix_s = 0.0;
        if (in_buf->metadata_pool && in_buf->metadata_pool->type_name == "chartsMetadata") {
            auto c_meta = get_charts_metadata(in_buf, in_frame_id);
            if (c_meta) {
                if (c_meta->has_time0_fpga() && c_meta->has_fpga_seq_num()) {
                    const std::int64_t t0 = c_meta->get_time0_fpga();
                    if (t0 > 1000000000000LL) {
                        utc_unix_s = static_cast<double>(t0) * 1.0e-6;
                    }
                }
                if (utc_unix_s <= 0.0 && c_meta->has_first_packet_recv_time()) {
                    const timeval tv = c_meta->get_first_packet_recv_time();
                    utc_unix_s = static_cast<double>(tv.tv_sec) + static_cast<double>(tv.tv_usec) * 1.0e-6;
                }
            }
        }
        if (utc_unix_s <= 0.0) {
            using namespace std::chrono;
            utc_unix_s =
                duration_cast<duration<double>>(system_clock::now().time_since_epoch()).count();
        }

        const auto* vis_in = reinterpret_cast<const int32_t*>(in_frame);
        for (std::size_t i = 0; i < vis_elems; ++i) {
            vis_sum[i] += static_cast<int64_t>(vis_in[i]);
        }

        if (vc_frame) {
            const auto* vc = reinterpret_cast<const std::uint32_t*>(vc_frame);
            for (int f = 0; f < _num_local_freq; ++f) {
                valid_samples[static_cast<std::size_t>(f)] += static_cast<uint64_t>(vc[f]);
            }
            valid_counts_buf->mark_frame_empty(unique_name, vc_frame_id);
            vc_frame_id = (vc_frame_id + 1) % valid_counts_buf->num_frames;
        } else {
            for (int f = 0; f < _num_local_freq; ++f) {
                valid_samples[static_cast<std::size_t>(f)] +=
                    static_cast<uint64_t>(_samples_per_frame);
            }
        }

        in_buf->mark_frame_empty(unique_name, in_frame_id);
        in_frame_id = (in_frame_id + 1) % in_buf->num_frames;

        ++frames_accumulated;
        ++frames_since_solve;

        if (frames_accumulated < _integration_frames && frames_since_solve < _update_period_frames) {
            continue;
        }
        if (frames_accumulated < _integration_frames) {
            continue;
        }

        SharedConfig cfg;
        {
            std::lock_guard<std::mutex> lk(_global_mutex);
            cfg = _shared_cfg;
        }

        if (applied_cfg_gen != cfg.generation) {
            auto p = _engine->params();
            p.mode = cfg.mode;
            p.hard_null_rfi_modes = cfg.hard_null_rfi_modes;
            p.rfi_eigenvalue_ratio_threshold = cfg.rfi_eigenvalue_ratio_threshold;
            p.mode_eigenvalue_ratio_threshold = cfg.mode_eigenvalue_ratio_threshold;
            p.max_null_modes = cfg.max_null_modes;
            p.diagonal_loading = cfg.diagonal_loading;
            p.max_wng_db = cfg.max_wng_db;
            p.protect_sun = cfg.protect_sun;
            p.protect_tracked_beams = cfg.protect_tracked_beams;
            _engine->update_params(p);
            _auto_manage_rfi_channels = cfg.auto_manage_rfi_channels;
            applied_cfg_gen = cfg.generation;
        }

        if (!cfg.enabled) {
            if (was_enabled) {
                auto empty_snap = std::make_shared<kotekan::charts_fast_slow::SpatialFilterSnapshot>();
                empty_snap->num_freq = _num_local_freq;
                empty_snap->num_elements = _num_elements;
                empty_snap->gains_file = _klt_gains_file;
                empty_snap->conjugate_gains = _klt_conjugate_gains;
                empty_snap->gains_first_channel = _klt_gains_first_channel;
                empty_snap->gains_loaded = _klt_gains_loaded;
                empty_snap->channel_active.assign(static_cast<std::size_t>(_num_local_freq), 0);
                empty_snap->channel_nulled_modes.assign(static_cast<std::size_t>(_num_local_freq), 0);
                empty_snap->channel_eig_ratio.assign(static_cast<std::size_t>(_num_local_freq), 1.0f);
                bridge.publish_spatial_filter(_tracker_rest_prefix, _freq_start_hz, _num_local_freq,
                                              empty_snap);
                if (_auto_manage_rfi_channels) {
                    bridge.publish_spatial_managed_channels(
                        _freq_start_hz, _num_local_freq,
                        std::vector<std::uint8_t>(static_cast<std::size_t>(_num_local_freq), 0));
                }
                was_enabled = false;
            }
            std::fill(vis_sum.begin(), vis_sum.end(), 0);
            std::fill(valid_samples.begin(), valid_samples.end(), 0ULL);
            frames_accumulated = 0;
            frames_since_solve = 0;
            continue;
        }
        was_enabled = true;

        std::vector<std::uint8_t> live_mask = _base_active_mask;
        if (auto mask_snap = bridge.get_antenna_mask(_tracker_rest_prefix)) {
            if (!mask_snap->mask.empty()) {
                const std::size_t lim =
                    std::min<std::size_t>(live_mask.size(), mask_snap->mask.size());
                for (std::size_t e = 0; e < lim; ++e) {
                    live_mask[e] = (live_mask[e] != 0 && mask_snap->mask[e] != 0) ? 1 : 0;
                }
            }
        }

        std::vector<std::array<double, 3>> tracked_lmn;
        if (auto beams_snap = bridge.get_tracked_beams(_tracker_rest_prefix)) {
            tracked_lmn.reserve(beams_snap->beams.size());
            for (const auto& b : beams_snap->beams) {
                if (b.calibrated) {
                    tracked_lmn.push_back({static_cast<double>(b.l), static_cast<double>(b.m),
                                           static_cast<double>(b.n)});
                }
            }
        }

        auto snap = std::make_shared<kotekan::charts_fast_slow::SpatialFilterSnapshot>();
        snap->gains_file = _klt_gains_file;
        snap->conjugate_gains = _klt_conjugate_gains;
        snap->gains_first_channel = _klt_gains_first_channel;
        snap->gains_loaded = _klt_gains_loaded;
        charts_klt::KltDiagnostics diag;

        const auto t0 = std::chrono::steady_clock::now();
        const bool ok = _engine->solve_from_accumulated(
            vis_sum, valid_samples, static_cast<std::size_t>(frames_accumulated), live_mask,
            tracked_lmn, utc_unix_s, *snap, diag);
        const auto t1 = std::chrono::steady_clock::now();
        const double solve_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

        if (ok) {
            bridge.publish_spatial_filter(_tracker_rest_prefix, _freq_start_hz, _num_local_freq,
                                          snap);
            if (_auto_manage_rfi_channels) {
                bridge.publish_spatial_managed_channels(_freq_start_hz, _num_local_freq,
                                                        snap->channel_active);
            }
            ++update_count;

            std::lock_guard<std::mutex> lk(_status_mutex);
            _status.update_count = update_count;
            _status.last_solve_ms = solve_ms;
            _status.diag = diag;
            _status.channel_active = snap->channel_active;
            _status.channel_nulled_modes = snap->channel_nulled_modes;
            _status.channel_eig_ratio = snap->channel_eig_ratio;
        }

        std::fill(vis_sum.begin(), vis_sum.end(), 0);
        std::fill(valid_samples.begin(), valid_samples.end(), 0ULL);
        frames_accumulated = 0;
        frames_since_solve = 0;
    }
}
