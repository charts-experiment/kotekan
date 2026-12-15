#include "chartsTraceabilityMetadataStage.hpp"

#include "StageFactory.hpp"
#include "chartsConstants.hpp"
#include "chartsFastSlowBridge.hpp"
#include "chartsMetadata.hpp"
#include "kotekanLogging.hpp"
#include "restServer.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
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

REGISTER_KOTEKAN_STAGE(chartsTraceabilityMetadata);

std::mutex chartsTraceabilityMetadata::_global_mutex;
std::vector<chartsTraceabilityMetadata*> chartsTraceabilityMetadata::_instances;
bool chartsTraceabilityMetadata::_endpoints_registered = false;

namespace {

/// Compute min, median, max across a non-empty contiguous slice of weight norms.
nlohmann::json summarize_beam_norms(const float* norms, int n_freq) {
    if (n_freq <= 0 || norms == nullptr) {
        return {{"min", 0.0}, {"median", 0.0}, {"max", 0.0}};
    }
    std::vector<float> vals(norms, norms + n_freq);
    std::sort(vals.begin(), vals.end());
    const float min_v = vals.front();
    const float max_v = vals.back();
    const float med_v = (n_freq & 1) ? vals[n_freq / 2] : 0.5f * (vals[n_freq / 2 - 1] + vals[n_freq / 2]);
    return {{"min", min_v}, {"median", med_v}, {"max", max_v}};
}

std::string format_bitmap_hex(const std::vector<std::uint8_t>& mask, int num_elements,
                              int& out_active_count) {
    std::uint64_t bitmap = 0ULL;
    int active_cnt = 0;
    const std::size_t limit =
        std::min<std::size_t>(mask.size(), static_cast<std::size_t>(std::max(0, num_elements)));
    const std::size_t n_bits = std::min<std::size_t>(limit, 64U);
    for (std::size_t i = 0; i < n_bits; ++i) {
        if (mask[i] != 0U) {
            bitmap |= (1ULL << i);
            active_cnt++;
        }
    }
    for (std::size_t i = n_bits; i < limit; ++i) {
        if (mask[i] != 0U) {
            active_cnt++;
        }
    }
    out_active_count = active_cnt;
    return fmt::format("0x{:016x}", bitmap);
}

} // namespace

chartsTraceabilityMetadata::chartsTraceabilityMetadata(Config& config,
                                                       const std::string& unique_name,
                                                       bufferContainer& buffer_container) :
    Stage(config, unique_name, buffer_container,
          std::bind(&chartsTraceabilityMetadata::main_thread, this)),
    in_buf(get_buffer("in_buf")) {

    if (!in_buf) {
        throw std::invalid_argument("chartsTraceabilityMetadata requires in_buf");
    }

    _tracker_rest_prefix =
        config.get_default<std::string>(unique_name, "tracker_rest_prefix", "/direct_tracker");
    _antenna_mask_scope =
        config.get_default<std::string>(unique_name, "antenna_mask_scope", _tracker_rest_prefix);
    if (_antenna_mask_scope.empty()) {
        _antenna_mask_scope = _tracker_rest_prefix;
    }

    const double default_f0 = kotekan::charts::constants::subband0_freq_start_hz;
    if (config.exists(unique_name, "freq_start_mhz")) {
        _freq_start_hz = config.get<double>(unique_name, "freq_start_mhz") * 1.0e6;
    } else {
        _freq_start_hz = config.get_default<double>(unique_name, "freq_start_hz", default_f0);
    }

    _num_local_freq = std::max(1, config.get_default<int>(unique_name, "num_local_freq", 336));
    _num_elements = std::max(1, config.get_default<int>(unique_name, "num_elements", 64));
    _emit_every_n_frames =
        std::max(1, config.get_default<int>(unique_name, "emit_every_n_frames", 1));
    _ring_capacity = static_cast<std::size_t>(
        std::max(1, config.get_default<int>(unique_name, "ring_capacity", 128)));
    _include_per_channel = config.get_default<bool>(unique_name, "include_per_channel", false);
    _output_path = config.get_default<std::string>(unique_name, "output_path", "");

    if (!_output_path.empty()) {
        _out_file.open(_output_path, std::ios::out | std::ios::app);
        if (!_out_file.is_open()) {
            throw std::runtime_error(
                fmt::format("chartsTraceabilityMetadata: failed to open output_path '{:s}'",
                            _output_path));
        }
    }

    in_buf->register_consumer(unique_name);

    {
        std::lock_guard<std::mutex> glk(_global_mutex);
        _instances.push_back(this);
        if (!_endpoints_registered) {
            auto& rest = restServer::instance();

            rest.register_get_callback("/traceability/status", [](connectionInstance& conn) {
                std::vector<chartsTraceabilityMetadata*> sorted_insts;
                {
                    std::lock_guard<std::mutex> lk(_global_mutex);
                    std::map<double, chartsTraceabilityMetadata*> by_freq;
                    for (auto* ptr : _instances) {
                        auto it = by_freq.find(ptr->get_freq_start_hz());
                        if (it == by_freq.end()
                            || ptr->get_frames_processed() > it->second->get_frames_processed()) {
                            by_freq[ptr->get_freq_start_hz()] = ptr;
                        }
                    }
                    for (auto& kv : by_freq) {
                        sorted_insts.push_back(kv.second);
                    }
                }
                nlohmann::json reply;
                reply["status"] = "ok";
                reply["subbands"] = nlohmann::json::array();
                for (auto* ptr : sorted_insts) {
                    reply["subbands"].push_back(ptr->get_status_json());
                }
                conn.send_json_reply(reply);
            });

            rest.register_get_callback("/traceability/recent", [](connectionInstance& conn) {
                std::vector<chartsTraceabilityMetadata*> sorted_insts;
                {
                    std::lock_guard<std::mutex> lk(_global_mutex);
                    std::map<double, chartsTraceabilityMetadata*> by_freq;
                    for (auto* ptr : _instances) {
                        auto it = by_freq.find(ptr->get_freq_start_hz());
                        if (it == by_freq.end()
                            || ptr->get_frames_processed() > it->second->get_frames_processed()) {
                            by_freq[ptr->get_freq_start_hz()] = ptr;
                        }
                    }
                    for (auto& kv : by_freq) {
                        sorted_insts.push_back(kv.second);
                    }
                }
                nlohmann::json reply;
                reply["status"] = "ok";
                reply["subbands"] = nlohmann::json::array();
                for (auto* ptr : sorted_insts) {
                    reply["subbands"].push_back(ptr->get_recent_json(32));
                }
                conn.send_json_reply(reply);
            });

            _endpoints_registered = true;
        }
    }
}

chartsTraceabilityMetadata::~chartsTraceabilityMetadata() {
    std::lock_guard<std::mutex> glk(_global_mutex);
    _instances.erase(std::remove(_instances.begin(), _instances.end(), this), _instances.end());
}

nlohmann::json chartsTraceabilityMetadata::get_status_json() const {
    std::lock_guard<std::mutex> lk(_state_mutex);
    nlohmann::json j;
    j["freq_start_hz"] = _freq_start_hz;
    j["num_local_freq"] = _num_local_freq;
    j["frames_processed"] = _frames_processed;
    j["records_emitted"] = _records_emitted;
    j["output_path"] = _output_path;
    if (!_recent_records.empty()) {
        j["latest"] = _recent_records.back();
    }
    return j;
}

nlohmann::json chartsTraceabilityMetadata::get_recent_json(std::size_t limit) const {
    std::lock_guard<std::mutex> lk(_state_mutex);
    nlohmann::json j;
    j["freq_start_hz"] = _freq_start_hz;
    j["records"] = nlohmann::json::array();
    const std::size_t n = std::min(limit, _recent_records.size());
    const std::size_t start = _recent_records.size() - n;
    for (std::size_t i = start; i < _recent_records.size(); ++i) {
        j["records"].push_back(_recent_records[i]);
    }
    return j;
}

void chartsTraceabilityMetadata::main_thread() {
    int in_frame_id = 0;
    std::uint64_t seq = 0;
    auto& bridge = kotekan::charts_fast_slow::FastSlowBridge::instance();

    while (!stop_thread) {
        uint8_t* frame = in_buf->wait_for_full_frame(unique_name, in_frame_id);
        if (frame == nullptr) {
            break;
        }

        std::uint64_t frame_id = seq;
        std::int64_t fpga_seq = -1;
        double timestamp_utc = 0.0;

        if (in_buf->metadata_pool && in_buf->metadata_pool->type_name == "chartsMetadata") {
            auto c_meta = get_charts_metadata(in_buf, in_frame_id);
            if (c_meta) {
                if (c_meta->has_frame_counter()) {
                    frame_id = static_cast<std::uint64_t>(c_meta->get_frame_counter());
                }
                if (c_meta->has_fpga_seq_num()) {
                    fpga_seq = c_meta->get_fpga_seq_num();
                }
                if (c_meta->has_time0_fpga() && fpga_seq >= 0) {
                    const std::int64_t t0 = c_meta->get_time0_fpga();
                    if (t0 > 1000000000000LL) {
                        timestamp_utc = static_cast<double>(t0) * 1.0e-6;
                    }
                }
                if (timestamp_utc <= 0.0 && c_meta->has_first_packet_recv_time()) {
                    const timeval tv = c_meta->get_first_packet_recv_time();
                    timestamp_utc =
                        static_cast<double>(tv.tv_sec) + static_cast<double>(tv.tv_usec) * 1.0e-6;
                }
            }
        }
        in_buf->mark_frame_empty(unique_name, in_frame_id);
        in_frame_id = (in_frame_id + 1) % in_buf->num_frames;

        if (timestamp_utc <= 0.0) {
            using namespace std::chrono;
            timestamp_utc =
                duration_cast<duration<double>>(system_clock::now().time_since_epoch()).count();
        }

        const auto mask_snap = bridge.get_antenna_mask(_antenna_mask_scope);
        const auto rfi_snap = bridge.get_rfi_summary(_freq_start_hz, _num_local_freq);
        const auto klt_snap =
            bridge.get_spatial_filter(_tracker_rest_prefix, _freq_start_hz, _num_local_freq);
        const auto wnorm_snap =
            bridge.get_beam_weight_norms(_tracker_rest_prefix, _freq_start_hz, _num_local_freq);
        const auto beams_snap = bridge.get_tracked_beams(_tracker_rest_prefix);

        int active_ant_cnt = 0;
        std::string bitmap_hex = "0x0000000000000000";
        if (mask_snap) {
            bitmap_hex = format_bitmap_hex(mask_snap->mask, _num_elements, active_ant_cnt);
        }

        int klt_active_cnt = 0;
        int klt_max_modes = 0;
        float klt_max_eig_ratio = 1.0f;
        nlohmann::json klt_modes = nlohmann::json::array();
        if (klt_snap) {
            const std::size_t n_f = std::min(klt_snap->channel_active.size(),
                                             static_cast<std::size_t>(_num_local_freq));
            for (std::size_t f = 0; f < n_f; ++f) {
                if (klt_snap->channel_active[f] != 0U) {
                    klt_active_cnt++;
                    const int modes =
                        (f < klt_snap->channel_nulled_modes.size())
                            ? static_cast<int>(klt_snap->channel_nulled_modes[f])
                            : 0;
                    klt_max_modes = std::max(klt_max_modes, modes);
                    klt_modes.push_back({static_cast<int>(f), modes});
                }
                if (f < klt_snap->channel_eig_ratio.size()) {
                    klt_max_eig_ratio = std::max(klt_max_eig_ratio, klt_snap->channel_eig_ratio[f]);
                }
            }
        }

        nlohmann::json wnorm_summary = nlohmann::json::array();
        if (wnorm_snap && wnorm_snap->num_beams > 0 && wnorm_snap->num_freq > 0) {
            for (int b = 0; b < wnorm_snap->num_beams; ++b) {
                const std::size_t off =
                    static_cast<std::size_t>(b) * static_cast<std::size_t>(wnorm_snap->num_freq);
                if (off + static_cast<std::size_t>(wnorm_snap->num_freq)
                    <= wnorm_snap->weight_norms.size()) {
                    wnorm_summary.push_back(
                        summarize_beam_norms(&wnorm_snap->weight_norms[off], wnorm_snap->num_freq));
                }
            }
        }

        nlohmann::json rec;
        rec["frame_id"] = frame_id;
        rec["fpga_seq"] = fpga_seq;
        rec["timestamp_utc"] = timestamp_utc;
        rec["freq_start_hz"] = _freq_start_hz;
        rec["active_antennas_count"] = active_ant_cnt;
        rec["active_antennas_bitmap_hex"] = bitmap_hex;
        rec["rfi_generation"] = rfi_snap ? rfi_snap->generation : 0ULL;
        rec["rfi_flagged_fraction"] = rfi_snap ? rfi_snap->overall_flagged_fraction : 0.0f;
        rec["rfi_flagged_channels"] = rfi_snap ? rfi_snap->flagged_channels : 0;
        rec["klt_generation"] = klt_snap ? klt_snap->generation : 0ULL;
        rec["klt_active_channels"] = klt_active_cnt;
        rec["klt_max_nulled_modes"] = klt_max_modes;
        rec["klt_max_eig_ratio"] = klt_max_eig_ratio;
        rec["klt_channel_modes"] = std::move(klt_modes);
        rec["gains_generation"] = wnorm_snap ? wnorm_snap->gains_generation : 0ULL;
        rec["num_beams"] = wnorm_snap ? wnorm_snap->num_beams : 0;
        rec["beam_weight_norm_summary"] = std::move(wnorm_summary);

        if (beams_snap) {
            nlohmann::json tb = nlohmann::json::array();
            for (const auto& d : beams_snap->beams) {
                tb.push_back({d.l, d.m, d.n, d.calibrated});
            }
            rec["tracked_beams"] = std::move(tb);
        }

        if (_include_per_channel) {
            if (rfi_snap) {
                rec["rfi_channel_flagged_fraction"] = rfi_snap->channel_flagged_fraction;
            }
            if (wnorm_snap) {
                rec["beam_weight_norms"] = wnorm_snap->weight_norms;
            }
        }

        const bool should_emit = ((seq % static_cast<std::uint64_t>(_emit_every_n_frames)) == 0ULL);
        if (should_emit && _out_file.is_open()) {
            _out_file << rec.dump() << '\n';
            _out_file.flush();
        }

        {
            std::lock_guard<std::mutex> lk(_state_mutex);
            _frames_processed++;
            if (should_emit) {
                _records_emitted++;
            }
            if (_recent_records.size() >= _ring_capacity) {
                _recent_records.pop_front();
            }
            _recent_records.push_back(std::move(rec));
        }

        seq++;
    }
}
