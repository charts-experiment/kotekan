#include "cudaTransientTriggerCommand.hpp"

#include "cudaDirectBeamTracker.hpp"
#include "cudaTransientTrigger.hpp"
#include "cudaUtils.hpp"
#include "gpuCommand.hpp"
#include "kotekanLogging.hpp"
#include "restServer.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <tuple>
#include <vector>

using kotekan::bufferContainer;
using kotekan::Config;
using kotekan::connectionInstance;
using kotekan::cudaTransientTriggerCommand;
using kotekan::cudaTransientTriggerState;
using kotekan::HTTP_RESPONSE;
using kotekan::restServer;

REGISTER_CUDA_COMMAND_WITH_STATE(cudaTransientTriggerCommand, cudaTransientTriggerState);

namespace kotekan {

std::mutex cudaTransientTriggerCommand::_global_mutex;
TransientTriggerConfig cudaTransientTriggerCommand::_shared_config;
bool cudaTransientTriggerCommand::_endpoints_registered = false;
std::atomic<uint32_t> cudaTransientTriggerCommand::_manual_trigger_count{0};
uint32_t cudaTransientTriggerCommand::_total_triggers_fired = 0;
uint32_t cudaTransientTriggerCommand::_total_dispersed_alerts = 0;
std::atomic<uint32_t> cudaTransientTriggerCommand::_auto_dumps_written{0};
TransientFrameMetrics cudaTransientTriggerCommand::_last_trigger_metrics;
DispersedCandidateEvent cudaTransientTriggerCommand::_last_dispersed_event;
std::string cudaTransientTriggerCommand::_last_dump_path = "none";

void cudaTransientTriggerCommand::set_shared_config(const TransientTriggerConfig& config) {
    std::lock_guard<std::mutex> lock(_global_mutex);
    _shared_config = config;
}

TransientTriggerConfig cudaTransientTriggerCommand::get_shared_config() {
    std::lock_guard<std::mutex> lock(_global_mutex);
    return _shared_config;
}

void cudaTransientTriggerCommand::trigger_manual() {
    _manual_trigger_count++;
}

// -----------------------------------------------------------------------------
// cudaTransientTriggerState Implementation (Shared per cudaProcess Stage)
// -----------------------------------------------------------------------------

cudaTransientTriggerState::cudaTransientTriggerState(Config& config, const std::string& unique_name,
                                                     bufferContainer& host_buffers,
                                                     cudaDeviceInterface& device) :
    cudaCommandState(config, unique_name, host_buffers, device), device(device),
    unique_name(unique_name) {

    num_local_freq = config.get<int>(unique_name, "num_local_freq");
    samples_per_data_set = config.get<int>(unique_name, "samples_per_data_set");
    max_beams = config.get_default<int>(unique_name, "max_beams", 2);

    const std::string fmt_str =
        config.get_default<std::string>(unique_name, "input_format", "complex64");
    input_format = parse_output_format(fmt_str);
    input_scale = config.get_default<float>(unique_name, "input_scale",
                                            default_output_scale(input_format));
    freq_start_hz = config.get_default<double>(unique_name, "freq_start_hz", 300.0e6);
    freq_step_hz = config.get_default<double>(unique_name, "freq_step_hz", 300.0e3);
    const double sample_period_s = config.get_default<double>(
        unique_name, "sample_period_s", charts::constants::fpga_time_resolution_s);

    auto_dump_enabled = config.get_default<bool>(unique_name, "auto_dump_enabled", true);
    const int default_ring_depth = auto_dump_enabled ? 16 : 0;
    ring_buffer_depth = static_cast<uint32_t>(
        std::max<int>(0, config.get_default<int>(unique_name, "ring_buffer_depth", default_ring_depth)));
    pre_trigger_frames =
        static_cast<uint32_t>(config.get_default<int>(unique_name, "pre_trigger_frames", 4));
    post_trigger_frames =
        static_cast<uint32_t>(config.get_default<int>(unique_name, "post_trigger_frames", 4));
    dump_directory =
        config.get_default<std::string>(unique_name, "dump_directory", "./transient_dumps");

    frame_elements = static_cast<std::size_t>(samples_per_data_set)
                     * static_cast<std::size_t>(num_local_freq)
                     * static_cast<std::size_t>(max_beams);
    frame_bytes = frame_elements * output_format_sample_bytes(input_format);

    dispersed_enabled = config.get_default<bool>(unique_name, "enable_dispersed_search", false);
    fb_presum_samples = static_cast<std::size_t>(
        std::max<int>(1, config.get_default<int>(unique_name, "filterbank_presum_samples", 480)));
    fb_bins_per_frame =
        static_cast<std::size_t>(samples_per_data_set) / std::max<std::size_t>(1, fb_presum_samples);

    if (dispersed_enabled && fb_bins_per_frame > 0) {
        const float hist_s = config.get_default<float>(unique_name, "dispersion_history_s", 22.0f);
        const float snr_th =
            config.get_default<float>(unique_name, "dispersed_snr_threshold", 7.0f);
        const float dm0_min =
            config.exists(unique_name, "dm0_ratio_min")
                ? config.get<float>(unique_name, "dm0_ratio_min")
                : config.get_default<float>(unique_name, "dm0_veto_ratio", 1.5f);
        const float max_vr = config.get_default<float>(unique_name, "max_veto_beam_ratio", 0.45f);
        const float veto_snr_max = config.get_default<float>(unique_name, "veto_snr_max", 5.0f);
        const uint32_t cooldown_frames = static_cast<uint32_t>(
            std::max<int>(0, config.get_default<int>(unique_name, "cooldown_frames", 200)));
        const std::string notch_spec =
            config.get_default<std::string>(unique_name, "rfi_notch_ranges_mhz", "");
        const auto notch_ranges = parse_notch_ranges_mhz(notch_spec);
        const auto dm_trials = config.get_default<std::vector<double>>(
            unique_name, "dm_trials", {68.0, 175.0, 292.5, 460.8, 527.7, 830.0});
        std::vector<uint32_t> veto_ids;
        for (int b : config.get_default<std::vector<int>>(unique_name, "veto_beam_ids", {})) {
            if (b >= 0 && b < max_beams) {
                veto_ids.push_back(static_cast<uint32_t>(b));
            }
        }
        const double dt_bin_s = static_cast<double>(fb_presum_samples) * sample_period_s;
        const std::size_t cooldown_bins =
            static_cast<std::size_t>(cooldown_frames) * fb_bins_per_frame;
        dispersed_detector.configure(static_cast<std::size_t>(num_local_freq),
                                     static_cast<std::size_t>(max_beams), freq_start_hz * 1.0e-6,
                                     freq_step_hz * 1.0e-6, dt_bin_s, static_cast<double>(hist_s),
                                     dm_trials, veto_ids, snr_th, dm0_min, max_vr, veto_snr_max,
                                     notch_ranges, cooldown_bins);
        INFO_NON_OO("cudaTransientTriggerState: Armed DispersedSweepDetector ({:d}/{:d} active ch, "
                    "{:d} beams, dt_bin={:.2f} ms, ring={:d} bins / max_shift={:d} bins, "
                    "cooldown={:d} frames) [{:s}]",
                    dispersed_detector.active_freq_count(), num_local_freq, max_beams,
                    dt_bin_s * 1e3, dispersed_detector.capacity_bins(),
                    dispersed_detector.max_shift_bins(), cooldown_frames, unique_name.c_str());
    }

    allocate_device_buffers();
}

cudaTransientTriggerState::~cudaTransientTriggerState() {
    free_device_buffers();
}

void cudaTransientTriggerState::allocate_device_buffers() {
    if (!auto_dump_enabled && ring_buffer_depth == 0U) {
        INFO_NON_OO("cudaTransientTriggerState: Skipping VRAM ring buffer allocation "
                    "(auto_dump_enabled=false, ring_buffer_depth=0) [{:s}]",
                    unique_name.c_str());
        return;
    }

    device.set_thread_device();

    const std::size_t total_ring_bytes = static_cast<std::size_t>(ring_buffer_depth) * frame_bytes;
    CHECK_CUDA_ERROR_NON_OO(cudaMalloc(reinterpret_cast<void**>(&d_ring_buffer), total_ring_bytes));

    const std::size_t max_dump_frames =
        static_cast<std::size_t>(pre_trigger_frames + 1 + post_trigger_frames);
    const std::size_t total_dump_bytes = max_dump_frames * frame_bytes;
    CHECK_CUDA_ERROR_NON_OO(cudaHostAlloc(reinterpret_cast<void**>(&h_dump_pinned),
                                          total_dump_bytes, cudaHostAllocDefault));

    CHECK_CUDA_ERROR_NON_OO(cudaStreamCreateWithFlags(&dump_stream, cudaStreamNonBlocking));

    INFO_NON_OO("cudaTransientTriggerState: Allocated Shared VRAM Ring Buffer ({:d} frames, "
                "fmt={:s}, {:.2f} MB, Pinned Dump: {:.2f} MB) [{:s}]",
                ring_buffer_depth, output_format_to_string(input_format),
                static_cast<double>(total_ring_bytes) / (1024.0 * 1024.0),
                static_cast<double>(total_dump_bytes) / (1024.0 * 1024.0), unique_name.c_str());
}

void cudaTransientTriggerState::free_device_buffers() {
    {
        std::lock_guard<std::mutex> tlk(dump_thread_mutex);
        if (dump_worker.joinable()) {
            dump_worker.join();
        }
    }

    device.set_thread_device();

    if (dump_stream) {
        cudaStreamSynchronize(dump_stream);
        cudaStreamDestroy(dump_stream);
        dump_stream = nullptr;
    }
    if (d_ring_buffer) {
        cudaFree(d_ring_buffer);
        d_ring_buffer = nullptr;
    }
    if (h_dump_pinned) {
        cudaFreeHost(h_dump_pinned);
        h_dump_pinned = nullptr;
    }
}

void cudaTransientTriggerState::dispatch_candidate_dump(uint32_t trigger_frame,
                                                        const TransientFrameMetrics& metrics) {

    if (d_ring_buffer == nullptr || h_dump_pinned == nullptr || dump_stream == nullptr
        || ring_buffer_depth == 0U) {
        WARN_NON_OO("TransientTrigger: Ring buffer disabled on [{:s}]; cannot dump frame {:d}",
                    unique_name.c_str(), trigger_frame);
        return;
    }

    if (dump_in_flight.exchange(true)) {
        WARN_NON_OO("TransientTrigger: Candidate dump already in flight on [{:s}]; skipping "
                    "overlapping dump for frame {:d}",
                    unique_name.c_str(), trigger_frame);
        return;
    }

    std::lock_guard<std::mutex> tlk(dump_thread_mutex);
    if (dump_worker.joinable()) {
        dump_worker.join();
    }

    TransientTriggerConfig current_config = cudaTransientTriggerCommand::get_shared_config();
    const uint32_t pre = std::min(current_config.pre_trigger_frames, this->pre_trigger_frames);
    const uint32_t post = std::min(current_config.post_trigger_frames, this->post_trigger_frames);

    const uint32_t start_frame = (trigger_frame > pre) ? (trigger_frame - pre) : 0;
    const uint32_t end_frame = trigger_frame + post;
    const uint32_t num_frames_to_dump = end_frame - start_frame + 1;

    DEBUG(
        "TransientTrigger: Dispatching dump for candidate window frames [{:d}..{:d}] ({:d} frames)",
        start_frame, end_frame, num_frames_to_dump);

    for (uint32_t f_idx = 0; f_idx < num_frames_to_dump; ++f_idx) {
        const uint32_t target_frame = start_frame + f_idx;
        const uint32_t slot = target_frame % ring_buffer_depth;

        const std::uint8_t* d_src = d_ring_buffer + slot * frame_bytes;
        std::uint8_t* h_dst = h_dump_pinned + f_idx * frame_bytes;

        CHECK_CUDA_ERROR_NON_OO(
            cudaMemcpyAsync(h_dst, d_src, frame_bytes, cudaMemcpyDeviceToHost, dump_stream));
    }

    std::string dump_dir =
        !this->dump_directory.empty() ? this->dump_directory : current_config.dump_directory;
    std::size_t total_bytes = static_cast<std::size_t>(num_frames_to_dump) * frame_bytes;
    cudaStream_t stream_to_sync = dump_stream;
    const std::uint8_t* host_data = h_dump_pinned;
    std::string stage_tag = unique_name;
    std::replace(stage_tag.begin(), stage_tag.end(), '/', '_');
    const std::string fmt_name = output_format_to_string(input_format);
    const float fmt_scale = input_scale;

    dump_worker = std::thread([this, dump_dir, trigger_frame, start_frame, end_frame,
                               num_frames_to_dump, total_bytes, stream_to_sync, host_data, metrics,
                               stage_tag, fmt_name, fmt_scale]() {
        struct ScopeReset {
            std::atomic<bool>& flag;
            ~ScopeReset() {
                flag.store(false);
            }
        } reset_guard{this->dump_in_flight};

        try {
            this->device.set_thread_device();
            CHECK_CUDA_ERROR_NON_OO(cudaStreamSynchronize(stream_to_sync));

            std::filesystem::create_directories(dump_dir);

            std::error_code ec;
            auto space_info = std::filesystem::space(dump_dir, ec);
            if (!ec) {
                uint64_t free_gb = space_info.available / (1024ULL * 1024ULL * 1024ULL);
                uint32_t min_free =
                    cudaTransientTriggerCommand::get_shared_config().min_free_disk_gb;
                if (free_gb < min_free) {
                    ERROR_NON_OO("TransientTrigger: DISK SAFETY TRIP! Free disk space ({:d} GB) < "
                                 "min_free_disk_gb ({:d} GB). Dump aborted to protect filesystem!",
                                 free_gb, min_free);
                    return;
                }
            }

            auto now = std::chrono::system_clock::now();
            auto now_ms =
                std::chrono::duration_cast<std::chrono::milliseconds>(now.time_since_epoch())
                    .count();

            std::string base_path = fmt::format("{:s}/candidate_{:s}_frame_{:08d}_{:d}", dump_dir,
                                                stage_tag, trigger_frame, now_ms);
            std::string raw_path = base_path + ".raw";
            std::string json_path = base_path + ".json";

            std::ofstream raw_file(raw_path, std::ios::binary);
            if (raw_file.is_open()) {
                raw_file.write(reinterpret_cast<const char*>(host_data), total_bytes);
                raw_file.close();
            }

            nlohmann::json meta_json;
            meta_json["trigger_frame"] = trigger_frame;
            meta_json["start_frame"] = start_frame;
            meta_json["end_frame"] = end_frame;
            meta_json["num_dump_frames"] = num_frames_to_dump;
            meta_json["total_bytes"] = total_bytes;
            meta_json["input_format"] = fmt_name;
            meta_json["input_scale"] = fmt_scale;
            meta_json["stage"] = stage_tag;
            meta_json["timestamp_epoch_ms"] = now_ms;
            meta_json["flagged_channels"] = metrics.flagged_channels;
            meta_json["mean_sk"] = metrics.mean_sk;
            meta_json["median_sk"] = metrics.median_sk;
            meta_json["min_sk"] = metrics.min_sk;
            meta_json["max_sk"] = metrics.max_sk;
            meta_json["mean_r01"] = metrics.mean_r01;
            meta_json["peak_beam_id"] = metrics.peak_beam_id;
            meta_json["veto_excess_ratio"] = metrics.veto_excess_ratio;

            std::ofstream json_file(json_path);
            if (json_file.is_open()) {
                json_file << meta_json.dump(4);
                json_file.close();
            }

            {
                std::lock_guard<std::mutex> lk(cudaTransientTriggerCommand::_global_mutex);
                cudaTransientTriggerCommand::_last_dump_path = raw_path;
            }

            INFO_NON_OO("TransientTrigger: Successfully saved candidate dump to {:s} ({:.2f} MB)",
                        raw_path, static_cast<double>(total_bytes) / (1024.0 * 1024.0));
        } catch (const std::exception& e) {
            ERROR_NON_OO("TransientTrigger: Failed to write candidate dump: {:s}", e.what());
        }
    });
}

// -----------------------------------------------------------------------------
// cudaTransientTriggerCommand Implementation
// -----------------------------------------------------------------------------

cudaTransientTriggerCommand::cudaTransientTriggerCommand(Config& config,
                                                         const std::string& unique_name,
                                                         bufferContainer& host_buffers,
                                                         cudaDeviceInterface& device, int inst,
                                                         std::shared_ptr<cudaCommandState> state) :
    cudaCommand(config, unique_name, host_buffers, device, inst, state,
                "cudaTransientTriggerCommand") {

    _num_local_freq = config.get<int>(unique_name, "num_local_freq");
    _samples_per_data_set = config.get<int>(unique_name, "samples_per_data_set");
    _buffer_depth = config.get<int>(unique_name, "buffer_depth");
    _max_beams = config.get_default<int>(unique_name, "max_beams", 2);
    _rfi_chunk_size = static_cast<std::size_t>(
        std::max<int>(1, config.get_default<int>(unique_name, "rfi_chunk_size", 256)));

    const std::string fallback_beams =
        config.get_default<std::string>(unique_name, "gpu_mem_formed_beams", "cleaned_beams");
    _gpu_mem_cleaned_beams =
        config.get_default<std::string>(unique_name, "gpu_mem_cleaned_beams", fallback_beams);
    _gpu_mem_output =
        config.get_default<std::string>(unique_name, "gpu_mem_output", _gpu_mem_cleaned_beams);
    _gpu_mem_rfi_mask = config.get_default<std::string>(unique_name, "gpu_mem_rfi_mask", "");

    gpu_buffers_used.push_back(std::make_tuple(_gpu_mem_cleaned_beams, true, false, false));
    if (_gpu_mem_output != _gpu_mem_cleaned_beams) {
        gpu_buffers_used.push_back(std::make_tuple(_gpu_mem_output, false, true, false));
        device.register_gpu_memory_name(_gpu_mem_output);
    }
    if (!_gpu_mem_rfi_mask.empty()) {
        gpu_buffers_used.push_back(std::make_tuple(_gpu_mem_rfi_mask, true, false, false));
    }

    device.set_thread_device();
    const std::size_t metrics_bytes =
        static_cast<std::size_t>(_max_beams) * static_cast<std::size_t>(_num_local_freq)
        * sizeof(float2);
    CHECK_CUDA_ERROR_NON_OO(cudaMalloc(reinterpret_cast<void**>(&_d_metrics), metrics_bytes));
    CHECK_CUDA_ERROR_NON_OO(cudaHostAlloc(reinterpret_cast<void**>(&_h_metrics_pinned),
                                          metrics_bytes, cudaHostAllocDefault));
    if (_max_beams >= 2) {
        CHECK_CUDA_ERROR_NON_OO(cudaMalloc(reinterpret_cast<void**>(&_d_subframe_metrics),
                                           sizeof(TransientSubframeMetrics)));
        CHECK_CUDA_ERROR_NON_OO(
            cudaHostAlloc(reinterpret_cast<void**>(&_h_subframe_metrics_pinned),
                          sizeof(TransientSubframeMetrics), cudaHostAllocDefault));
        const std::size_t scratch_elems = 256ULL * static_cast<std::size_t>(std::min(_max_beams, 64));
        CHECK_CUDA_ERROR_NON_OO(cudaMalloc(reinterpret_cast<void**>(&_d_subframe_chunk_power),
                                           scratch_elems * sizeof(float)));
    }

    cudaTransientTriggerState* st_init = get_state();
    if (st_init && st_init->dispersed_enabled && st_init->fb_bins_per_frame > 0) {
        _fb_frame_elems = st_init->fb_bins_per_frame * static_cast<std::size_t>(_num_local_freq)
                          * static_cast<std::size_t>(_max_beams);
        CHECK_CUDA_ERROR_NON_OO(cudaMalloc(reinterpret_cast<void**>(&_d_fb_frame),
                                           _fb_frame_elems * sizeof(float)));
        CHECK_CUDA_ERROR_NON_OO(cudaHostAlloc(reinterpret_cast<void**>(&_h_fb_pinned),
                                              _fb_frame_elems * sizeof(float),
                                              cudaHostAllocDefault));
    }

    {
        std::lock_guard<std::mutex> lock(_global_mutex);
        _shared_config.enabled = config.get_default<bool>(unique_name, "enabled", true);
        _shared_config.sk_threshold = config.get_default<float>(unique_name, "sk_threshold", 0.08f);
        _shared_config.rfi_threshold =
            config.get_default<float>(unique_name, "rfi_threshold", 0.30f);
        _shared_config.min_flagged_channels =
            static_cast<uint32_t>(config.get_default<int>(unique_name, "min_flagged_channels", 8));
        _shared_config.auto_dump_enabled =
            config.get_default<bool>(unique_name, "auto_dump_enabled", true);
        _shared_config.ring_buffer_depth = static_cast<uint32_t>(std::max<int>(
            0, config.get_default<int>(unique_name, "ring_buffer_depth",
                                       _shared_config.auto_dump_enabled ? 16 : 0)));
        _shared_config.pre_trigger_frames =
            static_cast<uint32_t>(config.get_default<int>(unique_name, "pre_trigger_frames", 4));
        _shared_config.post_trigger_frames =
            static_cast<uint32_t>(config.get_default<int>(unique_name, "post_trigger_frames", 4));
        _shared_config.dump_directory =
            config.get_default<std::string>(unique_name, "dump_directory", "./transient_dumps");
        _shared_config.cooldown_frames =
            static_cast<uint32_t>(config.get_default<int>(unique_name, "cooldown_frames", 200));
        _shared_config.min_free_disk_gb =
            static_cast<uint32_t>(config.get_default<int>(unique_name, "min_free_disk_gb", 20));
        _shared_config.max_auto_dumps =
            static_cast<uint32_t>(config.get_default<int>(unique_name, "max_auto_dumps", 20));
        _shared_config.enable_multibeam_veto =
            config.get_default<bool>(unique_name, "enable_multibeam_veto", true);
        _shared_config.min_sidelobe_confidence =
            config.get_default<float>(unique_name, "min_sidelobe_confidence", 0.5f);
        _shared_config.max_sidelobe_ratio =
            config.get_default<float>(unique_name, "max_sidelobe_ratio", 0.70f);
        _shared_config.subframe_chunk_samples = static_cast<uint32_t>(
            std::max<int>(16, config.get_default<int>(unique_name, "subframe_chunk_samples", 256)));

        const std::string fmt_str =
            config.get_default<std::string>(unique_name, "input_format", "complex64");
        _shared_config.input_format = parse_output_format(fmt_str);
        _shared_config.input_scale = config.get_default<float>(
            unique_name, "input_scale", default_output_scale(_shared_config.input_format));
        _shared_config.veto_beam_ids.clear();
        for (int b : config.get_default<std::vector<int>>(unique_name, "veto_beam_ids", {})) {
            if (b >= 0 && b < _max_beams) {
                _shared_config.veto_beam_ids.push_back(static_cast<uint32_t>(b));
            }
        }
        _shared_config.max_veto_beam_ratio =
            config.get_default<float>(unique_name, "max_veto_beam_ratio", 0.45f);
        _shared_config.enable_dispersed_search =
            config.get_default<bool>(unique_name, "enable_dispersed_search", false);
        _shared_config.dm0_ratio_min =
            config.exists(unique_name, "dm0_ratio_min")
                ? config.get<float>(unique_name, "dm0_ratio_min")
                : config.get_default<float>(unique_name, "dm0_veto_ratio", 1.5f);
        _shared_config.rfi_notch_ranges_mhz =
            config.get_default<std::string>(unique_name, "rfi_notch_ranges_mhz", "");
        _shared_config.alerts_jsonl_path =
            config.get_default<std::string>(unique_name, "alerts_jsonl_path", "");

        if (!_endpoints_registered) {
            auto& rest = restServer::instance();

            auto status_cb = [](connectionInstance& conn) {
                nlohmann::json reply;
                std::lock_guard<std::mutex> lk(_global_mutex);
                reply["version"] =
                    "cudaTransientTriggerCommand v2.0 (Multi-Format + Veto Beam + Dispersed Sweep)";
                reply["enabled"] = _shared_config.enabled;
                reply["input_format"] = output_format_to_string(_shared_config.input_format);
                reply["sk_threshold"] = _shared_config.sk_threshold;
                reply["rfi_threshold"] = _shared_config.rfi_threshold;
                reply["min_flagged_channels"] = _shared_config.min_flagged_channels;
                reply["ring_buffer_depth"] = _shared_config.ring_buffer_depth;
                reply["pre_trigger_frames"] = _shared_config.pre_trigger_frames;
                reply["post_trigger_frames"] = _shared_config.post_trigger_frames;
                reply["dump_directory"] = _shared_config.dump_directory;
                reply["auto_dump_enabled"] = _shared_config.auto_dump_enabled;
                reply["cooldown_frames"] = _shared_config.cooldown_frames;
                reply["min_free_disk_gb"] = _shared_config.min_free_disk_gb;
                reply["max_auto_dumps"] = _shared_config.max_auto_dumps;
                reply["auto_dumps_written"] = _auto_dumps_written.load();
                reply["total_triggers_fired"] = _total_triggers_fired;
                reply["total_dispersed_alerts"] = _total_dispersed_alerts;
                reply["last_dump_path"] = _last_dump_path;
                reply["last_trigger_frame"] = _last_trigger_metrics.frame_id;
                reply["last_trigger_flagged_channels"] = _last_trigger_metrics.flagged_channels;
                reply["last_trigger_mean_sk"] = _last_trigger_metrics.mean_sk;
                reply["last_trigger_median_sk"] = _last_trigger_metrics.median_sk;
                reply["last_trigger_min_sk"] = _last_trigger_metrics.min_sk;
                reply["last_trigger_max_sk"] = _last_trigger_metrics.max_sk;
                reply["last_trigger_mean_r01"] = _last_trigger_metrics.mean_r01;
                reply["enable_multibeam_veto"] = _shared_config.enable_multibeam_veto;
                reply["veto_beam_ids"] = _shared_config.veto_beam_ids;
                reply["max_veto_beam_ratio"] = _shared_config.max_veto_beam_ratio;
                reply["min_sidelobe_confidence"] = _shared_config.min_sidelobe_confidence;
                reply["max_sidelobe_ratio"] = _shared_config.max_sidelobe_ratio;
                reply["max_sidelobe_confidence"] = _last_trigger_metrics.max_sidelobe_confidence;
                reply["sidelobe_ratio"] = _last_trigger_metrics.sidelobe_ratio;
                reply["veto_excess_ratio"] = _last_trigger_metrics.veto_excess_ratio;
                reply["peak_beam_id"] = _last_trigger_metrics.peak_beam_id;
                reply["enable_dispersed_search"] = _shared_config.enable_dispersed_search;
                reply["last_dispersed_event"] = {
                    {"beam_id", _last_dispersed_event.beam_id},
                    {"dm", _last_dispersed_event.dm},
                    {"snr", _last_dispersed_event.snr},
                    {"snr_dm0", _last_dispersed_event.snr_dm0},
                    {"dm0_ratio", _last_dispersed_event.dm0_ratio},
                    {"veto_snr", _last_dispersed_event.veto_snr},
                    {"veto_ratio", _last_dispersed_event.veto_ratio},
                    {"width_ms", _last_dispersed_event.width_ms},
                    {"toa_unix_ns", _last_dispersed_event.toa_unix_ns},
                    {"sweep_s", _last_dispersed_event.sweep_s},
                };

                conn.send_json_reply(reply);
            };
            rest.register_get_callback("/transient_trigger/status", status_cb);

            auto set_thresholds_cb = [](connectionInstance& conn, nlohmann::json& j) {
                try {
                    std::lock_guard<std::mutex> lk(_global_mutex);
                    if (j.contains("sk_threshold")) {
                        _shared_config.sk_threshold = j["sk_threshold"];
                    }
                    if (j.contains("rfi_threshold")) {
                        _shared_config.rfi_threshold = j["rfi_threshold"];
                    }
                    if (j.contains("min_flagged_channels")) {
                        _shared_config.min_flagged_channels = j["min_flagged_channels"];
                    }
                    if (j.contains("cooldown_frames")) {
                        _shared_config.cooldown_frames = j["cooldown_frames"];
                    }
                    if (j.contains("min_free_disk_gb")) {
                        _shared_config.min_free_disk_gb = j["min_free_disk_gb"];
                    }
                    if (j.contains("max_auto_dumps")) {
                        _shared_config.max_auto_dumps = j["max_auto_dumps"];
                    }
                    if (j.contains("auto_dump_enabled")) {
                        _shared_config.auto_dump_enabled = j["auto_dump_enabled"];
                    }
                    if (j.contains("enable_multibeam_veto")) {
                        _shared_config.enable_multibeam_veto = j["enable_multibeam_veto"];
                    }
                    if (j.contains("min_sidelobe_confidence")) {
                        _shared_config.min_sidelobe_confidence = j["min_sidelobe_confidence"];
                    }
                    if (j.contains("max_sidelobe_ratio")) {
                        _shared_config.max_sidelobe_ratio = j["max_sidelobe_ratio"];
                    }
                    if (j.contains("max_veto_beam_ratio")) {
                        _shared_config.max_veto_beam_ratio = j["max_veto_beam_ratio"];
                    }
                    if (j.contains("veto_beam_ids") && j["veto_beam_ids"].is_array()) {
                        _shared_config.veto_beam_ids.clear();
                        for (const auto& elem : j["veto_beam_ids"]) {
                            const int b = elem.get<int>();
                            if (b >= 0) {
                                _shared_config.veto_beam_ids.push_back(static_cast<uint32_t>(b));
                            }
                        }
                    }
                    if (j.contains("reset_quota") && j["reset_quota"].get<bool>()) {
                        _auto_dumps_written.store(0);
                        INFO_NON_OO("TransientTrigger: Auto-dump quota reset to 0");
                    }
                    conn.send_text_reply("Transient trigger thresholds updated successfully\n");
                } catch (const std::exception& e) {
                    conn.send_error(e.what(), HTTP_RESPONSE::BAD_REQUEST);
                }
            };
            rest.register_post_callback("/transient_trigger/set_thresholds", set_thresholds_cb);

            auto manual_trig_cb = [](connectionInstance& conn, nlohmann::json&) {
                _manual_trigger_count++;
                INFO_NON_OO("TransientTrigger: Manual trigger requested via REST (count={:d})",
                            _manual_trigger_count.load());
                conn.send_text_reply("Manual candidate dump trigger queued\n");
            };
            rest.register_post_callback("/transient_trigger/manual_trigger", manual_trig_cb);
            auto manual_trig_get_cb = [](connectionInstance& conn) {
                _manual_trigger_count++;
                conn.send_text_reply("Manual candidate dump trigger queued\n");
            };
            rest.register_get_callback("/transient_trigger/manual_trigger", manual_trig_get_cb);

            auto enable_cb = [](connectionInstance& conn, nlohmann::json& j) {
                try {
                    bool en = j.value("enabled", true);
                    std::lock_guard<std::mutex> lk(_global_mutex);
                    _shared_config.enabled = en;
                    INFO_NON_OO("TransientTrigger: Monitoring {:s}", en ? "ENABLED" : "DISABLED");
                    conn.send_text_reply(fmt::format("Transient trigger monitoring {:s}\n",
                                                     en ? "enabled" : "disabled"));
                } catch (const std::exception& e) {
                    conn.send_error(e.what(), HTTP_RESPONSE::BAD_REQUEST);
                }
            };
            rest.register_post_callback("/transient_trigger/enable", enable_cb);

            _endpoints_registered = true;
        }
    }
}

cudaTransientTriggerCommand::~cudaTransientTriggerCommand() {
    device.set_thread_device();
    if (_d_metrics) {
        cudaFree(_d_metrics);
        _d_metrics = nullptr;
    }
    if (_h_metrics_pinned) {
        cudaFreeHost(_h_metrics_pinned);
        _h_metrics_pinned = nullptr;
    }
    if (_d_subframe_chunk_power) {
        cudaFree(_d_subframe_chunk_power);
        _d_subframe_chunk_power = nullptr;
    }
    if (_d_subframe_metrics) {
        cudaFree(_d_subframe_metrics);
        _d_subframe_metrics = nullptr;
    }
    if (_h_subframe_metrics_pinned) {
        cudaFreeHost(_h_subframe_metrics_pinned);
        _h_subframe_metrics_pinned = nullptr;
    }
    if (_d_fb_frame) {
        cudaFree(_d_fb_frame);
        _d_fb_frame = nullptr;
    }
    if (_h_fb_pinned) {
        cudaFreeHost(_h_fb_pinned);
        _h_fb_pinned = nullptr;
    }
}

cudaTransientTriggerState* cudaTransientTriggerCommand::get_state() {
    return static_cast<cudaTransientTriggerState*>(command_state.get());
}

cudaEvent_t cudaTransientTriggerCommand::execute(cudaPipelineState& /*pipestate*/,
                                                 const std::vector<cudaEvent_t>& pre_events) {

    pre_execute();
    _pending_eval = false;
    _pending_fb = false;

    cudaTransientTriggerState* state = get_state();
    if (!state) {
        return record_end_event();
    }

    void* input_memory = device.get_gpu_memory_array(_gpu_mem_cleaned_beams, gpu_frame_id,
                                                     _gpu_buffer_depth, state->frame_bytes);

    if (!input_memory) {
        return record_end_event();
    }

    if (_gpu_mem_output != _gpu_mem_cleaned_beams) {
        std::shared_ptr<metadataObject> meta =
            device.get_gpu_memory_array_metadata(_gpu_mem_cleaned_beams, gpu_frame_id);
        if (meta) {
            device.claim_gpu_memory_array_metadata(_gpu_mem_output, gpu_frame_id, meta);
        }
    }

    if (pre_events[cuda_stream_id]) {
        CHECK_CUDA_ERROR(
            cudaStreamWaitEvent(device.getStream(cuda_stream_id), pre_events[cuda_stream_id], 0));
    }

    record_start_event();
    cudaStream_t stream = device.getStream(cuda_stream_id);

    if (_gpu_mem_output != _gpu_mem_cleaned_beams) {
        void* output_memory = device.get_gpu_memory_array(_gpu_mem_output, gpu_frame_id,
                                                          _gpu_buffer_depth, state->frame_bytes);
        if (output_memory) {
            CHECK_CUDA_ERROR_NON_OO(cudaMemcpyAsync(output_memory, input_memory, state->frame_bytes,
                                                    cudaMemcpyDeviceToDevice, stream));
        }
    }

    const std::uint8_t* d_mask_ptr = nullptr;
    if (!_gpu_mem_rfi_mask.empty()) {
        const std::size_t n_chunks =
            (static_cast<std::size_t>(_samples_per_data_set) + _rfi_chunk_size - 1)
            / _rfi_chunk_size;
        const std::size_t mask_bytes =
            n_chunks * static_cast<std::size_t>(_num_local_freq) * sizeof(std::uint8_t);
        void* mask_mem = device.get_gpu_memory_array(_gpu_mem_rfi_mask, gpu_frame_id,
                                                     _gpu_buffer_depth, mask_bytes);
        if (mask_mem) {
            d_mask_ptr = reinterpret_cast<const std::uint8_t*>(mask_mem);
        }
    }

    uint32_t frame_seq = 0;
    {
        std::lock_guard<std::mutex> lock(state->state_mutex);
        frame_seq = state->frames_processed++;
        if (state->d_ring_buffer != nullptr && state->ring_buffer_depth > 0U) {
            const uint32_t current_slot = frame_seq % state->ring_buffer_depth;
            std::uint8_t* ring_dest = state->d_ring_buffer + current_slot * state->frame_bytes;
            CHECK_CUDA_ERROR_NON_OO(cudaMemcpyAsync(ring_dest, input_memory, state->frame_bytes,
                                                    cudaMemcpyDeviceToDevice, stream));
        }
    }

    TransientTriggerConfig current_config = get_shared_config();

    if (current_config.enabled && _d_metrics && _h_metrics_pinned) {
        const std::size_t veto_b =
            !current_config.veto_beam_ids.empty()
                ? static_cast<std::size_t>(current_config.veto_beam_ids.front())
                : ((state->max_beams >= 2) ? static_cast<std::size_t>(state->max_beams - 1) : 1U);

        launch_transient_detection_metrics_allbeams_formatted(
            input_memory, _d_metrics, static_cast<std::size_t>(state->samples_per_data_set),
            static_cast<std::size_t>(state->num_local_freq),
            static_cast<std::size_t>(state->max_beams), static_cast<std::size_t>(state->max_beams),
            stream, d_mask_ptr, _rfi_chunk_size, state->input_format, state->input_scale, veto_b);

        const std::size_t metrics_bytes = static_cast<std::size_t>(state->max_beams)
                                          * static_cast<std::size_t>(state->num_local_freq)
                                          * sizeof(float2);
        CHECK_CUDA_ERROR_NON_OO(cudaMemcpyAsync(_h_metrics_pinned, _d_metrics, metrics_bytes,
                                                cudaMemcpyDeviceToHost, stream));
        if (state->max_beams >= 2 && _d_subframe_metrics && _h_subframe_metrics_pinned) {
            launch_transient_subframe_coincidence_formatted(
                input_memory, _d_subframe_metrics,
                static_cast<std::size_t>(state->samples_per_data_set),
                static_cast<std::size_t>(state->num_local_freq),
                static_cast<std::size_t>(state->max_beams),
                static_cast<std::size_t>(state->max_beams),
                static_cast<std::size_t>(current_config.subframe_chunk_samples), stream,
                d_mask_ptr, _rfi_chunk_size, _d_subframe_chunk_power, state->input_format,
                state->input_scale, current_config.veto_beam_mask());
            CHECK_CUDA_ERROR_NON_OO(cudaMemcpyAsync(_h_subframe_metrics_pinned, _d_subframe_metrics,
                                                    sizeof(TransientSubframeMetrics),
                                                    cudaMemcpyDeviceToHost, stream));
        }
        if (state->dispersed_enabled && _d_fb_frame && _h_fb_pinned && _fb_frame_elems > 0) {
            launch_reduce_beam_filterbank_formatted(
                input_memory, _d_fb_frame, static_cast<std::size_t>(state->samples_per_data_set),
                static_cast<std::size_t>(state->num_local_freq),
                static_cast<std::size_t>(state->max_beams),
                static_cast<std::size_t>(state->max_beams), state->fb_presum_samples, stream, 1,
                d_mask_ptr, _rfi_chunk_size, state->input_format, state->input_scale);
            CHECK_CUDA_ERROR_NON_OO(cudaMemcpyAsync(_h_fb_pinned, _d_fb_frame,
                                                    _fb_frame_elems * sizeof(float),
                                                    cudaMemcpyDeviceToHost, stream));
            _pending_fb = true;
        }
        _pending_eval = true;
        _pending_frame_seq = frame_seq;
        _pending_config = current_config;
    }

    return record_end_event();
}

void cudaTransientTriggerCommand::finalize_frame() {
    cudaCommand::finalize_frame();
    if (!_pending_eval || !_h_metrics_pinned) {
        return;
    }
    _pending_eval = false;
    const bool run_fb = _pending_fb;
    _pending_fb = false;

    cudaTransientTriggerState* state = get_state();
    if (!state) {
        return;
    }

    const TransientTriggerConfig& current_config = _pending_config;
    const uint32_t frame_seq = _pending_frame_seq;

    auto now_ns = static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                            std::chrono::system_clock::now().time_since_epoch())
                                            .count());

    const TransientSubframeMetrics* sub_ptr =
        (state->max_beams >= 2 && _h_subframe_metrics_pinned) ? _h_subframe_metrics_pinned
                                                              : nullptr;
    const std::uint64_t veto_mask = current_config.veto_beam_mask();
    TransientFrameMetrics frame_metrics;
    bool have_best = false;
    for (int b = 0; b < state->max_beams; ++b) {
        if (b < 64 && ((veto_mask >> b) & 1ULL) != 0ULL) {
            continue;
        }
        const float2* beam_metrics =
            _h_metrics_pinned + static_cast<std::size_t>(b) * state->num_local_freq;
        TransientFrameMetrics cand = evaluate_transient_decision(
            beam_metrics, static_cast<std::size_t>(state->num_local_freq), current_config,
            frame_seq, now_ns, sub_ptr);
        if (sub_ptr == nullptr || sub_ptr->valid_chunks == 0U) {
            cand.peak_beam_id = static_cast<uint32_t>(b);
        }
        const bool cand_matches_sub =
            (sub_ptr != nullptr && sub_ptr->valid_chunks > 0U
             && sub_ptr->peak_beam_id == static_cast<uint32_t>(b));
        const bool best_matches_sub =
            have_best && (sub_ptr != nullptr && sub_ptr->valid_chunks > 0U
                          && sub_ptr->peak_beam_id == frame_metrics.peak_beam_id);
        if (!have_best
            || (cand.trigger_fired && !frame_metrics.trigger_fired)
            || (cand.trigger_fired == frame_metrics.trigger_fired
                && ((cand_matches_sub && !best_matches_sub)
                    || (cand_matches_sub == best_matches_sub
                        && cand.flagged_channels > frame_metrics.flagged_channels)))) {
            frame_metrics = cand;
            if (!cand_matches_sub && cand.trigger_fired) {
                frame_metrics.peak_beam_id = static_cast<uint32_t>(b);
            }
            have_best = true;
        }
    }

    std::lock_guard<std::mutex> lock(state->state_mutex);

    // Optional multi-second dispersed-sweep monitor
    if (run_fb && state->dispersed_enabled && _h_fb_pinned) {
        const auto events = state->dispersed_detector.push_frame(
            _h_fb_pinned, state->fb_bins_per_frame, static_cast<std::size_t>(state->max_beams),
            now_ns);
        for (const auto& ev : events) {
            {
                std::lock_guard<std::mutex> lk(_global_mutex);
                _total_dispersed_alerts++;
                _last_dispersed_event = ev;
                if (!current_config.alerts_jsonl_path.empty()) {
                    try {
                        nlohmann::json rec = {
                            {"stage", state->unique_name},
                            {"beam_id", ev.beam_id},
                            {"dm", ev.dm},
                            {"snr", ev.snr},
                            {"snr_dm0", ev.snr_dm0},
                            {"dm0_ratio", ev.dm0_ratio},
                            {"veto_snr", ev.veto_snr},
                            {"veto_ratio", ev.veto_ratio},
                            {"width_ms", ev.width_ms},
                            {"toa_unix_ns", ev.toa_unix_ns},
                            {"sweep_s", ev.sweep_s},
                        };
                        std::ofstream af(current_config.alerts_jsonl_path, std::ios::app);
                        if (af.is_open()) {
                            af << rec.dump() << "\n";
                        }
                    } catch (...) {
                    }
                }
            }
            INFO_NON_OO("DISPERSED TRANSIENT ALERT! [{:s}] beam={:d} DM={:.2f} S/N={:.2f} "
                        "dm0_ratio={:.2f} veto_snr={:.2f} width={:.2f}ms sweep={:.2f}s",
                        state->unique_name.c_str(), ev.beam_id, ev.dm, ev.snr, ev.dm0_ratio,
                        ev.veto_snr, ev.width_ms, ev.sweep_s);
            if (frame_seq >= state->cooldown_until_frame) {
                frame_metrics.trigger_fired = true;
                frame_metrics.peak_beam_id = ev.beam_id;
            }
        }
    }

    bool is_manual_trigger = false;
    uint32_t current_manual_count = _manual_trigger_count.load();
    if (state->last_manual_trigger_id != current_manual_count) {
        state->last_manual_trigger_id = current_manual_count;
        frame_metrics.trigger_fired = true;
        is_manual_trigger = true;
        INFO_NON_OO("TransientTrigger: Manual trigger executed on frame {:d} [{:s}]", frame_seq,
                    state->unique_name.c_str());
    }

    if (!is_manual_trigger && frame_seq < state->cooldown_until_frame) {
        frame_metrics.trigger_fired = false;
    }

    if (frame_metrics.trigger_fired) {
        {
            std::lock_guard<std::mutex> lk(_global_mutex);
            _total_triggers_fired++;
            _last_trigger_metrics = frame_metrics;
        }

        INFO_NON_OO("TRANSIENT DETECTED! Frame {:d} [{:s}]: Beam={:d}, FlaggedCh={:d}/{:d}, "
                    "MeanSK={:.3f}, MeanR01={:.3f}, VetoRatio={:.3f}",
                    frame_seq, state->unique_name.c_str(), frame_metrics.peak_beam_id,
                    frame_metrics.flagged_channels, state->num_local_freq, frame_metrics.mean_sk,
                    frame_metrics.mean_r01, frame_metrics.veto_excess_ratio);

        // Always apply refractory cooldown even when auto_dump_enabled == false so alert
        // telemetry cannot storm every frame.
        if (!is_manual_trigger) {
            state->cooldown_until_frame =
                std::max(state->cooldown_until_frame, frame_seq + current_config.cooldown_frames);
        }

        if (!is_manual_trigger && _auto_dumps_written.load() >= current_config.max_auto_dumps) {
            WARN_NON_OO("TransientTrigger: Auto-dump quota reached ({:d}/{:d}) on [{:s}]. Dump "
                        "skipped! Reset quota or increase max_auto_dumps via REST.",
                        _auto_dumps_written.load(), current_config.max_auto_dumps,
                        state->unique_name.c_str());
        } else if (current_config.auto_dump_enabled && !state->dump_pending
                   && state->d_ring_buffer != nullptr && state->ring_buffer_depth > 0U) {
            state->dump_pending = true;
            state->dump_trigger_frame = frame_seq;
            state->dump_target_frame =
                frame_seq + std::min(current_config.post_trigger_frames, state->post_trigger_frames);
            state->dump_metrics = frame_metrics;

            state->cooldown_until_frame = state->dump_target_frame + current_config.cooldown_frames;
            if (!is_manual_trigger) {
                _auto_dumps_written++;
            }
        }
    }

    if (state->dump_pending && frame_seq >= state->dump_target_frame) {
        state->dispatch_candidate_dump(state->dump_trigger_frame, state->dump_metrics);
        state->dump_pending = false;
    }
}

} // namespace kotekan
