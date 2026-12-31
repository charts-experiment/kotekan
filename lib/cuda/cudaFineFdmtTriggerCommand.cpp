#include "cudaFineFdmtTriggerCommand.hpp"

#include "../stages/chartsGpuFdmtBridge.hpp"
#include "chartsMetadata.hpp"
#include "cudaUtils.hpp"
#include "gpuCommand.hpp"
#include "kotekanLogging.hpp"
#include "prometheusMetrics.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <deque>
#include <map>
#include <mutex>
#include <thread>
#include <tuple>
#include <vector>

using kotekan::bufferContainer;
using kotekan::Config;
using kotekan::cudaFineFdmtTriggerCommand;
using kotekan::prometheus::Metrics;
using nlohmann::json;

REGISTER_CUDA_COMMAND(cudaFineFdmtTriggerCommand);

namespace kotekan {

namespace {

uint64_t current_unix_ns() {
    return static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::system_clock::now().time_since_epoch())
            .count());
}

} // namespace

/**
 * @brief Coordinates multi-subband GPU ingest events and asynchronous candidate collection
 *        for all ``cudaFineFdmtTriggerCommand`` instances sharing one ``endpoint_prefix`` on GPU 0.
 */
class SharedGpuFdmtCoordinator {
public:
    SharedGpuFdmtCoordinator(const std::string& key, const GpuFineFdmtConfig& cfg, int gpu_id) :
        _key(key), _gpu_id(gpu_id), _n_subbands(std::max<std::size_t>(1U, cfg.subbands.size())),
        _metric_last_ms(Metrics::instance().add_gauge("kotekan_gpu_fdmt_last_frame_ms", key)),
        _metric_frames(Metrics::instance().add_counter("kotekan_gpu_fdmt_frames_total", key)),
        _metric_alerts(Metrics::instance().add_counter("kotekan_gpu_fdmt_alerts_total", key)),
        _metric_vram_mib(Metrics::instance().add_gauge("kotekan_gpu_fdmt_vram_mib", key)) {
        _engine.configure(cfg, gpu_id);
        CHECK_CUDA_ERROR_NON_OO(cudaSetDevice(_gpu_id));
        CHECK_CUDA_ERROR_NON_OO(
            cudaStreamCreateWithFlags(&_collect_stream, cudaStreamNonBlocking));
        _ingest_events.resize(_n_subbands, nullptr);
        for (std::size_t s = 0; s < _n_subbands; ++s) {
            CHECK_CUDA_ERROR_NON_OO(
                cudaEventCreateWithFlags(&_ingest_events[s], cudaEventDisableTiming));
        }
        _ingest_seq.assign(_n_subbands, -1);

        const auto st = _engine.stats();
        _metric_vram_mib.set(static_cast<double>(st.total_vram_bytes) / (1024.0 * 1024.0));

        // Register hooks into ChartsGpuFdmtBridge so chartsBasebandTrigger REST calls control GPU FDMT
        ChartsGpuFdmtBridge::EngineHooks hooks;
        hooks.on_beam_targets = [this](const std::vector<FineBeamTargetSpec>& specs, bool reset_ema) {
            for (const auto& sp : specs) {
                _engine.update_beam_target(sp, reset_ema);
            }
        };
        hooks.on_thresholds = [this](float snr_th, float dm0_min, float max_vr, float veto_max,
                                     double cd_s) {
            _engine.update_thresholds(snr_th, dm0_min, max_vr, veto_max, cd_s);
        };
        hooks.on_enabled = [this](bool en) { _engine.set_enabled(en); };
        hooks.on_status = [this]() { return build_status_json(); };
        ChartsGpuFdmtBridge::instance().register_engine(_key, std::move(hooks));

        _collector_thread = std::thread(&SharedGpuFdmtCoordinator::collector_loop, this);
        INFO_NON_OO("SharedGpuFdmtCoordinator: Armed GPU 2-tier FDMT engine [key={:s}, gpu={:d}, "
                    "subbands={:d}, fine_ch={:d}/{:d}, coarse_ch={:d}, fine_vram={:.1f} MiB, "
                    "coarse_vram={:.1f} MiB, total_vram={:.1f} MiB]",
                    _key.c_str(), _gpu_id, _n_subbands, st.active_fine_channels,
                    st.total_fine_channels, st.active_coarse_channels,
                    static_cast<double>(st.fine_ring_bytes) / (1024.0 * 1024.0),
                    static_cast<double>(st.coarse_ring_bytes) / (1024.0 * 1024.0),
                    static_cast<double>(st.total_vram_bytes) / (1024.0 * 1024.0));
    }

    ~SharedGpuFdmtCoordinator() {
        ChartsGpuFdmtBridge::instance().unregister_engine(_key);
        {
            std::lock_guard<std::mutex> lk(_q_mutex);
            _stopping = true;
        }
        _q_cv.notify_all();
        if (_collector_thread.joinable()) {
            _collector_thread.join();
        }
        cudaSetDevice(_gpu_id);
        for (auto& item : _pending_evals) {
            if (item.ev) {
                cudaEventDestroy(item.ev);
            }
        }
        _pending_evals.clear();
        for (cudaEvent_t ev : _ingest_events) {
            if (ev) {
                cudaEventDestroy(ev);
            }
        }
        if (_collect_stream) {
            cudaStreamSynchronize(_collect_stream);
            cudaStreamDestroy(_collect_stream);
            _collect_stream = nullptr;
        }
        _engine.release();
    }

    /// Non-blocking enqueue called from cudaFineFdmtTriggerCommand::execute() on each subband stream.
    void on_subband_frame(std::size_t sb_slot, const void* d_fine_fb, std::size_t n_bins_in,
                          int64_t frame_start_seq, uint64_t frame_start_unix_ns,
                          cudaStream_t stream) {
        if (sb_slot >= _n_subbands || !d_fine_fb) {
            return;
        }
        std::lock_guard<std::mutex> lk(_coord_mutex);
        _engine.enqueue_ingest_subband(sb_slot, d_fine_fb, n_bins_in, frame_start_seq,
                                       frame_start_unix_ns, stream);
        CHECK_CUDA_ERROR_NON_OO(cudaEventRecord(_ingest_events[sb_slot], stream));
        _ingest_seq[sb_slot] = frame_start_seq;

        bool all_ready = true;
        for (std::size_t s = 0; s < _n_subbands; ++s) {
            if (_ingest_seq[s] != frame_start_seq) {
                all_ready = false;
                break;
            }
        }
        if (!all_ready) {
            return;
        }

        // Cross-stream GPU-only synchronization (zero host stall!)
        for (std::size_t s = 0; s < _n_subbands; ++s) {
            if (s != sb_slot) {
                CHECK_CUDA_ERROR_NON_OO(cudaStreamWaitEvent(stream, _ingest_events[s], 0));
            }
        }

        // Avoid overwriting pinned candidate buffer if previous eval has not finished collecting
        {
            std::lock_guard<std::mutex> qlk(_q_mutex);
            if (_pending_evals.size() >= 2U) {
                _eval_frames_dropped.fetch_add(1ULL, std::memory_order_relaxed);
                return;
            }
        }

        _engine.enqueue_fdmt_evaluate(n_bins_in, frame_start_seq, frame_start_unix_ns, stream);

        cudaEvent_t eval_done = nullptr;
        CHECK_CUDA_ERROR_NON_OO(cudaEventCreateWithFlags(&eval_done, cudaEventDisableTiming));
        CHECK_CUDA_ERROR_NON_OO(cudaEventRecord(eval_done, stream));
        {
            std::lock_guard<std::mutex> qlk(_q_mutex);
            _pending_evals.push_back({eval_done, frame_start_seq});
        }
        _q_cv.notify_one();
    }

    json build_status_json() const {
        const auto st = _engine.stats();
        const auto cfg = _engine.config();
        json beams_arr = json::array();
        for (const auto& bt : _engine.beam_targets()) {
            beams_arr.push_back({
                {"beam_id", bt.beam_id},
                {"target_name", bt.target_name},
                {"role", bt.role},
                {"ra_deg", bt.ra_deg},
                {"dec_deg", bt.dec_deg},
                {"enabled", bt.enabled},
                {"target_dm", bt.target_dm},
                {"dm_half_width", bt.dm_half_width},
                {"dm_step", bt.dm_step},
            });
        }
        return {
            {"backend", "gpu_fdmt"},
            {"frames_processed", st.frames_processed},
            {"total_bins", st.total_fine_bins},
            {"total_coarse_bins", st.total_coarse_bins},
            {"active_channels", st.active_fine_channels},
            {"active_coarse_channels", st.active_coarse_channels},
            {"total_channels", st.total_fine_channels},
            {"dt_ms", (static_cast<double>(cfg.samples_per_frame) * cfg.sample_period_s
                       / static_cast<double>(cfg.bins_per_frame))
                          * 1e3},
            {"f_low_mhz", _engine.f_low_mhz()},
            {"f_high_mhz", _engine.f_high_mhz()},
            {"ref_freq_mhz", cfg.ref_freq_mhz},
            {"fine_dm_max", cfg.fine_dm_max},
            {"coarse_dm_max", cfg.coarse_dm_max},
            {"fine_tier_vram_mib", static_cast<double>(st.fine_ring_bytes) / (1024.0 * 1024.0)},
            {"coarse_tier_vram_mib", static_cast<double>(st.coarse_ring_bytes) / (1024.0 * 1024.0)},
            {"z_ring_mib", static_cast<double>(st.total_vram_bytes) / (1024.0 * 1024.0)},
            {"dropped_bins", st.dropped_bins},
            {"seq_gaps", st.seq_gaps},
            {"alerts_emitted", st.alerts_emitted},
            {"fine_tier_alerts", st.fine_tier_alerts},
            {"coarse_tier_alerts", st.coarse_tier_alerts},
            {"rejected_dm0", st.rejected_dm0},
            {"rejected_veto", st.rejected_veto},
            {"rejected_subband", st.rejected_subband},
            {"rejected_cross_beam", st.rejected_cross_beam},
            {"rejected_cooldown", st.rejected_cooldown},
            {"last_frame_ms", st.last_frame_ms},
            {"ema_frame_ms", st.ema_frame_ms},
            {"trigger_frames_dropped", _eval_frames_dropped.load(std::memory_order_relaxed)},
            {"beam_targets", beams_arr},
        };
    }

    static std::shared_ptr<SharedGpuFdmtCoordinator>
    get_or_create(const std::string& key, const GpuFineFdmtConfig& cfg, int gpu_id) {
        static std::mutex reg_mutex;
        static std::map<std::string, std::weak_ptr<SharedGpuFdmtCoordinator>> registry;
        std::lock_guard<std::mutex> lk(reg_mutex);
        auto it = registry.find(key);
        if (it != registry.end()) {
            if (auto existing = it->second.lock()) {
                return existing;
            }
        }
        auto created = std::make_shared<SharedGpuFdmtCoordinator>(key, cfg, gpu_id);
        registry[key] = created;
        return created;
    }

private:
    struct PendingEval {
        cudaEvent_t ev = nullptr;
        int64_t seq = 0;
    };

    void collector_loop() {
        cudaSetDevice(_gpu_id);
        while (true) {
            PendingEval item;
            {
                std::unique_lock<std::mutex> lk(_q_mutex);
                _q_cv.wait(lk, [this]() { return _stopping || !_pending_evals.empty(); });
                if (_stopping && _pending_evals.empty()) {
                    break;
                }
                item = _pending_evals.front();
                _pending_evals.pop_front();
            }
            if (item.ev) {
                cudaEventSynchronize(item.ev);
                cudaEventDestroy(item.ev);
            }
            const auto events = _engine.collect_candidates(_collect_stream);
            const auto st = _engine.stats();
            _metric_last_ms.set(st.last_frame_ms);
            _metric_frames.inc();
            for (const auto& ev : events) {
                _metric_alerts.inc();
                ChartsGpuFdmtBridge::instance().emit_event(_key, ev, st.last_frame_ms);
            }
        }
    }

    std::string _key;
    int _gpu_id = 0;
    std::size_t _n_subbands = 1;
    GpuFineFdmtEngine _engine;

    std::mutex _coord_mutex;
    std::vector<cudaEvent_t> _ingest_events;
    std::vector<int64_t> _ingest_seq;

    std::mutex _q_mutex;
    std::condition_variable _q_cv;
    std::deque<PendingEval> _pending_evals;
    bool _stopping = false;
    std::atomic<uint64_t> _eval_frames_dropped{0};

    cudaStream_t _collect_stream = nullptr;
    std::thread _collector_thread;

    kotekan::prometheus::Gauge& _metric_last_ms;
    kotekan::prometheus::Counter& _metric_frames;
    kotekan::prometheus::Counter& _metric_alerts;
    kotekan::prometheus::Gauge& _metric_vram_mib;
};

// =============================================================================
// cudaFineFdmtTriggerCommand
// =============================================================================

cudaFineFdmtTriggerCommand::cudaFineFdmtTriggerCommand(Config& config,
                                                       const std::string& unique_name,
                                                       bufferContainer& host_buffers,
                                                       cudaDeviceInterface& device, int inst) :
    cudaCommand(config, unique_name, host_buffers, device, inst, no_cuda_command_state,
                "cudaFineFdmtTriggerCommand") {
    _gpu_mem_fine_filterbank =
        config.get_default<std::string>(unique_name, "gpu_mem_fine_filterbank", "fine_filterbank");
    _endpoint_prefix =
        config.get_default<std::string>(unique_name, "endpoint_prefix", "/transient_trigger");
    _subband_slot =
        static_cast<std::size_t>(std::max(0, config.get_default<int>(unique_name, "subband_slot", 0)));

    GpuFineFdmtConfig fcfg;
    fcfg.subbands = config.get_default<std::vector<int>>(unique_name, "subbands", {0, 1});
    if (fcfg.subbands.empty()) {
        fcfg.subbands = {0};
    }
    _n_local_freq = static_cast<std::size_t>(
        std::max(1, config.get_default<int>(unique_name, "num_local_freq", 336)));
    _samples_per_data_set = static_cast<std::size_t>(
        std::max(1, config.get_default<int>(unique_name, "samples_per_data_set", 15360)));
    _upchan_factor = static_cast<std::size_t>(
        std::max(1, config.get_default<int>(unique_name, "upchan_factor", 16)));
    _filterbank_presum_blocks = static_cast<std::size_t>(
        std::max(1, config.get_default<int>(unique_name, "filterbank_presum_blocks", 20)));
    _n_bins_per_frame = std::max<std::size_t>(
        1U, (_samples_per_data_set / _upchan_factor) / _filterbank_presum_blocks);
    _max_beams =
        static_cast<std::size_t>(std::max(1, config.get_default<int>(unique_name, "max_beams", 8)));
    const std::string fb_fmt =
        config.get_default<std::string>(unique_name, "filterbank_format", "float16");
    fcfg.filterbank_is_fp16 = (fb_fmt != "float32" && fb_fmt != "fp32" && fb_fmt != "float");
    _fb_sample_bytes = fcfg.filterbank_is_fp16 ? 2U : 4U;

    fcfg.n_local_freq = _n_local_freq;
    fcfg.upchan_factor = _upchan_factor;
    fcfg.invert_fine_freq_order =
        config.get_default<bool>(unique_name, "invert_fine_freq_order", true);
    fcfg.freq_start_mhz = config.get_default<double>(unique_name, "freq_start_mhz", 300.0);
    fcfg.coarse_step_mhz = config.get_default<double>(unique_name, "coarse_step_mhz", 0.3);
    fcfg.ref_freq_mhz = config.get_default<double>(
        unique_name, "ref_freq_mhz", charts::constants::charts_frequency_end_hz * 1.0e-6);
    fcfg.sample_period_s = config.get_default<double>(unique_name, "sample_period_s",
                                                      charts::constants::fpga_time_resolution_s);
    fcfg.samples_per_frame = _samples_per_data_set;
    fcfg.bins_per_frame = _n_bins_per_frame;
    fcfg.max_beams = _max_beams;
    fcfg.fine_history_s = config.get_default<double>(unique_name, "fine_history_s", 35.0);
    fcfg.coarse_history_s = config.get_default<double>(unique_name, "coarse_history_s", 95.0);
    fcfg.fine_dm_max = config.get_default<double>(unique_name, "fine_dm_max", 1100.0);
    fcfg.coarse_dm_max = config.get_default<double>(unique_name, "coarse_dm_max", 3000.0);
    fcfg.snr_threshold = config.get_default<float>(unique_name, "dispersed_snr_threshold", 7.5f);
    fcfg.dm0_ratio_min = config.get_default<float>(unique_name, "dm0_ratio_min", 1.5f);
    fcfg.max_veto_beam_ratio = config.get_default<float>(unique_name, "max_veto_beam_ratio", 0.45f);
    fcfg.veto_snr_max = config.get_default<float>(unique_name, "veto_snr_max", 5.0f);
    fcfg.rfi_ch_sigma = config.get_default<float>(unique_name, "rfi_ch_sigma", 5.0f);
    fcfg.cooldown_s = config.get_default<double>(unique_name, "cooldown_s", 30.0);
    fcfg.rfi_notch_ranges_mhz = config.get_default<std::string>(
        unique_name, "rfi_notch_ranges_mhz",
        "357.5-380.0,414.0-418.0,450.0-463.0,489.15-502.0");
    fcfg.veto_beam_ids.clear();
    for (int vb : config.get_default<std::vector<int>>(unique_name, "veto_beam_ids",
                                                       {static_cast<int>(_max_beams) - 1})) {
        if (vb >= 0 && static_cast<std::size_t>(vb) < _max_beams) {
            fcfg.veto_beam_ids.push_back(static_cast<uint32_t>(vb));
        }
    }

    set_command_type(gpuCommandType::KERNEL);
    set_name("cudaFineFdmtTriggerCommand");
    gpu_buffers_used.push_back(std::make_tuple(_gpu_mem_fine_filterbank, true, false, true));

    _coordinator =
        SharedGpuFdmtCoordinator::get_or_create(_endpoint_prefix, fcfg, device.get_gpu_id());
}

cudaFineFdmtTriggerCommand::~cudaFineFdmtTriggerCommand() {
    _coordinator.reset();
}

cudaEvent_t cudaFineFdmtTriggerCommand::execute(cudaPipelineState&,
                                                const std::vector<cudaEvent_t>& pre_events) {
    pre_execute();

    const std::size_t fb_bytes = _n_bins_per_frame * (_n_local_freq * _upchan_factor) * _max_beams
                                 * _fb_sample_bytes;
    void* fb_mem = device.get_gpu_memory_array(_gpu_mem_fine_filterbank, gpu_frame_id,
                                               _gpu_buffer_depth, fb_bytes);
    if (!fb_mem || !_coordinator) {
        return record_end_event();
    }

    int64_t seq = 0;
    uint64_t time_unix_ns = current_unix_ns();
    // Guard against unsynced RFSoC FPGA Unix epochs (e.g. 1970-01-01 < 2020-01-01T00:00:00Z).
    constexpr int64_t kMinValidUnixUs = 1577836800000000LL;
    if (auto meta = device.get_gpu_memory_array_metadata(_gpu_mem_fine_filterbank, gpu_frame_id)) {
        if (auto* cm = dynamic_cast<chartsMetadata*>(meta.get())) {
            if (cm->has_fpga_seq_num()) {
                seq = cm->get_fpga_seq_num();
            }
            if (cm->has_time0_fpga() && cm->get_time0_fpga() >= kMinValidUnixUs) {
                time_unix_ns = static_cast<uint64_t>(cm->get_time0_fpga()) * 1000ULL;
            }
        }
    }

    cudaStream_t stream = device.getStream(cuda_stream_id);
    if (pre_events[cuda_stream_id]) {
        CHECK_CUDA_ERROR(cudaStreamWaitEvent(stream, pre_events[cuda_stream_id], 0));
    }

    record_start_event();
    _coordinator->on_subband_frame(_subband_slot, fb_mem, _n_bins_per_frame, seq, time_unix_ns,
                                   stream);
    return record_end_event();
}

} // namespace kotekan
