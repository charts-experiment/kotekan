#ifndef CHARTS_BASEBAND_TRIGGER_HPP
#define CHARTS_BASEBAND_TRIGGER_HPP

#include "Config.hpp"
#include "Stage.hpp"
#include "buffer.hpp"
#include "bufferContainer.hpp"
#include "chartsFineDispersedTrigger.hpp"

#include "json.hpp"

#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace kotekan {

/**
 * @class BasebandHostRingBuffer
 * @brief Lock-free seqlock-guarded Host-RAM circular ring buffer for Tier-1 complex formed beams.
 *
 * Holds a bounded rolling history (e.g. 20-30 s) across one or more frequency subbands in host
 * RAM (zero GPU VRAM overhead). Ingest threads write sequentially without blocking on disk I/O;
 * an asynchronous dump worker extracts ONLY selected beams ([target_beam, veto_beam]) for a
 * requested FPGA sequence interval while verifying per-slot generation counters to guarantee
 * zero torn reads.
 */
class BasebandHostRingBuffer {
public:
    struct FrameMeta {
        int32_t frame_counter = 0;
        int64_t fpga_seq_num = 0;
        uint64_t time0_fpga_us = 0;
    };

    struct DumpSliceResult {
        bool ok = false;
        std::string error;
        std::vector<uint32_t> frames_written_per_subband;
        std::vector<uint32_t> files_written_per_subband;
        std::vector<std::string> files;
        uint64_t total_bytes = 0;
        int64_t actual_seq_start = 0;
        int64_t actual_seq_end = 0;
        uint64_t actual_time_start_us = 0;
        uint64_t actual_time_end_us = 0;
        uint32_t torn_retries = 0;
        bool truncated = false;
    };

    BasebandHostRingBuffer() = default;

    /// Allocate ring memory for num_subbands x ring_frames x frame_bytes (bounded by max_ring_gib).
    void configure(std::size_t num_subbands, std::size_t frame_bytes, uint32_t max_beams,
                   uint32_t sample_bytes, double ring_duration_s, double frame_period_s,
                   double max_ring_gib, int64_t samples_per_data_set = 15360,
                   double sample_period_s = charts::constants::fpga_time_resolution_s);

    /// Lock-free write of one Tier-1 formed-beam frame into subband sb.
    void push_frame(std::size_t sb, const uint8_t* data, std::size_t bytes, const FrameMeta& meta);

    /// Return current available FPGA sequence range [oldest, newest] across all subbands.
    bool available_seq_range(int64_t& seq_oldest, int64_t& seq_newest,
                             uint64_t& time_oldest_us, uint64_t& time_newest_us) const;

    /// Return newest FPGA sequence seen on subband sb (or false if empty).
    bool newest_seq(std::size_t sb, int64_t& seq_out, uint64_t& time_us_out) const;

    /// Extract [seq_start, seq_end] for selected beam_ids into out_dir as standard compact-metadata
    /// formed_beam_chunk{subband_ids[sb]}_NNNNNNN.bin files + beam_selection.json.
    DumpSliceResult dump_selected_window(const std::string& out_dir,
                                         const std::vector<int>& subband_ids,
                                         const std::vector<uint32_t>& beam_ids,
                                         int64_t seq_start, int64_t seq_end,
                                         uint32_t frames_per_file) const;

    /// Extract selected beam columns from [n_rows][max_beams] into contiguous [n_rows][n_sel].
    static void extract_beam_columns(const uint8_t* src, std::size_t frame_bytes,
                                     uint32_t max_beams, uint32_t sample_bytes,
                                     const std::vector<uint32_t>& beam_ids,
                                     std::vector<uint8_t>& dst);

    std::size_t ring_frames() const {
        return _ring_frames;
    }
    std::size_t desired_frames() const {
        return _desired_frames;
    }
    bool was_clamped() const {
        return _clamped_by_max_gib;
    }
    std::size_t num_subbands() const {
        return _subbands.size();
    }
    std::size_t frame_bytes() const {
        return _frame_bytes;
    }
    uint64_t total_ring_bytes() const {
        return static_cast<uint64_t>(_subbands.size()) * _ring_frames * _frame_bytes;
    }
    double ring_duration_s() const {
        return static_cast<double>(_ring_frames) * _frame_period_s;
    }
    uint64_t frames_ingested(std::size_t sb) const {
        return (sb < _subbands.size()) ? _subbands[sb]->write_count.load(std::memory_order_acquire)
                                       : 0ULL;
    }

private:
    struct Slot {
        std::atomic<uint64_t> gen{0}; // even = stable, odd = writer updating
        FrameMeta meta;
    };

    struct SubbandRing {
        std::vector<uint8_t> storage; // [ring_frames * frame_bytes]
        std::unique_ptr<Slot[]> slots;
        std::atomic<uint64_t> write_count{0};
    };

    static bool read_slot_meta(const Slot& slot, FrameMeta& out, int max_attempts = 4);

    std::size_t _frame_bytes = 0;
    std::size_t _ring_frames = 0;
    std::size_t _desired_frames = 0;
    bool _clamped_by_max_gib = false;
    uint32_t _max_beams = 1;
    uint32_t _sample_bytes = 1;
    double _frame_period_s = 0.0512;
    int64_t _samples_per_data_set = 15360;
    double _sample_period_s = charts::constants::fpga_time_resolution_s;
    std::vector<std::unique_ptr<SubbandRing>> _subbands;
};

/**
 * @class chartsBasebandTrigger
 * @brief Unified Closed-Loop Tier-2 -> Tier-1 Real-Time Fine-Channel Trigger & Host-RAM Baseband
 *        Ring-Buffer Dump Stage.
 *
 * Co-consumes:
 *   - formed_beam_bufs: Tier-1 complex formed beams -> lock-free Host-RAM rolling ring buffer
 *   - fine_filterbank_bufs: Tier-2 18.75 kHz / 1.067 ms GPU fine filterbank -> full-band
 *     real-time dispersed-sweep trigger & multi-beam veto gate
 *
 * On a validated dispersed trigger (or controlled manual REST trigger), asynchronously dumps
 * ONLY [target_beam, veto_beam] over the exact in-band dispersion sweep
 * [t_arrival(f_high) - pre_margin_s, t_arrival(f_low) + post_margin_s] without stalling DPDK or
 * GPU beamforming, writing standard formed_beam_chunk{sb}_NNNNNNN.bin files, beam_selection.json,
 * and an atomic trigger_event.json manifest.
 */
class chartsBasebandTrigger : public kotekan::Stage {
public:
    chartsBasebandTrigger(kotekan::Config& config, const std::string& unique_name,
                          kotekan::bufferContainer& buffer_container);
    ~chartsBasebandTrigger() override;
    void main_thread() override;

    nlohmann::json status() const;
    nlohmann::json update_beam_targets(const nlohmann::json& req);
    nlohmann::json set_thresholds(const nlohmann::json& req);
    nlohmann::json set_enabled(const nlohmann::json& req);
    nlohmann::json manual_trigger(const nlohmann::json& req);

private:
    struct DumpRequest {
        std::string event_id;
        std::string trigger_type; // "dispersed_auto" | "manual"
        std::string reason;
        uint32_t beam_id = 0;
        uint32_t veto_beam_id = 0;
        std::vector<uint32_t> beam_ids;
        std::string target_name;
        double ra_deg = 0.0;
        double dec_deg = 0.0;
        double dm = 0.0;
        float snr = 0.0f;
        float snr_dm0 = 0.0f;
        float dm0_ratio = 0.0f;
        float veto_snr = 0.0f;
        float veto_ratio = 0.0f;
        uint32_t width_bins = 1;
        double width_ms = 0.0;
        uint64_t toa_unix_ns = 0;
        double ref_freq_mhz = charts::constants::charts_frequency_end_hz * 1.0e-6;
        double sweep_s = 0.0;
        double pre_margin_s = 0.3;
        double post_margin_s = 0.3;
        int64_t seq_start = 0;
        int64_t seq_end = 0;
        std::array<float, 4> subband_snrs = {0.0f, 0.0f, 0.0f, 0.0f};
        float min_loo_snr = 0.0f;
    };

    struct StagedFbFrame {
        int64_t seq = 0;
        uint64_t time_unix_ns = 0;
        std::vector<std::vector<uint8_t>> subbands;
    };

    void handle_dispersed_event(const FineDispersedEvent& ev, double elapsed_ms);
    void formed_beam_ingest_worker(std::size_t sb_idx);
    void fine_filterbank_ingest_worker();
    void fine_filterbank_compute_worker();
    void dump_worker_loop();
    void execute_dump_request(const DumpRequest& req);
    void append_alert_jsonl(const nlohmann::json& record);
    bool check_and_record_hourly_cap_locked(double now_s);
    std::string resolve_dump_root(uint64_t est_bytes, std::string& chosen_tier) const;
    void pin_current_thread_off_dpdk() const;

    std::vector<Buffer*> _formed_bufs;
    std::vector<Buffer*> _fine_fb_bufs;
    std::vector<int> _subband_ids;
    std::string _node_id = "node0";
    std::string _endpoint_prefix = "/transient_trigger";
    std::string _dump_directory = "/dev/shm/charts_campaign/transient_dumps";
    std::string _fallback_dump_directory = "/data/charts_campaign/held_raw/baseband_triggers";
    std::string _alerts_jsonl_path = "/data/charts_campaign/logs/transient_alerts.jsonl";
    std::string _output_format = "int4x2";
    float _output_scale = 0.6f;
    std::string _gains_file;
    std::string _sefd_weights_file;

    uint32_t _max_beams = 8;
    uint32_t _sample_bytes = 1;
    uint32_t _fb_sample_bytes = 2;
    uint32_t _frames_per_file = 20;
    double _sample_period_s = charts::constants::fpga_time_resolution_s;
    int64_t _samples_per_data_set = 15360;
    double _pre_margin_s = 0.35;
    double _post_margin_s = 0.35;
    double _min_free_disk_gb = 25.0;
    double _max_dump_dir_gib = 40.0;
    uint32_t _max_dumps_per_hour = 12;
    uint32_t _max_total_dumps = 200;
    double _manual_cooldown_s = 5.0;
    uint32_t _max_manual_dumps_per_hour = 30;
    std::vector<int> _trigger_cpu_affinity;

    BasebandHostRingBuffer _ring;
    FineChannelDispersedEngine _engine;

    mutable std::mutex _mutex;
    bool _gpu_fdmt_trigger = false;
    bool _enabled = true;
    bool _auto_dump_enabled = true;
    uint64_t _event_counter = 0;
    uint64_t _total_auto_dumps = 0;
    uint64_t _total_manual_dumps = 0;
    uint64_t _rejected_rate_cap = 0;
    bool _has_last_manual_trigger = false;
    double _last_manual_trigger_s = 0.0;
    std::deque<double> _auto_dump_timestamps_s;
    std::deque<double> _manual_dump_timestamps_s;
    std::deque<nlohmann::json> _recent_alerts;
    std::deque<nlohmann::json> _recent_dumps;
    nlohmann::json _last_dispersed_event;
    std::string _last_dump_path = "none";

    std::mutex _fb_queue_mutex;
    std::condition_variable _fb_queue_cv;
    std::deque<StagedFbFrame> _fb_queue;
    std::atomic<uint64_t> _fb_frames_dropped{0};

    std::mutex _dump_queue_mutex;
    std::condition_variable _dump_queue_cv;
    std::deque<DumpRequest> _dump_queue;
    std::atomic<bool> _dump_in_flight{false};
    std::atomic<bool> _stopping{false};
};

} // namespace kotekan

#endif // CHARTS_BASEBAND_TRIGGER_HPP
