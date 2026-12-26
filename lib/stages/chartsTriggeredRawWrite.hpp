#ifndef CHARTS_TRIGGERED_RAW_WRITE_HPP
#define CHARTS_TRIGGERED_RAW_WRITE_HPP

#include "Config.hpp"          // for Config
#include "Stage.hpp"           // for Stage
#include "buffer.hpp"          // for Buffer
#include "bufferContainer.hpp" // for bufferContainer

#include "json.hpp" // for json

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

/**
 * @class chartsTriggeredRawWrite
 * @brief Drain one or more buffers continuously and write N files per stream on REST trigger,
 *        supporting concurrent multi-job recordings and per-beam selective extraction.
 *
 * Replaces restart-based @c rawFileWrite workflows when the live multi-beam pipeline must stay
 * up 24/7. While idle, incoming frames are immediately returned to producers without touching
 * disk. On a @c POST @c /direct_tracker/record trigger, one or more named jobs capture
 * synchronized @c n_files files using the exact per-frame binary format of @c rawFileWrite
 * (full or 24-byte compact metadata header followed by raw payload bytes).
 *
 * When @c stream_max_beams is configured for a stream (payload layout [rows][max_beams] of
 * @c stream_sample_bytes elements, matching @c formed_beams and @c beam_filterbank), a REST
 * trigger may specify @c beam_ids (e.g. @c [0, 7]) to extract only those beam columns on the fly,
 * avoiding full-tracker-output disk I/O during multi-beam operation.
 *
 * @conf in_bufs              List of input buffer names to record in lockstep.
 * @conf file_names           List of output base filenames (same length as @c in_bufs).
 * @conf file_ext             Output file extension. Default "bin".
 * @conf default_base_dir     Default destination directory when @c out_dir is omitted. Default "/dev/shm".
 * @conf num_frames_per_file  Default frames per output file. Default 20.
 * @conf prefix_hostname      Prefix filenames with the host name. Default false.
 * @conf compact_metadata     Bool list (or single bool broadcast to all streams) enabling 24-byte
 *                            compact metadata headers per frame. Default false.
 * @conf stream_max_beams     Optional int list (or single int) giving max_beams for beam-slicing
 *                            per stream (0 disables beam slicing on that stream). Default 0.
 * @conf stream_sample_bytes  Optional int list (or single int) giving bytes per beam sample
 *                            (1=int4x2, 2=int8x2, 4=fp16/float32, 8=complex64). Default 1.
 * @conf skip_zero_frames     Skip all-zero frames while recording. Default false.
 * @conf allow_ndarray        Allow recording buffers with NDArray frame descriptors. Default false.
 * @conf endpoint             REST GET/POST endpoint path. Default "/direct_tracker/record".
 */
class chartsTriggeredRawWrite : public kotekan::Stage {
public:
    chartsTriggeredRawWrite(kotekan::Config& config, const std::string& unique_name,
                            kotekan::bufferContainer& buffer_container);
    ~chartsTriggeredRawWrite() override;
    void main_thread() override;

    /// Start or stop a triggered disk recording (optionally named / beam-filtered).
    nlohmann::json trigger(const nlohmann::json& request);
    /// Return current recording state, active jobs, progress, and completed job summaries.
    nlohmann::json status() const;

private:
    struct StreamInfo {
        Buffer* buf = nullptr;
        std::string file_name;
        bool compact_metadata = false;
        uint32_t max_beams = 0;    // 0 -> whole-frame copy (no beam slicing)
        uint32_t sample_bytes = 1; // bytes per sample per beam when max_beams > 0
    };

    struct RecordingJob {
        uint64_t job_id = 0;
        std::string job_name = "default";
        std::string out_dir;
        uint32_t target_n_files = 0;
        uint32_t frames_per_file = 20;
        double start_time = 0.0;
        std::vector<uint32_t> beam_ids; // empty -> write full frame
        bool has_min_start_seq = false;
        int64_t min_start_seq = 0;
        bool stop_requested = false;
        std::string error;
        std::vector<uint32_t> files_written;
        std::vector<uint64_t> frames_written;
        std::vector<uint64_t> bytes_written;
        std::vector<bool> stream_done;
    };

    void stream_worker(std::size_t idx);
    void finish_job_stream_locked(const std::shared_ptr<RecordingJob>& job, std::size_t idx);
    nlohmann::json job_to_json_locked(const RecordingJob& job, bool completed) const;

    std::vector<StreamInfo> _streams;
    std::unique_ptr<std::atomic<int64_t>[]> _last_seen_seq;
    std::unique_ptr<std::atomic<bool>[]> _has_seen_seq;
    std::string _file_ext = "bin";
    std::string _default_base_dir = "/dev/shm";
    uint32_t _default_frames_per_file = 20;
    bool _prefix_hostname = false;
    bool _skip_zero_frames = false;
    bool _allow_ndarray = false;
    std::string _endpoint = "/direct_tracker/record";

    std::atomic<uint32_t> _active_job_count{0};
    mutable std::mutex _mutex;
    uint64_t _next_job_id = 0;
    std::vector<std::shared_ptr<RecordingJob>> _active_jobs;
    nlohmann::json _last_completed;
    std::deque<nlohmann::json> _recent_completed;
    std::string _last_error;
};

#endif // CHARTS_TRIGGERED_RAW_WRITE_HPP
