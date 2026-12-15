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
#include <mutex>
#include <string>
#include <vector>

/**
 * @class chartsTriggeredRawWrite
 * @brief Drain one or more buffers continuously and write N files per stream on REST trigger.
 *
 * Replaces restart-based @c rawFileWrite workflows when the live pipeline must stay up (for
 * example during @c /direct_tracker/record captures staged into @c /dev/shm). While idle,
 * incoming frames are immediately returned to producers without touching disk. On a
 * @c POST @c /direct_tracker/record trigger, all streams capture synchronized @c n_files
 * files using the exact per-frame binary format of @c rawFileWrite (full or 24-byte compact
 * metadata header followed by raw payload bytes).
 *
 * @conf in_bufs              List of input buffer names to record in lockstep.
 * @conf file_names           List of output base filenames (same length as @c in_bufs).
 * @conf file_ext             Output file extension. Default "bin".
 * @conf default_base_dir     Default destination directory when @c out_dir is omitted. Default "/dev/shm".
 * @conf num_frames_per_file  Default frames per output file. Default 20.
 * @conf prefix_hostname      Prefix filenames with the host name. Default false.
 * @conf compact_metadata     Bool list (or single bool broadcast to all streams) enabling 24-byte
 *                            compact metadata headers per frame. Default false.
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

    /// Start or stop a triggered disk recording. Also used by the REST POST callback.
    nlohmann::json trigger(const nlohmann::json& request);
    /// Return current recording state, progress, and last completed job summary.
    nlohmann::json status() const;

private:
    struct StreamInfo {
        Buffer* buf = nullptr;
        std::string file_name;
        bool compact_metadata = false;
    };

    void stream_worker(std::size_t idx);
    void finish_stream_locked(std::size_t idx, uint64_t job_id, int& fd, bool& is_file_open,
                              uint32_t& frame_ctr);

    std::vector<StreamInfo> _streams;
    std::string _file_ext = "bin";
    std::string _default_base_dir = "/dev/shm";
    uint32_t _default_frames_per_file = 20;
    bool _prefix_hostname = false;
    bool _skip_zero_frames = false;
    bool _allow_ndarray = false;
    std::string _endpoint = "/direct_tracker/record";

    std::atomic<bool> _recording_active{false};
    mutable std::mutex _mutex;
    uint64_t _job_id = 0;
    std::string _out_dir;
    uint32_t _target_n_files = 0;
    uint32_t _job_frames_per_file = 20;
    double _job_start_time = 0.0;
    bool _stop_requested = false;
    std::string _last_error;
    std::vector<uint32_t> _files_written;
    std::vector<uint64_t> _frames_written;
    std::vector<uint64_t> _bytes_written;
    std::vector<bool> _stream_done;
    nlohmann::json _last_completed;
};

#endif // CHARTS_TRIGGERED_RAW_WRITE_HPP
