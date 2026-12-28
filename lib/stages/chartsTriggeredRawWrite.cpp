#include "chartsTriggeredRawWrite.hpp"

#include "NDArray.hpp"        // for GenericNDArray
#include "StageFactory.hpp"   // for REGISTER_KOTEKAN_STAGE
#include "chartsMetadata.hpp" // for get_charts_metadata
#include "kotekanLogging.hpp"    // for INFO, WARN, ERROR, FATAL_ERROR
#include "metadata.hpp"          // for metadataObject
#include "prometheusMetrics.hpp" // for Counter, Gauge, MetricFamily, Metrics
#include "restServer.hpp"        // for restServer
#include "visUtil.hpp"           // for current_time, double_to_ts

#include "fmt.hpp" // for format

#include <algorithm>
#include <chrono>
#include <cstring>
#include <errno.h>
#include <fcntl.h>
#include <filesystem>
#include <fstream>
#include <map>
#include <memory>
#include <set>
#include <stdexcept>
#include <system_error>
#include <thread>
#include <unistd.h>

using kotekan::bufferContainer;
using kotekan::Config;
using kotekan::Stage;
using nlohmann::json;

REGISTER_KOTEKAN_STAGE(chartsTriggeredRawWrite);

namespace {

struct TriggeredWriterPromMetrics {
    kotekan::prometheus::MetricFamily<kotekan::prometheus::Counter>& frames_written_total;
    kotekan::prometheus::MetricFamily<kotekan::prometheus::Counter>& frames_dropped_total;
    kotekan::prometheus::MetricFamily<kotekan::prometheus::Counter>& bytes_written_total;
    kotekan::prometheus::MetricFamily<kotekan::prometheus::Gauge>& active_jobs;

    static TriggeredWriterPromMetrics& instance() {
        static TriggeredWriterPromMetrics inst;
        return inst;
    }

private:
    TriggeredWriterPromMetrics() :
        frames_written_total(kotekan::prometheus::Metrics::instance().add_counter(
            "kotekan_triggered_writer_frames_written_total", "/triggered_writer", {"stream"})),
        frames_dropped_total(kotekan::prometheus::Metrics::instance().add_counter(
            "kotekan_triggered_writer_frames_dropped_total", "/triggered_writer", {"stream"})),
        bytes_written_total(kotekan::prometheus::Metrics::instance().add_counter(
            "kotekan_triggered_writer_bytes_written_total", "/triggered_writer", {"stream"})),
        active_jobs(kotekan::prometheus::Metrics::instance().add_gauge(
            "kotekan_triggered_writer_active_jobs", "/triggered_writer", {"endpoint"})) {}
};

bool write_all(int fd, const void* data, std::size_t size) {
    const auto* ptr = static_cast<const uint8_t*>(data);
    std::size_t remaining = size;
    while (remaining > 0) {
        const ssize_t written = ::write(fd, ptr, remaining);
        if (written < 0) {
            if (errno == EINTR)
                continue;
            return false;
        }
        if (written == 0)
            return false;
        ptr += written;
        remaining -= static_cast<std::size_t>(written);
    }
    return true;
}

bool frame_is_all_zero(const uint8_t* frame, std::size_t frame_size) {
    const auto* p64 = reinterpret_cast<const uint64_t*>(frame);
    const std::size_t num_u64 = frame_size / sizeof(uint64_t);
    for (std::size_t i = 0; i < num_u64; ++i) {
        if (p64[i] != 0)
            return false;
    }
    const std::size_t rem = frame_size % sizeof(uint64_t);
    for (std::size_t i = frame_size - rem; i < frame_size; ++i) {
        if (frame[i] != 0)
            return false;
    }
    return true;
}

/// Extract selected beam columns from [n_rows][max_beams] of sample_bytes-byte elements
/// into contiguous [n_rows][beam_ids.size()] in dst.
void extract_beam_columns(const uint8_t* src, std::size_t frame_size, uint32_t max_beams,
                          uint32_t sample_bytes, const std::vector<uint32_t>& beam_ids,
                          std::vector<uint8_t>& dst) {
    const std::size_t row_in_bytes = static_cast<std::size_t>(max_beams) * sample_bytes;
    const std::size_t n_rows = frame_size / row_in_bytes;
    const std::size_t n_sel = beam_ids.size();
    const std::size_t row_out_bytes = n_sel * sample_bytes;
    dst.resize(n_rows * row_out_bytes);
    uint8_t* out = dst.data();

    if (sample_bytes == 1) {
        if (n_sel == 1) {
            const std::size_t b0 = beam_ids[0];
            for (std::size_t r = 0; r < n_rows; ++r) {
                out[r] = src[r * max_beams + b0];
            }
            return;
        }
        if (n_sel == 2) {
            const std::size_t b0 = beam_ids[0];
            const std::size_t b1 = beam_ids[1];
            for (std::size_t r = 0; r < n_rows; ++r) {
                const uint8_t* row = src + r * max_beams;
                out[2 * r] = row[b0];
                out[2 * r + 1] = row[b1];
            }
            return;
        }
        for (std::size_t r = 0; r < n_rows; ++r) {
            const uint8_t* row = src + r * max_beams;
            uint8_t* dst_row = out + r * n_sel;
            for (std::size_t k = 0; k < n_sel; ++k) {
                dst_row[k] = row[beam_ids[k]];
            }
        }
        return;
    }

    if (sample_bytes == 2) {
        const auto* src16 = reinterpret_cast<const uint16_t*>(src);
        auto* out16 = reinterpret_cast<uint16_t*>(out);
        for (std::size_t r = 0; r < n_rows; ++r) {
            const uint16_t* row = src16 + r * max_beams;
            uint16_t* dst_row = out16 + r * n_sel;
            for (std::size_t k = 0; k < n_sel; ++k) {
                dst_row[k] = row[beam_ids[k]];
            }
        }
        return;
    }

    if (sample_bytes == 4) {
        const auto* src32 = reinterpret_cast<const uint32_t*>(src);
        auto* out32 = reinterpret_cast<uint32_t*>(out);
        for (std::size_t r = 0; r < n_rows; ++r) {
            const uint32_t* row = src32 + r * max_beams;
            uint32_t* dst_row = out32 + r * n_sel;
            for (std::size_t k = 0; k < n_sel; ++k) {
                dst_row[k] = row[beam_ids[k]];
            }
        }
        return;
    }

    if (sample_bytes == 8) {
        const auto* src64 = reinterpret_cast<const uint64_t*>(src);
        auto* out64 = reinterpret_cast<uint64_t*>(out);
        for (std::size_t r = 0; r < n_rows; ++r) {
            const uint64_t* row = src64 + r * max_beams;
            uint64_t* dst_row = out64 + r * n_sel;
            for (std::size_t k = 0; k < n_sel; ++k) {
                dst_row[k] = row[beam_ids[k]];
            }
        }
        return;
    }

    for (std::size_t r = 0; r < n_rows; ++r) {
        const uint8_t* row = src + r * row_in_bytes;
        uint8_t* dst_row = out + r * row_out_bytes;
        for (std::size_t k = 0; k < n_sel; ++k) {
            std::memcpy(dst_row + k * sample_bytes, row + beam_ids[k] * sample_bytes, sample_bytes);
        }
    }
}

std::vector<uint32_t> parse_uint_list_or_scalar(Config& config, const std::string& unique_name,
                                                const std::string& key, std::size_t n_streams,
                                                uint32_t default_val) {
    std::vector<uint32_t> out(n_streams, default_val);
    if (!config.exists(unique_name, key)) {
        return out;
    }
    try {
        const auto vals = config.get<std::vector<int>>(unique_name, key);
        if (vals.size() == 1) {
            if (vals[0] < 0)
                throw std::invalid_argument(key + " entries must be >= 0");
            std::fill(out.begin(), out.end(), static_cast<uint32_t>(vals[0]));
            return out;
        }
        if (vals.size() == n_streams) {
            for (std::size_t i = 0; i < n_streams; ++i) {
                if (vals[i] < 0)
                    throw std::invalid_argument(key + " entries must be >= 0");
                out[i] = static_cast<uint32_t>(vals[i]);
            }
            return out;
        }
        throw std::invalid_argument(key + " must have length 1 or match in_bufs");
    } catch (const std::invalid_argument&) {
        throw;
    } catch (...) {
        const int scalar = config.get<int>(unique_name, key);
        if (scalar < 0)
            throw std::invalid_argument(key + " must be >= 0");
        std::fill(out.begin(), out.end(), static_cast<uint32_t>(scalar));
        return out;
    }
}

} // namespace

chartsTriggeredRawWrite::chartsTriggeredRawWrite(Config& config, const std::string& unique_name,
                                                 bufferContainer& buffer_container) :
    Stage(config, unique_name, buffer_container,
          std::bind(&chartsTriggeredRawWrite::main_thread, this)) {

    const auto in_buf_names = config.get<std::vector<std::string>>(unique_name, "in_bufs");
    const auto file_names = config.get<std::vector<std::string>>(unique_name, "file_names");
    if (in_buf_names.empty() || in_buf_names.size() != file_names.size()) {
        throw std::invalid_argument(
            "chartsTriggeredRawWrite: in_bufs and file_names must be non-empty and equal length");
    }

    _file_ext = config.get_default<std::string>(unique_name, "file_ext", "bin");
    _default_base_dir =
        config.get_default<std::string>(unique_name, "default_base_dir", "/dev/shm");
    _default_frames_per_file =
        std::max<uint32_t>(1, config.get_default<uint32_t>(unique_name, "num_frames_per_file", 20));
    _prefix_hostname = config.get_default<bool>(unique_name, "prefix_hostname", false);
    _skip_zero_frames = config.get_default<bool>(unique_name, "skip_zero_frames", false);
    _allow_ndarray = config.get_default<bool>(unique_name, "allow_ndarray", false);
    _endpoint =
        config.get_default<std::string>(unique_name, "endpoint", "/direct_tracker/record");
    if (_endpoint.empty() || _endpoint.front() != '/') {
        throw std::invalid_argument("chartsTriggeredRawWrite: endpoint must start with '/'");
    }

    std::vector<bool> compact_flags(in_buf_names.size(), false);
    if (config.exists(unique_name, "compact_metadata")) {
        const auto cfg_flags = config.get<std::vector<bool>>(unique_name, "compact_metadata");
        if (cfg_flags.size() == 1) {
            std::fill(compact_flags.begin(), compact_flags.end(), cfg_flags[0]);
        } else if (cfg_flags.size() == in_buf_names.size()) {
            compact_flags = cfg_flags;
        } else {
            throw std::invalid_argument(
                "chartsTriggeredRawWrite: compact_metadata must have length 1 or match in_bufs");
        }
    }

    const auto max_beams_list =
        parse_uint_list_or_scalar(config, unique_name, "stream_max_beams", in_buf_names.size(), 0);
    const auto sample_bytes_list = parse_uint_list_or_scalar(
        config, unique_name, "stream_sample_bytes", in_buf_names.size(), 1);

    _streams.reserve(in_buf_names.size());
    _last_seen_seq = std::make_unique<std::atomic<int64_t>[]>(in_buf_names.size());
    _has_seen_seq = std::make_unique<std::atomic<bool>[]>(in_buf_names.size());
    for (std::size_t i = 0; i < in_buf_names.size(); ++i) {
        _last_seen_seq[i].store(0, std::memory_order_relaxed);
        _has_seen_seq[i].store(false, std::memory_order_relaxed);
        if (file_names[i].empty()) {
            throw std::invalid_argument("chartsTriggeredRawWrite: file_names cannot be empty");
        }
        Buffer* b = buffer_container.get_buffer(in_buf_names[i]);
        const uint32_t mb = max_beams_list[i];
        const uint32_t sb = std::max<uint32_t>(1, sample_bytes_list[i]);
        if (mb > 0 && b->frame_size > 0
            && (b->frame_size % (static_cast<std::size_t>(mb) * sb) != 0)) {
            throw std::invalid_argument(fmt::format(
                fmt("chartsTriggeredRawWrite: stream {:d} frame_size {:d} not divisible by "
                    "stream_max_beams ({:d}) * stream_sample_bytes ({:d})"),
                i, b->frame_size, mb, sb));
        }
        _streams.push_back({b, file_names[i], compact_flags[i], mb, sb});
    }
    for (auto& stream : _streams) {
        stream.buf->register_consumer(unique_name);
        auto& pm = TriggeredWriterPromMetrics::instance();
        pm.frames_written_total.labels({stream.file_name}).inc(0);
        pm.frames_dropped_total.labels({stream.file_name}).inc(0);
        pm.bytes_written_total.labels({stream.file_name}).inc(0);
    }
    TriggeredWriterPromMetrics::instance().active_jobs.labels({_endpoint}).set(0.0);

    auto& server = kotekan::restServer::instance();
    server.register_get_callback(_endpoint, [this](kotekan::connectionInstance& conn) {
        conn.send_json_reply(status());
    });
    server.register_post_callback(_endpoint,
                                  [this](kotekan::connectionInstance& conn, json& request) {
                                      try {
                                          conn.send_json_reply(trigger(request));
                                      } catch (const std::exception& ex) {
                                          conn.send_error(ex.what(),
                                                          kotekan::HTTP_RESPONSE::BAD_REQUEST);
                                      }
                                  });
}

chartsTriggeredRawWrite::~chartsTriggeredRawWrite() {
    auto& server = kotekan::restServer::instance();
    server.remove_get_callback(_endpoint);
    server.remove_json_callback(_endpoint);
    stop();
    join();
}

json chartsTriggeredRawWrite::job_to_json_locked(const RecordingJob& job, bool completed) const {
    const double elapsed_s =
        (job.start_time > 0.0) ? (current_time() - job.start_time) : 0.0;
    json j = {
        {"job_id", job.job_id},
        {"job_name", job.job_name},
        {"out_dir", job.out_dir},
        {"n_files", job.target_n_files},
        {"num_frames_per_file", job.frames_per_file},
        {"beam_ids", job.beam_ids},
        {"files_written", job.files_written},
        {"frames_written", job.frames_written},
        {"bytes_written", job.bytes_written},
        {"elapsed_s", elapsed_s},
    };
    if (completed) {
        j["stopped"] = job.stop_requested;
        j["error"] = job.error;
    } else {
        j["stop_requested"] = job.stop_requested;
        j["error"] = job.error;
    }
    return j;
}

json chartsTriggeredRawWrite::status() const {
    std::lock_guard<std::mutex> lock(_mutex);
    const bool active = !_active_jobs.empty();

    json active_arr = json::array();
    for (const auto& job : _active_jobs) {
        active_arr.push_back(job_to_json_locked(*job, false));
    }

    // Legacy top-level fields mirror the most recently started active job (or empty/zero when idle)
    uint64_t primary_job_id = _next_job_id;
    std::string primary_out_dir;
    uint32_t primary_n_files = 0;
    uint32_t primary_fpf = _default_frames_per_file;
    bool primary_stop = false;
    double primary_elapsed = 0.0;
    std::vector<uint32_t> primary_files(_streams.size(), 0);
    std::vector<uint64_t> primary_frames(_streams.size(), 0);
    std::vector<uint64_t> primary_bytes(_streams.size(), 0);
    std::vector<uint32_t> primary_beams;

    if (active) {
        const auto& j = *_active_jobs.back();
        primary_job_id = j.job_id;
        primary_out_dir = j.out_dir;
        primary_n_files = j.target_n_files;
        primary_fpf = j.frames_per_file;
        primary_stop = j.stop_requested;
        primary_elapsed = (j.start_time > 0.0) ? (current_time() - j.start_time) : 0.0;
        primary_files = j.files_written;
        primary_frames = j.frames_written;
        primary_bytes = j.bytes_written;
        primary_beams = j.beam_ids;
    } else if (_last_completed.is_object()) {
        primary_job_id = _last_completed.value("job_id", _next_job_id);
        primary_out_dir = _last_completed.value("out_dir", std::string());
        primary_n_files = _last_completed.value("n_files", uint32_t{0});
        primary_fpf = _last_completed.value("num_frames_per_file", _default_frames_per_file);
        if (_last_completed.contains("files_written"))
            primary_files = _last_completed["files_written"].get<std::vector<uint32_t>>();
        if (_last_completed.contains("frames_written"))
            primary_frames = _last_completed["frames_written"].get<std::vector<uint64_t>>();
        if (_last_completed.contains("bytes_written"))
            primary_bytes = _last_completed["bytes_written"].get<std::vector<uint64_t>>();
        if (_last_completed.contains("beam_ids"))
            primary_beams = _last_completed["beam_ids"].get<std::vector<uint32_t>>();
    }

    json recent_arr = json::array();
    for (const auto& c : _recent_completed) {
        recent_arr.push_back(c);
    }

    return {
        {"state", active ? "recording" : "idle"},
        {"endpoint", _endpoint},
        {"num_streams", _streams.size()},
        {"default_base_dir", _default_base_dir},
        {"job_id", primary_job_id},
        {"out_dir", primary_out_dir},
        {"n_files", primary_n_files},
        {"num_frames_per_file", primary_fpf},
        {"beam_ids", primary_beams},
        {"stop_requested", primary_stop},
        {"files_written", primary_files},
        {"frames_written", primary_frames},
        {"bytes_written", primary_bytes},
        {"elapsed_s", primary_elapsed},
        {"last_error", _last_error},
        {"last_completed", _last_completed},
        {"active_jobs", active_arr},
        {"recent_completed", recent_arr},
    };
}

json chartsTriggeredRawWrite::trigger(const json& request) {
    if (!request.is_object()) {
        throw std::invalid_argument("Request body must be a JSON object");
    }

    const std::string action = request.value("action", std::string("start"));
    const bool stop_flag = request.value("stop", false) || (action == "stop");

    if (stop_flag) {
        std::lock_guard<std::mutex> lock(_mutex);
        const std::string target_name = request.value("job_name", std::string());
        std::size_t stopped_count = 0;
        for (auto& job : _active_jobs) {
            if (target_name.empty() || job->job_name == target_name) {
                job->stop_requested = true;
                stopped_count++;
                INFO("{:s}: Stop requested for job {:d} ('{:s}', {:s})", unique_name, job->job_id,
                     job->job_name, job->out_dir);
            }
        }
        return {
            {"status", "ok"},
            {"state", _active_jobs.empty() ? "idle" : "recording"},
            {"job_id", _active_jobs.empty() ? _next_job_id : _active_jobs.back()->job_id},
            {"job_name", target_name},
            {"stopped_jobs", stopped_count},
            {"stop_requested", stopped_count > 0},
        };
    }

    if (action != "start") {
        throw std::invalid_argument("action must be 'start' or 'stop'");
    }

    if (!request.contains("n_files") || !request.at("n_files").is_number_integer()) {
        throw std::invalid_argument("n_files must be a positive integer");
    }
    const int64_t n_files_signed = request.at("n_files").get<int64_t>();
    if (n_files_signed <= 0 || n_files_signed > UINT32_MAX) {
        throw std::invalid_argument("n_files must be between 1 and UINT32_MAX");
    }
    const uint32_t n_files = static_cast<uint32_t>(n_files_signed);

    uint32_t frames_per_file = _default_frames_per_file;
    if (request.contains("num_frames_per_file")) {
        if (!request.at("num_frames_per_file").is_number_integer()) {
            throw std::invalid_argument("num_frames_per_file must be a positive integer");
        }
        const int64_t fpf = request.at("num_frames_per_file").get<int64_t>();
        if (fpf <= 0 || fpf > UINT32_MAX) {
            throw std::invalid_argument("num_frames_per_file must be between 1 and UINT32_MAX");
        }
        frames_per_file = static_cast<uint32_t>(fpf);
    }

    std::string out_dir = _default_base_dir;
    if (request.contains("out_dir") && !request.at("out_dir").is_null()) {
        if (!request.at("out_dir").is_string()) {
            throw std::invalid_argument("out_dir must be a string");
        }
        out_dir = request.at("out_dir").get<std::string>();
    }
    if (out_dir.empty()) {
        throw std::invalid_argument("out_dir cannot be empty");
    }

    const std::string job_name = request.value("job_name", std::string("default"));
    if (job_name.empty()) {
        throw std::invalid_argument("job_name cannot be empty");
    }

    std::vector<uint32_t> beam_ids;
    if (request.contains("beam_ids") && !request.at("beam_ids").is_null()) {
        if (!request.at("beam_ids").is_array() || request.at("beam_ids").empty()) {
            throw std::invalid_argument("beam_ids must be a non-empty array of beam indices");
        }
        std::set<uint32_t> seen;
        uint32_t min_configured_max = UINT32_MAX;
        for (const auto& s : _streams) {
            if (s.max_beams > 0) {
                min_configured_max = std::min(min_configured_max, s.max_beams);
            }
        }
        for (const auto& elem : request.at("beam_ids")) {
            if (!elem.is_number_integer()) {
                throw std::invalid_argument("beam_ids entries must be integers");
            }
            const int64_t b = elem.get<int64_t>();
            if (b < 0 || b > UINT32_MAX) {
                throw std::invalid_argument("beam_ids entries must be non-negative");
            }
            const uint32_t bu = static_cast<uint32_t>(b);
            if (min_configured_max != UINT32_MAX && bu >= min_configured_max) {
                throw std::invalid_argument(fmt::format(
                    fmt("beam_id {:d} out of range for stream_max_beams={:d}"), bu,
                    min_configured_max));
            }
            if (!seen.insert(bu).second) {
                throw std::invalid_argument(fmt::format(fmt("duplicate beam_id {:d}"), bu));
            }
            beam_ids.push_back(bu);
        }
    }

    std::error_code ec;
    std::filesystem::create_directories(out_dir, ec);
    if (ec) {
        throw std::runtime_error(
            fmt::format(fmt("Failed to create out_dir {:s}: {:s}"), out_dir, ec.message()));
    }

    std::shared_ptr<RecordingJob> new_job;
    {
        std::lock_guard<std::mutex> lock(_mutex);
        for (const auto& existing : _active_jobs) {
            if (existing->job_name == job_name) {
                throw std::runtime_error(fmt::format(
                    fmt("Recording job '{:s}' (id {:d}) already active into {:s}"), job_name,
                    existing->job_id, existing->out_dir));
            }
            if (existing->out_dir == out_dir) {
                throw std::runtime_error(fmt::format(
                    fmt("Output directory {:s} already in use by active job '{:s}'"), out_dir,
                    existing->job_name));
            }
        }

        new_job = std::make_shared<RecordingJob>();
        new_job->job_id = ++_next_job_id;
        new_job->job_name = job_name;
        new_job->out_dir = out_dir;
        new_job->target_n_files = n_files;
        new_job->frames_per_file = frames_per_file;
        new_job->start_time = current_time();
        new_job->beam_ids = beam_ids;
        new_job->files_written.assign(_streams.size(), 0);
        new_job->frames_written.assign(_streams.size(), 0);
        new_job->bytes_written.assign(_streams.size(), 0);
        new_job->stream_done.assign(_streams.size(), false);

        // Stamp a shared start FPGA sequence across all stream workers so multi-subband
        // recordings never start skewed by 1 frame across chunk0/chunk1.
        bool any_seen = false;
        int64_t max_seen_seq = 0;
        for (std::size_t i = 0; i < _streams.size(); ++i) {
            if (_has_seen_seq[i].load(std::memory_order_acquire)) {
                const int64_t s = _last_seen_seq[i].load(std::memory_order_acquire);
                if (!any_seen || s > max_seen_seq) {
                    max_seen_seq = s;
                    any_seen = true;
                }
            }
        }
        if (any_seen) {
            new_job->has_min_start_seq = true;
            new_job->min_start_seq = max_seen_seq + 1;
        }

        // Write and verify beam_selection.json before activating the job so readers and
        // workers never observe a recording without its beam manifest.
        if (!beam_ids.empty()) {
            json manifest = {
                {"job_id", new_job->job_id},
                {"job_name", new_job->job_name},
                {"beam_ids", beam_ids},
                {"num_selected_beams", beam_ids.size()},
                {"file_names", json::array()},
                {"stream_max_beams", json::array()},
                {"stream_sample_bytes", json::array()},
            };
            for (const auto& s : _streams) {
                manifest["file_names"].push_back(s.file_name);
                manifest["stream_max_beams"].push_back(s.max_beams);
                manifest["stream_sample_bytes"].push_back(s.sample_bytes);
            }
            const std::string manifest_path = out_dir + "/beam_selection.json";
            std::ofstream mf(manifest_path, std::ios::out | std::ios::trunc);
            if (!mf.is_open()) {
                throw std::runtime_error(fmt::format(
                    fmt("Failed to open {:s} for writing"), manifest_path));
            }
            mf << manifest.dump(2) << "\n";
            mf.flush();
            if (!mf.good()) {
                throw std::runtime_error(fmt::format(
                    fmt("Failed to write {:s}"), manifest_path));
            }
        }

        _last_error.clear();
        _active_jobs.push_back(new_job);
        _active_job_count.store(static_cast<uint32_t>(_active_jobs.size()),
                                std::memory_order_release);
        TriggeredWriterPromMetrics::instance().active_jobs.labels({_endpoint}).set(
            static_cast<double>(_active_jobs.size()));
        INFO("{:s}: Started job {:d} ('{:s}') -> {:s} ({:d} files/stream, {:d} frames/file, "
             "beam_ids={:s})",
             unique_name, new_job->job_id, new_job->job_name, new_job->out_dir,
             new_job->target_n_files, new_job->frames_per_file,
             beam_ids.empty() ? std::string("all") : json(beam_ids).dump());
    }

    return status();
}

void chartsTriggeredRawWrite::finish_job_stream_locked(const std::shared_ptr<RecordingJob>& job,
                                                       std::size_t idx) {
    if (!job || job->stream_done[idx]) {
        return;
    }
    job->stream_done[idx] = true;

    const bool all_done =
        std::all_of(job->stream_done.begin(), job->stream_done.end(), [](bool d) { return d; });
    if (!all_done) {
        return;
    }

    json summary = job_to_json_locked(*job, true);
    _last_completed = summary;
    _recent_completed.push_back(summary);
    while (_recent_completed.size() > 32) {
        _recent_completed.pop_front();
    }
    if (!job->error.empty()) {
        _last_error = job->error;
    }

    _active_jobs.erase(std::remove(_active_jobs.begin(), _active_jobs.end(), job),
                       _active_jobs.end());
    _active_job_count.store(static_cast<uint32_t>(_active_jobs.size()),
                            std::memory_order_release);
    TriggeredWriterPromMetrics::instance().active_jobs.labels({_endpoint}).set(
        static_cast<double>(_active_jobs.size()));

    INFO("{:s}: Completed job {:d} ('{:s}') in {:.2f} s ({:s})", unique_name, job->job_id,
         job->job_name, summary.value("elapsed_s", 0.0), job->out_dir);
}

void chartsTriggeredRawWrite::stream_worker(std::size_t idx) {
    Buffer* buf = _streams[idx].buf;
    const std::string& file_name = _streams[idx].file_name;
    const bool compact_metadata = _streams[idx].compact_metadata;
    const uint32_t stream_max_beams = _streams[idx].max_beams;
    const uint32_t stream_sample_bytes = _streams[idx].sample_bytes;

    char hostname[64];
    hostname[0] = '\0';
    gethostname(hostname, sizeof(hostname));
    hostname[sizeof(hostname) - 1] = '\0';

    struct LocalFileState {
        int fd = -1;
        bool is_open = false;
        std::string open_path;
        uint32_t frame_ctr = 0;
        uint32_t local_file_num = 0;
        off_t last_complete_offset = 0;
    };

    std::map<uint64_t, LocalFileState> open_files;
    std::vector<uint8_t> slice_scratch;
    uint32_t frame_id = 0;
    auto& prom = TriggeredWriterPromMetrics::instance();
    auto& stream_written_ctr = prom.frames_written_total.labels({file_name});
    auto& stream_dropped_ctr = prom.frames_dropped_total.labels({file_name});
    auto& stream_bytes_ctr = prom.bytes_written_total.labels({file_name});
    auto& endpoint_active_jobs = prom.active_jobs.labels({_endpoint});
    auto last_active_jobs_refresh = std::chrono::steady_clock::now() - std::chrono::seconds(2);
    auto maybe_refresh_active_jobs = [&]() {
        if (idx != 0)
            return;
        const auto now = std::chrono::steady_clock::now();
        if (std::chrono::duration_cast<std::chrono::milliseconds>(now - last_active_jobs_refresh)
                .count()
            >= 1000) {
            endpoint_active_jobs.set(
                static_cast<double>(_active_job_count.load(std::memory_order_relaxed)));
            last_active_jobs_refresh = now;
        }
    };

    auto close_local = [&](LocalFileState& st) {
        if (st.is_open) {
            if (::close(st.fd) == -1) {
                ERROR("{:s}: Error closing {:s} on stream {:d}: {:s}", unique_name, st.open_path,
                      idx, strerror(errno));
            }
            st.fd = -1;
            st.is_open = false;
        }
        st.frame_ctr = 0;
        st.last_complete_offset = 0;
    };

    while (!stop_thread) {
        maybe_refresh_active_jobs();
        const timespec timeout = double_to_ts(current_time() + 0.1);
        const int wait_rc =
            buf->wait_for_full_frame_timeout(unique_name, static_cast<int>(frame_id), timeout);
        if (wait_rc == 1) {
            if (!open_files.empty()) {
                std::lock_guard<std::mutex> lock(_mutex);
                for (auto& job : _active_jobs) {
                    if (!job->stream_done[idx] && (job->stop_requested || !job->error.empty())) {
                        auto it = open_files.find(job->job_id);
                        if (it != open_files.end()) {
                            close_local(it->second);
                            open_files.erase(it);
                        }
                        finish_job_stream_locked(job, idx);
                    }
                }
            }
            continue;
        }
        if (wait_rc == -1) {
            break;
        }

        uint8_t* frame = buf->frames[frame_id];
        if (buf->get_frame_desc<kotekan::GenericNDArray>() && !_allow_ndarray) {
            FATAL_ERROR("chartsTriggeredRawWrite does not support NDArray buffers unless "
                        "allow_ndarray is set to true.");
        }

        // Always track last-seen FPGA sequence per stream (even while idle) so multi-stream
        // triggers can align on a shared min_start_seq.
        bool frame_has_seq = false;
        int64_t frame_seq = 0;
        if (auto cm = get_charts_metadata(buf, static_cast<int>(frame_id))) {
            if (cm->has_fpga_seq_num()) {
                frame_seq = cm->get_fpga_seq_num();
                frame_has_seq = true;
                _last_seen_seq[idx].store(frame_seq, std::memory_order_release);
                _has_seen_seq[idx].store(true, std::memory_order_release);
            }
        }

        if (_active_job_count.load(std::memory_order_acquire) > 0) {
            std::vector<std::shared_ptr<RecordingJob>> jobs_snapshot;
            {
                std::lock_guard<std::mutex> lock(_mutex);
                jobs_snapshot = _active_jobs;
            }

            const bool skip_zero =
                _skip_zero_frames && frame_is_all_zero(frame, buf->frame_size);

            // Serialize frame metadata once for all active jobs on this stream
            std::shared_ptr<metadataObject> mc = buf->get_metadata(static_cast<int>(frame_id));
            uint32_t metadata_size = mc ? mc->get_serialized_size() : 0;
            std::vector<char> serialized_hdr;
            if (compact_metadata && mc && metadata_size >= 24) {
                std::vector<char> full_meta(metadata_size);
                mc->serialize(full_meta.data());
                constexpr uint32_t compact_size = 24;
                serialized_hdr.resize(sizeof(uint32_t) + compact_size);
                std::memcpy(serialized_hdr.data(), &compact_size, sizeof(uint32_t));
                std::memcpy(serialized_hdr.data() + sizeof(uint32_t), full_meta.data(), 16);
                std::memcpy(serialized_hdr.data() + sizeof(uint32_t) + 16,
                            full_meta.data() + metadata_size - 8, 8);
            } else {
                serialized_hdr.resize(sizeof(uint32_t) + (mc ? metadata_size : 0));
                std::memcpy(serialized_hdr.data(), &metadata_size, sizeof(uint32_t));
                if (mc && metadata_size > 0) {
                    mc->serialize(serialized_hdr.data() + sizeof(uint32_t));
                }
            }

            for (auto& job : jobs_snapshot) {
                auto& fstate = open_files[job->job_id];
                bool should_write = false;
                {
                    std::lock_guard<std::mutex> lock(_mutex);
                    if (job->stream_done[idx]) {
                        close_local(fstate);
                        open_files.erase(job->job_id);
                        continue;
                    }
                    if (job->stop_requested || !job->error.empty()) {
                        close_local(fstate);
                        open_files.erase(job->job_id);
                        finish_job_stream_locked(job, idx);
                        continue;
                    }
                    if (fstate.local_file_num < job->target_n_files && !skip_zero
                        && (!job->has_min_start_seq || !frame_has_seq
                            || frame_seq >= job->min_start_seq)) {
                        should_write = true;
                    }
                }

                if (!should_write) {
                    continue;
                }

                if (!fstate.is_open) {
                    fstate.open_path =
                        _prefix_hostname
                            ? fmt::format(fmt("{:s}/{:s}_{:s}_{:07d}.{:s}"), job->out_dir, hostname,
                                          file_name, fstate.local_file_num, _file_ext)
                            : fmt::format(fmt("{:s}/{:s}_{:07d}.{:s}"), job->out_dir, file_name,
                                          fstate.local_file_num, _file_ext);

                    std::error_code ec;
                    std::filesystem::create_directories(job->out_dir, ec);
                    fstate.fd = ::open(fstate.open_path.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0666);
                    if (fstate.fd == -1) {
                        const std::string err =
                            fmt::format(fmt("Cannot open {:s}: {:s}"), fstate.open_path,
                                        strerror(errno));
                        ERROR("{:s}: {:s}", unique_name, err);
                        stream_dropped_ctr.inc();
                        std::lock_guard<std::mutex> lock(_mutex);
                        job->error = err;
                        job->stop_requested = true;
                        open_files.erase(job->job_id);
                        finish_job_stream_locked(job, idx);
                        continue;
                    }
                    fstate.is_open = true;
                    fstate.last_complete_offset = 0;
                }

                const uint8_t* payload_ptr = frame;
                std::size_t payload_bytes = buf->frame_size;
                if (!job->beam_ids.empty() && stream_max_beams > 0
                    && job->beam_ids.size() <= stream_max_beams) {
                    const bool is_identity = (job->beam_ids.size() == stream_max_beams)
                                             && [&]() {
                                                    for (uint32_t k = 0; k < stream_max_beams; ++k) {
                                                        if (job->beam_ids[k] != k)
                                                            return false;
                                                    }
                                                    return true;
                                                }();
                    if (!is_identity) {
                        extract_beam_columns(frame, buf->frame_size, stream_max_beams,
                                             stream_sample_bytes, job->beam_ids, slice_scratch);
                        payload_ptr = slice_scratch.data();
                        payload_bytes = slice_scratch.size();
                    }
                }

                bool write_ok = write_all(fstate.fd, serialized_hdr.data(), serialized_hdr.size());
                if (write_ok) {
                    write_ok = write_all(fstate.fd, payload_ptr, payload_bytes);
                }
                const uint64_t bytes_this_frame = serialized_hdr.size() + payload_bytes;

                if (!write_ok) {
                    const int write_errno = errno;
                    const std::string err = fmt::format(fmt("Write failed for {:s}: {:s}"),
                                                        fstate.open_path, strerror(write_errno));
                    ERROR("{:s}: {:s}", unique_name, err);
                    stream_dropped_ctr.inc();
                    const std::string failed_path = fstate.open_path;
                    const uint32_t written_frames = fstate.frame_ctr;
                    const off_t valid_bytes = fstate.last_complete_offset;
                    if (written_frames > 0 && fstate.is_open) {
                        if (::ftruncate(fstate.fd, valid_bytes) == -1) {
                            ERROR("{:s}: Failed to ftruncate {:s} to {:d} bytes: {:s}", unique_name,
                                  failed_path, static_cast<long long>(valid_bytes),
                                  strerror(errno));
                        }
                    }
                    close_local(fstate);
                    if (written_frames == 0 && !failed_path.empty()) {
                        ::unlink(failed_path.c_str());
                    }
                    std::lock_guard<std::mutex> lock(_mutex);
                    job->error = err;
                    job->stop_requested = true;
                    open_files.erase(job->job_id);
                    finish_job_stream_locked(job, idx);
                } else {
                    fstate.frame_ctr++;
                    fstate.last_complete_offset += static_cast<off_t>(bytes_this_frame);
                    bool completed_file = false;
                    if (fstate.frame_ctr == job->frames_per_file) {
                        if (::close(fstate.fd) == -1) {
                            ERROR("{:s}: Cannot close {:s}: {:s}", unique_name, fstate.open_path,
                                  strerror(errno));
                        } else {
                            INFO("{:s}: Data file write done for {:s}", unique_name,
                                 fstate.open_path);
                        }
                        fstate.fd = -1;
                        fstate.is_open = false;
                        fstate.frame_ctr = 0;
                        fstate.last_complete_offset = 0;
                        fstate.local_file_num++;
                        completed_file = true;
                    }

                    std::lock_guard<std::mutex> lock(_mutex);
                    job->frames_written[idx]++;
                    job->bytes_written[idx] += bytes_this_frame;
                    stream_written_ctr.inc();
                    stream_bytes_ctr.inc(bytes_this_frame);
                    if (completed_file) {
                        job->files_written[idx] = fstate.local_file_num;
                    }
                    if (fstate.local_file_num >= job->target_n_files || job->stop_requested) {
                        close_local(fstate);
                        open_files.erase(job->job_id);
                        finish_job_stream_locked(job, idx);
                    }
                }
            }
        } else if (!open_files.empty()) {
            for (auto& [jid, st] : open_files) {
                close_local(st);
            }
            open_files.clear();
        }

        buf->mark_frame_empty(unique_name, static_cast<int>(frame_id));
        frame_id = (frame_id + 1) % static_cast<uint32_t>(buf->num_frames);
    }

    {
        std::lock_guard<std::mutex> lock(_mutex);
        for (auto& [jid, st] : open_files) {
            close_local(st);
        }
        open_files.clear();
        auto remaining = _active_jobs;
        for (auto& job : remaining) {
            finish_job_stream_locked(job, idx);
        }
    }
    buf->unregister_consumer(unique_name, true);
}

void chartsTriggeredRawWrite::main_thread() {
    std::vector<std::thread> workers;
    workers.reserve(_streams.size());
    for (std::size_t i = 0; i < _streams.size(); ++i) {
        workers.emplace_back(&chartsTriggeredRawWrite::stream_worker, this, i);
    }
    for (auto& w : workers) {
        w.join();
    }
}
