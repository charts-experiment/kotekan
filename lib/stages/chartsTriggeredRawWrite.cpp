#include "chartsTriggeredRawWrite.hpp"

#include "NDArray.hpp"           // for GenericNDArray
#include "StageFactory.hpp"      // for REGISTER_KOTEKAN_STAGE
#include "kotekanLogging.hpp"    // for INFO, WARN, ERROR, FATAL_ERROR
#include "metadata.hpp"          // for metadataObject
#include "restServer.hpp"        // for restServer
#include "visUtil.hpp"           // for current_time, double_to_ts

#include "fmt.hpp" // for format

#include <algorithm>
#include <cstring>
#include <errno.h>
#include <fcntl.h>
#include <filesystem>
#include <memory>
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

    _streams.reserve(in_buf_names.size());
    for (std::size_t i = 0; i < in_buf_names.size(); ++i) {
        if (file_names[i].empty()) {
            throw std::invalid_argument("chartsTriggeredRawWrite: file_names cannot be empty");
        }
        Buffer* b = buffer_container.get_buffer(in_buf_names[i]);
        _streams.push_back({b, file_names[i], compact_flags[i]});
    }
    for (auto& stream : _streams) {
        stream.buf->register_consumer(unique_name);
    }

    _files_written.assign(_streams.size(), 0);
    _frames_written.assign(_streams.size(), 0);
    _bytes_written.assign(_streams.size(), 0);
    _stream_done.assign(_streams.size(), true);
    _job_frames_per_file = _default_frames_per_file;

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

json chartsTriggeredRawWrite::status() const {
    std::lock_guard<std::mutex> lock(_mutex);
    const bool active = _recording_active.load();
    const double elapsed_s = (active && _job_start_time > 0.0) ? (current_time() - _job_start_time)
                                                               : 0.0;
    return {
        {"state", active ? "recording" : "idle"},
        {"endpoint", _endpoint},
        {"num_streams", _streams.size()},
        {"default_base_dir", _default_base_dir},
        {"job_id", _job_id},
        {"out_dir", _out_dir},
        {"n_files", _target_n_files},
        {"num_frames_per_file", _job_frames_per_file},
        {"stop_requested", _stop_requested},
        {"files_written", _files_written},
        {"frames_written", _frames_written},
        {"bytes_written", _bytes_written},
        {"elapsed_s", elapsed_s},
        {"last_error", _last_error},
        {"last_completed", _last_completed},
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
        if (_recording_active.load()) {
            _stop_requested = true;
            INFO("{:s}: Stop requested for job {:d} ({:s})", unique_name, _job_id, _out_dir);
        }
        return {
            {"status", "ok"},
            {"state", _recording_active.load() ? "recording" : "idle"},
            {"job_id", _job_id},
            {"stop_requested", _stop_requested},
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

    std::error_code ec;
    std::filesystem::create_directories(out_dir, ec);
    if (ec) {
        throw std::runtime_error(
            fmt::format(fmt("Failed to create out_dir {:s}: {:s}"), out_dir, ec.message()));
    }

    {
        std::lock_guard<std::mutex> lock(_mutex);
        if (_recording_active.load()) {
            throw std::runtime_error(fmt::format(
                fmt("Recording job {:d} already active into {:s}"), _job_id, _out_dir));
        }
        _job_id++;
        _out_dir = out_dir;
        _target_n_files = n_files;
        _job_frames_per_file = frames_per_file;
        _job_start_time = current_time();
        _stop_requested = false;
        _last_error.clear();
        std::fill(_files_written.begin(), _files_written.end(), 0);
        std::fill(_frames_written.begin(), _frames_written.end(), 0);
        std::fill(_bytes_written.begin(), _bytes_written.end(), 0);
        std::fill(_stream_done.begin(), _stream_done.end(), false);
        _recording_active.store(true);
        INFO("{:s}: Started job {:d} -> {:s} ({:d} files/stream, {:d} frames/file)", unique_name,
             _job_id, _out_dir, _target_n_files, _job_frames_per_file);
    }

    return status();
}

void chartsTriggeredRawWrite::finish_stream_locked(std::size_t idx, uint64_t job_id, int& fd,
                                                   bool& is_file_open, uint32_t& frame_ctr) {
    if (is_file_open) {
        if (::close(fd) == -1) {
            ERROR("{:s}: Error closing file on stream {:zu}: {:s}", unique_name, idx,
                  strerror(errno));
        }
        fd = -1;
        is_file_open = false;
    }
    frame_ctr = 0;

    if (job_id != _job_id || _stream_done[idx]) {
        return;
    }
    _stream_done[idx] = true;

    const bool all_done =
        std::all_of(_stream_done.begin(), _stream_done.end(), [](bool d) { return d; });
    if (all_done) {
        const double elapsed_s =
            (_job_start_time > 0.0) ? (current_time() - _job_start_time) : 0.0;
        _last_completed = {
            {"job_id", _job_id},
            {"out_dir", _out_dir},
            {"n_files", _target_n_files},
            {"num_frames_per_file", _job_frames_per_file},
            {"files_written", _files_written},
            {"frames_written", _frames_written},
            {"bytes_written", _bytes_written},
            {"elapsed_s", elapsed_s},
            {"stopped", _stop_requested},
            {"error", _last_error},
        };
        _recording_active.store(false);
        INFO("{:s}: Completed job {:d} in {:.2f} s ({:s})", unique_name, _job_id, elapsed_s,
             _out_dir);
    }
}

void chartsTriggeredRawWrite::stream_worker(std::size_t idx) {
    Buffer* buf = _streams[idx].buf;
    const std::string& file_name = _streams[idx].file_name;
    const bool compact_metadata = _streams[idx].compact_metadata;

    char hostname[64];
    hostname[0] = '\0';
    gethostname(hostname, sizeof(hostname));
    hostname[sizeof(hostname) - 1] = '\0';

    int fd = -1;
    bool is_file_open = false;
    std::string open_path;
    uint32_t frame_ctr = 0;
    uint32_t frame_id = 0;
    uint64_t active_job_id = 0;
    uint32_t local_file_num = 0;
    std::string job_out_dir;
    uint32_t job_target_files = 0;
    uint32_t job_frames_per_file = _default_frames_per_file;

    while (!stop_thread) {
        const timespec timeout = double_to_ts(current_time() + 0.1);
        const int wait_rc =
            buf->wait_for_full_frame_timeout(unique_name, static_cast<int>(frame_id), timeout);
        if (wait_rc == 1) {
            // Check if a stop was requested while waiting.
            if (is_file_open) {
                std::lock_guard<std::mutex> lock(_mutex);
                if (active_job_id == _job_id && (_stop_requested || !_last_error.empty())) {
                    finish_stream_locked(idx, active_job_id, fd, is_file_open, frame_ctr);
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

        bool should_write = false;
        if (_recording_active.load(std::memory_order_acquire)) {
            std::lock_guard<std::mutex> lock(_mutex);
            if (_recording_active.load()) {
                if (_job_id != active_job_id) {
                    if (is_file_open) {
                        ::close(fd);
                        fd = -1;
                        is_file_open = false;
                    }
                    active_job_id = _job_id;
                    local_file_num = 0;
                    frame_ctr = 0;
                    job_out_dir = _out_dir;
                    job_target_files = _target_n_files;
                    job_frames_per_file = _job_frames_per_file;
                }
                if (_stop_requested || !_last_error.empty()) {
                    if (!_stream_done[idx]) {
                        finish_stream_locked(idx, active_job_id, fd, is_file_open, frame_ctr);
                    }
                } else if (!_stream_done[idx] && local_file_num < job_target_files) {
                    should_write = true;
                }
            }
        } else if (is_file_open) {
            ::close(fd);
            fd = -1;
            is_file_open = false;
            frame_ctr = 0;
        }

        if (should_write && _skip_zero_frames && frame_is_all_zero(frame, buf->frame_size)) {
            should_write = false;
        }

        if (should_write) {
            if (!is_file_open) {
                open_path = _prefix_hostname
                                ? fmt::format(fmt("{:s}/{:s}_{:s}_{:07d}.{:s}"), job_out_dir,
                                              hostname, file_name, local_file_num, _file_ext)
                                : fmt::format(fmt("{:s}/{:s}_{:07d}.{:s}"), job_out_dir,
                                              file_name, local_file_num, _file_ext);

                std::error_code ec;
                std::filesystem::create_directories(job_out_dir, ec);
                fd = ::open(open_path.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0666);
                if (fd == -1) {
                    const std::string err = fmt::format(fmt("Cannot open {:s}: {:s}"), open_path,
                                                        strerror(errno));
                    ERROR("{:s}: {:s}", unique_name, err);
                    std::lock_guard<std::mutex> lock(_mutex);
                    _last_error = err;
                    _stop_requested = true;
                    finish_stream_locked(idx, active_job_id, fd, is_file_open, frame_ctr);
                    should_write = false;
                } else {
                    is_file_open = true;
                }
            }
        }

        if (should_write) {
            uint64_t bytes_this_frame = 0;
            bool write_ok = true;

            uint32_t metadata_size = 0;
            std::shared_ptr<metadataObject> mc = buf->get_metadata(static_cast<int>(frame_id));
            if (mc) {
                metadata_size = mc->get_serialized_size();
            }

            if (compact_metadata && mc && metadata_size >= 24) {
                std::vector<char> full_meta(metadata_size);
                mc->serialize(full_meta.data());
                constexpr uint32_t compact_size = 24;
                char hdr[sizeof(uint32_t) + compact_size];
                std::memcpy(hdr, &compact_size, sizeof(uint32_t));
                std::memcpy(hdr + sizeof(uint32_t), full_meta.data(), 16);
                std::memcpy(hdr + sizeof(uint32_t) + 16, full_meta.data() + metadata_size - 8, 8);
                write_ok = write_all(fd, hdr, sizeof(hdr));
                bytes_this_frame += sizeof(hdr);
            } else {
                write_ok = write_all(fd, &metadata_size, sizeof(metadata_size));
                bytes_this_frame += sizeof(metadata_size);
                if (write_ok && mc && metadata_size > 0) {
                    std::vector<char> metabuf(metadata_size);
                    mc->serialize(metabuf.data());
                    write_ok = write_all(fd, metabuf.data(), metadata_size);
                    bytes_this_frame += metadata_size;
                }
            }

            if (write_ok) {
                write_ok = write_all(fd, frame, buf->frame_size);
                bytes_this_frame += buf->frame_size;
            }

            if (!write_ok) {
                const std::string err =
                    fmt::format(fmt("Write failed for {:s}: {:s}"), open_path, strerror(errno));
                ERROR("{:s}: {:s}", unique_name, err);
                std::lock_guard<std::mutex> lock(_mutex);
                _last_error = err;
                _stop_requested = true;
                finish_stream_locked(idx, active_job_id, fd, is_file_open, frame_ctr);
            } else {
                frame_ctr++;
                bool completed_file = false;
                if (frame_ctr == job_frames_per_file) {
                    if (::close(fd) == -1) {
                        ERROR("{:s}: Cannot close {:s}: {:s}", unique_name, open_path,
                              strerror(errno));
                    } else {
                        INFO("{:s}: Data file write done for {:s}", unique_name, open_path);
                    }
                    fd = -1;
                    is_file_open = false;
                    frame_ctr = 0;
                    local_file_num++;
                    completed_file = true;
                }

                std::lock_guard<std::mutex> lock(_mutex);
                if (active_job_id == _job_id) {
                    _frames_written[idx]++;
                    _bytes_written[idx] += bytes_this_frame;
                    if (completed_file) {
                        _files_written[idx] = local_file_num;
                    }
                    if (local_file_num >= job_target_files || _stop_requested) {
                        finish_stream_locked(idx, active_job_id, fd, is_file_open, frame_ctr);
                    }
                }
            }
        }

        buf->mark_frame_empty(unique_name, static_cast<int>(frame_id));
        frame_id = (frame_id + 1) % static_cast<uint32_t>(buf->num_frames);
    }

    {
        std::lock_guard<std::mutex> lock(_mutex);
        if (is_file_open) {
            if (::close(fd) == -1) {
                ERROR("{:s}: Cannot close {:s}: {:s}", unique_name, open_path, strerror(errno));
            }
            fd = -1;
            is_file_open = false;
        }
        if (_recording_active.load()) {
            finish_stream_locked(idx, active_job_id, fd, is_file_open, frame_ctr);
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
