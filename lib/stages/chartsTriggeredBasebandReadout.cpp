#include "chartsTriggeredBasebandReadout.hpp"

#include "BasebandMetadata.hpp"
#include "StageFactory.hpp"
#include "chartsConstants.hpp"
#include "chartsDispersion.hpp"
#include "chartsMetadata.hpp"
#include "restServer.hpp"
#include "visUtil.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <exception>
#include <immintrin.h>
#include <limits>
#include <pthread.h>
#include <set>
#include <stdexcept>
#include <thread>

using kotekan::basebandDumpStatus;
using kotekan::basebandReadoutManager;
using kotekan::bufferContainer;
using kotekan::Config;
using kotekan::Stage;
using nlohmann::json;

REGISTER_KOTEKAN_STAGE(chartsTriggeredBasebandReadout);

namespace {
int64_t capture_limit(Config& config, const std::string& name) {
    // Evaluate duration/rate expressions before converting to an integer sample count.
    const double samples = config.get<double>(name, "max_dump_samples");
    if (!std::isfinite(samples) || samples < 1
        || static_cast<long double>(samples) >= std::numeric_limits<int64_t>::max())
        throw std::invalid_argument("max_dump_samples must be a positive spectrum count");
    return static_cast<int64_t>(samples);
}

/// Optional finite number from a trigger, or @p fallback when absent.
double number(const json& request, const char* key, bool required, double fallback = 0) {
    if (!request.contains(key)) {
        if (required)
            throw std::invalid_argument(std::string(key) + " is required in mode dispersed");
        return fallback;
    }
    if (!request.at(key).is_number() || !std::isfinite(request.at(key).get<double>()))
        throw std::invalid_argument(std::string(key) + " must be a finite number");
    return request.at(key).get<double>();
}

// Rows copied per pass over a stream's channels, so input rows stay in cache.
constexpr int64_t copy_block_rows = 64;
}

chartsTriggeredBasebandReadout::chartsTriggeredBasebandReadout(Config& config,
                                                               const std::string& unique_name,
                                                               bufferContainer& buffers) :
    Stage(config, unique_name, buffers,
          std::bind(&chartsTriggeredBasebandReadout::main_thread, this)),
    samples_per_frame(config.get<int64_t>(unique_name, "samples_per_data_set")),
    output_spectra(config.get<int64_t>(unique_name, "output_spectra_per_frame")),
    retained_frames(config.get<int>(unique_name, "num_frames_buffer")),
    elements(config.get<int>(unique_name, "num_elements")),
    spectrum_rate(config.get<double>(unique_name, "spectra_per_second")),
    capture_timeout(config.get_default<double>(unique_name, "capture_timeout", 30.0)),
    max_capture_spectra(capture_limit(config, unique_name)),
    freq_start_mhz(
        config.get_default<double>(unique_name, "freq_start_mhz",
                                   kotekan::charts::constants::charts_frequency_start_hz / 1e6)),
    freq_step_mhz(config.get_default<double>(
        unique_name, "freq_step_mhz", kotekan::charts::constants::charts_channel_width_hz / 1e6)),
    selected_antennas(config.get<std::vector<int>>(unique_name, "selected_antennas")),
    endpoint(config.get_default<std::string>(unique_name, "endpoint", unique_name + "/trigger")),
    manager(basebandReadoutManager::named(config.get<std::string>(unique_name, "readout_status"))) {
    if (samples_per_frame <= 0 || output_spectra <= 0 || retained_frames < 1 || elements < 1
        || !std::isfinite(spectrum_rate) || spectrum_rate <= 0 || max_capture_spectra <= 0
        || !std::isfinite(capture_timeout) || capture_timeout <= 0 || selected_antennas.empty()
        || !std::isfinite(freq_start_mhz) || !std::isfinite(freq_step_mhz) || freq_step_mhz == 0
        || endpoint.empty() || endpoint.front() != '/'
        || config.get<std::string>(unique_name, "readout_status").empty())
        throw std::invalid_argument("chartsTriggeredBasebandReadout: invalid dimensions, timing or endpoint");
    std::set<int> selected;
    for (int antenna : selected_antennas) {
        if (antenna < 0 || antenna >= elements || !selected.insert(antenna).second)
            throw std::invalid_argument("chartsTriggeredBasebandReadout: invalid or repeated antenna");
    }

    auto inputs = config.get<std::vector<std::string>>(unique_name, "in_bufs");
    auto outputs = config.get<std::vector<std::string>>(unique_name, "out_bufs");
    auto frequencies = config.get<std::vector<uint64_t>>(unique_name, "freq_ids");
    if (inputs.empty() || inputs.size() != outputs.size() || inputs.size() != frequencies.size())
        throw std::invalid_argument("chartsTriggeredBasebandReadout: stream lists must have equal lengths");
    std::set<Buffer*> used;
    std::set<uint64_t> freq_ids;
    for (size_t i = 0; i < inputs.size(); ++i) {
        Buffer* input = buffers.get_buffer(inputs[i]);
        Buffer* output = buffers.get_buffer(outputs[i]);
        if (!used.insert(input).second || !used.insert(output).second
            || !freq_ids.insert(frequencies[i]).second || input->num_frames <= retained_frames
            || !input->metadata_pool || input->metadata_pool->type_name != "chartsMetadata"
            || !output->metadata_pool || output->metadata_pool->type_name != "BasebandMetadata")
            throw std::invalid_argument("chartsTriggeredBasebandReadout: invalid buffers or frequency IDs");
        if (static_cast<uint64_t>(samples_per_frame) > std::numeric_limits<uint64_t>::max() / elements)
            throw std::invalid_argument("chartsTriggeredBasebandReadout: input dimensions overflow");
        const uint64_t divisor = static_cast<uint64_t>(samples_per_frame) * elements;
        if (!input->frame_size || input->frame_size % divisor != 0)
            throw std::invalid_argument("chartsTriggeredBasebandReadout: input dimensions do not match frame size");
        const size_t num_freq = input->frame_size / divisor;
        const size_t out_stride = num_freq * selected_antennas.size();
        if (static_cast<uint64_t>(output_spectra) > output->frame_size / out_stride
            || output->frame_size != static_cast<uint64_t>(output_spectra) * out_stride)
            throw std::invalid_argument("chartsTriggeredBasebandReadout: output dimensions do not match frame size");
        streams.push_back({input, output, frequencies[i], num_freq,
                           num_freq * static_cast<size_t>(elements), out_stride, 0, {}, true});
    }
    // Register only after all dimensions have been validated.
    for (auto& stream : streams) {
        stream.input->register_consumer(unique_name);
        stream.output->register_producer(unique_name);
    }
    auto& server = kotekan::restServer::instance();
    server.register_get_callback(endpoint, [this](kotekan::connectionInstance& conn) {
        conn.send_json_reply(status());
    });
    server.register_post_callback(endpoint, [this](kotekan::connectionInstance& conn, json& request) {
        try {
            conn.send_json_reply(trigger(request));
        } catch (const std::exception& ex) {
            conn.send_error(ex.what(), kotekan::HTTP_RESPONSE::BAD_REQUEST);
        }
    });
}

chartsTriggeredBasebandReadout::~chartsTriggeredBasebandReadout() {
    kotekan::restServer::instance().remove_get_callback(endpoint);
    kotekan::restServer::instance().remove_json_callback(endpoint);
    stop();
    join();
}

json chartsTriggeredBasebandReadout::trigger(const json& request) {
    if (!request.at("event_id").is_number_integer()
        || (!request.at("event_id").is_number_unsigned()
            && request.at("event_id").get<int64_t>() < 0))
        throw std::invalid_argument("event_id must be a nonnegative integer");
    const uint64_t event_id = request.at("event_id").get<uint64_t>();
    const std::string mode = request.value("mode", std::string("next"));
    if (mode != "next" && mode != "previous" && mode != "spectrum" && mode != "dispersed")
        throw std::invalid_argument("mode must be next, previous, spectrum or dispersed");
    int64_t length = 0;
    if (mode != "dispersed") {
        const double seconds = request.at("duration_seconds").get<double>();
        const long double count = static_cast<long double>(seconds) * spectrum_rate;
        if (!std::isfinite(seconds) || seconds <= 0 || count < 0.5L
            || count >= static_cast<long double>(std::numeric_limits<int64_t>::max()) - 0.5L)
            throw std::invalid_argument(
                "duration_seconds exceeds max_dump_samples or rounds to zero");
        length = std::llround(count);
        if (length > max_capture_spectra)
            throw std::invalid_argument("duration_seconds exceeds max_dump_samples");
    }

    std::lock_guard<std::mutex> lock(mutex);
    if (!accepting || stop_thread)
        throw std::runtime_error("readout is stopping");
    if (manager->find(event_id))
        throw std::invalid_argument("event_id has already been used");
    if (worker_busy)
        throw std::runtime_error("another capture is being extracted");
    if (have_event) {
        auto previous = manager->find(last_event);
        if (previous && (previous->state == basebandDumpStatus::State::WAITING
                         || previous->state == basebandDumpStatus::State::INPROGRESS))
            throw std::runtime_error("previous capture has not finished writing to disk");
    }

    int64_t latest_end = 0;
    int64_t common_end = std::numeric_limits<int64_t>::max();
    int64_t common_start = 0;
    size_t bytes_per_spectrum = 0;
    for (const auto& stream : streams) {
        if (!stream.running || stream.frames.empty())
            throw std::runtime_error("all input streams must be receiving before triggering");
        const int64_t end = stream.frames.back().start + samples_per_frame;
        latest_end = std::max(latest_end, end);
        common_end = std::min(common_end, end);
        common_start = std::max(common_start, stream.frames.front().start);
        bytes_per_spectrum += stream.output_stride;
    }
    int64_t start = latest_end;
    double wait_seconds = 0;
    json dispersion;
    if (mode == "dispersed")
        dispersion = dispersed_windows(request, event_id, start, length, wait_seconds, common_end);
    for (const auto& stream : streams) {
        const int64_t chunks = 1 + (length - 1) / output_spectra;
        if (chunks > stream.output->num_frames)
            throw std::invalid_argument("capture exceeds staging capacity; shorten duration or enlarge buffers");
        for (int64_t i = 0; i < chunks; ++i) {
            if (!stream.output->is_frame_empty((stream.output_id + i) % stream.output->num_frames))
                throw std::runtime_error("baseband staging buffers have not drained");
        }
    }
    if (mode == "previous")
        start = common_end - length;
    if (mode == "spectrum") {
        if (!request.at("start_spectrum").is_number_integer())
            throw std::invalid_argument("start_spectrum must be a nonnegative integer");
        start = request.at("start_spectrum").get<int64_t>();
    }
    if (start < common_start || start > std::numeric_limits<int64_t>::max() - length)
        throw std::invalid_argument("requested start is outside available history or spectrum range");
    if (static_cast<uint64_t>(length) > std::numeric_limits<size_t>::max() / bytes_per_spectrum)
        throw std::invalid_argument("capture byte count overflows size_t");

    if (mode == "dispersed") {
        event_wait_seconds = wait_seconds;
    } else {
        event_wait_seconds = length / spectrum_rate;
        event_offsets.clear();
        for (const auto& stream : streams)
            event_offsets.emplace_back(stream.frequencies, 0);
    }
    manager->add({event_id, start, length, "", "", std::chrono::system_clock::now(),
                  mode == "dispersed" ? dispersion.dump() : ""});
    event_modes[event_id] = mode;
    worker_busy = true;
    have_event = true;
    last_event = event_id;
    json reply = {{"event_id", event_id},
                  {"status", "waiting"},
                  {"mode", mode},
                  {"start_spectrum", start},
                  {"capture_spectra", length},
                  {"duration_seconds", length / spectrum_rate}};
    if (mode == "dispersed")
        reply["channels"] = dispersion["channels"];
    return reply;
}

json chartsTriggeredBasebandReadout::dispersed_windows(const json& request, uint64_t event_id,
                                                       int64_t& start, int64_t& length,
                                                       double& wait_seconds, int64_t newest_end) {
    const double dm = number(request, "dm", true);
    const double dm_error = number(request, "dm_error", false);
    const double ref_freq = number(request, "ref_freq_mhz", true);
    const double width = number(request, "width_s", true);
    const double toa_error = number(request, "toa_error_s", false);
    const double pad = number(request, "pad_s", false);
    if (dm < 0 || dm_error < 0 || toa_error < 0 || pad < 0)
        throw std::invalid_argument("dm, dm_error, toa_error_s and pad_s must be nonnegative");
    if (width <= 0 || ref_freq <= 0)
        throw std::invalid_argument("width_s and ref_freq_mhz must be positive");

    const bool by_spectrum = request.contains("toa_spectrum");
    if (by_spectrum == request.contains("toa_unix_ns"))
        throw std::invalid_argument("give exactly one of toa_spectrum and toa_unix_ns");
    const json& toa_value = request.at(by_spectrum ? "toa_spectrum" : "toa_unix_ns");
    if (!toa_value.is_number_integer()
        || (!toa_value.is_number_unsigned() && toa_value.get<int64_t>() < 0)
        || (toa_value.is_number_unsigned()
            && toa_value.get<uint64_t>() > uint64_t(std::numeric_limits<int64_t>::max())))
        throw std::invalid_argument("toa_spectrum and toa_unix_ns must be nonnegative integers");
    int64_t toa = toa_value.get<int64_t>();
    if (!by_spectrum) {
        // Unix time of the newest retained frame of the first stream anchors the conversion.
        const auto& frame = streams.front().frames.back();
        const int64_t time0_us =
            get_charts_metadata(streams.front().input, frame.id)->get_time0_fpga();
        const long double offset_ns = static_cast<long double>(toa) - 1000.0L * time0_us;
        toa = frame.start + std::llround(offset_ns * spectrum_rate / 1e9L);
    }

    // Bound every delay so the spectrum arithmetic cannot overflow.
    double lowest = std::numeric_limits<double>::infinity();
    for (const auto& stream : streams) {
        for (size_t k = 0; k < stream.frequencies; ++k)
            lowest =
                std::min(lowest, std::abs(freq_start_mhz + (stream.freq_id + k) * freq_step_mhz));
    }
    const double half_width = std::abs(freq_step_mhz) / 2;
    lowest -= half_width;
    const double span = kotekan::charts::constants::k_dm * (dm + dm_error)
                            * (1 / (lowest * lowest) + 1 / (ref_freq * ref_freq))
                        + width + toa_error + pad;
    if (lowest <= 0 || !(spectrum_rate * span < 1e15) || toa > (int64_t(1) << 62))
        throw std::invalid_argument("dispersed window is out of range");

    struct Channel {
        uint64_t freq_id;
        double freq_mhz;
        int64_t start;
    };
    std::vector<Channel> channels;
    std::vector<std::vector<int64_t>> offsets;
    start = std::numeric_limits<int64_t>::max();
    length = 0;
    for (const auto& stream : streams) {
        offsets.emplace_back();
        for (size_t k = 0; k < stream.frequencies; ++k) {
            const uint64_t freq_id = stream.freq_id + k;
            const double freq = freq_start_mhz + freq_id * freq_step_mhz;
            if (freq - half_width <= 0)
                throw std::invalid_argument("channel frequency must be positive");
            const auto window =
                kotekan::charts::dispersed_window(freq, half_width, dm, dm_error, ref_freq, toa,
                                                  toa_error, width, pad, spectrum_rate);
            channels.push_back({freq_id, freq, window.start});
            offsets.back().push_back(window.start);
            start = std::min(start, window.start);
            length = std::max(length, window.end - window.start);
        }
    }
    if (length > max_capture_spectra)
        throw std::invalid_argument("dispersed capture exceeds max_dump_samples");
    int64_t last_start = start;
    for (auto& stream_offsets : offsets) {
        for (auto& offset : stream_offsets) {
            last_start = std::max(last_start, offset);
            offset -= start;
        }
    }
    wait_seconds = std::max(length, last_start + length - newest_end) / spectrum_rate;
    event_offsets = std::move(offsets);

    std::sort(channels.begin(), channels.end(),
              [](const Channel& a, const Channel& b) { return a.freq_id < b.freq_id; });
    json list = json::array();
    for (const auto& channel : channels)
        list.push_back({{"freq_id", channel.freq_id},
                        {"freq_mhz", channel.freq_mhz},
                        {"start_spectrum", channel.start}});
    return {{"event_id", event_id},
            {"mode", "dispersed"},
            {"dm", dm},
            {"dm_error", dm_error},
            {"ref_freq_mhz", ref_freq},
            {"toa_spectrum", toa},
            {"toa_error_s", toa_error},
            {"width_s", width},
            {"pad_s", pad},
            {"capture_spectra", length},
            {"spectra_per_second", spectrum_rate},
            {"output_spectra_per_frame", output_spectra},
            {"k_dm", kotekan::charts::constants::k_dm},
            {"channels", list}};
}

json chartsTriggeredBasebandReadout::status() {
    json reply;
    {
        std::lock_guard<std::mutex> lock(mutex);
        reply = {{"accepting", accepting && !stop_thread && manager->accepting_requests()}, {"spectra_per_second", spectrum_rate},
                 {"extracting", worker_busy},
                 {"max_capture_spectra", max_capture_spectra},
                 {"input_spectra_per_frame", samples_per_frame},
                 {"output_spectra_per_frame", output_spectra}, {"streams", json::array()}};
        for (const auto& stream : streams) {
            json entry = {{"freq_id", stream.freq_id}, {"receiving", stream.running}};
            if (!stream.frames.empty()) {
                entry["oldest_spectrum"] = stream.frames.front().start;
                entry["end_spectrum"] = stream.frames.back().start + samples_per_frame;
            }
            reply["streams"].push_back(entry);
        }
    }
    reply["events"] = json::array();
    for (const auto& event : manager->all()) {
        const char* state = "waiting";
        switch (event.state) {
            case basebandDumpStatus::State::WAITING: break;
            case basebandDumpStatus::State::INPROGRESS:
                state = event.bytes_staged == event.bytes_total ? "staged" : "capturing";
                break;
            case basebandDumpStatus::State::DONE: state = "done"; break;
            case basebandDumpStatus::State::ERROR: state = "error"; break;
        }
        json entry = {{"event_id", event.request.event_id},
                      {"status", state},
                      {"start_spectrum", event.request.start_fpga},
                      {"capture_spectra", event.request.length_fpga},
                      {"duration_seconds", event.request.length_fpga / spectrum_rate},
                      {"bytes_total", event.bytes_total},
                      {"bytes_staged", event.bytes_staged},
                      {"bytes_remaining", event.bytes_remaining},
                      {"reason", event.reason}};
        {
            std::lock_guard<std::mutex> lock(mutex);
            auto mode = event_modes.find(event.request.event_id);
            if (mode != event_modes.end())
                entry["mode"] = mode->second;
        }
        if (!event.request.dispersion.empty())
            entry["channels"] = json::parse(event.request.dispersion)["channels"];
        reply["events"].push_back(entry);
    }
    return reply;
}

void chartsTriggeredBasebandReadout::ingest(size_t index) {
    auto& stream = streams[index];
    int id = 0;
    while (!stop_thread) {
        const auto timeout = double_to_ts(current_time() + 0.1);
        const int result = stream.input->wait_for_full_frame_timeout(unique_name, id, timeout);
        if (result == 1)
            continue;
        if (result == -1)
            break;
        const auto meta = get_charts_metadata(stream.input, id);
        if (!meta || !meta->has_fpga_seq_num() || !meta->has_time0_fpga()
            || meta->get_fpga_seq_num() < 0
            || meta->get_fpga_seq_num() > std::numeric_limits<int64_t>::max() - samples_per_frame) {
            ERROR("CHARTS input is missing valid spectrum/time metadata");
            break;
        }
        {
            std::lock_guard<std::mutex> lock(mutex);
            // Sequence resets invalidate retained history, not an unrelated correlation consumer.
            if (!stream.frames.empty() && meta->get_fpga_seq_num() <= stream.frames.back().start) {
                for (const auto& frame : stream.frames)
                    release(stream, frame.id);
                stream.frames.clear();
            }
            stream.frames.push_back({id, meta->get_fpga_seq_num()});
            if (stream.frames.size() > static_cast<size_t>(retained_frames)) {
                release(stream, stream.frames.front().id);
                stream.frames.pop_front();
            }
        }
        data_ready.notify_all();
        id = (id + 1) % stream.input->num_frames;
    }
    {
        std::unique_lock<std::mutex> lock(mutex);
        stream.running = false;
        accepting = false;
        // Do not unregister while the readout still copies from this input.
        while (stream.copying >= 0)
            data_ready.wait(lock);
        for (const auto& frame : stream.frames)
            stream.input->mark_frame_empty(unique_name, frame.id);
        stream.frames.clear();
    }
    stream.input->unregister_consumer(unique_name, true);
    data_ready.notify_all();
}

void chartsTriggeredBasebandReadout::release(Stream& stream, int frame_id) {
    // Called with the lock held. A frame still being copied is released by the readout.
    if (frame_id == stream.copying)
        stream.release_copied = true;
    else
        stream.input->mark_frame_empty(unique_name, frame_id);
}

void chartsTriggeredBasebandReadout::main_thread() {
    std::thread worker(&chartsTriggeredBasebandReadout::readout, this);
    std::vector<std::thread> receivers;
    for (size_t i = 0; i < streams.size(); ++i)
        receivers.emplace_back(&chartsTriggeredBasebandReadout::ingest, this, i);
    for (auto& receiver : receivers)
        receiver.join();
    manager->stop();
    data_ready.notify_all();
    worker.join();
    manager->fail_pending("capture cancelled during readout shutdown");
    std::lock_guard<std::mutex> lock(mutex);
    worker_busy = false;
}

void chartsTriggeredBasebandReadout::fail(basebandDumpStatus& event, std::mutex& event_mutex,
                                  const std::string& reason) {
    std::lock_guard<std::mutex> lock(event_mutex);
    event.state = basebandDumpStatus::State::ERROR;
    event.reason = reason;
    event.finished = std::make_shared<std::chrono::system_clock::time_point>(
        std::chrono::system_clock::now());
    WARN("Baseband event {} failed: {}", event.request.event_id, reason);
}

void chartsTriggeredBasebandReadout::readout() {
    while (auto request = manager->get_next_waiting_request()) {
        auto& event = request->first;
        auto& event_mutex = request->second;
        try {
            extract(event, event_mutex);
        } catch (const std::exception& ex) {
            fail(event, event_mutex, ex.what());
        }
        std::lock_guard<std::mutex> lock(mutex);
        worker_busy = false;
    }
}

void chartsTriggeredBasebandReadout::extract(basebandDumpStatus& event, std::mutex& event_mutex) {
    const auto request = event.request;
    size_t total_stride = 0;
    for (const auto& stream : streams)
        total_stride += stream.output_stride;
    {
        std::lock_guard<std::mutex> lock(event_mutex);
        event.bytes_total = request.length_fpga * total_stride;
        event.bytes_remaining = event.bytes_total;
        event.state = basebandDumpStatus::State::INPROGRESS;
        event.started = std::make_shared<std::chrono::system_clock::time_point>(
            std::chrono::system_clock::now());
    }
    const auto deadline = std::chrono::steady_clock::now()
                          + std::chrono::duration_cast<std::chrono::steady_clock::duration>(
                              std::chrono::duration<double>(event_wait_seconds + capture_timeout));
    // One worker per stream: a single core cannot copy all frequencies in real time.
    cpu_set_t cpuset;
    CPU_ZERO(&cpuset);
    for (int core : get_cpu_affinity())
        CPU_SET(core, &cpuset);
    std::atomic<bool> abort{false};
    std::vector<std::exception_ptr> errors(streams.size());
    std::vector<std::thread> workers;
    for (size_t i = 0; i < streams.size(); ++i) {
        workers.emplace_back(&chartsTriggeredBasebandReadout::extract_stream, this, i,
                             std::ref(event), std::ref(event_mutex), deadline, std::ref(abort),
                             std::ref(errors[i]));
        pthread_setaffinity_np(workers.back().native_handle(), sizeof(cpu_set_t), &cpuset);
    }
    for (auto& worker : workers)
        worker.join();
    for (const auto& error : errors) {
        if (error)
            std::rethrow_exception(error);
    }
    const std::chrono::duration<double> elapsed =
        std::chrono::system_clock::now() - request.received;
    size_t staged;
    {
        std::lock_guard<std::mutex> lock(event_mutex);
        staged = event.bytes_staged;
    }
    INFO("Baseband event {} staged {} bytes, {:.3f} s after the trigger", request.event_id, staged,
         elapsed.count());
}

void chartsTriggeredBasebandReadout::extract_stream(size_t index, basebandDumpStatus& event,
                                                    std::mutex& event_mutex,
                                                    std::chrono::steady_clock::time_point deadline,
                                                    std::atomic<bool>& abort,
                                                    std::exception_ptr& error) {
    auto& stream = streams[index];
    const auto request = event.request;
    const int64_t length = request.length_fpga;
    const int64_t chunks = 1 + (length - 1) / output_spectra;
    const size_t antennas = selected_antennas.size();

    // Consecutive channels with the same window start are copied together. `copied` counts
    // the spectra of the window already copied.
    struct Run {
        size_t first;
        size_t count;
        int64_t start;
        int64_t copied;
    };
    std::vector<Run> runs;
    for (size_t k = 0; k < stream.frequencies; ++k) {
        const int64_t run_start = request.start_fpga + event_offsets[index][k];
        if (!runs.empty() && runs.back().start == run_start)
            ++runs.back().count;
        else
            runs.push_back({k, 1, run_start, 0});
    }

    std::vector<uint8_t*> outputs(chunks, nullptr);
    std::vector<std::shared_ptr<BasebandMetadata>> metas(chunks);
    int64_t staged = 0;
    try {
        // The trigger checked that every chunk of the capture is free in the staging buffer.
        for (int64_t k = 0; k < chunks; ++k) {
            const int id = (stream.output_id + k) % stream.output->num_frames;
            if (!stream.output->is_frame_empty(id))
                throw std::runtime_error("baseband output full; capture incomplete");
            outputs[k] = stream.output->wait_for_empty_frame(unique_name, id);
            if (!outputs[k])
                throw std::runtime_error("baseband output shutting down");
            stream.output->allocate_new_metadata_object(id);
            auto meta = std::static_pointer_cast<BasebandMetadata>(stream.output->get_metadata(id));
            meta->event_id = request.event_id;
            meta->freq_id = stream.freq_id;
            meta->event_start_fpga = request.start_fpga;
            meta->event_end_fpga = request.start_fpga + length;
            meta->time0_ctime_offset = 0;
            meta->first_packet_recv_time = 0;
            meta->frame_fpga_seq = runs.front().start + k * output_spectra;
            meta->valid_to = 0;
            meta->fpga0_ns = 0;
            meta->num_elements = antennas;
            meta->reserved = -1;
            metas[k] = meta;
            const int64_t rows = std::min(output_spectra, length - k * output_spectra);
            if (rows < output_spectra)
                std::memset(outputs[k] + rows * stream.output_stride, 0,
                            (output_spectra - rows) * stream.output_stride);
        }

        while (staged < chunks) {
            if (stop_thread)
                throw std::runtime_error("capture cancelled during shutdown");
            if (abort)
                return;
            if (std::chrono::steady_clock::now() >= deadline)
                throw std::runtime_error("timed out waiting for requested spectra");
            {
                std::lock_guard<std::mutex> lock(event_mutex);
                if (event.state == basebandDumpStatus::State::ERROR)
                    return; // The disk writer has reported a failure.
            }
            // Copy the oldest spectrum any channel still needs first, before it expires.
            int64_t next = std::numeric_limits<int64_t>::max();
            for (const auto& run : runs) {
                if (run.copied < length)
                    next = std::min(next, run.start + run.copied);
            }
            int64_t frame_start;
            int64_t frame_time0;
            int64_t batch_end;
            const uint8_t* frame_data;
            {
                std::unique_lock<std::mutex> lock(mutex);
                if (!stream.running)
                    throw std::runtime_error("input stream stopped before capture completed");
                auto frame = std::find_if(
                    stream.frames.begin(), stream.frames.end(), [&](const RetainedFrame& f) {
                        return f.start <= next && next < f.start + samples_per_frame;
                    });
                if (frame == stream.frames.end()) {
                    if (!stream.frames.empty()
                        && next < stream.frames.back().start + samples_per_frame)
                        throw std::runtime_error(
                            "requested spectra expired or input has a sequence gap");
                    data_ready.wait_for(lock, std::chrono::milliseconds(20));
                    continue;
                }
                frame_start = frame->start;
                frame_time0 = get_charts_metadata(stream.input, frame->id)->get_time0_fpga();
                frame_data = stream.input->frames[frame->id];
                // Bound how long one input frame stays pinned.
                batch_end = std::min(frame->start + samples_per_frame, next + int64_t(4096));
                stream.copying = frame->id;
            }
            // Copy without the lock so ingest and the REST status are not blocked. Every run
            // has been copied up to `next` or beyond, so each block continues every run.
            for (int64_t block = next; block < batch_end; block += copy_block_rows) {
                const int64_t block_end = std::min(batch_end, block + copy_block_rows);
                for (auto& run : runs) {
                    const int64_t to = std::min(block_end, run.start + length);
                    int64_t from = run.start + run.copied;
                    while (from < to) {
                        const int64_t chunk = run.copied / output_spectra;
                        const int64_t row = run.copied % output_spectra;
                        const int64_t count = std::min(to - from, output_spectra - row);
                        if (run.first == 0 && row == 0) {
                            // CHARTS time0_fpga is Unix microseconds at the input frame start.
                            metas[chunk]->time0_fpga =
                                frame_time0
                                + std::llround((from - frame_start) * 1e6 / spectrum_rate);
                            metas[chunk]->time0_ctime = metas[chunk]->time0_fpga / 1e6;
                        }
                        gather_antennas(
                            outputs[chunk] + row * stream.output_stride + run.first * antennas,
                            stream.output_stride,
                            frame_data + (from - frame_start) * stream.input_stride
                                + run.first * elements,
                            stream.input_stride, count, run.count, elements, selected_antennas);
                        run.copied += count;
                        from += count;
                    }
                }
            }
            {
                std::lock_guard<std::mutex> lock(mutex);
                if (stream.release_copied)
                    stream.input->mark_frame_empty(unique_name, stream.copying);
                stream.release_copied = false;
                stream.copying = -1;
            }
            data_ready.notify_all();
            // Stage, in order, every chunk that all channels have filled.
            int64_t copied = length;
            for (const auto& run : runs)
                copied = std::min(copied, run.copied);
            while (staged < chunks && std::min(length, (staged + 1) * output_spectra) <= copied) {
                const int64_t rows = std::min(output_spectra, length - staged * output_spectra);
                metas[staged]->valid_to = rows;
                {
                    std::lock_guard<std::mutex> event_lock(event_mutex);
                    event.bytes_staged += rows * stream.output_stride;
                }
                stream.output->mark_frame_full(unique_name, stream.output_id);
                stream.output_id = (stream.output_id + 1) % stream.output->num_frames;
                ++staged;
            }
        }
    } catch (...) {
        error = std::current_exception();
        abort = true;
    }
}

void chartsTriggeredBasebandReadout::gather_antennas(uint8_t* dst, const uint8_t* src, size_t rows,
                                                     int elements,
                                                     const std::vector<int>& selected) {
    gather_antennas(dst, 0, src, 0, 1, rows, elements, selected);
}

void chartsTriggeredBasebandReadout::gather_antennas(uint8_t* dst, size_t dst_stride,
                                                     const uint8_t* src, size_t src_stride,
                                                     size_t spectra, size_t rows, int elements,
                                                     const std::vector<int>& selected) {
    const size_t count = selected.size();
#ifdef __AVX512VBMI__
    if (elements == 64) {
        alignas(64) uint8_t lanes[64] = {};
        for (size_t a = 0; a < count; ++a)
            lanes[a] = static_cast<uint8_t>(63 - selected[a]);
        const __m512i index = _mm512_load_si512(lanes);
        const __mmask64 keep = count == 64 ? ~__mmask64(0) : (__mmask64(1) << count) - 1;
        for (size_t s = 0; s < spectra; ++s) {
            const uint8_t* in = src + s * src_stride;
            uint8_t* out = dst + s * dst_stride;
            for (size_t row = 0; row < rows; ++row) {
                const __m512i raw = _mm512_loadu_si512(in + row * 64);
                _mm512_mask_storeu_epi8(out + row * count, keep,
                                        _mm512_permutexvar_epi8(index, raw));
            }
        }
        return;
    }
#endif
    for (size_t s = 0; s < spectra; ++s) {
        const uint8_t* in = src + s * src_stride;
        uint8_t* out = dst + s * dst_stride;
        for (size_t row = 0; row < rows; ++row)
            for (size_t a = 0; a < count; ++a)
                out[row * count + a] = in[row * elements + elements - 1 - selected[a]];
    }
}
