#define BOOST_TEST_MODULE "test_chartsTriggeredBasebandReadout"

#include "BasebandMetadata.hpp"
#include "BasebandWriter.hpp"
#include "bufferMerge.hpp"
#include "chartsMetadata.hpp"
#include "chartsTriggeredBasebandReadout.hpp"
#include "metadata.hpp"
#include "visUtil.hpp"

#include <boost/test/included/unit_test.hpp>
#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <functional>
#include <sched.h>
#include <thread>
#include <unistd.h>

using namespace kotekan;
using nlohmann::json;

namespace {
void eventually(const std::function<bool()>& predicate) {
    const auto end = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    while (!predicate()) {
        BOOST_REQUIRE_MESSAGE(std::chrono::steady_clock::now() < end, "timed out waiting for stage");
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
    }
}

uint8_t sample(int64_t spectrum, int frequency, int raw_element, int stream) {
    return (spectrum + frequency * 17 + raw_element * 3 + stream * 53) & 255;
}

struct Pipeline {
    int input_spectra;
    int chunk_spectra;
    int input_id[2] = {0, 0};
    int output_id[2] = {0, 0};
    int correlation_frames = 0;
    std::string root;
    Config config;
    bufferContainer buffers;
    std::shared_ptr<metadataPool> input_pool;
    std::shared_ptr<metadataPool> output_pool;
    std::vector<std::unique_ptr<Buffer>> inputs;
    std::vector<std::unique_ptr<Buffer>> outputs;
    std::unique_ptr<Buffer> merged;
    std::unique_ptr<chartsTriggeredBasebandReadout> readout;
    std::unique_ptr<bufferMerge> merge;
    std::unique_ptr<BasebandWriter> writer;

    Pipeline(int input_size = 7, int chunk_size = 5, bool start_writer = true) :
        input_spectra(input_size), chunk_spectra(chunk_size) {
        char path[] = "/tmp/charts-triggered-test-XXXXXX";
        const char* directory = mkdtemp(path);
        BOOST_REQUIRE(directory != nullptr);
        root = directory;
        input_pool = metadataPool::create(64, sizeof(chartsMetadata), root + "-in", "chartsMetadata");
        output_pool = metadataPool::create(64, sizeof(BasebandMetadata), root + "-out", "BasebandMetadata");
        for (int i = 0; i < 2; ++i) {
            inputs.emplace_back(std::make_unique<Buffer>(10, input_size * 2 * 4, input_pool,
                "in" + std::to_string(i), "standard", 0, false, false, std::vector<int>{}, true));
            outputs.emplace_back(std::make_unique<Buffer>(16, chunk_size * 2 * 2, output_pool,
                "out" + std::to_string(i), "standard", 0, false, false, std::vector<int>{}, true));
            buffers.add_buffer("in" + std::to_string(i), inputs.back().get());
            buffers.add_buffer("out" + std::to_string(i), outputs.back().get());
            inputs.back()->register_producer("network");
            inputs.back()->register_consumer("correlator");
            outputs.back()->register_consumer("inspect");
        }
        merged = std::make_unique<Buffer>(8, chunk_size * 2 * 2, output_pool,
            "merged", "standard", 0, false, false, std::vector<int>{}, true);
        buffers.add_buffer("merged", merged.get());
        json cfg = {{"log_level", "ERROR"}, {"cpu_affinity", {sched_getcpu()}},
            {"samples_per_data_set", input_size}, {"num_elements", 4},
            {"capture", {{"in_bufs", {"in0", "in1"}}, {"out_bufs", {"out0", "out1"}},
                {"freq_ids", {0, 2}}, {"selected_antennas", {0, 2}},
                {"output_spectra_per_frame", chunk_size}, {"num_frames_buffer", 6},
                {"spectra_per_second", 10.0}, {"max_dump_samples", "99.9 * spectra_per_second"},
                {"capture_timeout", 0.1}, {"readout_status", root}, {"endpoint", "/charts/baseband-test"}}},
            {"merge", {{"in_bufs", {"out0", "out1"}}, {"out_buf", "merged"}, {"timeout", 0.01}}},
            {"writer", {{"in_buf", "merged"}, {"num_elements", 2},
                {"selected_antennas", {0, 2}}, {"root_path", root},
                {"spectra_per_frame", chunk_size}, {"readout_status", root}}}};
        const auto writer_name = "writer_" + root.substr(root.find_last_of('/') + 1);
        cfg[writer_name] = cfg["writer"];
        cfg.erase("writer");
        config.update_config(cfg);
        readout = std::make_unique<chartsTriggeredBasebandReadout>(config, "/capture", buffers);
        merge = std::make_unique<bufferMerge>(config, "/merge", buffers);
        writer = std::make_unique<BasebandWriter>(config, "/" + writer_name, buffers);
        if (start_writer) {
            writer->start();
            merge->start();
        }
        readout->start();
    }

    ~Pipeline() {
        readout->stop();
        merge->stop();
        writer->stop();
        for (auto& buffer : inputs)
            buffer->send_shutdown_signal();
        for (auto& buffer : outputs)
            buffer->send_shutdown_signal();
        merged->send_shutdown_signal();
        readout->join();
        merge->join();
        writer->join();
        readout.reset();
        merge.reset();
        writer.reset();
        std::filesystem::remove_all(root);
    }

    void feed(int64_t start, int only_stream = -1) {
        for (int stream = 0; stream < 2; ++stream) {
            if (only_stream >= 0 && stream != only_stream)
                continue;
            auto& buffer = *inputs[stream];
            const int id = input_id[stream];
            uint8_t* data = buffer.wait_for_empty_frame("network", id);
            BOOST_REQUIRE(data != nullptr);
            for (int t = 0; t < input_spectra; ++t)
                for (int f = 0; f < 2; ++f)
                    for (int a = 0; a < 4; ++a)
                        data[(t * 2 + f) * 4 + a] = sample(start + t, f, a, stream);
            buffer.allocate_new_metadata_object(id);
            auto meta = get_charts_metadata(&buffer, id);
            meta->set_fpga_seq_num(start);
            meta->set_time0_fpga(1000000 + start * 100000);
            buffer.mark_frame_full("network", id);
            BOOST_REQUIRE(buffer.wait_for_full_frame("correlator", id) != nullptr);
            buffer.mark_frame_empty("correlator", id);
            ++correlation_frames;
            input_id[stream] = (id + 1) % buffer.num_frames;
        }
        eventually([&] {
            const auto state = readout->status();
            for (int i = 0; i < 2; ++i) {
                if (only_stream >= 0 && i != only_stream)
                    continue;
                if (state["streams"][i].value("end_spectrum", int64_t(-1)) != start + input_spectra)
                    return false;
            }
            return true;
        });
    }

    json trigger(uint64_t id, int64_t length, const std::string& mode = "previous") {
        return readout->trigger({{"event_id", id}, {"duration_seconds", length / 10.0}, {"mode", mode}});
    }

    void inspect(uint64_t event, int64_t start, int64_t length) {
        for (int stream = 0; stream < 2; ++stream) {
            int64_t copied = 0;
            while (copied < length) {
                auto& buffer = *outputs[stream];
                int& id = output_id[stream];
                BOOST_REQUIRE_EQUAL(buffer.wait_for_full_frame_timeout("inspect", id,
                    double_to_ts(current_time() + 5)), 0);
                auto meta = std::static_pointer_cast<BasebandMetadata>(buffer.get_metadata(id));
                BOOST_CHECK_EQUAL(meta->event_id, event);
                BOOST_CHECK_EQUAL(meta->freq_id, stream * 2);
                BOOST_CHECK_EQUAL(meta->event_start_fpga, start);
                BOOST_CHECK_EQUAL(meta->event_end_fpga, start + length);
                BOOST_CHECK_EQUAL(meta->frame_fpga_seq, start + copied);
                const int64_t valid = std::min<int64_t>(chunk_spectra, length - copied);
                BOOST_CHECK_EQUAL(meta->valid_to, valid);
                for (int64_t t = 0; t < valid; ++t)
                    for (int f = 0; f < 2; ++f)
                        for (int a = 0; a < 2; ++a)
                            BOOST_CHECK_EQUAL(buffer.frames[id][(t * 2 + f) * 2 + a],
                                sample(start + copied + t, f, a == 0 ? 3 : 1, stream));
                for (size_t byte = valid * 4; byte < buffer.frame_size; ++byte)
                    BOOST_CHECK_EQUAL(buffer.frames[id][byte], 0);
                copied += valid;
                buffer.mark_frame_empty("inspect", id);
                id = (id + 1) % buffer.num_frames;
            }
        }
        eventually([&] { return readout->status()["events"][0]["status"] == "done"; });
        const auto state = readout->status()["events"][0];
        BOOST_CHECK_EQUAL(state["bytes_total"].get<size_t>(), length * 8);
        BOOST_CHECK_EQUAL(state["bytes_staged"].get<size_t>(), length * 8);
        BOOST_CHECK_EQUAL(state["bytes_remaining"].get<size_t>(), 0);
        const size_t record_size = chunk_spectra * 4 + BasebandMetadata().get_serialized_size();
        for (int stream = 0; stream < 2; ++stream) {
            const auto path = root + "/baseband_raw_" + std::to_string(event) + "/baseband_"
                              + std::to_string(event) + "_" + std::to_string(stream * 2) + ".data";
            BOOST_CHECK_EQUAL(std::filesystem::file_size(path),
                              ((length + chunk_spectra - 1) / chunk_spectra) * record_size);
            std::ifstream file(path, std::ios::binary);
            std::vector<char> bytes(BasebandMetadata().get_serialized_size());
            file.read(bytes.data(), bytes.size());
            BasebandMetadata metadata;
            metadata.set_from_bytes(bytes.data(), bytes.size());
            BOOST_CHECK_EQUAL(metadata.frame_fpga_seq, start);
            uint8_t first;
            file.read(reinterpret_cast<char*>(&first), 1);
            BOOST_CHECK_EQUAL(first, sample(start, 0, 3, stream));
        }
        eventually([&] { return !readout->status()["extracting"].get<bool>(); });
    }
};
}

BOOST_AUTO_TEST_CASE(previous_capture_rechunks_arbitrary_input_frames) {
    for (const auto& sizes : std::vector<std::pair<int, int>>{{7, 5}, {3, 7}, {8, 8}}) {
        Pipeline p(sizes.first, sizes.second);
        p.feed(0);
        p.feed(sizes.first);
        p.feed(2 * sizes.first);
        const int64_t length = sizes.first + 2;
        const int64_t start = 3 * sizes.first - length;
        BOOST_CHECK_EQUAL(p.trigger(1, length)["start_spectrum"].get<int64_t>(), start);
        p.inspect(1, start, length);
        BOOST_CHECK_EQUAL(p.correlation_frames, 6);
    }
}

BOOST_AUTO_TEST_CASE(next_capture_aligns_streams_and_allows_repeated_events) {
    Pipeline p;
    p.feed(0);
    p.feed(7, 0); // Stream 0 is one frame ahead.
    BOOST_CHECK_EQUAL(p.trigger(10, 9, "next")["start_spectrum"].get<int64_t>(), 14);
    p.feed(7, 1);
    p.feed(14);
    p.feed(21);
    p.inspect(10, 14, 9);
    eventually([&] { return p.outputs[0]->is_frame_empty(0) && p.outputs[1]->is_frame_empty(0); });
    p.trigger(11, 2);
    p.inspect(11, 26, 2);
    // Continue well beyond capture and ring wrap; the correlation consumer keeps receiving.
    for (int64_t s = 28; s < 140; s += 7)
        p.feed(s);
    BOOST_CHECK_GT(p.correlation_frames, 30);
}

BOOST_AUTO_TEST_CASE(reject_invalid_busy_expired_and_oversized_requests) {
    Pipeline p;
    BOOST_CHECK_THROW(p.trigger(1, 2), std::runtime_error);
    for (int64_t s = 0; s < 70; s += 7)
        p.feed(s);
    BOOST_CHECK_THROW(p.trigger(1, 1001), std::invalid_argument);
    BOOST_CHECK_THROW(p.trigger(1, 81), std::invalid_argument); // Staging holds only 80 spectra.
    BOOST_CHECK_THROW(p.trigger(1, 0), std::invalid_argument);
    BOOST_CHECK_THROW(p.trigger(1, 2, "bad-mode"), std::invalid_argument);
    BOOST_CHECK_THROW(p.readout->trigger({{"event_id", 1}, {"mode", "spectrum"},
        {"start_spectrum", 0}, {"duration_seconds", 0.2}}), std::invalid_argument);
    p.trigger(2, 9, "next");
    BOOST_CHECK_THROW(p.trigger(2, 2), std::invalid_argument);
    BOOST_CHECK_THROW(p.trigger(3, 2), std::runtime_error);
    p.feed(70);
    p.feed(77);
    p.inspect(2, 70, 9);
}

BOOST_AUTO_TEST_CASE(staging_is_not_reported_as_disk_completion_and_capture_can_timeout) {
    Pipeline p(7, 5, false);
    p.feed(0);
    p.trigger(1, 2);
    eventually([&] { return p.readout->status()["events"][0]["status"] == "staged"; });
    BOOST_CHECK_EQUAL(p.readout->status()["events"][0]["bytes_remaining"].get<int>(), 16);
    BOOST_CHECK_THROW(p.trigger(2, 2), std::runtime_error);
    // Explicit disk failure releases admission and remains visible in status.
    basebandReadoutManager::named(p.root)->written(1, 0, "injected disk failure");
    eventually([&] { return p.readout->status()["events"][0]["status"] == "error"; });
    eventually([&] { return !p.readout->status()["extracting"].get<bool>(); });
    p.trigger(3, 1, "next");
    eventually([&] { return p.readout->status()["events"][0]["status"] == "error"; });
    BOOST_CHECK(p.readout->status()["events"][0]["reason"].get<std::string>().find("timed out")
                != std::string::npos);
}

BOOST_AUTO_TEST_CASE(sequence_gaps_fail_and_shutdown_cancels_future_capture) {
    Pipeline p;
    p.feed(0);
    p.trigger(1, 9, "next");
    p.feed(14); // Missing spectra [7,14).
    eventually([&] { return p.readout->status()["events"][0]["status"] == "error"; });
    eventually([&] { return !p.readout->status()["extracting"].get<bool>(); });
    p.trigger(2, 9, "next");
    p.readout->stop();
    eventually([&] { return p.readout->status()["events"][0]["status"] == "error"; });
}

BOOST_AUTO_TEST_CASE(drain_closes_admission_and_preserves_accepted_capture) {
    Pipeline p;
    p.feed(0);
    p.trigger(1, 2, "next");
    auto manager = basebandReadoutManager::named(p.root);
    manager->close_requests();
    BOOST_CHECK(!p.readout->status()["accepting"].get<bool>());
    p.feed(7);
    p.inspect(1, 7, 2);
    BOOST_CHECK_THROW(p.trigger(2, 2), std::runtime_error);
}

BOOST_AUTO_TEST_CASE(duration_rounding_and_explicit_unaligned_start) {
    Pipeline p;
    p.feed(0);
    p.feed(7);
    BOOST_CHECK_EQUAL(p.readout->status()["max_capture_spectra"].get<int64_t>(), 999);
    BOOST_CHECK_THROW(p.readout->trigger({{"event_id", -1}, {"duration_seconds", 0.1}}),
                      std::invalid_argument);
    BOOST_CHECK_THROW(p.readout->trigger({{"event_id", 1}, {"duration_seconds", 0.01}}),
                      std::invalid_argument);
    const auto response = p.readout->trigger({{"event_id", 1}, {"mode", "spectrum"},
        {"start_spectrum", 6}, {"duration_seconds", 0.26}});
    BOOST_CHECK_EQUAL(response["capture_spectra"].get<int64_t>(), 3);
    BOOST_CHECK_CLOSE(response["duration_seconds"].get<double>(), 0.3, 0.0001);
    p.inspect(1, 6, 3);
}

BOOST_AUTO_TEST_CASE(writer_failure_does_not_stop_input_or_subsequent_captures) {
    Pipeline p(7, 5, false);
    p.feed(0);
    // A regular file obstructs the event directory and forces a real writer error.
    std::ofstream(p.root + "/baseband_raw_1") << "not a directory";
    p.trigger(1, 2);
    eventually([&] { return p.readout->status()["events"][0]["status"] == "staged"; });
    p.writer->start();
    p.merge->start();
    eventually([&] { return p.readout->status()["events"][0]["status"] == "error"; });
    for (int i = 0; i < 2; ++i) {
        BOOST_REQUIRE_EQUAL(p.outputs[i]->wait_for_full_frame_timeout("inspect", 0,
            double_to_ts(current_time() + 5)), 0);
        p.outputs[i]->mark_frame_empty("inspect", 0);
        p.output_id[i] = 1;
    }
    eventually([&] { return !p.readout->status()["extracting"].get<bool>(); });
    p.feed(7);
    p.trigger(2, 2);
    p.inspect(2, 12, 2);
    BOOST_CHECK_EQUAL(p.correlation_frames, 4);
}

BOOST_AUTO_TEST_CASE(gather_matches_raw_element_order_for_64_elements) {
    // 64 raw elements per row takes the AVX-512 path when the build supports it.
    const size_t rows = 1001;
    std::vector<uint8_t> src(rows * 64);
    for (size_t i = 0; i < src.size(); ++i)
        src[i] = (i * 131 + 7) & 255;
    std::vector<int> all(64);
    for (int a = 0; a < 64; ++a)
        all[a] = 63 - a;
    const std::vector<std::vector<int>> selections = {
        {0, 1, 2, 3, 4, 5, 6, 7, 32, 33, 34, 35, 36, 37, 38, 61}, {63, 0, 17}, all};
    for (const auto& selected : selections) {
        // Trailing guard bytes catch stores past the last row.
        std::vector<uint8_t> dst(rows * selected.size() + 64, 0xAA);
        chartsTriggeredBasebandReadout::gather_antennas(dst.data(), src.data(), rows, 64, selected);
        for (size_t row = 0; row < rows; ++row)
            for (size_t a = 0; a < selected.size(); ++a)
                BOOST_REQUIRE_EQUAL(dst[row * selected.size() + a], src[row * 64 + 63 - selected[a]]);
        for (size_t i = rows * selected.size(); i < dst.size(); ++i)
            BOOST_REQUIRE_EQUAL(dst[i], 0xAA);
    }
}

#include <algorithm>
#include <array>
#include <cmath>

namespace {

using kotekan::charts::constants::charts_channel_width_hz;
using kotekan::charts::constants::charts_frequency_start_hz;
using kotekan::charts::constants::k_dm;

uint8_t dispersed_sample(int64_t spectrum, int global_freq_id, int raw_element) {
    return static_cast<uint8_t>((spectrum * 13 + global_freq_id * 37 + raw_element * 7 + 5) & 0xFF);
}

struct ExpectedChannel {
    int freq_id;
    double freq_mhz;
    int64_t start;
    int64_t end;
};

struct ExpectedPlan {
    std::vector<ExpectedChannel> channels;
    int64_t capture_spectra = 0;
    int64_t min_start = 0;
};

ExpectedPlan compute_expected_plan(const std::vector<int>& freq_ids, int freqs_per_stream,
                                   double freq_start_mhz, double freq_step_mhz, double dm,
                                   double dm_error, double ref_freq_mhz, int64_t toa_spectrum,
                                   double toa_error_s, double width_s, double pad_s,
                                   double spectra_per_second) {
    const double half_width = std::abs(freq_step_mhz) / 2.0;
    const std::array<double, 2> dms = {std::max(0.0, dm - dm_error), dm + dm_error};
    ExpectedPlan plan;
    for (int base_id : freq_ids) {
        for (int k = 0; k < freqs_per_stream; ++k) {
            const int q = base_id + k;
            const double f_center = freq_start_mhz + static_cast<double>(q) * freq_step_mhz;
            const std::array<double, 2> freqs = {f_center - half_width, f_center + half_width};
            double lo = 0.0;
            double hi = 0.0;
            bool first = true;
            for (double f : freqs) {
                for (double d : dms) {
                    const double delay =
                        k_dm * d * (1.0 / (f * f) - 1.0 / (ref_freq_mhz * ref_freq_mhz));
                    if (first) {
                        lo = delay;
                        hi = delay;
                        first = false;
                    } else {
                        lo = std::min(lo, delay);
                        hi = std::max(hi, delay);
                    }
                }
            }
            const int64_t start = toa_spectrum
                                  + static_cast<int64_t>(std::floor(
                                      spectra_per_second * (lo - toa_error_s - pad_s)));
            const int64_t end = toa_spectrum
                                + static_cast<int64_t>(std::ceil(
                                    spectra_per_second * (hi + width_s + toa_error_s + pad_s)));
            plan.channels.push_back({q, f_center, start, end});
        }
    }
    std::sort(plan.channels.begin(), plan.channels.end(),
              [](const ExpectedChannel& a, const ExpectedChannel& b) {
                  return a.freq_id < b.freq_id;
              });
    plan.capture_spectra = 0;
    plan.min_start = plan.channels.front().start;
    for (const auto& ch : plan.channels) {
        plan.capture_spectra = std::max(plan.capture_spectra, ch.end - ch.start);
        plan.min_start = std::min(plan.min_start, ch.start);
    }
    return plan;
}

const ExpectedChannel& find_channel(const ExpectedPlan& plan, int freq_id) {
    for (const auto& ch : plan.channels) {
        if (ch.freq_id == freq_id)
            return ch;
    }
    BOOST_FAIL("channel freq_id not found in expected plan");
    return plan.channels.front();
}

struct DispersedPipelineOptions {
    int input_spectra = 8;
    int chunk_spectra = 5;
    int input_ring_frames = 20;
    int retained_frames = 14;
    int output_ring_frames = 16;
    int num_elements = 4;
    std::vector<int> selected_antennas = {0, 2};
    std::vector<int> freq_ids = {0, 2};
    int freqs_per_stream = 2;
    double spectra_per_second = 100.0;
    bool set_freq_keys = true;
    double freq_start_mhz = 300.0;
    double freq_step_mhz = 50.0;
    std::string max_dump_samples = "1000";
    double capture_timeout = 0.2;
    bool start_writer = true;
};

struct CapturedChunk {
    BasebandMetadata meta;
    std::vector<uint8_t> bytes;
};

struct DispersedPipeline {
    DispersedPipelineOptions opts;
    std::vector<int> input_id;
    std::vector<int> output_id;
    int64_t base_time0_us = 1700000000000000LL;
    int64_t us_per_spectrum = 0;
    std::string root;
    Config config;
    bufferContainer buffers;
    std::shared_ptr<metadataPool> input_pool;
    std::shared_ptr<metadataPool> output_pool;
    std::vector<std::unique_ptr<Buffer>> inputs;
    std::vector<std::unique_ptr<Buffer>> outputs;
    std::unique_ptr<Buffer> merged;
    std::unique_ptr<chartsTriggeredBasebandReadout> readout;
    std::unique_ptr<bufferMerge> merge;
    std::unique_ptr<BasebandWriter> writer;

    explicit DispersedPipeline(DispersedPipelineOptions options = {}) :
        opts(std::move(options)), input_id(opts.freq_ids.size(), 0),
        output_id(opts.freq_ids.size(), 0),
        us_per_spectrum(std::llround(1e6 / opts.spectra_per_second)) {
        char path[] = "/tmp/charts-dispersed-test-XXXXXX";
        const char* directory = mkdtemp(path);
        BOOST_REQUIRE(directory != nullptr);
        root = directory;
        const std::string tag = root.substr(root.find_last_of('/') + 1);
        const size_t n_streams = opts.freq_ids.size();
        const size_t n_sel = opts.selected_antennas.size();
        const size_t in_frame_bytes =
            static_cast<size_t>(opts.input_spectra) * opts.freqs_per_stream * opts.num_elements;
        const size_t out_frame_bytes =
            static_cast<size_t>(opts.chunk_spectra) * opts.freqs_per_stream * n_sel;

        input_pool = metadataPool::create(
            std::max<size_t>(64, n_streams * (opts.input_ring_frames + 8)), sizeof(chartsMetadata),
            root + "-in", "chartsMetadata");
        output_pool = metadataPool::create(
            std::max<size_t>(64, (n_streams + 1) * (opts.output_ring_frames + 8)),
            sizeof(BasebandMetadata), root + "-out", "BasebandMetadata");

        json in_bufs = json::array();
        json out_bufs = json::array();
        for (size_t i = 0; i < n_streams; ++i) {
            const std::string in_name = "in" + std::to_string(i);
            const std::string out_name = "out" + std::to_string(i);
            in_bufs.push_back(in_name);
            out_bufs.push_back(out_name);
            inputs.emplace_back(std::make_unique<Buffer>(
                opts.input_ring_frames, in_frame_bytes, input_pool, in_name, "standard", 0, false,
                false, std::vector<int>{}, true));
            outputs.emplace_back(std::make_unique<Buffer>(
                opts.output_ring_frames, out_frame_bytes, output_pool, out_name, "standard", 0,
                false, false, std::vector<int>{}, true));
            buffers.add_buffer(in_name, inputs.back().get());
            buffers.add_buffer(out_name, outputs.back().get());
            inputs.back()->register_producer("network");
            inputs.back()->register_consumer("correlator");
            outputs.back()->register_consumer("inspect");
        }
        merged = std::make_unique<Buffer>(std::max(8, opts.output_ring_frames), out_frame_bytes,
                                          output_pool, "merged", "standard", 0, false, false,
                                          std::vector<int>{}, true);
        buffers.add_buffer("merged", merged.get());

        json capture_cfg = {{"in_bufs", in_bufs},
                            {"out_bufs", out_bufs},
                            {"freq_ids", opts.freq_ids},
                            {"selected_antennas", opts.selected_antennas},
                            {"output_spectra_per_frame", opts.chunk_spectra},
                            {"num_frames_buffer", opts.retained_frames},
                            {"spectra_per_second", opts.spectra_per_second},
                            {"max_dump_samples", opts.max_dump_samples},
                            {"capture_timeout", opts.capture_timeout},
                            {"readout_status", root},
                            {"endpoint", "/charts/baseband-dispersed-" + tag}};
        if (opts.set_freq_keys) {
            capture_cfg["freq_start_mhz"] = opts.freq_start_mhz;
            capture_cfg["freq_step_mhz"] = opts.freq_step_mhz;
        }
        const std::string writer_name = "writer_" + tag;
        json cfg = {{"log_level", "ERROR"},
                    {"cpu_affinity", {sched_getcpu()}},
                    {"samples_per_data_set", opts.input_spectra},
                    {"num_elements", opts.num_elements},
                    {"capture", capture_cfg},
                    {"merge", {{"in_bufs", out_bufs}, {"out_buf", "merged"}, {"timeout", 0.01}}},
                    {writer_name,
                     {{"in_buf", "merged"},
                      {"num_elements", static_cast<int>(n_sel)},
                      {"selected_antennas", opts.selected_antennas},
                      {"root_path", root},
                      {"spectra_per_frame", opts.chunk_spectra},
                      {"readout_status", root}}}};
        config.update_config(cfg);
        readout = std::make_unique<chartsTriggeredBasebandReadout>(config, "/capture", buffers);
        merge = std::make_unique<bufferMerge>(config, "/merge", buffers);
        writer = std::make_unique<BasebandWriter>(config, "/" + writer_name, buffers);
        if (opts.start_writer) {
            writer->start();
            merge->start();
        }
        readout->start();
    }

    ~DispersedPipeline() {
        readout->stop();
        merge->stop();
        writer->stop();
        for (auto& buffer : inputs)
            buffer->send_shutdown_signal();
        for (auto& buffer : outputs)
            buffer->send_shutdown_signal();
        merged->send_shutdown_signal();
        readout->join();
        merge->join();
        writer->join();
        readout.reset();
        merge.reset();
        writer.reset();
        std::filesystem::remove_all(root);
    }

    int64_t time0_for_spectrum(int64_t spectrum) const {
        return base_time0_us + spectrum * us_per_spectrum;
    }

    void feed(int64_t start) {
        const size_t n_streams = opts.freq_ids.size();
        for (size_t stream = 0; stream < n_streams; ++stream) {
            auto& buffer = *inputs[stream];
            const int id = input_id[stream];
            uint8_t* data = buffer.wait_for_empty_frame("network", id);
            BOOST_REQUIRE(data != nullptr);
            for (int t = 0; t < opts.input_spectra; ++t) {
                for (int lf = 0; lf < opts.freqs_per_stream; ++lf) {
                    const int q = opts.freq_ids[stream] + lf;
                    for (int a = 0; a < opts.num_elements; ++a) {
                        data[(t * opts.freqs_per_stream + lf) * opts.num_elements + a] =
                            dispersed_sample(start + t, q, a);
                    }
                }
            }
            buffer.allocate_new_metadata_object(id);
            auto meta = get_charts_metadata(&buffer, id);
            meta->set_fpga_seq_num(start);
            meta->set_time0_fpga(time0_for_spectrum(start));
            buffer.mark_frame_full("network", id);
            BOOST_REQUIRE(buffer.wait_for_full_frame("correlator", id) != nullptr);
            buffer.mark_frame_empty("correlator", id);
            input_id[stream] = (id + 1) % buffer.num_frames;
        }
        eventually([&] {
            const auto state = readout->status();
            for (size_t i = 0; i < n_streams; ++i) {
                if (state["streams"][i].value("end_spectrum", int64_t(-1))
                    != start + opts.input_spectra)
                    return false;
            }
            return true;
        });
    }

    std::vector<std::vector<CapturedChunk>> drain_all(int64_t capture_spectra) {
        const size_t n_streams = opts.freq_ids.size();
        std::vector<std::vector<CapturedChunk>> result(n_streams);
        for (size_t stream = 0; stream < n_streams; ++stream) {
            int64_t copied = 0;
            while (copied < capture_spectra) {
                auto& buffer = *outputs[stream];
                int& id = output_id[stream];
                BOOST_REQUIRE_EQUAL(buffer.wait_for_full_frame_timeout(
                                        "inspect", id, double_to_ts(current_time() + 5)),
                                    0);
                auto meta = std::static_pointer_cast<BasebandMetadata>(buffer.get_metadata(id));
                CapturedChunk chunk;
                chunk.meta = *meta;
                chunk.bytes.assign(buffer.frames[id], buffer.frames[id] + buffer.frame_size);
                result[stream].push_back(std::move(chunk));
                copied += std::min<int64_t>(opts.chunk_spectra, capture_spectra - copied);
                buffer.mark_frame_empty("inspect", id);
                id = (id + 1) % buffer.num_frames;
            }
        }
        return result;
    }

    void verify_chunks(const std::vector<std::vector<CapturedChunk>>& chunks, uint64_t event_id,
                       const ExpectedPlan& plan) const {
        const size_t n_streams = opts.freq_ids.size();
        const size_t n_sel = opts.selected_antennas.size();
        const int64_t L = plan.capture_spectra;
        BOOST_REQUIRE_EQUAL(chunks.size(), n_streams);
        for (size_t stream = 0; stream < n_streams; ++stream) {
            const int base_q = opts.freq_ids[stream];
            const int64_t base_start = find_channel(plan, base_q).start;
            const int64_t expected_chunks = (L + opts.chunk_spectra - 1) / opts.chunk_spectra;
            BOOST_REQUIRE_EQUAL(static_cast<int64_t>(chunks[stream].size()), expected_chunks);
            for (int64_t k = 0; k < expected_chunks; ++k) {
                const auto& chunk = chunks[stream][static_cast<size_t>(k)];
                const int64_t valid = std::min<int64_t>(opts.chunk_spectra, L - k * opts.chunk_spectra);
                const int64_t expected_seq = base_start + k * opts.chunk_spectra;
                BOOST_CHECK_EQUAL(chunk.meta.event_id, event_id);
                BOOST_CHECK_EQUAL(chunk.meta.freq_id, static_cast<uint64_t>(base_q));
                BOOST_CHECK_EQUAL(chunk.meta.event_start_fpga, static_cast<uint64_t>(plan.min_start));
                BOOST_CHECK_EQUAL(chunk.meta.event_end_fpga,
                                  static_cast<uint64_t>(plan.min_start + L));
                BOOST_CHECK_EQUAL(chunk.meta.frame_fpga_seq, expected_seq);
                BOOST_CHECK_EQUAL(chunk.meta.time0_fpga,
                                  static_cast<uint64_t>(time0_for_spectrum(expected_seq)));
                BOOST_CHECK_EQUAL(chunk.meta.valid_to, valid);

                for (int64_t j = 0; j < valid; ++j) {
                    for (int lf = 0; lf < opts.freqs_per_stream; ++lf) {
                        const int q = base_q + lf;
                        const int64_t ch_start = find_channel(plan, q).start;
                        const int64_t spec = ch_start + k * opts.chunk_spectra + j;
                        for (size_t a = 0; a < n_sel; ++a) {
                            const int raw_el = opts.num_elements - 1 - opts.selected_antennas[a];
                            const size_t idx =
                                (static_cast<size_t>(j) * opts.freqs_per_stream + lf) * n_sel + a;
                            BOOST_REQUIRE_EQUAL(chunk.bytes[idx], dispersed_sample(spec, q, raw_el));
                        }
                    }
                }
                const size_t valid_bytes =
                    static_cast<size_t>(valid) * opts.freqs_per_stream * n_sel;
                for (size_t b = valid_bytes; b < chunk.bytes.size(); ++b) {
                    BOOST_REQUIRE_EQUAL(chunk.bytes[b], 0);
                }
            }
        }
    }

    void wait_event_status(uint64_t event_id, const std::string& target) {
        eventually([&] {
            const json state = readout->status();
            for (const auto& ev : state["events"]) {
                if (ev["event_id"].get<uint64_t>() == event_id)
                    return ev["status"].get<std::string>() == target;
            }
            return false;
        });
    }

    json find_event_status(uint64_t event_id) {
        const json state = readout->status();
        for (const auto& ev : state["events"]) {
            if (ev["event_id"].get<uint64_t>() == event_id)
                return ev;
        }
        BOOST_FAIL("event not found in status()");
        return json::object();
    }
};

void check_channels_json(const json& channels_json, const ExpectedPlan& expected) {
    BOOST_REQUIRE(channels_json.is_array());
    BOOST_REQUIRE_EQUAL(channels_json.size(), expected.channels.size());
    for (size_t i = 0; i < expected.channels.size(); ++i) {
        BOOST_CHECK_EQUAL(channels_json[i]["freq_id"].get<int>(), expected.channels[i].freq_id);
        BOOST_CHECK_CLOSE(channels_json[i]["freq_mhz"].get<double>(), expected.channels[i].freq_mhz,
                          1e-6);
        BOOST_CHECK_EQUAL(channels_json[i]["start_spectrum"].get<int64_t>(),
                          expected.channels[i].start);
    }
}

} // namespace

// AC1 + AC2: per-channel start spectra, reply/GET schema, and byte-exact extraction.
BOOST_AUTO_TEST_CASE(dispersed_windows_and_extracted_bytes) {
    DispersedPipelineOptions opts;
    opts.input_spectra = 8;
    opts.chunk_spectra = 5;
    opts.freq_ids = {0, 2};
    opts.freqs_per_stream = 2;
    opts.freq_start_mhz = 300.0;
    opts.freq_step_mhz = 50.0;
    opts.spectra_per_second = 100.0;
    DispersedPipeline p(opts);

    for (int64_t s = 0; s < 80; s += opts.input_spectra)
        p.feed(s);

    const double dm = 5.0;
    const double dm_error = 0.2;
    const double ref_freq_mhz = 450.0; // highest local channel f(3)
    const int64_t toa = 40;
    const double toa_error_s = 0.01;
    const double width_s = 0.05;
    const double pad_s = 0.01;

    const auto expected =
        compute_expected_plan(opts.freq_ids, opts.freqs_per_stream, opts.freq_start_mhz,
                              opts.freq_step_mhz, dm, dm_error, ref_freq_mhz, toa, toa_error_s,
                              width_s, pad_s, opts.spectra_per_second);
    // Ensure channels differ by at least one spectrum and L is not a multiple of chunk_spectra.
    BOOST_REQUIRE_GT(expected.channels[0].start, expected.channels[1].start);
    BOOST_REQUIRE_GT(expected.channels[1].start, expected.channels[2].start);
    BOOST_REQUIRE_GT(expected.channels[2].start, expected.channels[3].start);
    BOOST_REQUIRE_NE(expected.capture_spectra % opts.chunk_spectra, 0);

    const json reply = p.readout->trigger({{"event_id", 101},
                                           {"mode", "dispersed"},
                                           {"dm", dm},
                                           {"dm_error", dm_error},
                                           {"ref_freq_mhz", ref_freq_mhz},
                                           {"toa_spectrum", toa},
                                           {"toa_error_s", toa_error_s},
                                           {"width_s", width_s},
                                           {"pad_s", pad_s}});

    BOOST_CHECK_EQUAL(reply["mode"].get<std::string>(), "dispersed");
    BOOST_CHECK_EQUAL(reply["capture_spectra"].get<int64_t>(), expected.capture_spectra);
    BOOST_CHECK_EQUAL(reply["start_spectrum"].get<int64_t>(), expected.min_start);
    check_channels_json(reply["channels"], expected);

    const auto chunks = p.drain_all(expected.capture_spectra);
    p.verify_chunks(chunks, 101, expected);

    p.wait_event_status(101, "done");
    eventually([&] { return !p.readout->status()["extracting"].get<bool>(); });

    const json ev = p.find_event_status(101);
    BOOST_CHECK_EQUAL(ev["mode"].get<std::string>(), "dispersed");
    check_channels_json(ev["channels"], expected);
}

// AC3: DM = 0 with zero errors and pads reduces identically to mode spectrum.
BOOST_AUTO_TEST_CASE(dispersed_dm_zero_matches_spectrum_mode) {
    DispersedPipelineOptions opts;
    opts.input_spectra = 8;
    opts.chunk_spectra = 5;
    opts.spectra_per_second = 100.0;
    DispersedPipeline p(opts);

    for (int64_t s = 0; s < 48; s += opts.input_spectra)
        p.feed(s);

    const int64_t toa = 11;
    const double width_s = 0.073; // ceil(100 * 0.073) = 8 spectra (non-multiple of chunk_spectra=5)
    const int64_t L = static_cast<int64_t>(std::ceil(opts.spectra_per_second * width_s));
    BOOST_REQUIRE_EQUAL(L, 8);

    const json rep_disp = p.readout->trigger({{"event_id", 201},
                                              {"mode", "dispersed"},
                                              {"dm", 0.0},
                                              {"dm_error", 0.0},
                                              {"ref_freq_mhz", 450.0},
                                              {"toa_spectrum", toa},
                                              {"toa_error_s", 0.0},
                                              {"width_s", width_s},
                                              {"pad_s", 0.0}});
    BOOST_CHECK_EQUAL(rep_disp["capture_spectra"].get<int64_t>(), L);
    BOOST_CHECK_EQUAL(rep_disp["start_spectrum"].get<int64_t>(), toa);
    for (const auto& ch : rep_disp["channels"]) {
        BOOST_CHECK_EQUAL(ch["start_spectrum"].get<int64_t>(), toa);
    }
    const auto disp_chunks = p.drain_all(L);
    p.wait_event_status(201, "done");
    eventually([&] { return !p.readout->status()["extracting"].get<bool>(); });

    const json rep_spec = p.readout->trigger({{"event_id", 202},
                                              {"mode", "spectrum"},
                                              {"start_spectrum", toa},
                                              {"duration_seconds", L / opts.spectra_per_second}});
    BOOST_CHECK_EQUAL(rep_spec["capture_spectra"].get<int64_t>(), L);
    const auto spec_chunks = p.drain_all(L);
    p.wait_event_status(202, "done");
    eventually([&] { return !p.readout->status()["extracting"].get<bool>(); });

    BOOST_REQUIRE_EQUAL(disp_chunks.size(), spec_chunks.size());
    for (size_t s = 0; s < disp_chunks.size(); ++s) {
        BOOST_REQUIRE_EQUAL(disp_chunks[s].size(), spec_chunks[s].size());
        for (size_t k = 0; k < disp_chunks[s].size(); ++k) {
            const auto& dm_c = disp_chunks[s][k];
            const auto& sp_c = spec_chunks[s][k];
            BOOST_CHECK_EQUAL_COLLECTIONS(dm_c.bytes.begin(), dm_c.bytes.end(), sp_c.bytes.begin(),
                                          sp_c.bytes.end());
            BOOST_CHECK_EQUAL(dm_c.meta.event_id, 201u);
            BOOST_CHECK_EQUAL(sp_c.meta.event_id, 202u);
            BOOST_CHECK_EQUAL(dm_c.meta.freq_id, sp_c.meta.freq_id);
            BOOST_CHECK_EQUAL(dm_c.meta.event_start_fpga, sp_c.meta.event_start_fpga);
            BOOST_CHECK_EQUAL(dm_c.meta.event_end_fpga, sp_c.meta.event_end_fpga);
            BOOST_CHECK_EQUAL(dm_c.meta.time0_fpga, sp_c.meta.time0_fpga);
            BOOST_CHECK_EQUAL(dm_c.meta.time0_ctime, sp_c.meta.time0_ctime);
            BOOST_CHECK_EQUAL(dm_c.meta.time0_ctime_offset, sp_c.meta.time0_ctime_offset);
            BOOST_CHECK_EQUAL(dm_c.meta.first_packet_recv_time, sp_c.meta.first_packet_recv_time);
            BOOST_CHECK_EQUAL(dm_c.meta.frame_fpga_seq, sp_c.meta.frame_fpga_seq);
            BOOST_CHECK_EQUAL(dm_c.meta.valid_to, sp_c.meta.valid_to);
            BOOST_CHECK_EQUAL(dm_c.meta.fpga0_ns, sp_c.meta.fpga0_ns);
            BOOST_CHECK_EQUAL(dm_c.meta.num_elements, sp_c.meta.num_elements);
            BOOST_CHECK_EQUAL(dm_c.meta.reserved, sp_c.meta.reserved);
        }
    }
}

// AC4: windows partly in the future wait for arriving frames, and time out in error if missing.
BOOST_AUTO_TEST_CASE(dispersed_waits_for_future_frames_and_times_out) {
    DispersedPipelineOptions opts;
    opts.input_spectra = 8;
    opts.chunk_spectra = 5;
    opts.freq_start_mhz = 300.0;
    opts.freq_step_mhz = 50.0;
    opts.spectra_per_second = 100.0;
    opts.capture_timeout = 0.1;
    DispersedPipeline p(opts);

    // Feed [0, 56). With toa=40, DM=5.0, L=18, channel 0 needs [47, 65) (> 56).
    for (int64_t s = 0; s < 56; s += opts.input_spectra)
        p.feed(s);

    const auto expected = compute_expected_plan(opts.freq_ids, opts.freqs_per_stream,
                                                opts.freq_start_mhz, opts.freq_step_mhz, 5.0, 0.2,
                                                450.0, 40, 0.01, 0.05, 0.01, opts.spectra_per_second);
    BOOST_REQUIRE_GT(expected.channels[0].start + expected.capture_spectra, 56);
    BOOST_REQUIRE_LE(expected.channels.back().start + expected.capture_spectra, 56);

    p.readout->trigger({{"event_id", 301},
                        {"mode", "dispersed"},
                        {"dm", 5.0},
                        {"dm_error", 0.2},
                        {"ref_freq_mhz", 450.0},
                        {"toa_spectrum", 40},
                        {"toa_error_s", 0.01},
                        {"width_s", 0.05},
                        {"pad_s", 0.01}});

    // Supply the missing future frames covering up to 72.
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
    p.feed(56);
    p.feed(64);

    const auto chunks = p.drain_all(expected.capture_spectra);
    p.verify_chunks(chunks, 301, expected);
    p.wait_event_status(301, "done");
    eventually([&] { return !p.readout->status()["extracting"].get<bool>(); });

    // Timeout path (Clarification 1): newest retained is N = 72. Trigger with DM = 15.0 and
    // toa = 70 so channel 3 starts inside history (< 72) while channel 0 ends at E = 127, giving
    // E - N = 55 > L = 29. Deadline is max(L, E - N) / R + capture_timeout = 0.65 s (longer than
    // L / R + capture_timeout = 0.39 s). Never supply the missing frames.
    const auto exp_timeout = compute_expected_plan(
        opts.freq_ids, opts.freqs_per_stream, opts.freq_start_mhz, opts.freq_step_mhz, 15.0, 0.0,
        450.0, 70, 0.0, 0.05, 0.0, opts.spectra_per_second);
    const int64_t N = 72;
    const int64_t E = exp_timeout.channels[0].start + exp_timeout.capture_spectra;
    BOOST_REQUIRE_LT(exp_timeout.channels.back().start, N);
    BOOST_REQUIRE_GT(E - N, exp_timeout.capture_spectra);

    const auto t_trigger = std::chrono::steady_clock::now();
    p.readout->trigger({{"event_id", 302},
                        {"mode", "dispersed"},
                        {"dm", 15.0},
                        {"ref_freq_mhz", 450.0},
                        {"toa_spectrum", 70},
                        {"width_s", 0.05}});
    p.wait_event_status(302, "error");
    const double elapsed_s =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - t_trigger).count();
    const double old_deadline_s =
        exp_timeout.capture_spectra / opts.spectra_per_second + opts.capture_timeout;
    BOOST_CHECK_GT(elapsed_s, old_deadline_s);
    eventually([&] { return !p.readout->status()["extracting"].get<bool>(); });
    BOOST_CHECK(!p.find_event_status(302)["reason"].get<std::string>().empty());
}

// AC5: invalid, out-of-history, oversized, and staging-overflow requests are rejected cleanly.
BOOST_AUTO_TEST_CASE(dispersed_rejects_invalid_and_out_of_history_requests) {
    auto assert_nothing_staged = [](DispersedPipeline& pipe) {
        const auto st = pipe.readout->status();
        BOOST_CHECK(st["events"].empty());
        BOOST_CHECK(!st["extracting"].get<bool>());
        for (const auto& out : pipe.outputs) {
            BOOST_CHECK(out->is_frame_empty(0));
        }
        BOOST_CHECK(std::filesystem::is_empty(pipe.root));
    };

    // 1. Out of available history, missing fields, negative/non-positive values, and both TOAs.
    {
        DispersedPipelineOptions opts;
        opts.input_spectra = 8;
        opts.chunk_spectra = 5;
        opts.input_ring_frames = 12;
        opts.retained_frames = 6; // Retains 48 spectra.
        opts.output_ring_frames = 16;
        opts.max_dump_samples = "25"; // Smaller than staging (80) to test max_dump_samples limit.
        DispersedPipeline p(opts);

        // Feed 12 frames -> retained history is [48, 96).
        for (int64_t s = 0; s < 96; s += opts.input_spectra)
            p.feed(s);

        const json valid_base = {{"event_id", 400},
                                 {"mode", "dispersed"},
                                 {"dm", 5.0},
                                 {"dm_error", 0.2},
                                 {"ref_freq_mhz", 450.0},
                                 {"toa_spectrum", 60},
                                 {"toa_error_s", 0.01},
                                 {"width_s", 0.05},
                                 {"pad_s", 0.01}};

        // min start_q older than oldest retained spectrum (48): at toa=50, start_3=46 < 48 while
        // start_0=57 >= 48.
        {
            json req = valid_base;
            req["toa_spectrum"] = 50;
            bool caught = false;
            try {
                p.readout->trigger(req);
            } catch (const std::invalid_argument& e) {
                caught = true;
                BOOST_CHECK_MESSAGE(std::string(e.what()).find("outside available history")
                                        != std::string::npos,
                                    "unexpected message: " << e.what());
            }
            BOOST_CHECK(caught);
        }

        // L > max_dump_samples (25), while still fitting in staging (80).
        {
            json req = valid_base;
            req["width_s"] = 0.30; // L >= 30 > 25
            BOOST_CHECK_THROW(p.readout->trigger(req), std::invalid_argument);
        }

        // Missing required keys: dm, ref_freq_mhz, width_s, toa.
        for (const char* key : {"dm", "ref_freq_mhz", "width_s", "toa_spectrum"}) {
            json req = valid_base;
            req.erase(key);
            BOOST_CHECK_THROW(p.readout->trigger(req), std::invalid_argument);
        }

        // Negative dm, dm_error, toa_error_s, pad_s.
        for (const char* key : {"dm", "dm_error", "toa_error_s", "pad_s"}) {
            json req = valid_base;
            req[key] = -0.01;
            BOOST_CHECK_THROW(p.readout->trigger(req), std::invalid_argument);
        }

        // width_s <= 0 and ref_freq_mhz <= 0.
        for (double bad : {0.0, -0.1}) {
            json req_w = valid_base;
            req_w["width_s"] = bad;
            BOOST_CHECK_THROW(p.readout->trigger(req_w), std::invalid_argument);

            json req_f = valid_base;
            req_f["ref_freq_mhz"] = bad;
            BOOST_CHECK_THROW(p.readout->trigger(req_f), std::invalid_argument);
        }

        // Both toa_spectrum and toa_unix_ns given.
        {
            json req = valid_base;
            req["toa_unix_ns"] = p.time0_for_spectrum(60) * 1000;
            BOOST_CHECK_THROW(p.readout->trigger(req), std::invalid_argument);
        }

        assert_nothing_staged(p);

        // Verify the stage still accepts a subsequent valid request.
        const auto expected = compute_expected_plan(
            opts.freq_ids, opts.freqs_per_stream, opts.freq_start_mhz, opts.freq_step_mhz, 5.0,
            0.2, 450.0, 60, 0.01, 0.05, 0.01, opts.spectra_per_second);
        p.readout->trigger(valid_base);
        const auto chunks = p.drain_all(expected.capture_spectra);
        p.verify_chunks(chunks, 400, expected);
        p.wait_event_status(400, "done");
    }

    // 2. L needs more chunks than the staging buffer holds (while L <= max_dump_samples).
    {
        DispersedPipelineOptions opts;
        opts.input_spectra = 8;
        opts.chunk_spectra = 5;
        opts.output_ring_frames = 4; // Staging holds at most 4 chunks = 20 spectra.
        opts.max_dump_samples = "500";
        DispersedPipeline p(opts);

        for (int64_t s = 0; s < 80; s += opts.input_spectra)
            p.feed(s);

        BOOST_CHECK_THROW(p.readout->trigger({{"event_id", 401},
                                              {"mode", "dispersed"},
                                              {"dm", 0.0},
                                              {"ref_freq_mhz", 450.0},
                                              {"toa_spectrum", 10},
                                              {"width_s", 0.25}}), // L=25 -> 5 chunks > 4
                          std::invalid_argument);
        assert_nothing_staged(p);
    }
}

// AC6: two split nodes with disjoint channels produce identical start_q and bytes as one combined
// node. When CHARTS_AC6_DUMP_DIR is set, also exports the three raw event directories for AC11.
BOOST_AUTO_TEST_CASE(dispersed_split_nodes_match_combined) {
    DispersedPipelineOptions combined_opts;
    combined_opts.input_spectra = 8;
    combined_opts.chunk_spectra = 5;
    combined_opts.freq_ids = {0, 2};
    combined_opts.freqs_per_stream = 2;
    combined_opts.freq_start_mhz = 300.0;
    combined_opts.freq_step_mhz = 50.0;
    combined_opts.spectra_per_second = 100.0;

    DispersedPipelineOptions node_a_opts = combined_opts;
    node_a_opts.freq_ids = {0};

    DispersedPipelineOptions node_b_opts = combined_opts;
    node_b_opts.freq_ids = {2};

    DispersedPipeline combined(combined_opts);
    DispersedPipeline node_a(node_a_opts);
    DispersedPipeline node_b(node_b_opts);

    for (int64_t s = 0; s < 80; s += combined_opts.input_spectra) {
        combined.feed(s);
        node_a.feed(s);
        node_b.feed(s);
    }

    const json trigger_req = {{"event_id", 600},
                              {"mode", "dispersed"},
                              {"dm", 5.0},
                              {"dm_error", 0.2},
                              {"ref_freq_mhz", 450.0},
                              {"toa_spectrum", 40},
                              {"toa_error_s", 0.01},
                              {"width_s", 0.05},
                              {"pad_s", 0.01}};

    const json rep_c = combined.readout->trigger(trigger_req);
    const json rep_a = node_a.readout->trigger(trigger_req);
    const json rep_b = node_b.readout->trigger(trigger_req);

    const auto exp_c = compute_expected_plan({0, 2}, 2, 300.0, 50.0, 5.0, 0.2, 450.0, 40, 0.01,
                                             0.05, 0.01, 100.0);
    const auto exp_a = compute_expected_plan({0}, 2, 300.0, 50.0, 5.0, 0.2, 450.0, 40, 0.01, 0.05,
                                             0.01, 100.0);
    const auto exp_b = compute_expected_plan({2}, 2, 300.0, 50.0, 5.0, 0.2, 450.0, 40, 0.01, 0.05,
                                             0.01, 100.0);
    // Node A (lower freq) has wider dispersion smearing than Node B (higher freq).
    BOOST_REQUIRE_GT(exp_a.capture_spectra, exp_b.capture_spectra);

    check_channels_json(rep_c["channels"], exp_c);
    check_channels_json(rep_a["channels"], exp_a);
    check_channels_json(rep_b["channels"], exp_b);

    // Every channel's start_q in the split runs equals the combined run.
    for (size_t i = 0; i < 2; ++i) {
        BOOST_CHECK_EQUAL(rep_a["channels"][i]["start_spectrum"].get<int64_t>(),
                          rep_c["channels"][i]["start_spectrum"].get<int64_t>());
        BOOST_CHECK_EQUAL(rep_b["channels"][i]["start_spectrum"].get<int64_t>(),
                          rep_c["channels"][i + 2]["start_spectrum"].get<int64_t>());
    }

    const auto chunks_c = combined.drain_all(exp_c.capture_spectra);
    const auto chunks_a = node_a.drain_all(exp_a.capture_spectra);
    const auto chunks_b = node_b.drain_all(exp_b.capture_spectra);

    combined.verify_chunks(chunks_c, 600, exp_c);
    node_a.verify_chunks(chunks_a, 600, exp_a);
    node_b.verify_chunks(chunks_b, 600, exp_b);

    // Compare extracted bytes per channel over the shorter length between split and combined.
    auto extract_stream_bytes = [&](const std::vector<CapturedChunk>& stream_chunks,
                                    int64_t length) {
        const size_t n_sel = combined_opts.selected_antennas.size();
        const size_t row_bytes = static_cast<size_t>(combined_opts.freqs_per_stream) * n_sel;
        std::vector<uint8_t> flat;
        flat.reserve(static_cast<size_t>(length) * row_bytes);
        int64_t taken = 0;
        for (const auto& ch : stream_chunks) {
            const int64_t take = std::min<int64_t>(ch.meta.valid_to, length - taken);
            flat.insert(flat.end(), ch.bytes.begin(),
                        ch.bytes.begin() + static_cast<ptrdiff_t>(take * row_bytes));
            taken += take;
            if (taken == length)
                break;
        }
        BOOST_REQUIRE_EQUAL(taken, length);
        return flat;
    };

    const int64_t len_a = std::min(exp_a.capture_spectra, exp_c.capture_spectra);
    const auto flat_a_split = extract_stream_bytes(chunks_a[0], len_a);
    const auto flat_a_comb = extract_stream_bytes(chunks_c[0], len_a);
    BOOST_CHECK_EQUAL_COLLECTIONS(flat_a_split.begin(), flat_a_split.end(), flat_a_comb.begin(),
                                  flat_a_comb.end());

    const int64_t len_b = std::min(exp_b.capture_spectra, exp_c.capture_spectra);
    const auto flat_b_split = extract_stream_bytes(chunks_b[0], len_b);
    const auto flat_b_comb = extract_stream_bytes(chunks_c[1], len_b);
    BOOST_CHECK_EQUAL_COLLECTIONS(flat_b_split.begin(), flat_b_split.end(), flat_b_comb.begin(),
                                  flat_b_comb.end());

    combined.wait_event_status(600, "done");
    node_a.wait_event_status(600, "done");
    node_b.wait_event_status(600, "done");

    if (const char* dump_dir = std::getenv("CHARTS_AC6_DUMP_DIR"); dump_dir && *dump_dir) {
        const std::filesystem::path dst(dump_dir);
        std::filesystem::create_directories(dst);
        std::filesystem::copy(node_a.root + "/baseband_raw_600", dst / "node_a",
                              std::filesystem::copy_options::recursive
                                  | std::filesystem::copy_options::overwrite_existing);
        std::filesystem::copy(node_b.root + "/baseband_raw_600", dst / "node_b",
                              std::filesystem::copy_options::recursive
                                  | std::filesystem::copy_options::overwrite_existing);
        std::filesystem::copy(combined.root + "/baseband_raw_600", dst / "combined",
                              std::filesystem::copy_options::recursive
                                  | std::filesystem::copy_options::overwrite_existing);
    }
}

// AC7: dispersion.json fields, toa_unix_ns resolution, default/negative freq steps, and no
// dispersion.json for non-dispersed modes.
BOOST_AUTO_TEST_CASE(dispersed_writes_dispersion_json_and_resolves_toa_unix_ns) {
    // 1. Explicit toa_spectrum, toa_unix_ns resolution, and non-dispersed absence.
    {
        DispersedPipelineOptions opts;
        opts.input_spectra = 8;
        opts.chunk_spectra = 5;
        opts.freq_ids = {0, 2};
        opts.freqs_per_stream = 2;
        opts.freq_start_mhz = 300.0;
        opts.freq_step_mhz = 50.0;
        opts.spectra_per_second = 100.0;
        DispersedPipeline p(opts);

        for (int64_t s = 0; s < 80; s += opts.input_spectra)
            p.feed(s);

        const auto exp1 = compute_expected_plan(opts.freq_ids, opts.freqs_per_stream, 300.0, 50.0,
                                                5.0, 0.2, 450.0, 40, 0.01, 0.05, 0.01, 100.0);
        p.readout->trigger({{"event_id", 701},
                            {"mode", "dispersed"},
                            {"dm", 5.0},
                            {"dm_error", 0.2},
                            {"ref_freq_mhz", 450.0},
                            {"toa_spectrum", 40},
                            {"toa_error_s", 0.01},
                            {"width_s", 0.05},
                            {"pad_s", 0.01}});
        p.drain_all(exp1.capture_spectra);
        p.wait_event_status(701, "done");
        eventually([&] { return !p.readout->status()["extracting"].get<bool>(); });

        const std::filesystem::path dir1 = p.root + "/baseband_raw_701";
        BOOST_REQUIRE(std::filesystem::exists(dir1 / "antenna_selection.json"));
        BOOST_REQUIRE(std::filesystem::exists(dir1 / "dispersion.json"));
        json desc1;
        std::ifstream(dir1 / "dispersion.json") >> desc1;
        BOOST_CHECK_EQUAL(desc1["event_id"].get<uint64_t>(), 701u);
        BOOST_CHECK_EQUAL(desc1["mode"].get<std::string>(), "dispersed");
        BOOST_CHECK_CLOSE(desc1["dm"].get<double>(), 5.0, 1e-6);
        BOOST_CHECK_CLOSE(desc1["dm_error"].get<double>(), 0.2, 1e-6);
        BOOST_CHECK_CLOSE(desc1["ref_freq_mhz"].get<double>(), 450.0, 1e-6);
        BOOST_CHECK_EQUAL(desc1["toa_spectrum"].get<int64_t>(), 40);
        BOOST_CHECK_CLOSE(desc1["toa_error_s"].get<double>(), 0.01, 1e-6);
        BOOST_CHECK_CLOSE(desc1["width_s"].get<double>(), 0.05, 1e-6);
        BOOST_CHECK_CLOSE(desc1["pad_s"].get<double>(), 0.01, 1e-6);
        BOOST_CHECK_EQUAL(desc1["capture_spectra"].get<int64_t>(), exp1.capture_spectra);
        BOOST_CHECK_CLOSE(desc1["spectra_per_second"].get<double>(), 100.0, 1e-6);
        BOOST_CHECK_EQUAL(desc1["output_spectra_per_frame"].get<int64_t>(), opts.chunk_spectra);
        BOOST_CHECK_CLOSE(desc1["k_dm"].get<double>(), k_dm, 1e-9);
        check_channels_json(desc1["channels"], exp1);

        // 2. toa_unix_ns resolution + omitted optional errors/pads default to 0.
        // Newest retained input frame on stream 0 starts at s0 = 72, time0_fpga = time0(72) us.
        // Add +3 ms (+0.3 spectra) to spectrum 40 to test llround().
        const int64_t s0 = 72;
        const int64_t time0_fpga = p.time0_for_spectrum(s0);
        const int64_t toa_unix_ns = p.time0_for_spectrum(40) * 1000LL + 3000000LL;
        const int64_t expected_toa =
            s0 + std::llround((toa_unix_ns - 1000LL * time0_fpga) * opts.spectra_per_second / 1e9);
        BOOST_REQUIRE_EQUAL(expected_toa, 40);

        const auto exp2 = compute_expected_plan(opts.freq_ids, opts.freqs_per_stream, 300.0, 50.0,
                                                5.0, 0.0, 450.0, expected_toa, 0.0, 0.05, 0.0,
                                                100.0);
        p.readout->trigger({{"event_id", 702},
                            {"mode", "dispersed"},
                            {"dm", 5.0},
                            {"ref_freq_mhz", 450.0},
                            {"toa_unix_ns", toa_unix_ns},
                            {"width_s", 0.05}});
        const auto chunks2 = p.drain_all(exp2.capture_spectra);
        p.verify_chunks(chunks2, 702, exp2);
        p.wait_event_status(702, "done");
        eventually([&] { return !p.readout->status()["extracting"].get<bool>(); });

        const std::filesystem::path dir2 = p.root + "/baseband_raw_702";
        BOOST_REQUIRE(std::filesystem::exists(dir2 / "dispersion.json"));
        json desc2;
        std::ifstream(dir2 / "dispersion.json") >> desc2;
        BOOST_CHECK_EQUAL(desc2["toa_spectrum"].get<int64_t>(), expected_toa);
        BOOST_CHECK_EQUAL(desc2["output_spectra_per_frame"].get<int64_t>(), opts.chunk_spectra);
        BOOST_CHECK_EQUAL(desc2["dm_error"].get<double>(), 0.0);
        BOOST_CHECK_EQUAL(desc2["toa_error_s"].get<double>(), 0.0);
        BOOST_CHECK_EQUAL(desc2["pad_s"].get<double>(), 0.0);
        check_channels_json(desc2["channels"], exp2);

        // 3. Non-dispersed modes write no dispersion.json.
        p.readout->trigger({{"event_id", 703}, {"mode", "previous"}, {"duration_seconds", 0.04}});
        p.drain_all(4);
        p.wait_event_status(703, "done");
        eventually([&] { return !p.readout->status()["extracting"].get<bool>(); });
        BOOST_CHECK(std::filesystem::exists(p.root + "/baseband_raw_703/antenna_selection.json"));
        BOOST_CHECK(!std::filesystem::exists(p.root + "/baseband_raw_703/dispersion.json"));

        p.readout->trigger({{"event_id", 704},
                            {"mode", "spectrum"},
                            {"start_spectrum", 10},
                            {"duration_seconds", 0.04}});
        p.drain_all(4);
        p.wait_event_status(704, "done");
        eventually([&] { return !p.readout->status()["extracting"].get<bool>(); });
        BOOST_CHECK(!std::filesystem::exists(p.root + "/baseband_raw_704/dispersion.json"));
    }

    // 4. Default freq_start_mhz / freq_step_mhz from chartsConstants.hpp when omitted from config.
    {
        DispersedPipelineOptions opts;
        opts.set_freq_keys = false;
        opts.freq_ids = {0, 336};
        opts.freqs_per_stream = 2;
        opts.spectra_per_second = 1000.0;
        DispersedPipeline p(opts);

        for (int64_t s = 0; s < 80; s += opts.input_spectra)
            p.feed(s);

        const double def_start = static_cast<double>(charts_frequency_start_hz) / 1e6;
        const double def_step = static_cast<double>(charts_channel_width_hz) / 1e6;
        const double f_top = def_start + 337.0 * def_step;
        const auto exp_def = compute_expected_plan(opts.freq_ids, opts.freqs_per_stream, def_start,
                                                   def_step, 1.0, 0.0, f_top, 10, 0.0, 0.005, 0.0,
                                                   opts.spectra_per_second);
        p.readout->trigger({{"event_id", 705},
                            {"mode", "dispersed"},
                            {"dm", 1.0},
                            {"ref_freq_mhz", f_top},
                            {"toa_spectrum", 10},
                            {"width_s", 0.005}});
        const auto chunks = p.drain_all(exp_def.capture_spectra);
        p.verify_chunks(chunks, 705, exp_def);
        p.wait_event_status(705, "done");

        json desc;
        std::ifstream(p.root + "/baseband_raw_705/dispersion.json") >> desc;
        check_channels_json(desc["channels"], exp_def);
    }

    // 5. Negative freq_step_mhz (flipped band): lower frequencies live at higher freq_ids.
    {
        DispersedPipelineOptions opts;
        opts.freq_ids = {0, 2};
        opts.freqs_per_stream = 2;
        opts.freq_start_mhz = 450.0;
        opts.freq_step_mhz = -50.0;
        opts.spectra_per_second = 100.0;
        DispersedPipeline p(opts);

        for (int64_t s = 0; s < 80; s += opts.input_spectra)
            p.feed(s);

        const auto exp_flip = compute_expected_plan(opts.freq_ids, opts.freqs_per_stream, 450.0,
                                                    -50.0, 5.0, 0.2, 450.0, 40, 0.01, 0.05, 0.01,
                                                    100.0);
        // In a flipped band, q=0 is highest freq (earliest start) and q=3 is lowest freq (latest).
        BOOST_REQUIRE_LT(exp_flip.channels[0].start, exp_flip.channels[3].start);

        p.readout->trigger({{"event_id", 706},
                            {"mode", "dispersed"},
                            {"dm", 5.0},
                            {"dm_error", 0.2},
                            {"ref_freq_mhz", 450.0},
                            {"toa_spectrum", 40},
                            {"toa_error_s", 0.01},
                            {"width_s", 0.05},
                            {"pad_s", 0.01}});
        const auto chunks = p.drain_all(exp_flip.capture_spectra);
        p.verify_chunks(chunks, 706, exp_flip);
        p.wait_event_status(706, "done");

        json desc;
        std::ifstream(p.root + "/baseband_raw_706/dispersion.json") >> desc;
        check_channels_json(desc["channels"], exp_flip);
    }
}

// AC8: oldest channels (smallest start_q) are copied first so retiring input frames while
// extraction runs does not expire data that was retained when the trigger was accepted.
BOOST_AUTO_TEST_CASE(dispersed_copies_oldest_channels_first_while_retiring_frames) {
    // 1. Two streams: stream 1 (higher freq, oldest start_q in frame [0, 8)) must be copied before
    // stream 0 (lower freq) blocks on future frame [64, 72) whose arrival retires [0, 8).
    {
        DispersedPipelineOptions opts;
        opts.input_spectra = 8;
        opts.chunk_spectra = 5;
        opts.input_ring_frames = 12;
        opts.retained_frames = 8; // Retains 64 spectra: [0, 64).
        opts.output_ring_frames = 16;
        opts.freq_ids = {0, 50};
        opts.freqs_per_stream = 2;
        opts.freq_start_mhz = 300.0;
        opts.freq_step_mhz = 4.0;
        opts.spectra_per_second = 100.0;
        opts.capture_timeout = 1.0;
        DispersedPipeline p(opts);

        for (int64_t s = 0; s < 64; s += opts.input_spectra)
            p.feed(s);

        const auto expected = compute_expected_plan(opts.freq_ids, opts.freqs_per_stream, 300.0,
                                                    4.0, 20.0, 0.0, 504.0, 4, 0.0, 0.05, 0.0,
                                                    100.0);
        // q=51 starts in oldest retained frame [0, 8); q=0 ends after 64.
        BOOST_REQUIRE_GE(find_channel(expected, 51).start, 0);
        BOOST_REQUIRE_LT(find_channel(expected, 51).start, opts.input_spectra);
        BOOST_REQUIRE_GT(find_channel(expected, 0).start + expected.capture_spectra, 64);

        p.readout->trigger({{"event_id", 801},
                            {"mode", "dispersed"},
                            {"dm", 20.0},
                            {"ref_freq_mhz", 504.0},
                            {"toa_spectrum", 4},
                            {"width_s", 0.05}});
        eventually([&] { return p.readout->status()["extracting"].get<bool>(); });
        std::this_thread::sleep_for(std::chrono::milliseconds(50));

        // Pushing [64, 72) and [72, 80) retires [0, 8) and [8, 16) while extraction runs.
        p.feed(64);
        p.feed(72);

        const auto chunks = p.drain_all(expected.capture_spectra);
        p.verify_chunks(chunks, 801, expected);
        p.wait_event_status(801, "done");
        eventually([&] { return !p.readout->status()["extracting"].get<bool>(); });
    }

    // 2. Single stream with 4 consecutive channels: highest-frequency channel q=3 starts in oldest
    // frame [0, 8) and spans [2, 36), while q=0 needs future frames [64, 96) whose arrival retires
    // frames [0, 32). Extraction must proceed in increasing start_q order within the stream too.
    {
        DispersedPipelineOptions opts;
        opts.input_spectra = 8;
        opts.chunk_spectra = 5;
        opts.input_ring_frames = 12;
        opts.retained_frames = 8; // Retains 64 spectra: [0, 64).
        opts.output_ring_frames = 16;
        opts.freq_ids = {0};
        opts.freqs_per_stream = 4;
        opts.freq_start_mhz = 300.0;
        opts.freq_step_mhz = 25.0;
        opts.spectra_per_second = 100.0;
        opts.capture_timeout = 1.0;
        DispersedPipeline p(opts);

        for (int64_t s = 0; s < 64; s += opts.input_spectra)
            p.feed(s);

        const auto expected = compute_expected_plan(opts.freq_ids, opts.freqs_per_stream, 300.0,
                                                    25.0, 40.0, 0.0, 375.0, 10, 0.0, 0.02, 0.0,
                                                    100.0);
        BOOST_REQUIRE_GE(find_channel(expected, 3).start, 0);
        BOOST_REQUIRE_LT(find_channel(expected, 3).start, opts.input_spectra);
        BOOST_REQUIRE_LE(find_channel(expected, 3).start + expected.capture_spectra, 64);
        BOOST_REQUIRE_GT(find_channel(expected, 0).start + expected.capture_spectra, 64);

        p.readout->trigger({{"event_id", 802},
                            {"mode", "dispersed"},
                            {"dm", 40.0},
                            {"ref_freq_mhz", 375.0},
                            {"toa_spectrum", 10},
                            {"width_s", 0.02}});
        eventually([&] { return p.readout->status()["extracting"].get<bool>(); });
        std::this_thread::sleep_for(std::chrono::milliseconds(50));

        // Pushing [64, 96) retires [0, 32) — all frames that q=3 needed — while extraction runs.
        p.feed(64);
        p.feed(72);
        p.feed(80);
        p.feed(88);

        const auto chunks = p.drain_all(expected.capture_spectra);
        p.verify_chunks(chunks, 802, expected);
        p.wait_event_status(802, "done");
        eventually([&] { return !p.readout->status()["extracting"].get<bool>(); });
    }
}
