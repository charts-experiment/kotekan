#define BOOST_TEST_MODULE "test_chartsTriggeredRawWrite"

#include "Config.hpp"
#include "buffer.hpp"
#include "bufferContainer.hpp"
#include "chartsMetadata.hpp"
#include "chartsTriggeredRawWrite.hpp"
#include "kotekanLoggingFixture.hpp"
#include "metadata.hpp"

#include "json.hpp"

#include <boost/test/included/unit_test.hpp>
#include <chrono>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <memory>
#include <sched.h>
#include <stdint.h>
#include <stdlib.h>
#include <string>
#include <system_error>
#include <thread>
#include <vector>

using kotekan::bufferContainer;
using kotekan::Config;
using json = nlohmann::json;
namespace fs = std::filesystem;

BOOST_GLOBAL_FIXTURE(kotekan_logging_fixture);

namespace {

constexpr size_t FRAME_SIZE = 64;

struct tmp_dir {
    fs::path path;
    tmp_dir() {
        char tmpl[] = "/tmp/test_triggered_raw_write_XXXXXX";
        BOOST_REQUIRE(mkdtemp(tmpl) != nullptr);
        path = tmpl;
    }
    ~tmp_dir() {
        std::error_code ec;
        fs::remove_all(path, ec);
    }
};

void eventually(const std::function<bool()>& pred) {
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    while (!pred()) {
        BOOST_REQUIRE_MESSAGE(std::chrono::steady_clock::now() < deadline,
                              "Timed out waiting for triggered raw writer");
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
}

void push_frame(Buffer* buf, uint32_t frame_id, uint8_t fill_byte, int64_t fpga_seq,
                int64_t time0_fpga) {
    uint8_t* frame = buf->wait_for_empty_frame("producer", static_cast<int>(frame_id));
    BOOST_REQUIRE(frame != nullptr);
    std::memset(frame, fill_byte, buf->frame_size);
    buf->allocate_new_metadata_object(static_cast<int>(frame_id));
    auto meta = get_charts_metadata(buf, static_cast<int>(frame_id));
    BOOST_REQUIRE(meta != nullptr);
    meta->set_fpga_seq_num(fpga_seq);
    meta->set_time0_fpga(time0_fpga);
    buf->mark_frame_full("producer", static_cast<int>(frame_id));
}

struct TestHarness {
    tmp_dir root;
    Config cfg;
    bufferContainer bc;
    std::shared_ptr<metadataPool> pool;
    std::unique_ptr<Buffer> buf0;
    std::unique_ptr<Buffer> buf1;
    std::unique_ptr<chartsTriggeredRawWrite> stage;
    uint32_t next_id0 = 0;
    uint32_t next_id1 = 0;

    explicit TestHarness(const std::string& ep) {
        pool = metadataPool::create(64, sizeof(chartsMetadata), root.path.string() + "-pool",
                                    "chartsMetadata");
        buf0 = std::make_unique<Buffer>(8, FRAME_SIZE, pool, "buf0", "standard", 0, false, false,
                                        std::vector<int>{}, true);
        buf1 = std::make_unique<Buffer>(8, FRAME_SIZE, pool, "buf1", "standard", 0, false, false,
                                        std::vector<int>{}, true);
        bc.add_buffer("buf0", buf0.get());
        bc.add_buffer("buf1", buf1.get());
        buf0->register_producer("producer");
        buf1->register_producer("producer");

        json j = {
            {"type", "config"},
            {"log_level", "ERROR"},
            {"cpu_affinity", std::vector<int>{sched_getcpu()}},
            {"writer",
             {
                 {"kotekan_stage", "chartsTriggeredRawWrite"},
                 {"in_bufs", std::vector<std::string>{"buf0", "buf1"}},
                 {"file_names", std::vector<std::string>{"formed_beam_chunk0", "beam_power_chunk0"}},
                 {"file_ext", "bin"},
                 {"default_base_dir", root.path.string()},
                 {"num_frames_per_file", 2},
                 {"prefix_hostname", false},
                 {"compact_metadata", std::vector<bool>{false, true}},
                 {"endpoint", ep},
             }},
        };
        cfg.update_config(j);
        stage = std::make_unique<chartsTriggeredRawWrite>(cfg, "/writer", bc);
        stage->start();
    }

    ~TestHarness() {
        if (stage) {
            stage->stop();
        }
        if (buf0)
            buf0->send_shutdown_signal();
        if (buf1)
            buf1->send_shutdown_signal();
        if (stage) {
            stage->join();
        }
    }

    void push_pair(uint8_t byte0, uint8_t byte1, int64_t seq) {
        push_frame(buf0.get(), next_id0, byte0, seq, 1000);
        push_frame(buf1.get(), next_id1, byte1, seq, 1000);
        next_id0 = (next_id0 + 1) % static_cast<uint32_t>(buf0->num_frames);
        next_id1 = (next_id1 + 1) % static_cast<uint32_t>(buf1->num_frames);
    }
};

std::vector<uint8_t> read_all_bytes(const fs::path& p) {
    std::ifstream in(p, std::ios::binary);
    BOOST_REQUIRE(in.good());
    return std::vector<uint8_t>(std::istreambuf_iterator<char>(in),
                                std::istreambuf_iterator<char>());
}

} // namespace

BOOST_AUTO_TEST_CASE(idle_drains_without_disk_writes) {
    TestHarness h("/direct_tracker/record_test_idle");
    // Push more than ring depth (8) so wrap-around proves idle draining advances frames.
    for (int i = 0; i < 12; ++i) {
        h.push_pair(static_cast<uint8_t>(10 + i), static_cast<uint8_t>(20 + i), i * 15360);
    }
    BOOST_REQUIRE(h.buf0->wait_for_empty_frame("producer", static_cast<int>(h.next_id0))
                  != nullptr);
    BOOST_REQUIRE(h.buf1->wait_for_empty_frame("producer", static_cast<int>(h.next_id1))
                  != nullptr);

    const auto st = h.stage->status();
    BOOST_CHECK_EQUAL(st.at("state").get<std::string>(), "idle");
    BOOST_CHECK(fs::is_empty(h.root.path));
}

BOOST_AUTO_TEST_CASE(triggered_multi_stream_write_and_compact_metadata) {
    TestHarness h("/direct_tracker/record_test_write");

    const fs::path run1 = h.root.path / "run1";
    const auto reply1 = h.stage->trigger({{"out_dir", run1.string()}, {"n_files", 2}});
    BOOST_CHECK_EQUAL(reply1.at("state").get<std::string>(), "recording");
    BOOST_CHECK_EQUAL(reply1.at("job_id").get<uint64_t>(), 1U);

    // 2 files * 2 frames/file = 4 frame pairs, plus 2 extra trailing pairs drained idly.
    for (int i = 0; i < 6; ++i) {
        h.push_pair(static_cast<uint8_t>(0x30 + i), static_cast<uint8_t>(0x80 + i), i * 15360);
    }

    eventually([&]() { return h.stage->status().at("state").get<std::string>() == "idle"; });

    const fs::path fb0 = run1 / "formed_beam_chunk0_0000000.bin";
    const fs::path fb1 = run1 / "formed_beam_chunk0_0000001.bin";
    const fs::path bp0 = run1 / "beam_power_chunk0_0000000.bin";
    const fs::path bp1 = run1 / "beam_power_chunk0_0000001.bin";
    BOOST_REQUIRE(fs::exists(fb0) && fs::exists(fb1));
    BOOST_REQUIRE(fs::exists(bp0) && fs::exists(bp1));

    // Stream 1 used compact_metadata: 2 frames * (4 + 24 + 64) bytes = 184 bytes.
    const auto bp_bytes = read_all_bytes(bp0);
    BOOST_REQUIRE_EQUAL(bp_bytes.size(), 2U * (4U + 24U + FRAME_SIZE));
    uint32_t meta_sz = 0;
    std::memcpy(&meta_sz, bp_bytes.data(), sizeof(meta_sz));
    BOOST_CHECK_EQUAL(meta_sz, 24U);
    int64_t seq0 = 0;
    int64_t time0 = 0;
    std::memcpy(&seq0, bp_bytes.data() + 4 + 8, sizeof(seq0));
    std::memcpy(&time0, bp_bytes.data() + 4 + 16, sizeof(time0));
    BOOST_CHECK_EQUAL(seq0, 0);
    BOOST_CHECK_EQUAL(time0, 1000);
    BOOST_CHECK_EQUAL(bp_bytes[4 + 24], 0x80);

    // Stream 0 used full metadata: size >= 24, payload matches byte pattern.
    const auto fb_bytes = read_all_bytes(fb0);
    uint32_t full_meta_sz = 0;
    std::memcpy(&full_meta_sz, fb_bytes.data(), sizeof(full_meta_sz));
    BOOST_CHECK_GE(full_meta_sz, 24U);
    BOOST_REQUIRE_EQUAL(fb_bytes.size(), 2U * (4U + full_meta_sz + FRAME_SIZE));
    BOOST_CHECK_EQUAL(fb_bytes[4 + full_meta_sz], 0x30);

    // Second trigger into a different output directory with overridden frames/file.
    const fs::path run2 = h.root.path / "run2";
    const auto reply2 = h.stage->trigger(
        {{"out_dir", run2.string()}, {"n_files", 1}, {"num_frames_per_file", 1}});
    BOOST_CHECK_EQUAL(reply2.at("job_id").get<uint64_t>(), 2U);
    h.push_pair(0xAA, 0xBB, 6 * 15360);
    eventually([&]() { return h.stage->status().at("state").get<std::string>() == "idle"; });
    BOOST_REQUIRE(fs::exists(run2 / "formed_beam_chunk0_0000000.bin"));
    BOOST_REQUIRE(fs::exists(run2 / "beam_power_chunk0_0000000.bin"));
}

BOOST_AUTO_TEST_CASE(validation_and_early_stop) {
    TestHarness h("/direct_tracker/record_test_stop");

    BOOST_CHECK_THROW(h.stage->trigger({{"n_files", 0}}), std::invalid_argument);
    BOOST_CHECK_THROW(h.stage->trigger(json::object()), std::invalid_argument);

    const fs::path run1 = h.root.path / "stop_run";
    h.stage->trigger({{"out_dir", run1.string()}, {"n_files", 10}});

    // Reject concurrent trigger while recording.
    BOOST_CHECK_THROW(h.stage->trigger({{"out_dir", run1.string()}, {"n_files", 1}}),
                      std::runtime_error);

    h.push_pair(0x01, 0x02, 0);
    eventually([&]() { return h.stage->status().at("frames_written").at(0).get<uint64_t>() >= 1; });

    const auto stop_reply = h.stage->trigger({{"action", "stop"}});
    BOOST_CHECK_EQUAL(stop_reply.at("status").get<std::string>(), "ok");
    eventually([&]() { return h.stage->status().at("state").get<std::string>() == "idle"; });
    BOOST_CHECK(h.stage->status().at("last_completed").at("stopped").get<bool>());
}

BOOST_AUTO_TEST_CASE(concurrent_named_jobs_and_beam_slicing) {
    tmp_dir root;
    Config cfg;
    bufferContainer bc;
    auto pool = metadataPool::create(64, sizeof(chartsMetadata), root.path.string() + "-pool",
                                     "chartsMetadata");
    // 16 time-freq rows * 8 beams * 1 byte/sample = 128 bytes per frame
    constexpr size_t N_ROWS = 16;
    constexpr uint32_t MAX_BEAMS = 8;
    constexpr uint32_t SAMPLE_BYTES = 1;
    constexpr size_t SLICE_FRAME_SIZE = N_ROWS * MAX_BEAMS * SAMPLE_BYTES;

    auto buf0 = std::make_unique<Buffer>(8, SLICE_FRAME_SIZE, pool, "sbuf0", "standard", 0, false,
                                         false, std::vector<int>{}, true);
    bc.add_buffer("sbuf0", buf0.get());
    buf0->register_producer("producer");

    json j = {
        {"type", "config"},
        {"log_level", "ERROR"},
        {"cpu_affinity", std::vector<int>{sched_getcpu()}},
        {"writer",
         {
             {"kotekan_stage", "chartsTriggeredRawWrite"},
             {"in_bufs", std::vector<std::string>{"sbuf0"}},
             {"file_names", std::vector<std::string>{"formed_beam_chunk0"}},
             {"file_ext", "bin"},
             {"default_base_dir", root.path.string()},
             {"num_frames_per_file", 1},
             {"prefix_hostname", false},
             {"compact_metadata", std::vector<bool>{true}},
             {"stream_max_beams", std::vector<uint32_t>{MAX_BEAMS}},
             {"stream_sample_bytes", std::vector<uint32_t>{SAMPLE_BYTES}},
             {"endpoint", "/direct_tracker/record_test_multijob"},
         }},
    };
    cfg.update_config(j);
    auto stage = std::make_unique<chartsTriggeredRawWrite>(cfg, "/writer", bc);
    stage->start();

    const fs::path job_a_dir = root.path / "job_vela";
    const fs::path job_b_dir = root.path / "job_frb";

    const auto rep_a = stage->trigger({
        {"job_name", "vela"},
        {"out_dir", job_a_dir.string()},
        {"n_files", 1},
        {"beam_ids", std::vector<uint32_t>{2}},
    });
    const auto rep_b = stage->trigger({
        {"job_name", "frb"},
        {"out_dir", job_b_dir.string()},
        {"n_files", 1},
        {"beam_ids", std::vector<uint32_t>{1, 7}},
    });
    BOOST_CHECK_EQUAL(rep_a.at("state").get<std::string>(), "recording");
    BOOST_CHECK_EQUAL(rep_b.at("state").get<std::string>(), "recording");
    BOOST_CHECK_EQUAL(stage->status().at("active_jobs").size(), 2U);

    // Push 1 frame with deterministic per-(row, beam) values: val = (row << 3) | beam
    uint8_t* frame = buf0->wait_for_empty_frame("producer", 0);
    BOOST_REQUIRE(frame != nullptr);
    for (size_t r = 0; r < N_ROWS; ++r) {
        for (uint32_t b = 0; b < MAX_BEAMS; ++b) {
            frame[r * MAX_BEAMS + b] = static_cast<uint8_t>((r << 3) | b);
        }
    }
    buf0->allocate_new_metadata_object(0);
    auto meta = get_charts_metadata(buf0.get(), 0);
    meta->set_fpga_seq_num(15360);
    meta->set_time0_fpga(2000);
    buf0->mark_frame_full("producer", 0);

    eventually([&]() { return stage->status().at("state").get<std::string>() == "idle"; });

    // Verify job_a (1 beam: [2]) -> payload size = N_ROWS * 1 = 16 bytes
    const auto a_bytes = read_all_bytes(job_a_dir / "formed_beam_chunk0_0000000.bin");
    BOOST_REQUIRE_EQUAL(a_bytes.size(), 4U + 24U + N_ROWS * 1U);
    for (size_t r = 0; r < N_ROWS; ++r) {
        BOOST_CHECK_EQUAL(a_bytes[4 + 24 + r], static_cast<uint8_t>((r << 3) | 2U));
    }
    BOOST_REQUIRE(fs::exists(job_a_dir / "beam_selection.json"));
    {
        std::ifstream sf(job_a_dir / "beam_selection.json");
        json sel;
        sf >> sel;
        BOOST_CHECK_EQUAL(sel.at("num_selected_beams").get<uint32_t>(), 1U);
        BOOST_CHECK_EQUAL(sel.at("beam_ids").at(0).get<uint32_t>(), 2U);
    }

    // Verify job_b (2 beams: [1, 7]) -> payload size = N_ROWS * 2 = 32 bytes
    const auto b_bytes = read_all_bytes(job_b_dir / "formed_beam_chunk0_0000000.bin");
    BOOST_REQUIRE_EQUAL(b_bytes.size(), 4U + 24U + N_ROWS * 2U);
    for (size_t r = 0; r < N_ROWS; ++r) {
        BOOST_CHECK_EQUAL(b_bytes[4 + 24 + r * 2 + 0], static_cast<uint8_t>((r << 3) | 1U));
        BOOST_CHECK_EQUAL(b_bytes[4 + 24 + r * 2 + 1], static_cast<uint8_t>((r << 3) | 7U));
    }
    BOOST_REQUIRE(fs::exists(job_b_dir / "beam_selection.json"));

    stage->stop();
    buf0->send_shutdown_signal();
    stage->join();
}

BOOST_AUTO_TEST_CASE(shared_min_start_seq_aligns_skewed_streams_and_manifest_atomic) {
    TestHarness h("/direct_tracker/record_test_sync_seq");

    // Advance stream 0 one frame ahead of stream 1 while idle:
    // stream 0 sees seq=0 and seq=15360; stream 1 only sees seq=0.
    push_frame(h.buf0.get(), h.next_id0, 0x10, 0, 1000);
    h.next_id0 = (h.next_id0 + 1) % static_cast<uint32_t>(h.buf0->num_frames);
    push_frame(h.buf1.get(), h.next_id1, 0x20, 0, 1000);
    h.next_id1 = (h.next_id1 + 1) % static_cast<uint32_t>(h.buf1->num_frames);
    push_frame(h.buf0.get(), h.next_id0, 0x11, 15360, 1051);
    h.next_id0 = (h.next_id0 + 1) % static_cast<uint32_t>(h.buf0->num_frames);

    // Wait for stream 0 worker to consume seq=15360 (buffer drains back to empty)
    BOOST_REQUIRE(h.buf0->wait_for_empty_frame("producer", static_cast<int>(h.next_id0))
                  != nullptr);
    std::this_thread::sleep_for(std::chrono::milliseconds(30));

    // Trigger now: min_start_seq should be 15360 + 1 = 15361, so stream 1's lagging
    // seq=15360 frame is skipped and BOTH streams begin recording at seq=30720.
    const fs::path sync_dir = h.root.path / "sync_run";
    h.stage->trigger({{"job_name", "sync"},
                      {"out_dir", sync_dir.string()},
                      {"n_files", 1},
                      {"num_frames_per_file", 2}});

    // Push lagging seq=15360 on stream 1 only (must be skipped), then aligned pairs seq=30720, 46080.
    push_frame(h.buf1.get(), h.next_id1, 0x21, 15360, 1051);
    h.next_id1 = (h.next_id1 + 1) % static_cast<uint32_t>(h.buf1->num_frames);
    h.push_pair(0xA0, 0xB0, 30720);
    h.push_pair(0xA1, 0xB1, 46080);

    eventually([&]() { return h.stage->status().at("state").get<std::string>() == "idle"; });

    const auto fb_bytes = read_all_bytes(sync_dir / "formed_beam_chunk0_0000000.bin");
    const auto bp_bytes = read_all_bytes(sync_dir / "beam_power_chunk0_0000000.bin");
    int64_t fb_seq0 = 0, bp_seq0 = 0;
    std::memcpy(&fb_seq0, fb_bytes.data() + 4 + 8, sizeof(fb_seq0));
    std::memcpy(&bp_seq0, bp_bytes.data() + 4 + 8, sizeof(bp_seq0));
    BOOST_CHECK_EQUAL(fb_seq0, 30720);
    BOOST_CHECK_EQUAL(bp_seq0, 30720);

    // Verify beam_selection.json failure prevents job activation (dir occupies manifest path).
    const fs::path bad_dir = h.root.path / "bad_manifest";
    fs::create_directories(bad_dir / "beam_selection.json");
    BOOST_CHECK_THROW(h.stage->trigger({{"job_name", "bad_sel"},
                                        {"out_dir", bad_dir.string()},
                                        {"n_files", 1},
                                        {"beam_ids", std::vector<uint32_t>{0}}}),
                      std::runtime_error);
    BOOST_CHECK_EQUAL(h.stage->status().at("state").get<std::string>(), "idle");
    BOOST_CHECK(h.stage->status().at("active_jobs").empty());
}
