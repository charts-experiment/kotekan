#define BOOST_TEST_MODULE "test_rawFileWrite"

#include "Config.hpp"                // for Config
#include "buffer.hpp"                // for Buffer
#include "bufferContainer.hpp"       // for bufferContainer
#include "chartsMetadata.hpp"        // for chartsMetadata
#include "kotekanLoggingFixture.hpp" // for kotekan_logging_fixture
#include "metadata.hpp"              // for metadataPool
#include "rawFileWrite.hpp"          // for rawFileWrite

#include "json.hpp" // for json

#include <boost/test/included/unit_test.hpp> // for BOOST_CHECK, BOOST_REQUIRE
#include <chrono>                            // for milliseconds
#include <filesystem>                        // for path, directory_iterator, file_size
#include <fstream>                           // for ifstream, ofstream
#include <iterator>                          // for istreambuf_iterator
#include <set>                               // for set
#include <stdint.h>                          // for uint32_t
#include <stdlib.h>                          // for mkdtemp
#include <string.h>                          // for memset
#include <string>                            // for string
#include <system_error>                      // for error_code
#include <thread>                            // for sleep_for
#include <unistd.h>                          // for gethostname
#include <vector>                            // for vector

using kotekan::bufferContainer;
using kotekan::Config;
using json = nlohmann::json;
namespace fs = std::filesystem;

BOOST_GLOBAL_FIXTURE(kotekan_logging_fixture);

static const size_t frame_size = 64;

// A new directory under /tmp, removed at the end of the test case.
struct tmp_dir {
    fs::path path;
    tmp_dir() {
        char name[] = "/tmp/test_rawFileWrite_XXXXXX";
        BOOST_REQUIRE(mkdtemp(name) != nullptr);
        path = name;
    }
    ~tmp_dir() {
        std::error_code ec;
        fs::remove_all(path, ec);
    }
};

static void write_file(const fs::path& path, const std::string& contents) {
    std::ofstream(path) << contents;
}

static std::string read_file(const fs::path& path) {
    std::ifstream in(path);
    return std::string(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
}

static std::set<std::string> list_dir(const fs::path& dir) {
    std::set<std::string> names;
    for (const auto& entry : fs::directory_iterator(dir))
        names.insert(entry.path().filename().string());
    return names;
}

// A config for one rawFileWrite named `name`. Each writer needs its own name, since the stage
// registers a metric under it.
static json writer_config(const std::string& name, const fs::path& base_dir) {
    json cfg;
    cfg["type"] = "config";
    cfg["log_level"] = "WARN";
    cfg["cpu_affinity"] = std::vector<int>{0};
    cfg[name] = {{"kotekan_stage", "rawFileWrite"},
                 {"in_buf", "in_buf"},
                 {"base_dir", base_dir.string()},
                 {"file_name", "x"},
                 {"file_ext", "dat"},
                 {"prefix_hostname", false}};
    return cfg;
}

// Run the rawFileWrite `name` on `num_files` frames, one frame per file, until it exits. It runs
// on this thread, where the logging fixture turns an error into a FatalError.
static void write_files(json cfg, const std::string& name, uint32_t num_files) {
    cfg[name]["exit_after_n_files"] = num_files;
    Config config;
    config.update_config(cfg);

    Buffer buf(num_files, frame_size, nullptr, "in_buf", "standard", 0, false, false,
               std::vector<int>{}, true);
    buf.register_producer("test");
    bufferContainer bc;
    bc.add_buffer("in_buf", &buf);
    rawFileWrite writer(config, "/" + name, bc);
    for (uint32_t i = 0; i < num_files; i++) {
        BOOST_REQUIRE(buf.wait_for_empty_frame("test", i) != nullptr);
        buf.mark_frame_full("test", i);
    }
    writer.main_thread();
}

BOOST_AUTO_TEST_CASE(test_numbering_default) {
    tmp_dir dir;
    write_file(dir.path / "x_0000004.dat", "old");

    write_files(writer_config("default", dir.path), "default", 1);

    const std::set<std::string> expected = {"x_0000000.dat", "x_0000004.dat"};
    const std::set<std::string> found = list_dir(dir.path);
    BOOST_CHECK_EQUAL_COLLECTIONS(found.begin(), found.end(), expected.begin(), expected.end());
}

BOOST_AUTO_TEST_CASE(test_continue_numbering) {
    tmp_dir dir;
    // Only x_<7 digits>.dat counts. Each of the other names would give a higher number or
    // fail to parse as one.
    const std::set<std::string> seeded = {"x_0000003.dat", "x_0000004.dat",  "y_0000009.dat",
                                          "x_0000009.raw", "x_00000099.dat", "x_9999a99.dat",
                                          "x_abcdefg.dat", "x_.dat"};
    for (const std::string& name : seeded)
        write_file(dir.path / name, "old");

    json cfg = writer_config("continue", dir.path);
    cfg["continue"]["continue_numbering"] = true;
    write_files(cfg, "continue", 2);

    std::set<std::string> expected = seeded;
    expected.insert({"x_0000005.dat", "x_0000006.dat"});
    const std::set<std::string> found = list_dir(dir.path);
    BOOST_CHECK_EQUAL_COLLECTIONS(found.begin(), found.end(), expected.begin(), expected.end());
    for (const char* name : {"x_0000005.dat", "x_0000006.dat"})
        if (fs::exists(dir.path / name))
            BOOST_CHECK_EQUAL(fs::file_size(dir.path / name), sizeof(uint32_t) + frame_size);
    BOOST_CHECK_EQUAL(read_file(dir.path / "x_0000004.dat"), "old");
}

BOOST_AUTO_TEST_CASE(test_continue_numbering_past_7_digits) {
    tmp_dir dir;
    // Past 9999999 the names have more digits. Names the stage does not write are ignored: a
    // leading zero past 7 digits, more than 10 digits, or a number above UINT32_MAX.
    const std::set<std::string> seeded = {"x_9999999.dat",    "x_10000000.dat",
                                          "x_010000005.dat",  "x_10000000000.dat",
                                          "x_4294967296.dat", "x_99999999999999999999.dat"};
    for (const std::string& name : seeded)
        write_file(dir.path / name, "old");

    json cfg = writer_config("continue_long", dir.path);
    cfg["continue_long"]["continue_numbering"] = true;
    write_files(cfg, "continue_long", 1);

    std::set<std::string> expected = seeded;
    expected.insert("x_10000001.dat");
    const std::set<std::string> found = list_dir(dir.path);
    BOOST_CHECK_EQUAL_COLLECTIONS(found.begin(), found.end(), expected.begin(), expected.end());
    BOOST_CHECK_EQUAL(read_file(dir.path / "x_10000000.dat"), "old");
}

BOOST_AUTO_TEST_CASE(test_continue_numbering_hostname) {
    char hostname[64];
    BOOST_REQUIRE(gethostname(hostname, sizeof(hostname)) == 0);
    const std::string host = hostname;

    tmp_dir dir;
    write_file(dir.path / (host + "_x_0000004.dat"), "old");
    write_file(dir.path / "x_0000009.dat", "old");

    json cfg = writer_config("continue_host", dir.path);
    cfg["continue_host"]["prefix_hostname"] = true;
    cfg["continue_host"]["continue_numbering"] = true;
    write_files(cfg, "continue_host", 1);

    const std::set<std::string> expected = {host + "_x_0000004.dat", host + "_x_0000005.dat",
                                            "x_0000009.dat"};
    const std::set<std::string> found = list_dir(dir.path);
    BOOST_CHECK_EQUAL_COLLECTIONS(found.begin(), found.end(), expected.begin(), expected.end());
}

static bool exhausted(const FatalError& e) {
    return std::string(e.what()).find("are exhausted") != std::string::npos;
}

BOOST_AUTO_TEST_CASE(test_continue_numbering_exhausted) {
    // base_dir already holds the last number, so there is no next one.
    tmp_dir dir;
    write_file(dir.path / "x_4294967295.dat", "old");
    json cfg = writer_config("exhausted_at_start", dir.path);
    cfg["exhausted_at_start"]["continue_numbering"] = true;
    BOOST_CHECK_EXCEPTION(write_files(cfg, "exhausted_at_start", 1), FatalError, exhausted);
    BOOST_CHECK_EQUAL(list_dir(dir.path).size(), 1);
    BOOST_CHECK_EQUAL(read_file(dir.path / "x_4294967295.dat"), "old");

    // The run writes the last number, and the next file would wrap to file 0.
    tmp_dir dir2;
    write_file(dir2.path / "x_4294967294.dat", "old");
    write_file(dir2.path / "x_0000000.dat", "old");
    cfg = writer_config("exhausted_in_run", dir2.path);
    cfg["exhausted_in_run"]["continue_numbering"] = true;
    BOOST_CHECK_EXCEPTION(write_files(cfg, "exhausted_in_run", 2), FatalError, exhausted);
    const std::set<std::string> expected = {"x_0000000.dat", "x_4294967294.dat",
                                            "x_4294967295.dat"};
    const std::set<std::string> found = list_dir(dir2.path);
    BOOST_CHECK_EQUAL_COLLECTIONS(found.begin(), found.end(), expected.begin(), expected.end());
    BOOST_CHECK_EQUAL(read_file(dir2.path / "x_0000000.dat"), "old");
}

static bool cannot_list(const FatalError& e) {
    return std::string(e.what()).find("Cannot list base_dir") != std::string::npos;
}

BOOST_AUTO_TEST_CASE(test_continue_numbering_missing_base_dir) {
    tmp_dir dir;
    json cfg = writer_config("continue_missing", dir.path / "missing");
    cfg["continue_missing"]["continue_numbering"] = true;
    BOOST_CHECK_EXCEPTION(write_files(cfg, "continue_missing", 1), FatalError, cannot_list);
}

// Construct the rawFileWrite `name` without starting it.
static void construct_writer(const json& cfg, const std::string& name) {
    Config config;
    config.update_config(cfg);

    Buffer buf(1, frame_size, nullptr, "in_buf", "standard", 0, false, false, std::vector<int>{},
               true);
    bufferContainer bc;
    bc.add_buffer("in_buf", &buf);
    rawFileWrite writer(config, "/" + name, bc);
}

BOOST_AUTO_TEST_CASE(test_create_base_dir) {
    tmp_dir dir;
    json cfg = writer_config("create", dir.path / "a" / "b");
    construct_writer(cfg, "create");
    BOOST_CHECK(!fs::exists(dir.path / "a"));

    cfg["create"]["create_base_dir"] = true;
    construct_writer(cfg, "create");
    BOOST_CHECK(fs::is_directory(dir.path / "a" / "b"));

    // A base_dir that cannot be created fails at construction.
    write_file(dir.path / "file", "");
    cfg = writer_config("create", dir.path / "file" / "b");
    cfg["create"]["create_base_dir"] = true;
    BOOST_CHECK_THROW(construct_writer(cfg, "create"), FatalError);
}

BOOST_AUTO_TEST_CASE(test_multi_frame_per_file) {
    tmp_dir dir;
    json cfg = writer_config("multi_frame", dir.path);
    cfg["multi_frame"]["num_frames_per_file"] = 3;
    cfg["multi_frame"]["exit_after_n_files"] = 2;

    Config config;
    config.update_config(cfg);

    Buffer buf(6, frame_size, nullptr, "in_buf", "standard", 0, false, false, std::vector<int>{},
               true);
    buf.register_producer("test");
    bufferContainer bc;
    bc.add_buffer("in_buf", &buf);
    rawFileWrite writer(config, "/multi_frame", bc);
    for (uint32_t i = 0; i < 6; i++) {
        BOOST_REQUIRE(buf.wait_for_empty_frame("test", i) != nullptr);
        buf.mark_frame_full("test", i);
    }
    writer.main_thread();

    const std::set<std::string> expected = {"x_0000000.dat", "x_0000001.dat"};
    const std::set<std::string> found = list_dir(dir.path);
    BOOST_CHECK_EQUAL_COLLECTIONS(found.begin(), found.end(), expected.begin(), expected.end());
    const size_t expected_bytes = 3 * (sizeof(uint32_t) + frame_size);
    for (const char* name : {"x_0000000.dat", "x_0000001.dat"})
        BOOST_CHECK_EQUAL(fs::file_size(dir.path / name), expected_bytes);
}

BOOST_AUTO_TEST_CASE(test_partial_file_closed_on_stop) {
    auto count_open_fds = []() -> size_t {
        size_t n = 0;
        if (fs::exists("/proc/self/fd")) {
            for (const auto& _ : fs::directory_iterator("/proc/self/fd")) {
                (void)_;
                ++n;
            }
        }
        return n;
    };

    const size_t fds_before = count_open_fds();
    tmp_dir dir;
    json cfg = writer_config("partial_stop", dir.path);
    cfg["partial_stop"]["num_frames_per_file"] = 4;

    Config config;
    config.update_config(cfg);

    Buffer buf(4, frame_size, nullptr, "in_buf", "standard", 0, false, false, std::vector<int>{},
               true);
    buf.register_producer("test");
    bufferContainer bc;
    bc.add_buffer("in_buf", &buf);
    rawFileWrite writer(config, "/partial_stop", bc);

    BOOST_REQUIRE(buf.wait_for_empty_frame("test", 0) != nullptr);
    buf.mark_frame_full("test", 0);

    writer.start();
    const fs::path out_file = dir.path / "x_0000000.dat";
    const size_t expected_bytes = sizeof(uint32_t) + frame_size;
    for (int i = 0; i < 200; ++i) {
        std::error_code ec;
        if (fs::exists(out_file, ec) && fs::file_size(out_file, ec) >= expected_bytes)
            break;
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    writer.stop();
    buf.send_shutdown_signal();
    writer.join();

    BOOST_REQUIRE(fs::exists(out_file));
    BOOST_CHECK_EQUAL(fs::file_size(out_file), expected_bytes);
    if (fds_before > 0)
        BOOST_CHECK_EQUAL(count_open_fds(), fds_before);
}

BOOST_AUTO_TEST_CASE(test_compact_metadata) {
    tmp_dir dir;
    auto pool = metadataPool::create(4, sizeof(chartsMetadata), "charts_compact_pool",
                                     "chartsMetadata");

    auto run_case = [&](const char* stage_name, const char* file_name, bool compact) {
        json cfg = writer_config(stage_name, dir.path);
        cfg[stage_name]["file_name"] = file_name;
        cfg[stage_name]["num_frames_per_file"] = 2;
        cfg[stage_name]["exit_after_n_files"] = 1;
        cfg[stage_name]["compact_metadata"] = compact;

        Config config;
        config.update_config(cfg);

        Buffer buf(2, frame_size, pool, "in_buf", "standard", 0, false, false, std::vector<int>{},
                   true);
        buf.register_producer("test");
        bufferContainer bc;
        bc.add_buffer("in_buf", &buf);
        rawFileWrite writer(config, std::string("/") + stage_name, bc);

        for (uint32_t i = 0; i < 2; ++i) {
            uint8_t* ptr = buf.wait_for_empty_frame("test", i);
            BOOST_REQUIRE(ptr != nullptr);
            memset(ptr, static_cast<int>(0xA0 + i), frame_size);
            buf.allocate_new_metadata_object(i);
            auto meta = std::dynamic_pointer_cast<chartsMetadata>(buf.get_metadata(i));
            BOOST_REQUIRE(meta != nullptr);
            meta->set_frame_counter(100 + i);
            meta->set_fpga_seq_num(5000 + i * 512);
            meta->set_time0_fpga(1796220000000000ULL + i * 1707ULL);
            buf.mark_frame_full("test", i);
        }
        writer.main_thread();
        return dir.path / (std::string(file_name) + "_0000000.dat");
    };

    chartsMetadata sample_meta;
    const size_t full_meta_size = sample_meta.get_serialized_size();
    const fs::path full_file = run_case("full_meta", "full", false);
    const fs::path compact_file = run_case("compact_meta", "compact", true);

    BOOST_CHECK_EQUAL(fs::file_size(full_file),
                      2 * (sizeof(uint32_t) + full_meta_size + frame_size));
    BOOST_CHECK_EQUAL(fs::file_size(compact_file), 2 * (sizeof(uint32_t) + 24 + frame_size));

    std::ifstream in(compact_file, std::ios::binary);
    BOOST_REQUIRE(in.is_open());
    for (uint32_t i = 0; i < 2; ++i) {
        uint32_t msz = 0;
        int32_t fctr = 0;
        int32_t pad = 0;
        int64_t seq = 0;
        uint64_t t0 = 0;
        std::vector<uint8_t> payload(frame_size);
        in.read(reinterpret_cast<char*>(&msz), sizeof(msz));
        in.read(reinterpret_cast<char*>(&fctr), sizeof(fctr));
        in.read(reinterpret_cast<char*>(&pad), sizeof(pad));
        in.read(reinterpret_cast<char*>(&seq), sizeof(seq));
        in.read(reinterpret_cast<char*>(&t0), sizeof(t0));
        in.read(reinterpret_cast<char*>(payload.data()), static_cast<std::streamsize>(frame_size));
        BOOST_CHECK_EQUAL(msz, 24u);
        BOOST_CHECK_EQUAL(fctr, static_cast<int32_t>(100 + i));
        BOOST_CHECK_EQUAL(pad, 0);
        BOOST_CHECK_EQUAL(seq, static_cast<int64_t>(5000 + i * 512));
        BOOST_CHECK_EQUAL(t0, 1796220000000000ULL + i * 1707ULL);
        for (uint8_t b : payload)
            BOOST_CHECK_EQUAL(b, static_cast<uint8_t>(0xA0 + i));
    }
}

BOOST_AUTO_TEST_CASE(test_fpga_spec_to_time0_us) {
    using kotekan::charts::constants::fpga_spec_to_time0_us;
    using kotekan::charts::constants::fpga_spectra_per_second;

    // Anchor at an arbitrary non-zero spectra_count within a GPS second (mod 3 == 2).
    const uint64_t anchor_sec = 1796200503ULL;
    const uint64_t anchor_spectra_count = 244328ULL;
    const uint64_t anchor_spec = 11794744320ULL;
    const uint64_t anchor_total_specs = anchor_sec * fpga_spectra_per_second + anchor_spectra_count;

    // Frame length divisible by 3 (15360 spectra = 51200 us exact): zero drift over 1000 frames.
    const uint64_t t0 = fpga_spec_to_time0_us(anchor_spec, anchor_spec, anchor_total_specs);
    for (uint64_t f = 0; f < 1000; ++f) {
        const uint64_t tf =
            fpga_spec_to_time0_us(anchor_spec + f * 15360ULL, anchor_spec, anchor_total_specs);
        BOOST_CHECK_EQUAL(tf - t0, f * 51200ULL);
    }

    // Frame length not divisible by 3 (512 spectra = 1706.6667 us): nearest-us rounding stays
    // within <= 0.34 us of exact rational time across 60,000 frames (102.4 s).
    const uint64_t t_end =
        fpga_spec_to_time0_us(anchor_spec + 60000ULL * 512ULL, anchor_spec, anchor_total_specs);
    BOOST_CHECK_EQUAL(t_end - t0, 102400000ULL);

    // Works even when computing a frame start earlier than the triggering anchor packet.
    const uint64_t t_prev =
        fpga_spec_to_time0_us(anchor_spec - 90ULL, anchor_spec, anchor_total_specs);
    BOOST_CHECK_EQUAL(t0 - t_prev, 300ULL);
}
