#define BOOST_TEST_MODULE "test_sengineNetworkSend"

#include "Config.hpp"             // for Config
#include "Telescope.hpp"          // for Telescope
#include "buffer.hpp"             // for Buffer
#include "bufferContainer.hpp"    // for bufferContainer
#include "chartsMetadata.hpp"     // for chartsMetadata
#include "chordMetadata.hpp"      // for chordMetadata
#include "configUpdater.hpp"      // for configUpdater
#include "errors.h"               // for get_exit_code, ReturnCode
#include "kotekanLogging.hpp"     // for kotekanLogging, FatalError
#include "metadata.hpp"           // for metadataPool
#include "prometheusMetrics.hpp"  // for Metrics
#include "sengineNetworkSend.hpp" // for sengineNetworkSend
#include "test_utils.hpp"         // for add_test_telescope_config

#include "json.hpp" // for json

#include <algorithm>                         // for equal
#include <arpa/inet.h>                       // for htonl, ntohs
#include <boost/test/included/unit_test.hpp> // for BOOST_CHECK, BOOST_REQUIRE
#include <chrono>                            // for milliseconds
#include <csignal>                           // for signal, SIGTERM, SIG_IGN
#include <cstdint>                           // for uint8_t, uint16_t, uint32_t, uint64_t
#include <cstring>                           // for memcpy
#include <fstream>                           // for ifstream
#include <iterator>                          // for istreambuf_iterator
#include <memory>                            // for shared_ptr
#include <netinet/in.h>                      // for sockaddr_in, INADDR_LOOPBACK
#include <string>                            // for string
#include <sys/socket.h>                      // for socket, bind, listen, accept, recv
#include <sys/time.h>                        // for timeval
#include <thread>                            // for sleep_for
#include <unistd.h>                          // for close
#include <vector>                            // for vector

using kotekan::bufferContainer;
using kotekan::Config;
using json = nlohmann::json;

// No kotekan_logging_fixture: it fails the test on an ERROR logged from another thread, and the
// stage logs one with its FATAL_ERROR and when the receiver closes the connection.

// FATAL_ERROR raises SIGTERM (exit_kotekan) before it throws.
struct ignore_sigterm {
    ignore_sigterm() {
        std::signal(SIGTERM, SIG_IGN);
    }
};
BOOST_GLOBAL_FIXTURE(ignore_sigterm);

// 2 beams, subbands [1, 3) and 6 samples per frame; testdata/sengine_network_send_golden.cpp
// uses the same values.
static constexpr int num_beams = 2;
static constexpr int subband_begin = 1;
static constexpr int num_subbands = 2;
static constexpr int samples_per_frame = 6;
static constexpr int row_bytes = 2688;
static constexpr int frame_size = samples_per_frame * num_beams * num_subbands * row_bytes;
static constexpr int packets_per_frame = samples_per_frame / 3 * num_beams * num_subbands;
static constexpr int header_bytes = 64;
static constexpr int packet_bytes = header_bytes + 3 * row_bytes;
static constexpr int64_t seq_per_frb_time_sample = 320;

// Telescope with a fixed time0 and CHARTS' FPGA sample, 8192 / 2457.6 MHz
static void configure_telescope() {
    json cfg;
    add_test_telescope_config(cfg);
    cfg["num_polarizations"] = 1;
    cfg["telescope"]["sampling_rate_MHz"] = 2457.6;
    cfg["telescope"]["fft_length"] = 8192;
    cfg["gps_time"]["frame0_nano"] = 1772483060000000000;
    Config config;
    config.update_config(cfg);
    kotekan::configUpdater::instance().apply_config(config);
    Telescope::instance(config);
}

struct telescope_fixture {
    telescope_fixture() {
        configure_telescope();
    }
};
BOOST_GLOBAL_FIXTURE(telescope_fixture);

static int listen_localhost(uint16_t& port) {
    const int fd = socket(AF_INET, SOCK_STREAM, 0);
    BOOST_REQUIRE(fd >= 0);
    sockaddr_in addr = {};
    addr.sin_family = AF_INET;
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    BOOST_REQUIRE(bind(fd, (sockaddr*)&addr, sizeof(addr)) == 0);
    socklen_t len = sizeof(addr);
    BOOST_REQUIRE(getsockname(fd, (sockaddr*)&addr, &len) == 0);
    port = ntohs(addr.sin_port);
    BOOST_REQUIRE(listen(fd, 1) == 0);
    return fd;
}

// Accepts a connection whose reads time out after 5 s.
static int accept_connection(int listener) {
    const int fd = accept(listener, nullptr, nullptr);
    BOOST_REQUIRE(fd >= 0);
    timeval timeout = {5, 0};
    setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &timeout, sizeof(timeout));
    return fd;
}

static std::vector<uint8_t> recv_bytes(int fd, size_t n) {
    std::vector<uint8_t> out(n);
    size_t got = 0;
    while (got < n) {
        const ssize_t r = recv(fd, out.data() + got, n - got, 0);
        BOOST_REQUIRE_MESSAGE(r > 0, "connection closed or timed out");
        got += r;
    }
    return out;
}

template<typename T>
static T read_le(const uint8_t* p) {
    T v;
    std::memcpy(&v, p, sizeof(T));
    return v;
}

static json sender_config(const std::string& name, uint16_t port) {
    json cfg;
    cfg["type"] = "config";
    cfg["log_level"] = "WARN";
    cfg["cpu_affinity"] = std::vector<int>{0};
    cfg[name] = {{"kotekan_stage", "sengineNetworkSend"},
                 {"in_buf", "sengine_buf"},
                 {"server_ip", "127.0.0.1"},
                 {"server_port", port},
                 {"num_beams", num_beams},
                 {"subband_range", {subband_begin, subband_begin + num_subbands}},
                 {"node_id", 1},
                 {"samples_per_frame", samples_per_frame},
                 {"seq_per_frb_time_sample", seq_per_frb_time_sample},
                 {"reconnect_time", 1}};
    return cfg;
}

static std::shared_ptr<metadataPool> chord_pool() {
    return metadataPool::create(8, sizeof(chordMetadata), "sengine_pool", "chordMetadata");
}

// Byte j of the row of sample t, beam b and subband s of frame `index`
static uint8_t row_byte(int index, int t, int b, int s, int j) {
    return uint8_t(31 * t + 17 * b + 7 * s + j + 5 * index);
}

static std::vector<uint8_t> frame_contents(int index, int nsamp = samples_per_frame) {
    std::vector<uint8_t> frame(nsamp * num_beams * num_subbands * row_bytes);
    uint8_t* p = frame.data();
    for (int t = 0; t < nsamp; ++t)
        for (int b = 0; b < num_beams; ++b)
            for (int s = 0; s < num_subbands; ++s)
                for (int j = 0; j < row_bytes; ++j)
                    *p++ = row_byte(index, t, b, s, j);
    return frame;
}

static void produce(Buffer& buf, int frame_id, int64_t sample, int index,
                    int nsamp = samples_per_frame) {
    uint8_t* frame = buf.wait_for_empty_frame("test", frame_id);
    BOOST_REQUIRE(frame != nullptr);
    buf.allocate_new_metadata_object(frame_id);
    const int64_t fpga_seq_num = sample * seq_per_frb_time_sample;
    const auto meta = buf.get_metadata(frame_id);
    if (const auto chord = std::dynamic_pointer_cast<chordMetadata>(meta))
        chord->set_fpga_seq_num(fpga_seq_num);
    else
        std::dynamic_pointer_cast<chartsMetadata>(meta)->set_fpga_seq_num(fpga_seq_num);
    const std::vector<uint8_t> contents = frame_contents(index, nsamp);
    std::memcpy(frame, contents.data(), contents.size());
    buf.mark_frame_full("test", frame_id);
}

static bool metric_has(const std::string& line) {
    return kotekan::prometheus::Metrics::instance().serialize().find(line) != std::string::npos;
}

// A free local port with nothing listening, so connections are refused.
static uint16_t closed_port() {
    uint16_t port = 0;
    close(listen_localhost(port));
    return port;
}

// Checks that the 3 rows of `packet` are rows [t, t + 3) of beam b and subband s of frame `index`.
static void check_payload(const uint8_t* packet, int index, int t, int b, int s) {
    for (int r = 0; r < 3; ++r) {
        const uint8_t* row = packet + header_bytes + r * row_bytes;
        bool same = true;
        for (int j = 0; j < row_bytes; ++j)
            same = same && row[j] == row_byte(index, t + r, b, s, j);
        BOOST_CHECK_MESSAGE(same, "frame " << index << " sample " << t + r << " beam " << b
                                           << " subband " << s);
    }
}

BOOST_AUTO_TEST_CASE(test_matches_sengine_format, *boost::unit_test::timeout(20)) {
    uint16_t port = 0;
    const int listener = listen_localhost(port);

    json cfg = sender_config("send_basic", port);
    cfg["send_basic"]["drop_frames"] = false;
    Config config;
    config.update_config(cfg);

    Buffer buf(4, frame_size, chord_pool(), "sengine_buf", "standard", 0, false, false,
               std::vector<int>{}, true);
    buf.register_producer("test");
    bufferContainer bc;
    bc.add_buffer("sengine_buf", &buf);
    sengineNetworkSend send(config, "/send_basic", bc);
    send.start();

    const int conn = accept_connection(listener);

    // The second frame follows a dropped one, which leaves a gap of samples.
    produce(buf, 0, 3000, 0);
    produce(buf, 1, 3012, 1);

    // The headers match the ones built with s-engine's charts_packet.hpp.
    std::ifstream golden_file(TEST_DATA_DIR "/sengine_network_send_golden.bin", std::ios::binary);
    BOOST_REQUIRE(golden_file);
    const std::vector<uint8_t> golden((std::istreambuf_iterator<char>(golden_file)),
                                      std::istreambuf_iterator<char>());
    BOOST_REQUIRE_EQUAL(golden.size(), 2 * packets_per_frame * header_bytes);

    const std::vector<uint8_t> stream = recv_bytes(conn, 2 * packets_per_frame * packet_bytes);
    int p = 0;
    for (int index = 0; index < 2; ++index)
        for (int t = 0; t < samples_per_frame; t += 3)
            for (int b = 0; b < num_beams; ++b)
                for (int s = 0; s < num_subbands; ++s, ++p) {
                    const uint8_t* packet = stream.data() + p * packet_bytes;
                    BOOST_CHECK_MESSAGE(
                        std::equal(packet, packet + header_bytes, golden.data() + p * header_bytes),
                        "header of packet " << p);
                    check_payload(packet, index, t, b, s);
                }

    // Nothing else was sent.
    uint8_t byte;
    BOOST_CHECK_LT(recv(conn, &byte, 1, MSG_DONTWAIT), 0);

    send.stop();
    buf.send_shutdown_signal();
    send.join();
    close(conn);
    close(listener);
}

BOOST_AUTO_TEST_CASE(test_charts_metadata, *boost::unit_test::timeout(20)) {
    uint16_t port = 0;
    const int listener = listen_localhost(port);

    json cfg = sender_config("send_charts", port);
    cfg["send_charts"]["drop_frames"] = false;
    Config config;
    config.update_config(cfg);

    Buffer buf(4, frame_size,
               metadataPool::create(8, sizeof(chartsMetadata), "charts_pool", "chartsMetadata"),
               "sengine_buf", "standard", 0, false, false, std::vector<int>{}, true);
    buf.register_producer("test");
    bufferContainer bc;
    bc.add_buffer("sengine_buf", &buf);
    sengineNetworkSend send(config, "/send_charts", bc);
    send.start();

    const int conn = accept_connection(listener);
    produce(buf, 0, 4800, 0);

    const std::vector<uint8_t> packet = recv_bytes(conn, packet_bytes);
    BOOST_CHECK_EQUAL(read_le<uint32_t>(packet.data()), 0x43485254);
    BOOST_CHECK_EQUAL(read_le<uint64_t>(packet.data() + 16), 4800);
    BOOST_CHECK_EQUAL(read_le<uint64_t>(packet.data() + 32), 1600);
    check_payload(packet.data(), 0, 0, 0, 0);

    send.stop();
    buf.send_shutdown_signal();
    send.join();
    close(conn);
    close(listener);
}

BOOST_AUTO_TEST_CASE(test_reconnect, *boost::unit_test::timeout(30)) {
    uint16_t port = 0;
    const int listener = listen_localhost(port);

    json cfg = sender_config("send_reconnect", port);
    cfg["send_reconnect"]["drop_frames"] = false;
    Config config;
    config.update_config(cfg);

    Buffer buf(4, frame_size, chord_pool(), "sengine_buf", "standard", 0, false, false,
               std::vector<int>{}, true);
    buf.register_producer("test");
    bufferContainer bc;
    bc.add_buffer("sengine_buf", &buf);
    sengineNetworkSend send(config, "/send_reconnect", bc);
    send.start();

    int conn = accept_connection(listener);
    produce(buf, 0, 0, 0);
    recv_bytes(conn, packets_per_frame * packet_bytes);
    close(conn);

    // Sends to the closed connection fail within a few frames; the stage then reconnects.
    int64_t sample = 0;
    int frame_id = 1;
    int index = 1;
    timeval no_wait = {0, 200000};
    setsockopt(listener, SOL_SOCKET, SO_RCVTIMEO, &no_wait, sizeof(no_wait));
    for (conn = -1; conn < 0; ++index, frame_id = (frame_id + 1) % 4) {
        sample += samples_per_frame;
        produce(buf, frame_id, sample, index);
        conn = accept(listener, nullptr, nullptr);
    }
    timeval timeout = {5, 0};
    setsockopt(conn, SOL_SOCKET, SO_RCVTIMEO, &timeout, sizeof(timeout));

    // The new connection starts at a packet boundary with a later frame, sent whole.
    const std::vector<uint8_t> stream = recv_bytes(conn, packets_per_frame * packet_bytes);
    const uint64_t first_sample = read_le<uint64_t>(stream.data() + 16);
    BOOST_REQUIRE_GT(first_sample, 0);
    BOOST_REQUIRE_EQUAL(first_sample % samples_per_frame, 0);
    // Frame `index` was produced with sample = index * samples_per_frame.
    const int resent = first_sample / samples_per_frame;
    int p = 0;
    for (int t = 0; t < samples_per_frame; t += 3)
        for (int b = 0; b < num_beams; ++b)
            for (int s = 0; s < num_subbands; ++s, ++p) {
                const uint8_t* packet = stream.data() + p * packet_bytes;
                BOOST_CHECK_EQUAL(read_le<uint32_t>(packet), 0x43485254);
                BOOST_CHECK_EQUAL(read_le<uint64_t>(packet + 16), first_sample + t);
                check_payload(packet, resent, t, b, s);
            }

    send.stop();
    buf.send_shutdown_signal();
    send.join();
    close(conn);
    close(listener);
}

BOOST_AUTO_TEST_CASE(test_bad_config, *boost::unit_test::timeout(10)) {
    Buffer buf(4, frame_size + 1, chord_pool(), "sengine_buf", "standard", 0, false, false,
               std::vector<int>{}, true);
    bufferContainer bc;
    bc.add_buffer("sengine_buf", &buf);

    Config config;
    config.update_config(sender_config("send_bad_size", 11024));
    BOOST_CHECK_THROW(sengineNetworkSend(config, "/send_bad_size", bc), FatalError);
    BOOST_CHECK_EQUAL(kotekan::kotekanLogging::get_error_message(),
                      "Buffer sengine_buf has frames of 64513 bytes, but 6 samples, 2 beams and 2 "
                      "subbands need 64512");

    Buffer good_buf(4, frame_size, chord_pool(), "good_buf", "standard", 0, false, false,
                    std::vector<int>{}, true);
    bufferContainer good_bc;
    good_bc.add_buffer("sengine_buf", &good_buf);
    json cfg = sender_config("send_bad_samples", 11024);
    cfg["send_bad_samples"]["samples_per_frame"] = 4;
    config.update_config(cfg);
    BOOST_CHECK_THROW(sengineNetworkSend(config, "/send_bad_samples", good_bc), FatalError);
    BOOST_CHECK_EQUAL(kotekan::kotekanLogging::get_error_message(),
                      "samples_per_frame must be a positive multiple of 3, got 4");

    cfg = sender_config("send_bad_subbands", 11024);
    cfg["send_bad_subbands"]["subband_range"] = {3, 5};
    config.update_config(cfg);
    BOOST_CHECK_THROW(sengineNetworkSend(config, "/send_bad_subbands", good_bc), FatalError);
    BOOST_CHECK_EQUAL(kotekan::kotekanLogging::get_error_message(),
                      "subband_range must be [begin, end) with 0 <= begin < end <= 4");

    // s-engine treats beam_id >= 512 as a corrupt packet.
    cfg = sender_config("send_bad_beams", 11024);
    cfg["send_bad_beams"]["num_beams"] = 513;
    config.update_config(cfg);
    BOOST_CHECK_THROW(sengineNetworkSend(config, "/send_bad_beams", good_bc), FatalError);
    BOOST_CHECK_EQUAL(kotekan::kotekanLogging::get_error_message(),
                      "num_beams must be between 1 and 512, got 513");
}

BOOST_AUTO_TEST_CASE(test_no_gps_time, *boost::unit_test::timeout(10)) {
    // Without a GPS time the Telescope's time0 is kotekan's start time.
    json tel_cfg;
    add_test_telescope_config(tel_cfg);
    tel_cfg["num_polarizations"] = 1;
    Config tel_config;
    tel_config.update_config(tel_cfg);
    kotekan::configUpdater::instance().apply_config(tel_config);
    Telescope::instance(tel_config);

    Buffer buf(4, frame_size, chord_pool(), "sengine_buf", "standard", 0, false, false,
               std::vector<int>{}, true);
    bufferContainer bc;
    bc.add_buffer("sengine_buf", &buf);
    Config config;
    config.update_config(sender_config("send_no_gps", 11024));
    BOOST_CHECK_THROW(sengineNetworkSend(config, "/send_no_gps", bc), FatalError);
    BOOST_CHECK_EQUAL(
        kotekan::kotekanLogging::get_error_message(),
        "The Telescope has no GPS time, so timestamp_ns would be wrong: configure one");

    // The other tests use the telescope with a GPS time.
    configure_telescope();
}

BOOST_AUTO_TEST_CASE(test_drop_while_disconnected, *boost::unit_test::timeout(20)) {
    // With the default drop_frames, frames are released while there is no connection.
    Config config;
    config.update_config(sender_config("send_drop", closed_port()));

    Buffer buf(4, frame_size, chord_pool(), "sengine_buf", "standard", 0, false, false,
               std::vector<int>{}, true);
    buf.register_producer("test");
    bufferContainer bc;
    bc.add_buffer("sengine_buf", &buf);
    sengineNetworkSend send(config, "/send_drop", bc);
    send.start();

    // More frames than the buffer holds: the producer only gets through if the stage drops them.
    for (int i = 0; i < 6; ++i)
        produce(buf, i % 4, i * samples_per_frame, i);
    for (int wait_ms = 0; wait_ms < 5000 && buf.get_num_full_frames() > 0; wait_ms += 10)
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    BOOST_CHECK_EQUAL(buf.get_num_full_frames(), 0);
    BOOST_CHECK(metric_has(
        "kotekan_sengine_network_send_dropped_frame_count{stage_name=\"/send_drop\"} 6"));

    send.stop();
    buf.send_shutdown_signal();
    send.join();
}

BOOST_AUTO_TEST_CASE(test_many_packets_per_frame, *boost::unit_test::timeout(20)) {
    // 264 packets per frame: more than one sendmsg batch (IOV_MAX / 4 = 256 packets).
    constexpr int nsamp = 198;
    constexpr int packets = nsamp / 3 * num_beams * num_subbands;
    uint16_t port = 0;
    const int listener = listen_localhost(port);

    json cfg = sender_config("send_many", port);
    cfg["send_many"]["drop_frames"] = false;
    cfg["send_many"]["samples_per_frame"] = nsamp;
    Config config;
    config.update_config(cfg);

    Buffer buf(2, nsamp * num_beams * num_subbands * row_bytes, chord_pool(), "sengine_buf",
               "standard", 0, false, false, std::vector<int>{}, true);
    buf.register_producer("test");
    bufferContainer bc;
    bc.add_buffer("sengine_buf", &buf);
    sengineNetworkSend send(config, "/send_many", bc);
    send.start();

    const int conn = accept_connection(listener);
    produce(buf, 0, 600, 3, nsamp);

    const std::vector<uint8_t> stream = recv_bytes(conn, packets * packet_bytes);
    int p = 0;
    for (int t = 0; t < nsamp; t += 3)
        for (int b = 0; b < num_beams; ++b)
            for (int s = 0; s < num_subbands; ++s, ++p) {
                const uint8_t* packet = stream.data() + p * packet_bytes;
                BOOST_CHECK_EQUAL(read_le<uint32_t>(packet), 0x43485254);
                BOOST_CHECK_EQUAL(read_le<uint64_t>(packet + 16), 600 + t);
                BOOST_CHECK_EQUAL(read_le<uint16_t>(packet + 6), b);
                BOOST_CHECK_EQUAL(packet[9], subband_begin + s);
                check_payload(packet, 3, t, b, s);
            }
    uint8_t byte;
    BOOST_CHECK_LT(recv(conn, &byte, 1, MSG_DONTWAIT), 0);

    send.stop();
    buf.send_shutdown_signal();
    send.join();
    close(conn);
    close(listener);
}

BOOST_AUTO_TEST_CASE(test_overlapping_frames, *boost::unit_test::timeout(10)) {
    uint16_t port = 0;
    const int listener = listen_localhost(port);

    json cfg = sender_config("send_overlap", port);
    cfg["send_overlap"]["drop_frames"] = false;
    Config config;
    config.update_config(cfg);

    Buffer buf(4, frame_size, chord_pool(), "sengine_buf", "standard", 0, false, false,
               std::vector<int>{}, true);
    buf.register_producer("test");
    bufferContainer bc;
    bc.add_buffer("sengine_buf", &buf);
    sengineNetworkSend send(config, "/send_overlap", bc);
    send.start();

    const int conn = accept_connection(listener);
    produce(buf, 0, 3000, 0);
    produce(buf, 1, 3003, 1);

    // The first frame is sent, then the stage closes the connection.
    recv_bytes(conn, packets_per_frame * packet_bytes);
    uint8_t byte;
    BOOST_CHECK_EQUAL(recv(conn, &byte, 1, 0), 0);

    // The stage thread ends with the FATAL_ERROR.
    send.stop();
    buf.send_shutdown_signal();
    send.join();
    BOOST_CHECK(get_exit_code() == ReturnCode::FATAL_ERROR);
    BOOST_CHECK_EQUAL(kotekan::kotekanLogging::get_error_message(),
                      "Frame sengine_buf[1]: sample_idx 3003 overlaps the previous frame, which "
                      "ends at 3006");
    close(conn);
    close(listener);
}

BOOST_AUTO_TEST_CASE(test_stop_while_connecting, *boost::unit_test::timeout(30)) {
    // An address that does not answer: connect() must give up after send_timeout, so the stage
    // stops well within its join_timeout instead of after the kernel's ~2 minutes of SYN retries.
    json cfg = sender_config("send_blackhole", 4000);
    cfg["send_blackhole"]["server_ip"] = "10.255.255.1";
    cfg["send_blackhole"]["send_timeout"] = 1;
    Config config;
    config.update_config(cfg);

    Buffer buf(4, frame_size, chord_pool(), "sengine_buf", "standard", 0, false, false,
               std::vector<int>{}, true);
    bufferContainer bc;
    bc.add_buffer("sengine_buf", &buf);
    sengineNetworkSend send(config, "/send_blackhole", bc);
    send.start();
    std::this_thread::sleep_for(std::chrono::milliseconds(300));

    const auto start = std::chrono::steady_clock::now();
    send.stop();
    buf.send_shutdown_signal();
    send.join();
    const std::chrono::duration<double> stop_time = std::chrono::steady_clock::now() - start;
    BOOST_CHECK_LT(stop_time.count(), 5.0);
}

BOOST_AUTO_TEST_CASE(test_slow_consumer_does_not_cause_drops, *boost::unit_test::timeout(20)) {
    // Another consumer of the buffer holds every frame. The buffer fills up, but this stage is not
    // behind, so it sends every frame instead of dropping them.
    uint16_t port = 0;
    const int listener = listen_localhost(port);
    Config config;
    config.update_config(sender_config("send_shared", port));

    Buffer buf(4, frame_size, chord_pool(), "sengine_buf", "standard", 0, false, false,
               std::vector<int>{}, true);
    buf.register_producer("test");
    buf.register_consumer("slow");
    bufferContainer bc;
    bc.add_buffer("sengine_buf", &buf);
    sengineNetworkSend send(config, "/send_shared", bc);
    send.start();

    const int conn = accept_connection(listener);
    for (int i = 0; i < 4; ++i) {
        produce(buf, i, i * samples_per_frame, i);
        const std::vector<uint8_t> stream = recv_bytes(conn, packets_per_frame * packet_bytes);
        BOOST_CHECK_EQUAL(read_le<uint64_t>(stream.data() + 16), i * samples_per_frame);
        check_payload(stream.data(), i, 0, 0, 0);
    }

    send.stop();
    buf.send_shutdown_signal();
    send.join();
    close(conn);
    close(listener);
}
