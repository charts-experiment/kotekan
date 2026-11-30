#include "sengineNetworkSend.hpp"

#include "Config.hpp"            // for Config
#include "PipelineGraph.hpp"     // for PipelineGraph, GraphNode
#include "StageFactory.hpp"      // for REGISTER_KOTEKAN_STAGE
#include "Telescope.hpp"         // for Telescope
#include "buffer.hpp"            // for Buffer
#include "bufferContainer.hpp"   // for bufferContainer
#include "chartsMetadata.hpp"    // for chartsMetadata
#include "chordMetadata.hpp"     // for chordMetadata
#include "kotekanLogging.hpp"    // for FATAL_ERROR, ERROR, WARN, INFO, DEBUG
#include "metadata.hpp"          // for metadataObject
#include "prometheusMetrics.hpp" // for Counter, Metrics

#include "fmt.hpp" // for format

#include <algorithm>    // for min
#include <arpa/inet.h>  // for htons, inet_pton
#include <cerrno>       // for errno, EINTR
#include <chrono>       // for seconds
#include <climits>      // for IOV_MAX
#include <cstring>      // for memcpy, strerror
#include <functional>   // for bind
#include <memory>       // for shared_ptr
#include <sys/socket.h> // for sendmsg, connect, bind, setsockopt, socket, MSG_NOSIGNAL
#include <sys/time.h>   // for timeval
#include <thread>       // for thread
#include <unistd.h>     // for close

using kotekan::bufferContainer;
using kotekan::Config;
using kotekan::Stage;
using kotekan::prometheus::Metrics;

REGISTER_KOTEKAN_STAGE(sengineNetworkSend);

// CHRT version 2 packet header, as `ChartsPacketHeader` in s-engine's charts_packet.hpp
#pragma pack(push, 1)
struct chrtHeader {
    uint32_t magic;
    uint16_t version;
    uint16_t beam_id;
    uint8_t node_id;
    uint8_t subband_idx;
    uint16_t payload_bytes;
    uint32_t first_channel;
    uint64_t sample_idx;
    uint64_t timestamp_ns;
    uint64_t sequence_num;
    uint32_t flags;
    uint8_t nbits;
    uint8_t nsamp;
    uint8_t reserved[18];
};
#pragma pack(pop)
static_assert(sizeof(chrtHeader) == 64, "CHRT headers are 64 bytes");

static constexpr uint32_t chrt_magic = 0x43485254;
static constexpr uint16_t chrt_version = 2;
static constexpr uint32_t chrt_flag_valid = 1;
static constexpr uint8_t chrt_nbits = 4;
static constexpr uint32_t channels_per_subband = 2 * sengineNetworkSend::row_bytes;

// Each packet is sent as its header and one row per sample.
static constexpr std::ptrdiff_t iovs_per_packet = 1 + sengineNetworkSend::samples_per_packet;

// Sends all of `iov`, resuming after partial sends. Returns false on a socket error, with errno
// set.
static bool send_all(int fd, iovec* iov, int iovcnt) {
    while (iovcnt > 0) {
        msghdr msg = {};
        msg.msg_iov = iov;
        msg.msg_iovlen = iovcnt;
        const ssize_t n = sendmsg(fd, &msg, MSG_NOSIGNAL);
        if (n < 0) {
            if (errno == EINTR)
                continue;
            return false;
        }
        size_t sent = n;
        while (iovcnt > 0 && sent >= iov->iov_len) {
            sent -= iov->iov_len;
            ++iov;
            --iovcnt;
        }
        if (iovcnt > 0) {
            iov->iov_base = static_cast<uint8_t*>(iov->iov_base) + sent;
            iov->iov_len -= sent;
        }
    }
    return true;
}

// fpga_seq_num of a frame with chordMetadata or chartsMetadata, or -1 if it has none
static int64_t frame_fpga_seq_num(const std::shared_ptr<metadataObject>& meta) {
    if (const auto chord = std::dynamic_pointer_cast<chordMetadata>(meta))
        return chord->has_fpga_seq_num() ? chord->get_fpga_seq_num() : -1;
    if (const auto charts = std::dynamic_pointer_cast<chartsMetadata>(meta))
        return charts->has_fpga_seq_num() ? charts->get_fpga_seq_num() : -1;
    return -1;
}

sengineNetworkSend::sengineNetworkSend(Config& config, const std::string& unique_name,
                                       bufferContainer& buffer_container) :
    Stage(config, unique_name, buffer_container, std::bind(&sengineNetworkSend::main_thread, this)),
    sent_counter(Metrics::instance().add_counter("kotekan_sengine_network_send_sent_packet_count",
                                                 unique_name)),
    dropped_counter(Metrics::instance().add_counter(
        "kotekan_sengine_network_send_dropped_frame_count", unique_name)),
    socket_fd(-1), connected(false) {

    in_buf = get_buffer("in_buf");
    if (!in_buf->metadata_pool)
        FATAL_ERROR("Buffer {:s} has no metadata_pool: the sample_idx of each frame comes from its "
                    "metadata",
                    in_buf->buffer_name);
    in_buf->register_consumer(unique_name);

    server_ip = config.get<std::string>(unique_name, "server_ip");
    server_port = config.get_default<uint32_t>(unique_name, "server_port", 4000);
    local_ip = config.get_default<std::string>(unique_name, "local_ip", "");

    num_beams = config.get<std::ptrdiff_t>(unique_name, "num_beams");
    if (num_beams < 1 || num_beams > max_beams)
        FATAL_ERROR("num_beams must be between 1 and {:d}, got {:d}", max_beams, num_beams);

    const auto subband_range =
        config.get<std::vector<std::ptrdiff_t>>(unique_name, "subband_range");
    if (subband_range.size() != 2 || subband_range[0] < 0 || subband_range[0] >= subband_range[1]
        || subband_range[1] > num_subbands_in_band)
        FATAL_ERROR("subband_range must be [begin, end) with 0 <= begin < end <= {:d}",
                    num_subbands_in_band);
    subband_begin = subband_range[0];
    subband_end = subband_range[1];

    const uint32_t node = config.get_default<uint32_t>(unique_name, "node_id", 0);
    if (node > UINT8_MAX)
        FATAL_ERROR("node_id must be at most {:d}, got {:d}", UINT8_MAX, node);
    node_id = node;

    samples_per_frame = config.get<std::ptrdiff_t>(unique_name, "samples_per_frame");
    if (samples_per_frame < 1 || samples_per_frame % samples_per_packet != 0)
        FATAL_ERROR("samples_per_frame must be a positive multiple of {:d}, got {:d}",
                    samples_per_packet, samples_per_frame);
    seq_per_frb_time_sample = config.get<int64_t>(unique_name, "seq_per_frb_time_sample");
    if (seq_per_frb_time_sample < 1)
        FATAL_ERROR("seq_per_frb_time_sample must be positive, got {:d}", seq_per_frb_time_sample);

    const std::ptrdiff_t num_subbands = subband_end - subband_begin;
    const std::ptrdiff_t frame_size = samples_per_frame * num_beams * num_subbands * row_bytes;
    if (in_buf->frame_size != (size_t)frame_size)
        FATAL_ERROR("Buffer {:s} has frames of {:d} bytes, but {:d} samples, {:d} beams and {:d} "
                    "subbands need {:d}",
                    in_buf->buffer_name, in_buf->frame_size, samples_per_frame, num_beams,
                    num_subbands, frame_size);

    send_timeout = config.get_default<uint32_t>(unique_name, "send_timeout", 20);
    reconnect_time = config.get_default<uint32_t>(unique_name, "reconnect_time", 5);
    drop_frames = config.get_default<bool>(unique_name, "drop_frames", true);
    drop_threshold = config.get_default<float>(unique_name, "drop_threshold", 0.6);

    const std::ptrdiff_t packets_per_frame =
        samples_per_frame / samples_per_packet * num_beams * num_subbands;
    headers.resize(packets_per_frame * sizeof(chrtHeader));
    iovs.resize(packets_per_frame * iovs_per_packet);

    // Without a GPS time, time0 is kotekan's start time and every timestamp_ns is off by the
    // F-engine's uptime.
    if (!Telescope::instance().gps_time_enabled())
        FATAL_ERROR("The Telescope has no GPS time, so timestamp_ns would be wrong: configure one");

    server_addr = {};
    server_addr.sin_family = AF_INET;
    server_addr.sin_port = htons(server_port);
    if (inet_pton(AF_INET, server_ip.c_str(), &server_addr.sin_addr) != 1)
        FATAL_ERROR("server_ip {:s} is not an IPv4 address", server_ip);
}

sengineNetworkSend::~sengineNetworkSend() {}

void sengineNetworkSend::main_thread() {
    int frame_id = 0;
    uint64_t frames_released = 0;
    // First sample after the last frame sent or dropped
    int64_t next_sample = 0;

    std::thread connect_thread(&sengineNetworkSend::connect_to_server, this);

    while (!stop_thread) {
        const uint8_t* frame = in_buf->wait_for_full_frame(unique_name, frame_id);
        if (frame == nullptr)
            break;

        const int64_t fpga_seq_num = frame_fpga_seq_num(in_buf->get_metadata(frame_id));
        std::string error;
        int64_t sample = -1;
        if (fpga_seq_num < 0) {
            error = fmt::format("Frame {:s}[{:d}] has no fpga_seq_num in a chordMetadata or "
                                "chartsMetadata",
                                in_buf->buffer_name, frame_id);
        } else if (fpga_seq_num % seq_per_frb_time_sample != 0) {
            error =
                fmt::format("Frame {:s}[{:d}]: fpga_seq_num {:d} is not a multiple of "
                            "seq_per_frb_time_sample {:d}",
                            in_buf->buffer_name, frame_id, fpga_seq_num, seq_per_frb_time_sample);
        } else {
            sample = fpga_seq_num / seq_per_frb_time_sample;
            if (sample < next_sample)
                error = fmt::format("Frame {:s}[{:d}]: sample_idx {:d} overlaps the previous "
                                    "frame, which ends at {:d}",
                                    in_buf->buffer_name, frame_id, sample, next_sample);
        }
        if (!error.empty()) {
            // FATAL_ERROR throws out of this function, so end the connect thread first.
            stop();
            close_connection();
            connect_thread.join();
            // The connect thread may have connected after the first close.
            close_connection();
            FATAL_ERROR("{:s}", error);
        }

        // This stage's own backlog: other consumers of the buffer must not make it drop frames.
        const float backlog_fraction =
            (float)(in_buf->get_frames_arrived() - frames_released) / in_buf->num_frames;
        if (drop_frames && (backlog_fraction > drop_threshold || !connected)) {
            INFO("Dropping frame {:s}[{:d}] (sample_idx {:d}): {:s}", in_buf->buffer_name, frame_id,
                 sample, connected ? "sending is too slow" : "not connected");
            dropped_counter.inc();
        } else if (connected) {
            if (!send_frame(frame, fpga_seq_num)) {
                ERROR("Failed to send sample_idx {:d} to {:s}:{:d}: {:s}", sample, server_ip,
                      server_port, std::strerror(errno));
                close_connection();
                continue;
            }
            DEBUG("Sent frame {:s}[{:d}] (sample_idx {:d}) to {:s}:{:d}", in_buf->buffer_name,
                  frame_id, sample, server_ip, server_port);
        } else {
            // Without dropping, hold the frame until connected.
            std::unique_lock<std::mutex> lock(connection_state_mutex);
            connection_state_cv.wait_for(lock, std::chrono::seconds(1),
                                         [&]() { return stop_thread || connected; });
            continue;
        }

        next_sample = sample + samples_per_frame;
        in_buf->mark_frame_empty(unique_name, frame_id);
        ++frames_released;
        frame_id = (frame_id + 1) % in_buf->num_frames;
    }

    close_connection();
    connect_thread.join();
    close_connection();
}

bool sengineNetworkSend::send_frame(const uint8_t* frame, const int64_t fpga_seq_num) {
    const Telescope& tel = Telescope::instance();
    const std::ptrdiff_t num_subbands = subband_end - subband_begin;
    const int64_t first_sample = fpga_seq_num / seq_per_frb_time_sample;

    std::ptrdiff_t p = 0;
    for (std::ptrdiff_t t = 0; t < samples_per_frame; t += samples_per_packet) {
        const uint64_t sample_idx = first_sample + t;
        const int64_t timestamp_ns = tel.to_time_ns(fpga_seq_num + t * seq_per_frb_time_sample);
        for (std::ptrdiff_t b = 0; b < num_beams; ++b) {
            for (std::ptrdiff_t s = 0; s < num_subbands; ++s) {
                chrtHeader header = {};
                header.magic = chrt_magic;
                header.version = chrt_version;
                header.beam_id = b;
                header.node_id = node_id;
                header.subband_idx = subband_begin + s;
                header.payload_bytes = samples_per_packet * row_bytes;
                header.first_channel = (subband_begin + s) * channels_per_subband;
                header.sample_idx = sample_idx;
                header.timestamp_ns = timestamp_ns;
                header.sequence_num = sample_idx / samples_per_packet;
                header.flags = chrt_flag_valid;
                header.nbits = chrt_nbits;
                header.nsamp = samples_per_packet;
                uint8_t* const header_bytes = headers.data() + p * sizeof(chrtHeader);
                std::memcpy(header_bytes, &header, sizeof(chrtHeader));

                iovec* const iov = iovs.data() + p * iovs_per_packet;
                iov[0] = {header_bytes, sizeof(chrtHeader)};
                for (std::ptrdiff_t r = 0; r < samples_per_packet; ++r) {
                    const uint8_t* const row =
                        frame + (((t + r) * num_beams + b) * num_subbands + s) * row_bytes;
                    iov[1 + r] = {const_cast<uint8_t*>(row), size_t(row_bytes)};
                }
                ++p;
            }
        }
    }

    // sendmsg takes at most IOV_MAX buffers, so send whole packets in batches.
    const std::ptrdiff_t packets_per_batch = IOV_MAX / iovs_per_packet;
    for (std::ptrdiff_t first = 0; first < p; first += packets_per_batch) {
        const std::ptrdiff_t n = std::min(packets_per_batch, p - first);
        if (!send_all(socket_fd, iovs.data() + first * iovs_per_packet, n * iovs_per_packet))
            return false;
        sent_counter.inc(n);
    }
    return true;
}

void sengineNetworkSend::close_connection() {
    {
        std::unique_lock<std::mutex> lock(connection_state_mutex);
        if (socket_fd >= 0)
            close(socket_fd);
        socket_fd = -1;
        connected = false;
    }
    connection_state_cv.notify_all();
}

void sengineNetworkSend::connect_to_server() {
    while (!stop_thread) {
        DEBUG("Connecting to {:s}:{:d}", server_ip, server_port);

        const int fd = socket(AF_INET, SOCK_STREAM, 0);
        bool ok = fd != -1;
        if (!ok)
            ERROR("Could not create a socket: {:s}", std::strerror(errno));
        // The timeouts also bound connect(), which otherwise blocks for minutes when the
        // receiver host does not answer, longer than the stage's join_timeout.
        if (ok) {
            timeval timeout = {};
            timeout.tv_sec = send_timeout;
            if (setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &timeout, sizeof(timeout)) < 0
                || setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &timeout, sizeof(timeout)) < 0)
                ERROR("Could not set the socket timeouts: {:s}", std::strerror(errno));
        }
        if (ok && !local_ip.empty()) {
            sockaddr_in local_addr = {};
            local_addr.sin_family = AF_INET;
            if (inet_pton(AF_INET, local_ip.c_str(), &local_addr.sin_addr) != 1
                || bind(fd, (sockaddr*)&local_addr, sizeof(local_addr)) == -1) {
                WARN("Could not bind to local_ip {:s}: {:s}", local_ip, std::strerror(errno));
                ok = false;
            }
        }
        if (ok && connect(fd, (sockaddr*)&server_addr, sizeof(server_addr)) == -1) {
            WARN("Could not connect to {:s}:{:d}: {:s}; retrying in {:d} s", server_ip, server_port,
                 std::strerror(errno), reconnect_time);
            ok = false;
        }
        if (!ok) {
            if (fd != -1)
                close(fd);
            std::unique_lock<std::mutex> lock(connection_state_mutex);
            connection_state_cv.wait_for(lock, std::chrono::seconds(reconnect_time),
                                         [&]() { return (bool)stop_thread; });
            continue;
        }

        INFO("Connected to {:s}:{:d}, sending subbands [{:d}, {:d}) of {:s}", server_ip,
             server_port, subband_begin, subband_end, in_buf->buffer_name);
        {
            std::unique_lock<std::mutex> lock(connection_state_mutex);
            socket_fd = fd;
            connected = true;
        }
        connection_state_cv.notify_all();

        std::unique_lock<std::mutex> lock(connection_state_mutex);
        connection_state_cv.wait(lock, [&]() { return !connected || stop_thread; });
    }
}

void sengineNetworkSend::add_graph_details(kotekan::PipelineGraph& graph) const {
    const std::string dest_id = fmt::format("{:s}/destination", get_unique_name());
    graph.add_node(dest_id)
        .add_line(fmt::format(fmt("{:s}:{:d}"), server_ip, server_port))
        .set_category(kotekan::GraphCategory::Endpoint);
    graph.add_edge(get_unique_name(), dest_id);
}
