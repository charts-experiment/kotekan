/**
 * @file
 * @brief Sends quantized FRB beams to the s-engine FRB search over TCP
 *  - sengineNetworkSend : public kotekan::Stage
 */
#ifndef SENGINE_NETWORK_SEND_HPP
#define SENGINE_NETWORK_SEND_HPP

#include "Config.hpp"            // for Config
#include "Stage.hpp"             // for Stage
#include "buffer.hpp"            // for Buffer
#include "bufferContainer.hpp"   // for bufferContainer
#include "prometheusMetrics.hpp" // for Counter

#include <atomic>             // for atomic
#include <condition_variable> // for condition_variable
#include <cstddef>            // for ptrdiff_t
#include <cstdint>            // for int64_t, uint32_t, uint8_t
#include <mutex>              // for mutex
#include <netinet/in.h>       // for sockaddr_in
#include <string>             // for string
#include <sys/uio.h>          // for iovec
#include <vector>             // for vector

/**
 * @class sengineNetworkSend
 * @brief Sends quantized FRB beams to the s-engine FRB search in its CHRT packet format,
 *        version 2.
 *
 * s-engine's ingest (github.com/charts-experiment/s-engine, `docs/tcp_ingestion.md`,
 * `ingest/include/charts_packet.hpp`) receives one persistent TCP connection per sender, carrying
 * packets back to back. Each packet holds 3 time samples of one beam and one subband, the 5376
 * fine channels of a quarter of the band:
 *  - a 64-byte header: magic `0x43485254` ("CHRT"), version 2, `beam_id`, `node_id`,
 *    `subband_idx`, `payload_bytes` (8064), `first_channel`, `sample_idx` of the first sample,
 *    `timestamp_ns` (UNIX time of the first sample), `sequence_num`, `flags` (bit 0, valid, always
 *    set), `nbits` (4), `nsamp` (3) and 18 zero bytes;
 *  - 3 rows of 2688 bytes, one per sample.
 * Everything is little-endian. s-engine assembles the four subbands of each sample from all its
 * senders.
 *
 * Each frame holds `samples_per_frame` consecutive time samples of all `num_beams` beams and the
 * subbands in `subband_range`, already in s-engine's conventions, as uint8
 * `[samples_per_frame][num_beams][num_subbands][2688]`: each row holds the subband's 5376
 * channels in descending frequency, two per byte with the even channel in the low nibble, as
 * unsigned 4-bit levels (7 is the mean, 2 levels per sigma, 15 marks a masked channel). Subband 0
 * is the top quarter of the band. The packets of a frame are sent in time order, then beam, then
 * subband, and point into the frame without copying.
 *
 * `sample_idx` is the frame's `fpga_seq_num` divided by `seq_per_frb_time_sample`, plus the
 * packet's first sample in the frame. `timestamp_ns` comes from the Telescope, which must have a
 * GPS time. `sequence_num` is
 * `sample_idx / 3`, so it increases by one per packet and jumps over dropped frames. The beam
 * index in the frame is the `beam_id`. Each frame's `sample_idx` must be at least the previous
 * frame's plus `samples_per_frame`; anything else is a FATAL_ERROR. Frames dropped while the
 * connection is down or slow leave a gap, which s-engine fills with the mean level.
 *
 * @par Buffers
 * @buffer in_buf The beams to send.
 *     @buffer_format uint8 rows as above; the frame size must be
 *                    samples_per_frame * num_beams * num_subbands * 2688 bytes.
 *     @buffer_metadata chordMetadata or chartsMetadata, with `fpga_seq_num` set
 *
 * @conf server_ip                String. IP address of the s-engine ingest.
 * @conf server_port              Int, default 4000. TCP port of the s-engine ingest.
 * @conf local_ip                 String, optional. Local address to send from, to choose the
 *                                interface.
 * @conf num_beams                Int. Number of beams in each frame, at most 512.
 * @conf subband_range            Array of 2 Ints. Half-open range of the subbands (0 to 4) held by
 *                                each frame, in frame order.
 * @conf node_id                  Int, default 0. `node_id` of the packets (not used by s-engine).
 * @conf samples_per_frame        Int. Number of time samples in each frame, a multiple of 3.
 * @conf seq_per_frb_time_sample  Int. Number of FPGA samples per time sample.
 * @conf send_timeout             Int, default 20. Seconds before a `send()` times out and the
 *                                connection is closed.
 * @conf reconnect_time           Int, default 5. Seconds between connection attempts.
 * @conf drop_frames              Bool, default true. Drop frames while the connection is down, and
 *                                when this stage is more than `drop_threshold` of the buffer
 *                                behind, instead of blocking.
 * @conf drop_threshold           Float, default 0.6. Fraction of the buffer's frames waiting for
 *                                this stage above which frames are dropped. Other consumers do not
 *                                count.
 *
 * @par Metrics
 * @metric kotekan_sengine_network_send_sent_packet_count
 *         The number of packets sent.
 * @metric kotekan_sengine_network_send_dropped_frame_count
 *         The number of frames dropped because the connection was down or too slow.
 */
class sengineNetworkSend : public kotekan::Stage {
public:
    sengineNetworkSend(kotekan::Config& config, const std::string& unique_name,
                       kotekan::bufferContainer& buffer_container);
    ~sengineNetworkSend();

    void main_thread() override;

    /// Adds the receiver to the pipeline graph
    void add_graph_details(kotekan::PipelineGraph& graph) const override;

    /// Highest number of beams s-engine accepts (its MAX_BEAMS)
    static constexpr std::ptrdiff_t max_beams = 512;
    /// Number of subbands in the band
    static constexpr std::ptrdiff_t num_subbands_in_band = 4;
    /// Number of time samples per packet
    static constexpr std::ptrdiff_t samples_per_packet = 3;
    /// Bytes of one sample of one subband: 5376 channels, two per byte
    static constexpr std::ptrdiff_t row_bytes = 2688;

private:
    /// Sends the packets of the frame `frame`, whose first sample is `fpga_seq_num`; returns false
    /// on a socket error
    bool send_frame(const uint8_t* frame, int64_t fpga_seq_num);
    /// Closes the connection and wakes the connect thread to reconnect
    void close_connection();
    /// Thread that connects to the receiver whenever the connection is down
    void connect_to_server();

    Buffer* in_buf;

    std::string server_ip;
    uint32_t server_port;
    std::string local_ip;

    std::ptrdiff_t num_beams;
    std::ptrdiff_t subband_begin, subband_end;
    uint8_t node_id;
    std::ptrdiff_t samples_per_frame;
    int64_t seq_per_frb_time_sample;

    uint32_t send_timeout;
    uint32_t reconnect_time;
    bool drop_frames;
    float drop_threshold;

    /// Packet headers of one frame, 64 bytes each
    std::vector<uint8_t> headers;
    /// Header and rows of each packet of one frame
    std::vector<iovec> iovs;

    kotekan::prometheus::Counter& sent_counter;
    kotekan::prometheus::Counter& dropped_counter;

    struct sockaddr_in server_addr;
    int socket_fd;
    std::atomic<bool> connected;

    std::mutex connection_state_mutex;
    std::condition_variable connection_state_cv;
};

#endif
