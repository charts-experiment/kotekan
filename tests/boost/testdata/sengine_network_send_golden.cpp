// Writes sengine_network_send_golden.bin, the packet headers test_sengineNetworkSend expects from
// the stage.
//
// The headers are built with s-engine's ChartsPacketHeader and checked with its
// validate_charts_packet (github.com/charts-experiment/s-engine, ingest/include/charts_packet.hpp),
// so the test checks the stage against s-engine's own definition of the format:
//
//     g++ -std=c++17 -I <s-engine>/ingest/include sengine_network_send_golden.cpp -o golden
//     ./golden
//
// The frames, beams, subbands, samples and times must match test_sengineNetworkSend.cpp.

#include "charts_packet.hpp"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

static constexpr int num_beams = 2;
static constexpr int subband_begin = 1;
static constexpr int subband_end = 3;
static constexpr int node_id = 1;
static constexpr int samples_per_frame = 6;
static constexpr int64_t seq_per_frb_time_sample = 320;
// CHORDTelescope with gps_time frame0_nano and an FPGA sample of 8192 / 2457.6 MHz, which it
// truncates to 3333 ns.
static constexpr int64_t time0_ns = 1772483060000000000;
static constexpr int64_t dt_ns = 3333;
// First sample of each frame; the second frame follows a dropped one.
static constexpr int64_t frame_samples[2] = {3000, 3012};

int main() {
    std::vector<uint8_t> golden;
    for (const int64_t frame_sample : frame_samples) {
        for (int t = 0; t < samples_per_frame; t += CHARTS_V2_NSAMP) {
            const uint64_t sample_idx = frame_sample + t;
            for (int b = 0; b < num_beams; ++b) {
                for (int s = subband_begin; s < subband_end; ++s) {
                    ChartsPacketHeader hdr = {};
                    hdr.magic = CHARTS_PACKET_MAGIC;
                    hdr.version = CHARTS_PACKET_VERSION_V2;
                    hdr.beam_id = b;
                    hdr.node_id = node_id;
                    hdr.subband_idx = s;
                    hdr.payload_bytes = CHARTS_V2_PAYLOAD_BYTES;
                    hdr.first_channel = s * NCHANS_PER_SB;
                    hdr.sample_idx = sample_idx;
                    hdr.timestamp_ns = time0_ns + sample_idx * seq_per_frb_time_sample * dt_ns;
                    hdr.sequence_num = sample_idx / CHARTS_V2_NSAMP;
                    hdr.flags = CHARTS_FLAG_VALID;
                    hdr.nbits = CHARTS_V2_NBITS;
                    hdr.nsamp = CHARTS_V2_NSAMP;

                    std::vector<uint8_t> packet(CHARTS_V2_PACKET_SZ, 0);
                    std::memcpy(packet.data(), &hdr, sizeof(hdr));
                    ChartsPacketMeta meta;
                    if (!validate_charts_packet(packet.data(), packet.size(), nullptr, nullptr,
                                                &meta)
                        || meta.nbits != 4 || meta.nsamp != 3 || meta.row_bytes != 2688) {
                        std::fprintf(stderr, "s-engine rejects the packet\n");
                        return 1;
                    }
                    golden.insert(golden.end(), packet.begin(), packet.begin() + sizeof(hdr));
                }
            }
        }
    }

    const char* const out = "sengine_network_send_golden.bin";
    FILE* const fh = std::fopen(out, "wb");
    if (!fh || std::fwrite(golden.data(), 1, golden.size(), fh) != golden.size()) {
        std::fprintf(stderr, "could not write %s\n", out);
        return 1;
    }
    std::fclose(fh);
    std::printf("wrote %zu bytes to %s\n", golden.size(), out);
    return 0;
}
