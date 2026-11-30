#ifndef CUDA_CHARTS_INT4_QUANTIZER_HPP
#define CUDA_CHARTS_INT4_QUANTIZER_HPP

// int4 FRB quantizer of the CHARTS beamformer (PIRATE_INT4_OUTPUT_PLAN.md WP10 and WP14).
//
// Runs after the beamformer on the fp32 intensity [T][F][B] (beam fastest) of one shard and
// writes, from the same codes, the pirate minichunk ring (int4 [B][F][256] per slot, preceded
// by Part A) and the per-frame s-engine rows (uint8 [T][B][F/2], channels descending). The
// rule, including every float32 operation and its order, is the one of the test reference
// test_charts/sim/int4_quantizer.py; the GPU test compares the two bit for bit.
//
// Per (channel g, beam b) series the kernel keeps a centre m, a spread s and two 16-bit
// counters (updates, consecutive rejected frames) and updates them after quantizing the
// frame (causal). Codes: q = clamp(rint((x - m) * (2 / s)), -7, 7); -8 for invalid samples
// (exposure != 10 or non-finite), statically flagged channels, series not yet warm and
// degenerate statistics (m or s not finite, s <= 0, s <= 1e-6 |m|, or 2 / s not finite).

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace beamformer {

inline constexpr std::size_t int4_max_windows = 48;          // T at T_raw = 15360
inline constexpr std::int64_t int4_seq_per_sample = 320;     // U * K raw ticks per FRB sample
inline constexpr std::size_t int4_minichunk_samples = 256;   // pirate minichunk
inline constexpr std::int64_t int4_minichunk_seq = 256 * 320;
inline constexpr std::int64_t int4_first_minichunk_seq = 2048 * 320; // pirate chunk alignment
inline constexpr int int4_masked_code = -8;
inline constexpr unsigned int int4_full_exposure = 10;        // K: a valid FRB sample
inline constexpr unsigned int int4_tile_beams = 32;
inline constexpr unsigned int int4_tile_channels = 16;
inline constexpr std::size_t int4_full_band_channels = 21504; // both shards
inline constexpr unsigned int int4_count_max = 0xFFFF;

enum class Int4Center : int { median = 0, clipped_mean = 1 };

inline const char* int4_center_name(Int4Center c) {
    return c == Int4Center::median ? "median" : "clipped_mean";
}

struct Int4QuantizerConfig {
    Int4Center center = Int4Center::median;
    unsigned int window_frames = 20;      // tau of the exponential update, raw frames
    float clip_sigma = 4.0F;              // k: samples beyond m +- k s are not used
    unsigned int warmup_frames = 20;      // updates before a series emits data codes
    unsigned int min_update_samples = 16; // accepted samples needed to update in a frame
};

// Persistent per-shard statistics, each [F][B] with b fastest.
struct Int4SeriesStats {
    float* center = nullptr;
    float* spread = nullptr;
    std::uint32_t* counters = nullptr; // bits 0-15: updates (saturating); 16-31: stale frames
};

// Pirate minichunk ring of one shard: `slots` slots of 132 * B * F bytes, each float16 Part A
// [B][F][2] then int4 Part B [B][F][128 bytes]. Minichunk m lives in slot m % slots.
struct PirateRingView {
    std::uint8_t* base = nullptr;
    std::size_t slots = 0;
    std::int64_t first_sample = 0; // global FRB sample of window 0 = seq / 320
};

constexpr std::size_t pirate_part_a_bytes(std::size_t n_beams, std::size_t n_freq) {
    return 4 * n_beams * n_freq;
}
constexpr std::size_t pirate_part_b_bytes(std::size_t n_beams, std::size_t n_freq) {
    return 128 * n_beams * n_freq;
}
constexpr std::size_t pirate_slot_bytes(std::size_t n_beams, std::size_t n_freq) {
    return pirate_part_a_bytes(n_beams, n_freq) + pirate_part_b_bytes(n_beams, n_freq);
}

// Minichunks per pirate chunk of 2048 samples: the first emitted minichunk has m % 8 == 0.
inline constexpr std::int64_t pirate_align_minichunks =
    int4_first_minichunk_seq / int4_minichunk_seq;

// One D2H piece of a pirateNetworkSend host frame of beams [b0, b1) taken from a ring slot of
// n_beams beams: Part A of those beams to offset 0, then Part B of the same beams (beam is the
// slowest index in both parts, so each piece is contiguous).
struct PirateCopyPiece {
    std::size_t host_offset, slot_offset, bytes;
};
inline std::array<PirateCopyPiece, 2> pirate_host_copy(std::size_t n_beams, std::size_t n_freq,
                                                       std::size_t b0, std::size_t b1) {
    const std::size_t nb = b1 - b0;
    return {{{0, 4 * b0 * n_freq, 4 * nb * n_freq},
             {4 * nb * n_freq, pirate_part_a_bytes(n_beams, n_freq) + 128 * b0 * n_freq,
              128 * nb * n_freq}}};
}
constexpr std::size_t sengine_frame_bytes(std::size_t n_time, std::size_t n_beams,
                                          std::size_t n_freq) {
    return n_time * n_beams * n_freq / 2;
}

// Launch the quantizer on `stream`. exposure is [T][F/32]; channel_flags [F] (1 = flagged).
// sengine_rows (or nullptr) receives [T][B][F/2]; ring.base (or nullptr) the pirate codes of
// this frame. Requires 1 <= T <= 48, F % 32 == 0, B % 32 == 0.
void launch_int4_quantizer(cudaStream_t stream, const float* intensity,
                           const std::uint8_t* exposure, const std::uint8_t* channel_flags,
                           Int4SeriesStats stats, const Int4QuantizerConfig& config,
                           std::size_t n_time, std::size_t n_freq, std::size_t n_beams,
                           std::uint8_t* sengine_rows, PirateRingView ring);

// ------------------------------------------------------------------- host-side helpers

// Global static channel mask: .npy of bool ('|b1') or uint8 ('|u1') values 0/1, C order,
// shape (21504,), indexed by the global fine channel g = 10752 * shard + 32 f + u
// (1 = flagged). Returns 0/1 bytes.
inline std::vector<std::uint8_t> parse_static_mask_npy(const std::vector<char>& bytes) {
    auto fail = [](const std::string& why) {
        throw std::invalid_argument("int4_static_mask_file .npy: " + why);
    };
    static const char magic[] = "\x93NUMPY";
    if (bytes.size() < 10 || std::memcmp(bytes.data(), magic, 6) != 0)
        fail("missing \\x93NUMPY magic");
    const auto major = static_cast<unsigned char>(bytes[6]);
    std::size_t header_len = 0, header_start = 0;
    if (major == 1) {
        header_len = static_cast<unsigned char>(bytes[8])
                     | (static_cast<std::size_t>(static_cast<unsigned char>(bytes[9])) << 8);
        header_start = 10;
    } else if (major == 2 || major == 3) {
        if (bytes.size() < 12)
            fail("truncated header");
        for (int i = 0; i < 4; ++i)
            header_len |= static_cast<std::size_t>(static_cast<unsigned char>(bytes[8 + i]))
                          << (8 * i);
        header_start = 12;
    } else {
        fail("unsupported format version " + std::to_string(major));
    }
    if (bytes.size() < header_start + header_len)
        fail("truncated header");
    std::string header(bytes.data() + header_start, header_len);
    std::string compact;
    for (const char c : header)
        if (c != ' ')
            compact += c;
    const bool is_bool = compact.find("'descr':'|b1'") != std::string::npos;
    const bool is_u8 = compact.find("'descr':'|u1'") != std::string::npos;
    if (!is_bool && !is_u8)
        fail("dtype must be bool ('|b1') or uint8 ('|u1')");
    if (compact.find("'fortran_order':False") == std::string::npos)
        fail("must be C order");
    if (compact.find("'shape':(" + std::to_string(int4_full_band_channels) + ",)")
        == std::string::npos)
        fail("shape must be (" + std::to_string(int4_full_band_channels) + ",)");
    const std::size_t payload = header_start + header_len;
    if (bytes.size() - payload != int4_full_band_channels)
        fail("payload must hold exactly 21504 bytes");
    std::vector<std::uint8_t> mask(int4_full_band_channels);
    std::memcpy(mask.data(), bytes.data() + payload, mask.size());
    for (const auto v : mask)
        if (v > 1)
            fail("values must be 0 or 1");
    return mask;
}

// c = sqrt(N / N_good) over the whole band: pirate assumes unit variance in every channel.
inline double int4_scale_correction_of(const std::vector<std::uint8_t>& global_mask) {
    if (global_mask.empty())
        return 1.0;
    std::size_t flagged = 0;
    for (const auto v : global_mask)
        flagged += v;
    if (flagged >= global_mask.size())
        throw std::invalid_argument("int4_static_mask_file flags every channel");
    return std::sqrt(static_cast<double>(global_mask.size())
                     / static_cast<double>(global_mask.size() - flagged));
}

// Part A [B][F][2] float16 (scale, offset): (fp16(fp32(0.5 c)), 0) for good channels and
// (0.5, 0) for flagged ones; constant in time, so written once into every ring slot.
inline std::vector<__half> pirate_part_a(std::size_t n_beams,
                                         const std::vector<std::uint8_t>& local_flags,
                                         double scale_correction) {
    const std::size_t n_freq = local_flags.size();
    const __half good = __float2half_rn(static_cast<float>(0.5 * scale_correction));
    const __half flagged = __float2half_rn(0.5F);
    const __half zero = __float2half_rn(0.0F);
    std::vector<__half> a(2 * n_beams * n_freq);
    for (std::size_t b = 0; b < n_beams; ++b)
        for (std::size_t g = 0; g < n_freq; ++g) {
            a[2 * (b * n_freq + g)] = local_flags[g] ? flagged : good;
            a[2 * (b * n_freq + g) + 1] = zero;
        }
    return a;
}

} // namespace beamformer

#endif
