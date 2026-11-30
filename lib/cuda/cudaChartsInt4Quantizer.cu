#include "cudaChartsInt4Quantizer.hpp"

#include <stdexcept>
#include <string>

namespace beamformer {
namespace {

constexpr unsigned int kWindows = static_cast<unsigned int>(int4_max_windows); // 48
constexpr unsigned int kSort = 64; // bitonic network size, padded with +inf
constexpr unsigned int kThreads = int4_tile_beams * int4_tile_channels;       // 512
static_assert(kWindows <= kSort && kWindows % 16 == 0, "window count layout");

// Every float32 operation uses an explicit round-to-nearest intrinsic so that nvcc never
// contracts it into an FMA: the test reference (numpy float32) rounds every operation.
__device__ __forceinline__ void order_pair(float& lo, float& hi) {
    const float a = lo, b = hi;
    lo = fminf(a, b);
    hi = fmaxf(a, b);
}

// Ascending bitonic sort of 64 values held in registers (indices are compile-time).
__device__ __forceinline__ void bitonic_sort64(float (&v)[kSort]) {
#pragma unroll
    for (unsigned int k = 2; k <= kSort; k <<= 1) {
#pragma unroll
        for (unsigned int j = k >> 1; j > 0; j >>= 1) {
#pragma unroll
            for (unsigned int i = 0; i < kSort; ++i) {
                const unsigned int l = i ^ j;
                if (l > i) {
                    if ((i & k) == 0)
                        order_pair(v[i], v[l]);
                    else
                        order_pair(v[l], v[i]);
                }
            }
        }
    }
}

// Percentile p of the n smallest (sorted) values: Hyndman-Fan type 8 position
// h = clamp(p (n + 1/3) - 2/3, 0, n - 1), linear interpolation a + frac (b - a).
__device__ __forceinline__ float sorted_percentile(const float (&v)[kSort], unsigned int n,
                                                   float p) {
    const float third = 1.0F / 3.0F;      // float32(1/3), as the reference
    const float two_thirds = 2.0F / 3.0F; // float32(2/3)
    const float nm1 = static_cast<float>(n - 1);
    float h = __fsub_rn(__fmul_rn(p, __fadd_rn(static_cast<float>(n), third)), two_thirds);
    h = fminf(fmaxf(h, 0.0F), nm1);
    const float lo_f = floorf(h);
    const unsigned int lo = static_cast<unsigned int>(lo_f);
    const unsigned int hi = min(lo + 1, n - 1);
    const float frac = __fsub_rn(h, lo_f);
    float a = 0.0F, b = 0.0F;
#pragma unroll
    for (unsigned int i = 0; i < kSort; ++i) {
        if (i == lo)
            a = v[i];
        if (i == hi)
            b = v[i];
    }
    return __fadd_rn(a, __fmul_rn(frac, __fsub_rn(b, a)));
}

__device__ __forceinline__ std::uint32_t code_nibble(const std::uint32_t (&packed)[kWindows / 8],
                                                     unsigned int w) {
    std::uint32_t word = 0;
#pragma unroll
    for (unsigned int i = 0; i < kWindows / 8; ++i)
        if ((w >> 3) == i)
            word = packed[i];
    return (word >> (4 * (w & 7))) & 0xFU;
}

// One thread per (channel g, beam b) series; block = 32 beams x 16 channels, which lie in one
// coarse channel (one exposure value per window).
template<Int4Center Center>
__global__ void __launch_bounds__(kThreads, 1)
    int4_quantizer_kernel(const float* __restrict__ intensity,
                          const std::uint8_t* __restrict__ exposure,
                          const std::uint8_t* __restrict__ channel_flags,
                          float* __restrict__ centers, float* __restrict__ spreads,
                          std::uint32_t* __restrict__ counters, const Int4QuantizerConfig cfg,
                          const unsigned int n_time, const unsigned int n_freq,
                          const unsigned int n_beams, std::uint8_t* __restrict__ sengine,
                          std::uint8_t* __restrict__ ring, const unsigned long long ring_slots,
                          const unsigned long long first_sample) {
    __shared__ std::uint8_t levels[kWindows][int4_tile_channels][int4_tile_beams];
    __shared__ unsigned long long window_valid;

    const unsigned int lane = threadIdx.x;
    const unsigned int ty = threadIdx.y;
    const unsigned int b = blockIdx.x * int4_tile_beams + lane;
    const unsigned int g0 = blockIdx.y * int4_tile_channels;
    const unsigned int g = g0 + ty;

    if (lane == 0 && ty == 0) {
        const unsigned int n_coarse = n_freq / 32;
        const unsigned int coarse = g0 / 32;
        unsigned long long bits = 0;
        for (unsigned int w = 0; w < n_time; ++w)
            if (exposure[w * n_coarse + coarse] == int4_full_exposure)
                bits |= 1ULL << w;
        window_valid = bits;
    }
    __syncthreads();
    const unsigned long long valid_windows = window_valid;

    const std::size_t series = static_cast<std::size_t>(g) * n_beams + b;
    float m = centers[series];
    float s = spreads[series];
    const std::uint32_t count_word = counters[series];
    unsigned int n_upd = count_word & int4_count_max;
    unsigned int stale = count_word >> 16;

    float x[kSort];
    unsigned long long ok = 0;
#pragma unroll
    for (unsigned int w = 0; w < kSort; ++w) {
        x[w] = 0.0F;
        if (w < kWindows && w < n_time) {
            x[w] = intensity[(static_cast<std::size_t>(w) * n_freq + g) * n_beams + b];
            if (((valid_windows >> w) & 1ULL) && isfinite(x[w]))
                ok |= 1ULL << w;
        }
    }

    // ---- codes, with the statistics of the previous frames
    // Degenerate: not finite, s <= 0, s <= 1e-6 |m| or 2 / s not finite (denormal s).
    const float inv_raw = __fdiv_rn(2.0F, s);
    const bool good = isfinite(m) && isfinite(s) && s > 0.0F && s > __fmul_rn(1e-6F, fabsf(m))
                      && isfinite(inv_raw);
    const bool emit = good && n_upd >= cfg.warmup_frames && channel_flags[g] == 0;
    const float inv = good ? inv_raw : 0.0F;
    std::uint32_t packed[kWindows / 8];
#pragma unroll
    for (unsigned int i = 0; i < kWindows / 8; ++i)
        packed[i] = 0;
#pragma unroll
    for (unsigned int w = 0; w < kWindows; ++w) {
        int q = int4_masked_code;
        if (emit && ((ok >> w) & 1ULL)) {
            const float y = rintf(__fmul_rn(__fsub_rn(x[w], m), inv));
            q = static_cast<int>(fminf(fmaxf(y, -7.0F), 7.0F));
        }
        packed[w / 8] |= (static_cast<std::uint32_t>(q) & 0xFU) << (4 * (w % 8));
        if (w < n_time)
            levels[w][ty][lane] = (q == int4_masked_code) ? 15 : static_cast<std::uint8_t>(q + 7);
    }

    // ---- statistics update with this frame
    const bool first = n_upd == 0;
    const float threshold = __fmul_rn(cfg.clip_sigma, s);
    unsigned long long accepted = 0;
#pragma unroll
    for (unsigned int w = 0; w < kWindows; ++w)
        if (((ok >> w) & 1ULL) && (first || fabsf(__fsub_rn(x[w], m)) <= threshold))
            accepted |= 1ULL << w;
    const unsigned int n_acc = __popcll(accepted);
    const unsigned int n_valid = __popcll(ok);

    if (n_acc >= cfg.min_update_samples) {
        float c, d;
        if constexpr (Center == Int4Center::clipped_mean) {
            float acc = 0.0F;
#pragma unroll
            for (unsigned int w = 0; w < kWindows; ++w)
                if (w < n_time)
                    acc = __fadd_rn(acc, ((accepted >> w) & 1ULL) ? x[w] : 0.0F);
            const float mean = __fdiv_rn(acc, static_cast<float>(n_acc));
            float ss = 0.0F;
#pragma unroll
            for (unsigned int w = 0; w < kWindows; ++w)
                if (w < n_time) {
                    const float dev = ((accepted >> w) & 1ULL) ? __fsub_rn(x[w], mean) : 0.0F;
                    ss = __fadd_rn(ss, __fmul_rn(dev, dev));
                }
            c = mean;
            d = __fsqrt_rn(__fdiv_rn(ss, __fsub_rn(static_cast<float>(n_acc), 1.0F)));
        } else {
#pragma unroll
            for (unsigned int w = 0; w < kSort; ++w)
                if (!(w < kWindows && ((accepted >> w) & 1ULL)))
                    x[w] = __int_as_float(0x7f800000); // +inf: sorts after the accepted
            bitonic_sort64(x);
            const float p16 = sorted_percentile(x, n_acc, 0.16F);
            const float p50 = sorted_percentile(x, n_acc, 0.5F);
            const float p84 = sorted_percentile(x, n_acc, 0.84F);
            c = p50;
            d = __fmul_rn(0.5F, __fsub_rn(p84, p16));
        }
        if (first) {
            m = c;
            s = d;
            n_upd = 1;
        } else {
            const float alpha = (n_upd + 1 < cfg.window_frames)
                                    ? __fdiv_rn(1.0F, static_cast<float>(n_upd + 1))
                                    : __fdiv_rn(1.0F, static_cast<float>(cfg.window_frames));
            m = __fadd_rn(m, __fmul_rn(alpha, __fsub_rn(c, m)));
            s = __fadd_rn(s, __fmul_rn(alpha, __fsub_rn(d, s)));
            n_upd = min(n_upd + 1, int4_count_max);
        }
        stale = 0;
    } else if (!first && n_valid >= cfg.min_update_samples) {
        stale = min(stale + 1, int4_count_max);
        if (stale >= cfg.window_frames) { // the level moved away: restart (warm-up again)
            m = 0.0F;
            s = 0.0F;
            n_upd = 0;
            stale = 0;
        }
    }
    centers[series] = m;
    spreads[series] = s;
    counters[series] = n_upd | (stale << 16);

    // ---- pirate ring: sample w of this frame is global FRB sample first_sample + w
    if (ring) {
        // pirate_slot_bytes / pirate_part_a_bytes (host helpers): 132 B F and 4 B F.
        const std::size_t beam_channels = static_cast<std::size_t>(n_beams) * n_freq;
        const std::size_t slot_bytes = 132 * beam_channels;
        const std::size_t row = 4 * beam_channels + 128 * (static_cast<std::size_t>(b) * n_freq + g);
        if (first_sample % 16 == 0 && n_time % 16 == 0) {
            // Aligned frames (production: seq multiple of 15360): 16 samples = 8 bytes, never
            // across a minichunk boundary.
#pragma unroll
            for (unsigned int i = 0; i < kWindows / 16; ++i)
                if (16 * i < n_time) {
                    const unsigned long long sample = first_sample + 16 * i;
                    std::uint8_t* dst = ring
                                        + ((sample / int4_minichunk_samples) % ring_slots)
                                              * slot_bytes
                                        + row + (sample % int4_minichunk_samples) / 2;
                    *reinterpret_cast<unsigned long long*>(dst) =
                        static_cast<unsigned long long>(packed[2 * i])
                        | (static_cast<unsigned long long>(packed[2 * i + 1]) << 32);
                }
        } else {
            for (unsigned int w = 0; w < n_time;) {
                const unsigned long long sample = first_sample + w;
                const unsigned int pos = sample % int4_minichunk_samples;
                std::uint8_t* dst = ring
                                    + ((sample / int4_minichunk_samples) % ring_slots) * slot_bytes
                                    + row + pos / 2;
                if ((pos & 1) == 0 && w + 1 < n_time) {
                    *dst = static_cast<std::uint8_t>(code_nibble(packed, w)
                                                     | (code_nibble(packed, w + 1) << 4));
                    w += 2;
                } else if ((pos & 1) == 0) { // last sample of the frame: low nibble only
                    *dst = static_cast<std::uint8_t>((*dst & 0xF0U) | code_nibble(packed, w));
                    w += 1;
                } else { // first sample at an odd position: high nibble only
                    *dst = static_cast<std::uint8_t>((*dst & 0x0FU) | (code_nibble(packed, w) << 4));
                    w += 1;
                }
            }
        }
    }

    // ---- s-engine rows: [T][B][F/2], local channel g at pos = F - 1 - g, even pos low nibble
    if (sengine) {
        __syncthreads();
        const unsigned int tid = ty * int4_tile_beams + lane;
        const std::size_t row_bytes = n_freq / 2;
        const unsigned int pos_start = n_freq - int4_tile_channels - g0; // multiple of 16
        for (unsigned int i = tid; i < n_time * int4_tile_beams; i += kThreads) {
            const unsigned int w = i / int4_tile_beams;
            const unsigned int bl = i % int4_tile_beams;
            unsigned long long word = 0;
#pragma unroll
            for (unsigned int j = 0; j < 8; ++j) {
                const unsigned long long lo = levels[w][15 - 2 * j][bl];
                const unsigned long long hi = levels[w][14 - 2 * j][bl];
                word |= (lo | (hi << 4)) << (8 * j);
            }
            const std::size_t row_start =
                (static_cast<std::size_t>(w) * n_beams + blockIdx.x * int4_tile_beams + bl)
                * row_bytes;
            *reinterpret_cast<unsigned long long*>(sengine + row_start + pos_start / 2) = word;
        }
    }
}

void check_launch(cudaError_t err, const char* what) {
    if (err != cudaSuccess)
        throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(err));
}

} // namespace

void launch_int4_quantizer(cudaStream_t stream, const float* intensity,
                           const std::uint8_t* exposure, const std::uint8_t* channel_flags,
                           Int4SeriesStats stats, const Int4QuantizerConfig& config,
                           std::size_t n_time, std::size_t n_freq, std::size_t n_beams,
                           std::uint8_t* sengine_rows, PirateRingView ring) {
    if (!intensity || !exposure || !channel_flags || !stats.center || !stats.spread
        || !stats.counters)
        throw std::invalid_argument("int4 quantizer: missing input, flags or statistics");
    if (n_time < 1 || n_time > int4_max_windows || n_freq == 0 || n_freq % 32 != 0
        || n_beams == 0 || n_beams % int4_tile_beams != 0)
        throw std::invalid_argument("int4 quantizer: need 1 <= T <= 48, F % 32 == 0, B % 32 == 0");
    if (config.window_frames < 1 || config.warmup_frames < 1 || config.min_update_samples < 2
        || !(config.clip_sigma > 0.0F) || !std::isfinite(config.clip_sigma))
        throw std::invalid_argument("int4 quantizer: invalid configuration");
    if (ring.base && (ring.slots < 1 || ring.first_sample < 0))
        throw std::invalid_argument("int4 quantizer: invalid pirate ring");
    if (!sengine_rows && !ring.base)
        throw std::invalid_argument("int4 quantizer: no output");

    const dim3 block(int4_tile_beams, int4_tile_channels);
    const dim3 grid(static_cast<unsigned int>(n_beams / int4_tile_beams),
                    static_cast<unsigned int>(n_freq / int4_tile_channels));
    const auto args = [&](auto kernel) {
        kernel<<<grid, block, 0, stream>>>(
            intensity, exposure, channel_flags, stats.center, stats.spread, stats.counters,
            config, static_cast<unsigned int>(n_time), static_cast<unsigned int>(n_freq),
            static_cast<unsigned int>(n_beams), sengine_rows, ring.base,
            static_cast<unsigned long long>(ring.base ? ring.slots : 1),
            static_cast<unsigned long long>(ring.base ? ring.first_sample : 0));
    };
    if (config.center == Int4Center::median)
        args(int4_quantizer_kernel<Int4Center::median>);
    else
        args(int4_quantizer_kernel<Int4Center::clipped_mean>);
    check_launch(cudaGetLastError(), "int4_quantizer_kernel launch");
}

} // namespace beamformer
