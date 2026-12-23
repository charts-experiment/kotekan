#ifndef CUDA_CHARTS_REFERENCE_UPCHANNELIZER_HPP
#define CUDA_CHARTS_REFERENCE_UPCHANNELIZER_HPP

// GPU reference of the CHARTS U = 32 upchannelizer, for validation only (never in a
// production configuration). It evaluates the defining equation directly, per output:
//
//   Y[m, f*32 + u, e] = G[u] * sum_{s=0}^{127} h_s * x[32m - 96 + s, f, e]
//                                * exp(+2 pi i (u - 15.5) s / 32)
//   h_s = cos^2(pi s') * sinc(4 s') / 32,   s' = (2s - 127) / 256   (CHORD upchan.jl)
//
// with x = low nibble + i * high nibble = i * conj(x_raw) (both signed -8..7); the positive
// exponent puts fine bin u in ascending RF order f_c + (u - 15.5)/32 * 300 kHz. Samples before
// the frame are taken from the previous frame of the same shard (zero at startup and after a
// sequence jump), in float64, stored as two float32 planes Re and Im
// [T_raw/32][n_coarse*32][n_element].
// No FFT, no fp16, no shared memory. It deliberately shares no code or constants with
// cudaChartsUpchannelizer.{hpp,cu}: an error in production must not be reproduced here.

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace charts_reference {

inline constexpr std::size_t ref_upchan_factor = 32;   // U
inline constexpr std::size_t ref_prototype_taps = 128; // M * U, M = 4
inline constexpr std::size_t ref_history_samples = 96; // (M - 1) * U
inline constexpr std::size_t ref_coarse_channels = 336;

// 32 real gains G[u], passed by value to the kernel.
struct ReferenceGain {
    float g[ref_upchan_factor];
};

// km[s][u] = h_s * exp(+2 pi i (u - 15.5) s / 32), float64, 128 x 32 double2 (64 KiB).
void launch_reference_analysis_table(cudaStream_t stream, double2* table);

// raw: [raw_n_time][n_coarse][n_element] packed int4 bytes.
// history: [96][n_coarse][n_element] bytes, the last 96 raw rows of the previous frame;
//          ignored (zeros) when history_valid is false.
// out_real, out_imag: [raw_n_time/32][n_coarse*32][n_element] float32.
void launch_reference_upchannelizer(cudaStream_t stream, const std::uint8_t* raw,
                                    const std::uint8_t* history, bool history_valid,
                                    const double2* table, const ReferenceGain& gain,
                                    float* out_real, float* out_imag, std::size_t raw_n_time,
                                    std::size_t n_coarse, std::size_t n_element);

} // namespace charts_reference

#endif // CUDA_CHARTS_REFERENCE_UPCHANNELIZER_HPP
