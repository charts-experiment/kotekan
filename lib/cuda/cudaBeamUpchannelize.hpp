#ifndef CUDA_BEAM_UPCHANNELIZE_HPP
#define CUDA_BEAM_UPCHANNELIZE_HPP

#include "cudaDirectBeamTracker.hpp"

#include <cstddef>
#include <cstdint>
#include <cuda_runtime.h>
#include <string>

namespace kotekan {

enum class BeamUpchanWindowType : int { RECTANGULAR = 0, HANN = 1 };

BeamUpchanWindowType parse_beam_upchan_window(const std::string& name);
const char* beam_upchan_window_to_string(BeamUpchanWindowType w);

enum class BeamUpchanFilterbankFormat : int { FLOAT32 = 0, FLOAT16 = 1 };

BeamUpchanFilterbankFormat parse_beam_upchan_filterbank_format(const std::string& name);
const char* beam_upchan_filterbank_format_to_string(BeamUpchanFilterbankFormat fmt);
std::size_t beam_upchan_filterbank_sample_bytes(BeamUpchanFilterbankFormat fmt);

struct BeamUpchannelizeConfig {
    std::size_t n_time = 15360;
    std::size_t n_freq = 336;
    std::size_t num_beams = 1;
    std::size_t max_beams_stride = 1;
    std::size_t n_pol = 1;
    std::size_t upchan_factor = 16;
    BeamUpchanWindowType window_type = BeamUpchanWindowType::HANN;
    DirectOutputFormat input_format = DirectOutputFormat::COMPLEX64;
    float input_scale = 1.0f;
    bool invert_fine_freq_order = false;
    std::size_t filterbank_presum_blocks = 1;
    BeamUpchanFilterbankFormat filterbank_format = BeamUpchanFilterbankFormat::FLOAT16;
    std::size_t rfi_chunk_size = 256;
};

/**
 * @brief Launch GPU 16-point unitary in-register temporal upchannelizer for formed beam voltages.
 *
 * Converts complex formed beam voltages of shape
 * `[n_time, n_freq, max_beams_stride, n_pol]` into fine spectra of shape
 * `[n_time / 16, n_freq * 16, max_beams_stride, n_pol]` with FFT-shifted frequency ordering
 * (`-BW/2` to `+BW/2` within each coarse channel, or reversed sky-ascending order for CHARTS
 * analysis voltages `i*v` when `invert_fine_freq_order` is true). Optionally accumulates mean
 * fine-channel power `[num_beams, n_freq * 16]` summed across polarizations and averaged over
 * `n_time / 16`.
 */
void launch_beam_upchannelize_16pt(const float2* d_formed_beams, float2* d_upchan_beams,
                                   float* d_upchan_power, const BeamUpchannelizeConfig& cfg,
                                   cudaStream_t stream = nullptr);

/**
 * @brief Launch fused 16-point temporal upchannelizer + time-integrated Stokes-I fine filterbank.
 *
 * Reads formed beam voltages in `cfg.input_format` (`complex64`, `fp16`, `int8x2`, or `int4x2`)
 * of shape `[n_time, n_freq, max_beams_stride, n_pol]`, runs unitary 16-point FFTs in-register,
 * sums Stokes-I power across polarizations, and averages over `cfg.filterbank_presum_blocks`
 * consecutive fine spectra into `d_upchan_filterbank` of shape
 * `[n_time / (16 * filterbank_presum_blocks), n_freq * 16, max_beams_stride]` in
 * `cfg.filterbank_format` (`float16` or `float32`). All-zero 16-sample blocks (dropped packets)
 * and RFI-masked chunks are excluded from the average; bins with zero valid blocks write 0.
 */
void launch_beam_upchannelize_filterbank_16pt(const void* d_formed_beams, void* d_upchan_filterbank,
                                              const BeamUpchannelizeConfig& cfg,
                                              cudaStream_t stream = nullptr,
                                              const std::uint8_t* d_rfi_mask = nullptr);

} // namespace kotekan

#endif // CUDA_BEAM_UPCHANNELIZE_HPP
