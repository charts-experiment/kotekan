#include "cudaBeamUpchannelizeCommand.hpp"

#include "cudaUtils.hpp"
#include "gpuCommand.hpp"
#include "kotekanLogging.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <memory>
#include <tuple>

using kotekan::bufferContainer;
using kotekan::Config;
using kotekan::cudaBeamUpchannelizeCommand;

REGISTER_CUDA_COMMAND(cudaBeamUpchannelizeCommand);

namespace kotekan {

cudaBeamUpchannelizeCommand::cudaBeamUpchannelizeCommand(Config& config,
                                                         const std::string& unique_name,
                                                         bufferContainer& host_buffers,
                                                         cudaDeviceInterface& device, int inst) :
    cudaCommand(config, unique_name, host_buffers, device, inst, no_cuda_command_state,
                "cudaBeamUpchannelizeCommand") {

    _cfg.n_freq = static_cast<std::size_t>(
        std::max(1, config.get_default<int>(unique_name, "num_local_freq", 336)));
    _cfg.n_time = static_cast<std::size_t>(
        std::max(1, config.get_default<int>(unique_name, "samples_per_data_set", 15360)));
    _cfg.max_beams_stride =
        static_cast<std::size_t>(std::max(1, config.get_default<int>(unique_name, "max_beams", 1)));
    _cfg.num_beams = static_cast<std::size_t>(std::max(
        1, config.get_default<int>(unique_name, "num_beams",
                                   static_cast<int>(_cfg.max_beams_stride))));
    _cfg.num_beams = std::min(_cfg.num_beams, _cfg.max_beams_stride);
    _cfg.n_pol =
        static_cast<std::size_t>(std::max(1, config.get_default<int>(unique_name, "num_pols", 1)));
    _cfg.upchan_factor = static_cast<std::size_t>(
        config.get_default<int>(unique_name, "upchan_factor", 16));
    if (_cfg.upchan_factor != 16) {
        FATAL_ERROR("cudaBeamUpchannelizeCommand: upchan_factor must be 16 (got {:d})",
                    _cfg.upchan_factor);
    }
    if (_cfg.n_time % _cfg.upchan_factor != 0) {
        FATAL_ERROR("cudaBeamUpchannelizeCommand: samples_per_data_set ({:d}) must be a multiple "
                    "of upchan_factor ({:d})",
                    _cfg.n_time, _cfg.upchan_factor);
    }

    const std::string win_str =
        config.get_default<std::string>(unique_name, "window_type", "hann");
    const std::string in_fmt_str =
        config.get_default<std::string>(unique_name, "input_format", "complex64");
    const std::string fb_fmt_str =
        config.get_default<std::string>(unique_name, "filterbank_format", "float16");
    try {
        _cfg.window_type = parse_beam_upchan_window(win_str);
        _cfg.input_format = parse_output_format(in_fmt_str);
        _cfg.filterbank_format = parse_beam_upchan_filterbank_format(fb_fmt_str);
    } catch (const std::exception& e) {
        FATAL_ERROR("cudaBeamUpchannelizeCommand: {:s}", e.what());
    }
    _cfg.input_scale = config.get_default<float>(unique_name, "input_scale",
                                                 default_output_scale(_cfg.input_format));
    if (!std::isfinite(_cfg.input_scale) || _cfg.input_scale <= 0.0f) {
        FATAL_ERROR("cudaBeamUpchannelizeCommand: input_scale must be finite and > 0 (got {:g})",
                    _cfg.input_scale);
    }
    _cfg.invert_fine_freq_order =
        config.get_default<bool>(unique_name, "invert_fine_freq_order", false);
    _cfg.filterbank_presum_blocks = static_cast<std::size_t>(
        std::max(1, config.get_default<int>(unique_name, "filterbank_presum_blocks", 20)));
    _cfg.rfi_chunk_size = static_cast<std::size_t>(
        std::max(1, config.get_default<int>(unique_name, "rfi_chunk_size", 256)));

    _gpu_mem_formed_beams =
        config.get_default<std::string>(unique_name, "gpu_mem_formed_beams", "formed_beams");
    _gpu_mem_upchan_filterbank =
        config.get_default<std::string>(unique_name, "gpu_mem_upchan_filterbank", "");
    const std::string default_upchan_beams =
        _gpu_mem_upchan_filterbank.empty() ? "upchan_beams" : "";
    _gpu_mem_upchan_beams = config.get_default<std::string>(unique_name, "gpu_mem_upchan_beams",
                                                            default_upchan_beams);
    _gpu_mem_upchan_power =
        config.get_default<std::string>(unique_name, "gpu_mem_upchan_power", "");
    _gpu_mem_rfi_mask = config.get_default<std::string>(unique_name, "gpu_mem_rfi_mask", "");

    const bool want_complex = !_gpu_mem_upchan_beams.empty() || !_gpu_mem_upchan_power.empty();
    const bool want_filterbank = !_gpu_mem_upchan_filterbank.empty();
    if (!want_complex && !want_filterbank) {
        FATAL_ERROR("cudaBeamUpchannelizeCommand: at least one of gpu_mem_upchan_beams, "
                    "gpu_mem_upchan_power, or gpu_mem_upchan_filterbank must be set");
    }
    if (want_complex && _cfg.input_format != DirectOutputFormat::COMPLEX64) {
        FATAL_ERROR("cudaBeamUpchannelizeCommand: gpu_mem_upchan_beams/gpu_mem_upchan_power "
                    "require input_format='complex64' (got '{:s}')",
                    output_format_to_string(_cfg.input_format));
    }
    if (want_filterbank) {
        const std::size_t n_blocks = _cfg.n_time / _cfg.upchan_factor;
        if (n_blocks % _cfg.filterbank_presum_blocks != 0) {
            FATAL_ERROR("cudaBeamUpchannelizeCommand: n_time/16 ({:d}) must be divisible by "
                        "filterbank_presum_blocks ({:d})",
                        n_blocks, _cfg.filterbank_presum_blocks);
        }
    }

    set_command_type(gpuCommandType::KERNEL);
    set_name("cudaBeamUpchannelizeCommand");

    gpu_buffers_used.push_back(std::make_tuple(_gpu_mem_formed_beams, true, false, true));
    if (!_gpu_mem_rfi_mask.empty()) {
        gpu_buffers_used.push_back(std::make_tuple(_gpu_mem_rfi_mask, true, false, false));
    }
    if (!_gpu_mem_upchan_beams.empty()) {
        gpu_buffers_used.push_back(std::make_tuple(_gpu_mem_upchan_beams, false, true, true));
        device.register_gpu_memory_name(_gpu_mem_upchan_beams);
    }
    if (!_gpu_mem_upchan_power.empty()) {
        gpu_buffers_used.push_back(std::make_tuple(_gpu_mem_upchan_power, false, true, true));
        device.register_gpu_memory_name(_gpu_mem_upchan_power);
    }
    if (want_filterbank) {
        gpu_buffers_used.push_back(std::make_tuple(_gpu_mem_upchan_filterbank, false, true, true));
        device.register_gpu_memory_name(_gpu_mem_upchan_filterbank);
    }
}

cudaEvent_t cudaBeamUpchannelizeCommand::execute(cudaPipelineState&,
                                                 const std::vector<cudaEvent_t>& pre_events) {
    pre_execute();

    const std::size_t in_elems = _cfg.n_time * _cfg.n_freq * _cfg.max_beams_stride * _cfg.n_pol;
    const std::size_t in_bytes = in_elems * output_format_sample_bytes(_cfg.input_format);

    void* formed_mem =
        device.get_gpu_memory_array(_gpu_mem_formed_beams, gpu_frame_id, _gpu_buffer_depth, in_bytes);
    if (!formed_mem) {
        return record_end_event();
    }

    float2* upchan_ptr = nullptr;
    if (!_gpu_mem_upchan_beams.empty()) {
        const std::size_t out_bytes = in_elems * sizeof(float2);
        void* upchan_mem = device.get_gpu_memory_array(_gpu_mem_upchan_beams, gpu_frame_id,
                                                       _gpu_buffer_depth, out_bytes);
        upchan_ptr = static_cast<float2*>(upchan_mem);
    }

    float* power_ptr = nullptr;
    if (!_gpu_mem_upchan_power.empty()) {
        const std::size_t power_bytes =
            _cfg.num_beams * _cfg.n_freq * _cfg.upchan_factor * sizeof(float);
        void* power_mem = device.get_gpu_memory_array(_gpu_mem_upchan_power, gpu_frame_id,
                                                      _gpu_buffer_depth, power_bytes);
        power_ptr = static_cast<float*>(power_mem);
    }

    void* fb_ptr = nullptr;
    if (!_gpu_mem_upchan_filterbank.empty()) {
        const std::size_t n_bins =
            (_cfg.n_time / _cfg.upchan_factor) / _cfg.filterbank_presum_blocks;
        const std::size_t fb_bytes = n_bins * (_cfg.n_freq * _cfg.upchan_factor)
                                     * _cfg.max_beams_stride
                                     * beam_upchan_filterbank_sample_bytes(_cfg.filterbank_format);
        fb_ptr = device.get_gpu_memory_array(_gpu_mem_upchan_filterbank, gpu_frame_id,
                                             _gpu_buffer_depth, fb_bytes);
    }

    const std::uint8_t* rfi_mask_ptr = nullptr;
    if (!_gpu_mem_rfi_mask.empty()) {
        const std::size_t n_chunks = (_cfg.n_time + _cfg.rfi_chunk_size - 1) / _cfg.rfi_chunk_size;
        const std::size_t mask_bytes = n_chunks * _cfg.n_freq * sizeof(std::uint8_t);
        void* mask_mem = device.get_gpu_memory_array(_gpu_mem_rfi_mask, gpu_frame_id,
                                                     _gpu_buffer_depth, mask_bytes);
        rfi_mask_ptr = static_cast<const std::uint8_t*>(mask_mem);
    }

    std::shared_ptr<metadataObject> meta =
        device.get_gpu_memory_array_metadata(_gpu_mem_formed_beams, gpu_frame_id);
    if (meta) {
        if (upchan_ptr) {
            device.claim_gpu_memory_array_metadata(_gpu_mem_upchan_beams, gpu_frame_id, meta);
        }
        if (power_ptr) {
            device.claim_gpu_memory_array_metadata(_gpu_mem_upchan_power, gpu_frame_id, meta);
        }
        if (fb_ptr) {
            device.claim_gpu_memory_array_metadata(_gpu_mem_upchan_filterbank, gpu_frame_id, meta);
        }
    }

    if (pre_events[cuda_stream_id]) {
        CHECK_CUDA_ERROR(
            cudaStreamWaitEvent(device.getStream(cuda_stream_id), pre_events[cuda_stream_id], 0));
    }

    record_start_event();
    cudaStream_t stream = device.getStream(cuda_stream_id);
    if (upchan_ptr || power_ptr) {
        launch_beam_upchannelize_16pt(static_cast<const float2*>(formed_mem), upchan_ptr, power_ptr,
                                      _cfg, stream);
    }
    if (fb_ptr) {
        launch_beam_upchannelize_filterbank_16pt(formed_mem, fb_ptr, _cfg, stream, rfi_mask_ptr);
    }
    return record_end_event();
}

} // namespace kotekan
