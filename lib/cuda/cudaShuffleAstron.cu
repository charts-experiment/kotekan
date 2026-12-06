#include "cudaShuffleAstron.cuh"

#include "chartsMetadata.hpp"
#include "chordMetadata.hpp"
#include "cudaAntennaMaskCommand.hpp"
#include "cudaDirectBeamTrackerCommand.hpp"
#include "cudaUtils.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <mma.h>
#include <tuple>
#include <vector>

using kotekan::bufferContainer;
using kotekan::Config;

REGISTER_CUDA_COMMAND(cudaShuffleAstron);

cudaShuffleAstron::cudaShuffleAstron(Config& config, const std::string& unique_name,
                                     bufferContainer& host_buffers, cudaDeviceInterface& device,
                                     int inst) :
    cudaCommand(config, unique_name, host_buffers, device, inst, no_cuda_command_state,
                "cudaShuffleRomein", "cudaShuffleRomein.cu") {
    _num_elements = config.get_value(unique_name, "num_elements").get<int>();
    _num_local_freq = config.get_value(unique_name, "num_local_freq").get<int>();
    _samples_per_data_set = config.get_value(unique_name, "samples_per_data_set").get<int>();
    _num_data_sets = config.get_value(unique_name, "num_data_sets").get<int>();
    _block_size = config.get_value(unique_name, "block_size").get<int>();
    _num_blocks = config.get_value(unique_name, "num_blocks").get<int>();
    _buffer_depth = config.get_value(unique_name, "buffer_depth").get<int>();

    _gpu_mem_voltage = config.get_value(unique_name, "gpu_mem_voltage").get<std::string>();
    _gpu_mem_ordered_voltage =
        config.get_value(unique_name, "gpu_mem_ordered_voltage").get<std::string>();
    _gpu_mem_rfi_mask = config.get_default<std::string>(unique_name, "gpu_mem_rfi_mask", "");
    _gpu_mem_valid_counts =
        config.get_default<std::string>(unique_name, "gpu_mem_valid_counts", "");

    _apply_antenna_mask = config.get_default<bool>(unique_name, "apply_antenna_mask", false);
    _apply_rfi_mask =
        config.get_default<bool>(unique_name, "apply_rfi_mask_to_correlator", true);
    _time_chunk_size = static_cast<std::size_t>(
        std::max<int32_t>(16, config.get_default<int32_t>(unique_name, "time_chunk_size", 256)));

    if (_apply_antenna_mask && _num_elements > 0) {
        CHECK_CUDA_ERROR_NON_OO(
            cudaMalloc(&_d_antenna_mask, static_cast<std::size_t>(_num_elements)));
        std::vector<std::uint8_t> init_mask(static_cast<std::size_t>(_num_elements), 1U);
        CHECK_CUDA_ERROR_NON_OO(cudaMemcpy(_d_antenna_mask, init_mask.data(),
                                           init_mask.size(), cudaMemcpyHostToDevice));
    }

    if (!_gpu_mem_rfi_mask.empty()) {
        gpu_buffers_used.push_back(std::make_tuple(_gpu_mem_rfi_mask, true, false, true));
    }
    if (!_gpu_mem_valid_counts.empty()) {
        gpu_buffers_used.push_back(std::make_tuple(_gpu_mem_valid_counts, false, true, true));
        device.register_gpu_memory_name(_gpu_mem_valid_counts);
    }

    set_command_type(gpuCommandType::KERNEL);
}

cudaShuffleAstron::~cudaShuffleAstron() {
    if (_d_antenna_mask) {
        cudaFree(_d_antenna_mask);
        _d_antenna_mask = nullptr;
    }
}

namespace {

template <bool USE_ANT_MASK, bool USE_RFI_MASK, bool CHUNK_DIV_32, bool OFFSET_ENCODED>
__global__ void __launch_bounds__(64, 8)
shuffle_astron_masked_kernel(const std::uint32_t* __restrict__ input,
                             std::uint32_t* __restrict__ output,
                             const std::uint8_t* __restrict__ d_antenna_mask,
                             const std::uint8_t* __restrict__ d_rfi_mask, int ne, int nt, int nf,
                             int chunk_size) {
    // input[nt][nf][ne]
    // output[nf][nt/32][ne][32]
    // block(8, 8): threadIdx.x in 0..7 -> 4 elements/thread (32 elems/block),
    //              threadIdx.y in 0..7 -> 4 time samples/thread (32 times/block)
    const int E = blockIdx.x * 32 + threadIdx.x * 4;
    const int T = blockIdx.y * 32 + threadIdx.y * 4;
    const int F = blockIdx.z;

    if constexpr (USE_RFI_MASK && CHUNK_DIV_32) {
        const int c = (blockIdx.y * 32) / chunk_size;
        if (__ldg(&d_rfi_mask[static_cast<std::size_t>(c) * nf + F]) != 0U) {
            #pragma unroll
            for (int e = 0; e < 4; ++e) {
                const std::size_t out_idx =
                    (((static_cast<std::size_t>(F) * (nt / 32) + blockIdx.y) * ne + (E + e))
                     * 8U)
                    + threadIdx.y;
                output[out_idx] = 0U;
            }
            return;
        }
    }

    std::uint32_t d[4];
    const int ne_words = ne >> 2;
    const int e_word = E >> 2;
    #pragma unroll
    for (int t = 0; t < 4; ++t) {
        if constexpr (USE_RFI_MASK && !CHUNK_DIV_32) {
            const int c = (T + t) / chunk_size;
            if (__ldg(&d_rfi_mask[static_cast<std::size_t>(c) * nf + F]) != 0U) {
                d[t] = 0U;
                continue;
            }
        }
        const std::size_t in_idx =
            (static_cast<std::size_t>(T + t) * nf + F) * ne_words + e_word;
        std::uint32_t val = __ldg(&input[in_idx]);
        if constexpr (OFFSET_ENCODED) {
            // Convert offset-8 nibbles to two's complement signed 4-bit expected by TCCorrelator
            val ^= 0x88888888u;
        }
        d[t] = val;
    }

    std::uint32_t dd[4];
    dd[0] = ((d[0] & 0x000000ffu) >> 0) | ((d[1] & 0x000000ffu) << 8)
            | ((d[2] & 0x000000ffu) << 16) | ((d[3] & 0x000000ffu) << 24);
    dd[1] = ((d[0] & 0x0000ff00u) >> 8) | ((d[1] & 0x0000ff00u) << 0)
            | ((d[2] & 0x0000ff00u) << 8) | ((d[3] & 0x0000ff00u) << 16);
    dd[2] = ((d[0] & 0x00ff0000u) >> 16) | ((d[1] & 0x00ff0000u) >> 8)
            | ((d[2] & 0x00ff0000u) >> 0) | ((d[3] & 0x00ff0000u) << 8);
    dd[3] = ((d[0] & 0xff000000u) >> 24) | ((d[1] & 0xff000000u) >> 16)
            | ((d[2] & 0xff000000u) >> 8) | ((d[3] & 0xff000000u) << 0);

    if constexpr (USE_ANT_MASK) {
        const std::uint32_t m0 = (d_antenna_mask[E + 0] != 0U) ? 0xFFFFFFFFu : 0U;
        const std::uint32_t m1 = (d_antenna_mask[E + 1] != 0U) ? 0xFFFFFFFFu : 0U;
        const std::uint32_t m2 = (d_antenna_mask[E + 2] != 0U) ? 0xFFFFFFFFu : 0U;
        const std::uint32_t m3 = (d_antenna_mask[E + 3] != 0U) ? 0xFFFFFFFFu : 0U;
        const std::uint32_t masks[4] = {m0, m1, m2, m3};
        #pragma unroll
        for (int e = 0; e < 4; ++e) {
            const std::uint32_t swapped =
                ((dd[e] & 0xf0f0f0f0u) >> 4) | ((dd[e] & 0x0f0f0f0fu) << 4);
            const std::size_t out_idx =
                (((static_cast<std::size_t>(F) * (nt / 32) + blockIdx.y) * ne + (E + e)) * 8U)
                + threadIdx.y;
            output[out_idx] = swapped & masks[e];
        }
    } else {
        #pragma unroll
        for (int e = 0; e < 4; ++e) {
            dd[e] = ((dd[e] & 0xf0f0f0f0u) >> 4) | ((dd[e] & 0x0f0f0f0fu) << 4);
            const std::size_t out_idx =
                (((static_cast<std::size_t>(F) * (nt / 32) + blockIdx.y) * ne + (E + e)) * 8U)
                + threadIdx.y;
            output[out_idx] = dd[e];
        }
    }
}

__global__ void compute_correlator_valid_counts_kernel(const std::uint8_t* __restrict__ d_rfi_mask,
                                                       std::uint32_t* __restrict__ d_valid_counts,
                                                       std::size_t n_time, std::size_t n_freq,
                                                       std::size_t chunk_size,
                                                       std::size_t n_chunks) {
    const std::size_t f = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (f >= n_freq)
        return;

    if (d_rfi_mask == nullptr || chunk_size == 0 || n_chunks == 0) {
        d_valid_counts[f] = static_cast<std::uint32_t>(n_time);
        return;
    }

    std::uint32_t valid = 0U;
    for (std::size_t c = 0; c < n_chunks; ++c) {
        if (d_rfi_mask[c * n_freq + f] == 0U) {
            const std::size_t c_start = c * chunk_size;
            const std::size_t c_end =
                (c_start + chunk_size < n_time) ? (c_start + chunk_size) : n_time;
            if (c_end > c_start) {
                valid += static_cast<std::uint32_t>(c_end - c_start);
            }
        }
    }
    d_valid_counts[f] = valid;
}

} // namespace

cudaEvent_t cudaShuffleAstron::execute(cudaPipelineState& pipestate,
                                       const std::vector<cudaEvent_t>& pre_events) {
    pre_execute();

    const std::size_t input_frame_len =
        static_cast<std::size_t>(_num_elements) * _num_local_freq * _samples_per_data_set;
    void* input_memory = device.get_gpu_memory_array(_gpu_mem_voltage, pipestate.gpu_frame_id,
                                                     _gpu_buffer_depth, input_frame_len);
    void* output_memory = device.get_gpu_memory(_gpu_mem_ordered_voltage, input_frame_len);

    if (pre_events[cuda_stream_id]) {
        CHECK_CUDA_ERROR(
            cudaStreamWaitEvent(device.getStream(cuda_stream_id), pre_events[cuda_stream_id], 0));
    }
    record_start_event();

    cudaStream_t stream = device.getStream(cuda_stream_id);

    bool is_offset_encoded = false;
    auto meta = device.get_gpu_memory_array_metadata(_gpu_mem_voltage, pipestate.gpu_frame_id);
    if (auto c_meta = std::dynamic_pointer_cast<chartsMetadata>(meta)) {
        if (c_meta->type == kotekan::int4x2_swapped_withoffset) {
            is_offset_encoded = true;
        }
    } else if (auto ch_meta = std::dynamic_pointer_cast<chordMetadata>(meta)) {
        if (ch_meta->type == kotekan::int4x2_swapped_withoffset) {
            is_offset_encoded = true;
        }
    }

    if (_apply_antenna_mask && _d_antenna_mask != nullptr) {
        const auto mask_cfg = kotekan::cudaAntennaMaskCommand::get_config();
        const auto tracker_cfg = kotekan::cudaDirectBeamTrackerCommand::get_shared_config();
        const std::uint64_t combined_gen =
            mask_cfg.mask_generation ^ (tracker_cfg.mask_generation << 16);
        if (!_mask_uploaded || _applied_mask_generation != combined_gen) {
            const auto ant_mask = kotekan::cudaAntennaMaskCommand::get_current_mask();
            const auto tracker_mask =
                kotekan::cudaDirectBeamTrackerCommand::get_shared_antenna_mask();
            _h_antenna_mask.assign(static_cast<std::size_t>(_num_elements), 1U);
            for (int e = 0; e < _num_elements && e < static_cast<int>(kotekan::MAX_MASK_ANTENNAS);
                 ++e) {
                bool alive = (ant_mask[static_cast<std::size_t>(e)] != 0U);
                if (tracker_cfg.calibration_mask_initialized) {
                    alive = alive && (tracker_mask[static_cast<std::size_t>(e)] != 0U);
                }
                _h_antenna_mask[static_cast<std::size_t>(e)] = alive ? 1U : 0U;
            }
            CHECK_CUDA_ERROR_NON_OO(cudaMemcpyAsync(_d_antenna_mask, _h_antenna_mask.data(),
                                                    _h_antenna_mask.size(), cudaMemcpyHostToDevice,
                                                    stream));
            _applied_mask_generation = combined_gen;
            _mask_uploaded = true;
        }
    }

    const std::uint8_t* d_rfi_mask_ptr = nullptr;
    const std::size_t n_chunks =
        (_samples_per_data_set + _time_chunk_size - 1) / _time_chunk_size;
    if (!_gpu_mem_rfi_mask.empty() && _apply_rfi_mask) {
        const std::size_t mask_bytes =
            n_chunks * static_cast<std::size_t>(_num_local_freq) * sizeof(std::uint8_t);
        void* mask_mem = device.get_gpu_memory_array(_gpu_mem_rfi_mask, pipestate.gpu_frame_id,
                                                     _gpu_buffer_depth, mask_bytes);
        if (mask_mem) {
            d_rfi_mask_ptr = reinterpret_cast<const std::uint8_t*>(mask_mem);
        }
    }

    const dim3 blk(8, 8, 1);
    const dim3 grd(_num_elements / 32, _samples_per_data_set / 32, _num_local_freq);
    const int chunk_sz_i = static_cast<int>(_time_chunk_size);
    const bool use_ant = (_apply_antenna_mask && _d_antenna_mask != nullptr);
    const bool use_rfi = (d_rfi_mask_ptr != nullptr);
    const bool div32 = ((_time_chunk_size % 32) == 0);

    auto launch_shuffle = [&](auto ant_tag, auto rfi_tag, auto div32_tag, auto off_tag) {
        shuffle_astron_masked_kernel<decltype(ant_tag)::value, decltype(rfi_tag)::value,
                                     decltype(div32_tag)::value, decltype(off_tag)::value>
            <<<grd, blk, 0, stream>>>(reinterpret_cast<const std::uint32_t*>(input_memory),
                                      reinterpret_cast<std::uint32_t*>(output_memory),
                                      _d_antenna_mask, d_rfi_mask_ptr, _num_elements,
                                      _samples_per_data_set, _num_local_freq, chunk_sz_i);
    };

    auto dispatch_off = [&](auto ant_tag, auto rfi_tag, auto div32_tag) {
        if (is_offset_encoded) {
            launch_shuffle(ant_tag, rfi_tag, div32_tag, std::true_type{});
        } else {
            launch_shuffle(ant_tag, rfi_tag, div32_tag, std::false_type{});
        }
    };

    auto dispatch_div32 = [&](auto ant_tag, auto rfi_tag) {
        if (div32) {
            dispatch_off(ant_tag, rfi_tag, std::true_type{});
        } else {
            dispatch_off(ant_tag, rfi_tag, std::false_type{});
        }
    };

    auto dispatch_rfi = [&](auto ant_tag) {
        if (use_rfi) {
            dispatch_div32(ant_tag, std::true_type{});
        } else {
            dispatch_div32(ant_tag, std::false_type{});
        }
    };

    if (use_ant) {
        dispatch_rfi(std::true_type{});
    } else {
        dispatch_rfi(std::false_type{});
    }

    if (!_gpu_mem_valid_counts.empty()) {
        const std::size_t vc_bytes =
            static_cast<std::size_t>(_num_local_freq) * sizeof(std::uint32_t);
        void* vc_mem = device.get_gpu_memory_array(_gpu_mem_valid_counts, pipestate.gpu_frame_id,
                                                   _gpu_buffer_depth, vc_bytes);
        if (vc_mem) {
            const unsigned int threads = 256U;
            const unsigned int blocks =
                static_cast<unsigned int>((_num_local_freq + threads - 1U) / threads);
            compute_correlator_valid_counts_kernel<<<blocks, threads, 0, stream>>>(
                d_rfi_mask_ptr, reinterpret_cast<std::uint32_t*>(vc_mem),
                static_cast<std::size_t>(_samples_per_data_set),
                static_cast<std::size_t>(_num_local_freq), _time_chunk_size, n_chunks);
            if (meta) {
                device.claim_gpu_memory_array_metadata(_gpu_mem_valid_counts,
                                                       pipestate.gpu_frame_id, meta);
            }
        }
    }

    CHECK_CUDA_ERROR(cudaGetLastError());
    return record_end_event();
}
