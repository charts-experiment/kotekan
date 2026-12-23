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

    if (_num_elements <= 0 || (_num_elements % 32) != 0) {
        throw std::runtime_error(
            "cudaShuffleAstron: num_elements must be a positive multiple of 32");
    }
    if (_samples_per_data_set <= 0 || (_samples_per_data_set % 32) != 0) {
        throw std::runtime_error(
            "cudaShuffleAstron: samples_per_data_set must be a positive multiple of 32");
    }
    if (_num_local_freq <= 0) {
        throw std::runtime_error("cudaShuffleAstron: num_local_freq must be > 0");
    }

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

// Coalesced shared-memory transpose for input[nt][nf][ne] -> output[nf][nt/32][ne][32].
// TILE_E == 64 processes 2 adjacent frequencies x 64 elements x 32 time samples per block
// (128B full cache-line reads when ne == 64, 128-bit uint4 coalesced stores, 0 bank conflicts).
// TILE_E == 32 handles general multiples of 32 (e.g. ne == 32, 96).
template <int TILE_E, bool USE_ANT_MASK, bool USE_RFI_MASK, bool CHUNK_DIV_32, bool OFFSET_ENCODED>
__global__ void __launch_bounds__(TILE_E == 64 ? 128 : 64, 8)
shuffle_astron_wide_kernel(const std::uint32_t* __restrict__ input,
                           std::uint32_t* __restrict__ output,
                           const std::uint8_t* __restrict__ d_antenna_mask,
                           const std::uint8_t* __restrict__ d_rfi_mask, int ne, int nt, int nf,
                           int chunk_size) {
    static_assert(TILE_E == 64 || TILE_E == 32, "TILE_E must be 32 or 64");
    constexpr int TILE_F = (TILE_E == 64) ? 2 : 1;
    constexpr int EW_COUNT = TILE_E / 4; // uint32_t words per frequency (16 or 8)
    constexpr int SMEM_COLS = TILE_F * EW_COUNT + 1; // 33 or 9 -> zero bank conflicts

    __shared__ std::uint32_t smem[32][SMEM_COLS];

    const int F0 = static_cast<int>(blockIdx.x) * TILE_F;
    const int t_blk = static_cast<int>(blockIdx.y);
    const int E_base = static_cast<int>(blockIdx.z) * TILE_E;
    const int T_base = t_blk * 32;
    const int tid = static_cast<int>(threadIdx.x);
    const int ne_words = ne >> 2;
    const int nt_blocks = nt >> 5;
    uint4* out_u4 = reinterpret_cast<uint4*>(output);

    bool f_flagged[TILE_F];
    if constexpr (USE_RFI_MASK && CHUNK_DIV_32) {
        const int c = T_base / chunk_size;
        bool all_flagged = true;
        #pragma unroll
        for (int fl = 0; fl < TILE_F; ++fl) {
            const int F = F0 + fl;
            if (F < nf) {
                f_flagged[fl] = (__ldg(&d_rfi_mask[static_cast<std::size_t>(c) * nf + F]) != 0U);
                all_flagged = all_flagged && f_flagged[fl];
            } else {
                f_flagged[fl] = true;
            }
        }
        if (all_flagged) {
            const int e_loc = tid >> 1;
            const int half = tid & 1;
            const uint4 zero4 = make_uint4(0U, 0U, 0U, 0U);
            #pragma unroll
            for (int fl = 0; fl < TILE_F; ++fl) {
                const int F = F0 + fl;
                if (F < nf) {
                    const std::size_t out_idx =
                        ((static_cast<std::size_t>(F) * nt_blocks + t_blk) * ne + (E_base + e_loc))
                            * 2U
                        + half;
                    out_u4[out_idx] = zero4;
                }
            }
            return;
        }
    }

    // Cooperative load into smem[32][TILE_F * EW_COUNT + 1].
    if constexpr (TILE_E == 64) {
        // 128 threads = 4 warps; each warp loads 1 time sample across 2 freqs x 16 u32 words.
        const int warp = tid >> 5;
        const int lane = tid & 31;
        const int fl = lane >> 4;
        const int ew = lane & 15;
        const int F = F0 + fl;
        const bool f_valid = (F < nf);
        bool skip_f = !f_valid;
        if constexpr (USE_RFI_MASK && CHUNK_DIV_32) {
            skip_f = skip_f || f_flagged[fl];
        }
        const std::size_t base_word =
            static_cast<std::size_t>(F) * ne_words + static_cast<std::size_t>(E_base >> 2) + ew;
        const std::size_t time_stride = static_cast<std::size_t>(nf) * ne_words;

        #pragma unroll
        for (int iter = 0; iter < 8; ++iter) {
            const int t = iter * 4 + warp;
            std::uint32_t v = 0U;
            if (!skip_f) {
                bool rfi_hit = false;
                if constexpr (USE_RFI_MASK && !CHUNK_DIV_32) {
                    const int c = (T_base + t) / chunk_size;
                    rfi_hit = (__ldg(&d_rfi_mask[static_cast<std::size_t>(c) * nf + F]) != 0U);
                }
                if (!rfi_hit) {
                    v = __ldg(&input[static_cast<std::size_t>(T_base + t) * time_stride
                                     + base_word]);
                    if constexpr (OFFSET_ENCODED) {
                        v ^= 0x88888888u;
                    }
                    v = ((v & 0xf0f0f0f0u) >> 4) | ((v & 0x0f0f0f0fu) << 4);
                }
            }
            smem[t][lane] = v;
        }
    } else {
        // 64 threads: 8 time rows per iteration x 8 u32 words (32 elements), 4 iterations.
        const int t_sub = tid >> 3;
        const int ew = tid & 7;
        const int F = F0;
        const std::size_t base_word =
            static_cast<std::size_t>(F) * ne_words + static_cast<std::size_t>(E_base >> 2) + ew;
        const std::size_t time_stride = static_cast<std::size_t>(nf) * ne_words;

        #pragma unroll
        for (int iter = 0; iter < 4; ++iter) {
            const int t = iter * 8 + t_sub;
            std::uint32_t v = 0U;
            bool rfi_hit = false;
            if constexpr (USE_RFI_MASK && !CHUNK_DIV_32) {
                const int c = (T_base + t) / chunk_size;
                rfi_hit = (__ldg(&d_rfi_mask[static_cast<std::size_t>(c) * nf + F]) != 0U);
            }
            if (!rfi_hit) {
                v = __ldg(&input[static_cast<std::size_t>(T_base + t) * time_stride + base_word]);
                if constexpr (OFFSET_ENCODED) {
                    v ^= 0x88888888u;
                }
                v = ((v & 0xf0f0f0f0u) >> 4) | ((v & 0x0f0f0f0fu) << 4);
            }
            smem[t][ew] = v;
        }
    }

    __syncthreads();

    // Transpose 4x4 bytes via __byte_perm and write coalesced 128-bit uint4 stores.
    const int e_loc = tid >> 1;
    const int half = tid & 1;
    const int ew = e_loc >> 2;
    const unsigned int bl = static_cast<unsigned int>(e_loc & 3);
    const unsigned int sel01 = bl | ((bl + 4U) << 4);
    const int t0 = half * 16;

    std::uint32_t ant_mask = 0xFFFFFFFFu;
    if constexpr (USE_ANT_MASK) {
        ant_mask = (__ldg(&d_antenna_mask[E_base + e_loc]) != 0U) ? 0xFFFFFFFFu : 0U;
    }

    #pragma unroll
    for (int fl = 0; fl < TILE_F; ++fl) {
        const int F = F0 + fl;
        if (F >= nf) {
            continue;
        }
        const std::size_t out_idx =
            ((static_cast<std::size_t>(F) * nt_blocks + t_blk) * ne + (E_base + e_loc)) * 2U
            + half;
        if constexpr (USE_ANT_MASK) {
            if (ant_mask == 0U) {
                out_u4[out_idx] = make_uint4(0U, 0U, 0U, 0U);
                continue;
            }
        }
        if constexpr (USE_RFI_MASK && CHUNK_DIV_32) {
            if (f_flagged[fl]) {
                out_u4[out_idx] = make_uint4(0U, 0U, 0U, 0U);
                continue;
            }
        }

        const int col = fl * EW_COUNT + ew;
        std::uint32_t out_w[4];
        #pragma unroll
        for (int g = 0; g < 4; ++g) {
            const int tb = t0 + g * 4;
            const std::uint32_t w0 = smem[tb + 0][col];
            const std::uint32_t w1 = smem[tb + 1][col];
            const std::uint32_t w2 = smem[tb + 2][col];
            const std::uint32_t w3 = smem[tb + 3][col];
            const std::uint32_t p01 = __byte_perm(w0, w1, sel01);
            const std::uint32_t p23 = __byte_perm(w2, w3, sel01);
            out_w[g] = __byte_perm(p01, p23, 0x5410u);
        }
        out_u4[out_idx] = make_uint4(out_w[0], out_w[1], out_w[2], out_w[3]);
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
        const bool mask_changed = !_mask_uploaded
                                  || _applied_ant_mask_gen != mask_cfg.mask_generation
                                  || _applied_tracker_mask_gen != tracker_cfg.mask_generation
                                  || _applied_tracker_cal_init
                                         != tracker_cfg.calibration_mask_initialized;
        if (mask_changed) {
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
            _applied_ant_mask_gen = mask_cfg.mask_generation;
            _applied_tracker_mask_gen = tracker_cfg.mask_generation;
            _applied_tracker_cal_init = tracker_cfg.calibration_mask_initialized;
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

    const bool use_tile64 = ((_num_elements % 64) == 0);
    const dim3 blk(use_tile64 ? 128U : 64U, 1U, 1U);
    const dim3 grd(use_tile64 ? static_cast<unsigned int>((_num_local_freq + 1) / 2)
                              : static_cast<unsigned int>(_num_local_freq),
                   static_cast<unsigned int>(_samples_per_data_set / 32),
                   static_cast<unsigned int>(_num_elements / (use_tile64 ? 64 : 32)));
    const int chunk_sz_i = static_cast<int>(_time_chunk_size);
    const bool use_ant = (_apply_antenna_mask && _d_antenna_mask != nullptr);
    const bool use_rfi = (d_rfi_mask_ptr != nullptr);
    const bool div32 = ((_time_chunk_size % 32) == 0);

    auto launch_shuffle = [&](auto ant_tag, auto rfi_tag, auto div32_tag, auto off_tag) {
        if (use_tile64) {
            shuffle_astron_wide_kernel<64, decltype(ant_tag)::value, decltype(rfi_tag)::value,
                                       decltype(div32_tag)::value, decltype(off_tag)::value>
                <<<grd, blk, 0, stream>>>(reinterpret_cast<const std::uint32_t*>(input_memory),
                                          reinterpret_cast<std::uint32_t*>(output_memory),
                                          _d_antenna_mask, d_rfi_mask_ptr, _num_elements,
                                          _samples_per_data_set, _num_local_freq, chunk_sz_i);
        } else {
            shuffle_astron_wide_kernel<32, decltype(ant_tag)::value, decltype(rfi_tag)::value,
                                       decltype(div32_tag)::value, decltype(off_tag)::value>
                <<<grd, blk, 0, stream>>>(reinterpret_cast<const std::uint32_t*>(input_memory),
                                          reinterpret_cast<std::uint32_t*>(output_memory),
                                          _d_antenna_mask, d_rfi_mask_ptr, _num_elements,
                                          _samples_per_data_set, _num_local_freq, chunk_sz_i);
        }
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
