#ifndef KOTEKAN_CUDA_SHUFFLE_ASTRON_CUH
#define KOTEKAN_CUDA_SHUFFLE_ASTRON_CUH

#include "cudaCommand.hpp"
#include "cudaDeviceInterface.hpp"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

/**
 * @class cudaShuffleAstron
 * @brief Reorders 4+4-bit voltage frames [T][F][E] into the Astron Tensor-Core Correlator
 *        layout [F][T/32][E/2][2][32], with optional antenna-mask zeroing, RFI chunk-mask
 *        gating, and exact per-channel valid sample count output.
 *
 * Its nibble swap is what makes the correlator store S = sum x_a * conj(x_b) with x decoded
 * real = high nibble. Do not change it to flip a phase sign: see charts/SIGN_CONVENTION.md.
 *
 * @author Keith Vanderlinde
 */
class cudaShuffleAstron : public cudaCommand {
public:
    cudaShuffleAstron(kotekan::Config& config, const std::string& unique_name,
                      kotekan::bufferContainer& host_buffers, cudaDeviceInterface& device,
                      int inst);
    ~cudaShuffleAstron() override;
    cudaEvent_t execute(cudaPipelineState& pipestate,
                        const std::vector<cudaEvent_t>& pre_events) override;

protected:
private:
    int32_t _num_elements;
    int32_t _num_local_freq;
    int32_t _samples_per_data_set;
    int32_t _num_data_sets;
    int32_t _block_size;
    int32_t _num_blocks;
    int32_t _buffer_depth;

    std::string _gpu_mem_voltage;
    std::string _gpu_mem_ordered_voltage;
    std::string _gpu_mem_rfi_mask;
    std::string _gpu_mem_valid_counts;

    bool _apply_antenna_mask = false;
    bool _apply_rfi_mask = true;
    std::size_t _time_chunk_size = 256;

    std::uint64_t _applied_ant_mask_gen = 0;
    std::uint64_t _applied_tracker_mask_gen = 0;
    bool _applied_tracker_cal_init = false;
    bool _mask_uploaded = false;
    std::vector<std::uint8_t> _h_antenna_mask;
    std::uint8_t* _d_antenna_mask = nullptr;
};

#endif // KOTEKAN_CUDA_SHUFFLE_ASTRON_CUH
