#ifndef CUDA_BEAM_UPCHANNELIZE_COMMAND_HPP
#define CUDA_BEAM_UPCHANNELIZE_COMMAND_HPP

#include "Config.hpp"
#include "bufferContainer.hpp"
#include "cudaBeamUpchannelize.hpp"
#include "cudaCommand.hpp"
#include "cudaDeviceInterface.hpp"
#include "driver_types.h"

#include <string>
#include <vector>

namespace kotekan {

/**
 * @class cudaBeamUpchannelizeCommand
 * @brief GPU 16-point temporal upchannelizer for coherent formed beam voltages.
 *
 * Reads formed complex beam voltages from `gpu_mem_formed_beams`
 * (`[samples_per_data_set, num_local_freq, max_beams, num_pols]` in `input_format`),
 * optionally writes complex fine spectra into `gpu_mem_upchan_beams` (for `complex64`
 * inputs), optionally writes frame-averaged fine-channel power into `gpu_mem_upchan_power`,
 * and optionally writes a time-integrated Stokes-I fine filterbank
 * (`[n_bins, num_local_freq * 16, max_beams]` in `float16` or `float32`) into
 * `gpu_mem_upchan_filterbank`.
 */
class cudaBeamUpchannelizeCommand : public cudaCommand {
public:
    cudaBeamUpchannelizeCommand(Config& config, const std::string& unique_name,
                                bufferContainer& host_buffers, cudaDeviceInterface& device,
                                int inst);
    ~cudaBeamUpchannelizeCommand() override = default;

    cudaEvent_t execute(cudaPipelineState& pipestate,
                        const std::vector<cudaEvent_t>& pre_events) override;

private:
    BeamUpchannelizeConfig _cfg;

    std::string _gpu_mem_formed_beams;
    std::string _gpu_mem_upchan_beams;
    std::string _gpu_mem_upchan_power;
    std::string _gpu_mem_upchan_filterbank;
    std::string _gpu_mem_rfi_mask;
};

} // namespace kotekan

#endif // CUDA_BEAM_UPCHANNELIZE_COMMAND_HPP
