#ifndef CUDA_FINE_FDMT_TRIGGER_COMMAND_HPP
#define CUDA_FINE_FDMT_TRIGGER_COMMAND_HPP

#include "cudaCommand.hpp"
#include "cudaDeviceInterface.hpp"
#include "cudaFineFdmtTrigger.hpp"

#include <cstddef>
#include <memory>
#include <string>

namespace kotekan {

class SharedGpuFdmtCoordinator;

/**
 * @class cudaFineFdmtTriggerCommand
 * @brief In-pipeline CUDA command chained directly after ``cudaBeamUpchannelizeCommand`` on GPU 0
 *        to run 2-tier rolling int8 ring + 2-stage sub-band tree / FDMT dispersed transient search
 *        (DM = 0..3000 pc cm^-3) entirely on-device without CPU scanning of fine filterbank frames.
 *
 * Multiple ``cudaProcess`` subband stages (e.g. ``gpu_0`` for 300-400.8 MHz and ``gpu_1`` for
 * 400.8-501.6 MHz) share one ``SharedGpuFdmtCoordinator`` keyed by ``endpoint_prefix`` on GPU 0,
 * synchronizing cross-subband ingest solely via ``cudaStreamWaitEvent`` (zero CPU blocking in
 * ``execute()``) and emitting lightweight validated ``FineDispersedEvent`` descriptors into
 * ``chartsBasebandTrigger`` via ``ChartsGpuFdmtBridge``.
 */
class cudaFineFdmtTriggerCommand : public cudaCommand {
public:
    cudaFineFdmtTriggerCommand(Config& config, const std::string& unique_name,
                               bufferContainer& host_buffers, cudaDeviceInterface& device,
                               int inst = 0);
    ~cudaFineFdmtTriggerCommand() override;

    cudaEvent_t execute(cudaPipelineState& state,
                        const std::vector<cudaEvent_t>& pre_events) override;

private:
    std::string _gpu_mem_fine_filterbank;
    std::string _endpoint_prefix;
    std::size_t _subband_slot = 0;
    std::size_t _n_local_freq = 336;
    std::size_t _samples_per_data_set = 15360;
    std::size_t _upchan_factor = 16;
    std::size_t _filterbank_presum_blocks = 20;
    std::size_t _n_bins_per_frame = 48;
    std::size_t _max_beams = 8;
    std::size_t _fb_sample_bytes = 2;

    std::shared_ptr<SharedGpuFdmtCoordinator> _coordinator;
};

} // namespace kotekan

#endif // CUDA_FINE_FDMT_TRIGGER_COMMAND_HPP
