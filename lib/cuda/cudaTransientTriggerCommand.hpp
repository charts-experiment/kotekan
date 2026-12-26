#ifndef CUDA_TRANSIENT_TRIGGER_COMMAND_HPP
#define CUDA_TRANSIENT_TRIGGER_COMMAND_HPP

#include "Config.hpp"
#include "bufferContainer.hpp"
#include "cudaCommand.hpp"
#include "cudaDeviceInterface.hpp"
#include "cudaTransientTrigger.hpp"
#include "driver_types.h"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace kotekan {

/**
 * @class cudaTransientTriggerState
 * @brief Shared state across all pipeline instances of cudaTransientTriggerCommand in a cudaProcess
 * stage. Owns the single VRAM circular ring buffer, pinned dump staging buffer, and optional
 * multi-second rolling dispersed-sweep detector.
 */
class cudaTransientTriggerState : public cudaCommandState {
public:
    cudaTransientTriggerState(Config& config, const std::string& unique_name,
                              bufferContainer& host_buffers, cudaDeviceInterface& device);
    ~cudaTransientTriggerState();

    void allocate_device_buffers();
    void free_device_buffers();
    void dispatch_candidate_dump(uint32_t trigger_frame, const TransientFrameMetrics& metrics);

    cudaDeviceInterface& device;
    std::string unique_name;
    std::string dump_directory;

    int32_t num_local_freq = 0;
    int32_t samples_per_data_set = 0;
    int32_t max_beams = 2;
    DirectOutputFormat input_format = DirectOutputFormat::COMPLEX64;
    float input_scale = 1.0f;
    double freq_start_hz = 300.0e6;
    double freq_step_hz = 300.0e3;

    // GPU VRAM Buffers (single instance shared across buffer_depth commands)
    std::uint8_t* d_ring_buffer = nullptr;

    // Pinned Host Dump Staging Buffer
    std::uint8_t* h_dump_pinned = nullptr;

    // Dedicated Stream and joinable worker for non-blocking candidate dumps
    cudaStream_t dump_stream = nullptr;
    std::atomic<bool> dump_in_flight{false};
    std::mutex dump_thread_mutex;
    std::thread dump_worker;

    // Ring buffer sizing
    bool auto_dump_enabled = true;
    uint32_t ring_buffer_depth = 16;
    uint32_t pre_trigger_frames = 4;
    uint32_t post_trigger_frames = 4;
    std::size_t frame_elements = 0;
    std::size_t frame_bytes = 0;

    // Rolling multi-second dispersed-sweep detector (host RAM)
    bool dispersed_enabled = false;
    std::size_t fb_presum_samples = 480;
    std::size_t fb_bins_per_frame = 0;
    DispersedSweepDetector dispersed_detector;

    // Runtime state (protected by state_mutex)
    std::mutex state_mutex;
    uint32_t frames_processed = 0;
    bool dump_pending = false;
    uint32_t dump_trigger_frame = 0;
    uint32_t dump_target_frame = 0;
    TransientFrameMetrics dump_metrics;
    uint32_t last_manual_trigger_id = 0;
    uint32_t cooldown_until_frame = 0;
    uint32_t auto_dumps_written = 0;
};

/**
 * @class cudaTransientTriggerCommand
 * @brief High-performance CUDA processing and ring buffering stage that continuously monitors
 *        formed beams (complex64, fp16, int8x2, int4x2) for transient events using Spectral
 *        Kurtosis, multi-beam off-source RFI veto, and multi-second dispersed-sweep detection.
 */
class cudaTransientTriggerCommand : public cudaCommand {
public:
    cudaTransientTriggerCommand(Config& config, const std::string& unique_name,
                                bufferContainer& host_buffers, cudaDeviceInterface& device,
                                int inst, std::shared_ptr<cudaCommandState> state = nullptr);
    ~cudaTransientTriggerCommand() override;

    cudaEvent_t execute(cudaPipelineState& pipestate,
                        const std::vector<cudaEvent_t>& pre_events) override;
    void finalize_frame() override;

    static void set_shared_config(const TransientTriggerConfig& config);
    static TransientTriggerConfig get_shared_config();
    static void trigger_manual();

    friend class cudaTransientTriggerState;

protected:
    cudaTransientTriggerState* get_state();

private:
    int32_t _num_local_freq;
    int32_t _samples_per_data_set;
    int32_t _buffer_depth;
    int32_t _max_beams;
    std::size_t _rfi_chunk_size = 256;

    std::string _gpu_mem_cleaned_beams;
    std::string _gpu_mem_output;
    std::string _gpu_mem_rfi_mask;

    // Per-instance async metrics & filterbank buffers
    float2* _d_metrics = nullptr;
    float2* _h_metrics_pinned = nullptr;
    float* _d_subframe_chunk_power = nullptr;
    TransientSubframeMetrics* _d_subframe_metrics = nullptr;
    TransientSubframeMetrics* _h_subframe_metrics_pinned = nullptr;
    float* _d_fb_frame = nullptr;
    float* _h_fb_pinned = nullptr;
    std::size_t _fb_frame_elems = 0;
    bool _pending_eval = false;
    bool _pending_fb = false;
    uint32_t _pending_frame_seq = 0;
    TransientTriggerConfig _pending_config;

    // Thread-safe shared configuration and telemetry across all stages
    static std::mutex _global_mutex;
    static TransientTriggerConfig _shared_config;
    static bool _endpoints_registered;
    static std::atomic<uint32_t> _manual_trigger_count;
    static uint32_t _total_triggers_fired;
    static uint32_t _total_dispersed_alerts;
    static std::atomic<uint32_t> _auto_dumps_written;
    static TransientFrameMetrics _last_trigger_metrics;
    static DispersedCandidateEvent _last_dispersed_event;
    static std::string _last_dump_path;
};

} // namespace kotekan

#endif // CUDA_TRANSIENT_TRIGGER_COMMAND_HPP
