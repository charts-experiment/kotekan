#ifndef CUDA_ANTENNA_MASK_COMMAND_HPP
#define CUDA_ANTENNA_MASK_COMMAND_HPP

#include "Config.hpp"
#include "bufferContainer.hpp"
#include "cudaAntennaMask.hpp"
#include "cudaCommand.hpp"
#include "cudaDeviceInterface.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <string>
#include <vector>

namespace kotekan {

/**
 * @class cudaAntennaMaskCommand
 * @brief High-throughput GPU stage in Kotekan for dead, saturated, DC-locked, and
 *        RFI-contaminated antenna detection, in-place blanking, and cross-stage mask propagation.
 */
class cudaAntennaMaskCommand : public cudaCommand {
public:
    cudaAntennaMaskCommand(Config& config, const std::string& unique_name,
                           bufferContainer& host_buffers, cudaDeviceInterface& device, int inst);
    ~cudaAntennaMaskCommand() override;

    cudaEvent_t execute(cudaPipelineState& pipestate,
                        const std::vector<cudaEvent_t>& pre_events) override;
    void finalize_frame() override;

    // Static accessors for inter-stage queries & REST integration
    static std::array<std::uint8_t, MAX_MASK_ANTENNAS> get_current_mask();
    static AntennaHealthMetrics get_antenna_metrics(std::size_t ant_id);
    static void set_manual_mask(std::size_t ant_id, bool enable);
    static void reset_all_masks();
    static void update_config(const AntennaMaskConfig& cfg);
    static AntennaMaskConfig get_config();

    // Accessors for multi-subband telemetry aggregation
    int get_subband_id() const {
        return _subband_id;
    }
    double get_freq_start_hz() const {
        return _freq_start_hz;
    }
    int32_t get_num_elements() const {
        return _num_elements;
    }
    std::vector<std::uint8_t> get_last_active_mask() const {
        std::lock_guard<std::mutex> lk(_metric_mutex);
        return _last_active_mask;
    }
    std::vector<float> get_last_power_rms() const {
        std::lock_guard<std::mutex> lk(_metric_mutex);
        return _last_power_rms;
    }
    std::vector<float> get_last_clip_fraction() const {
        std::lock_guard<std::mutex> lk(_metric_mutex);
        return _last_clip_fraction;
    }
    std::vector<float> get_last_channel_power() const {
        std::lock_guard<std::mutex> lk(_metric_mutex);
        return _last_chan_power;
    }

private:
    void allocate_device_buffers();
    void free_device_buffers();

    int _subband_id = 0;
    double _freq_start_hz = 300.0e6;

    int32_t _num_elements = 64;
    int32_t _num_antennas = 64;
    int32_t _num_pols = 1;
    DirectPolLayout _pol_layout = DirectPolLayout::INTERLEAVED;
    int32_t _num_local_freq = 336;
    int32_t _samples_per_data_set = 3840;
    int32_t _buffer_depth = 3;

    std::string _gpu_mem_voltage;
    std::string _gpu_mem_alive_voltages;
    int32_t _max_alive_antennas = 64;
    std::string _antenna_order = "descending";
    bool _int4x2_real_high_nibble = true;

    std::uint64_t _applied_mask_generation = 0;
    std::uint64_t _uploaded_mask_generation = 0;
    bool _mask_indices_uploaded = false;
    std::uint64_t _frame_counter = 0;

    // Per-subband telemetry
    mutable std::mutex _metric_mutex;
    std::vector<std::uint8_t> _last_active_mask;
    std::vector<float> _last_power_rms;
    std::vector<float> _last_clip_fraction;
    std::vector<float> _last_chan_power;

    // Pending frame snapshot produced in execute() and consumed asynchronously in finalize_frame()
    bool _last_frame_executed = false;
    bool _last_frame_inspected = false;
    bool _last_frame_ran_coherence = false;
    bool _last_frame_authoritative = false;
    std::size_t _last_inspected_spectra = 0;
    AntennaMaskConfig _last_frame_cfg;

    // Device allocations
    AntennaRawStats* _d_raw_stats = nullptr;
    float* _d_antenna_powers = nullptr;
    std::uint32_t* _d_antenna_clips = nullptr;
    float* _d_chan_power = nullptr;
    float* _d_chan_coh = nullptr;
    int* _d_bad_antennas = nullptr;
    int* _d_alive_antennas = nullptr;

    // Pinned host memory for single-DMA telemetry and cached mask index transfers
    AntennaRawStats* _h_raw_stats = nullptr;
    float* _h_chan_power = nullptr;
    float* _h_chan_coh = nullptr;
    int* _h_bad_antennas = nullptr;
    int* _h_alive_antennas = nullptr;

    std::vector<int> _current_bad_indices;
    std::vector<int> _current_alive_indices;

    static std::mutex _registry_mutex;
    static std::vector<cudaAntennaMaskCommand*> _instances;

    static std::mutex _global_mutex;
    static AntennaMaskConfig _shared_config;
    static std::array<AntennaHealthMetrics, MAX_MASK_ANTENNAS> _shared_metrics;
    static std::array<std::uint8_t, MAX_MASK_ANTENNAS> _shared_mask;
    static bool _endpoints_registered;
};

} // namespace kotekan

#endif // CUDA_ANTENNA_MASK_COMMAND_HPP
