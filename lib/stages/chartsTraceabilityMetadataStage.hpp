#ifndef CHARTS_TRACEABILITY_METADATA_STAGE_HPP
#define CHARTS_TRACEABILITY_METADATA_STAGE_HPP

#include "Config.hpp"
#include "Stage.hpp"
#include "buffer.hpp"
#include "bufferContainer.hpp"
#include "json.hpp"

#include <cstdint>
#include <deque>
#include <fstream>
#include <mutex>
#include <string>
#include <vector>

/**
 * @class chartsTraceabilityMetadata
 * @brief Lightweight Stage 7 host traceability logger capturing per-frame_id active antenna
 *        bitmaps, Stage 2 RFI flagging fractions, Stage 4 KLT channel/mode state, and Stage 5
 *        beamformer weight norms ||w_b(f)||_2 via FastSlowBridge without adding GPU overhead.
 */
class chartsTraceabilityMetadata : public kotekan::Stage {
public:
    chartsTraceabilityMetadata(kotekan::Config& config, const std::string& unique_name,
                               kotekan::bufferContainer& buffer_container);
    ~chartsTraceabilityMetadata() override;
    void main_thread() override;

    nlohmann::json get_status_json() const;
    nlohmann::json get_recent_json(std::size_t limit) const;
    double get_freq_start_hz() const {
        return _freq_start_hz;
    }
    std::uint64_t get_frames_processed() const {
        std::lock_guard<std::mutex> lk(_state_mutex);
        return _frames_processed;
    }

private:
    Buffer* in_buf = nullptr;

    std::string _tracker_rest_prefix = "/direct_tracker";
    std::string _antenna_mask_scope = "/direct_tracker";
    double _freq_start_hz = 300.0e6;
    int _num_local_freq = 336;
    int _num_elements = 64;
    int _emit_every_n_frames = 1;
    std::size_t _ring_capacity = 128;
    bool _include_per_channel = false;
    std::string _output_path;
    std::ofstream _out_file;

    mutable std::mutex _state_mutex;
    std::uint64_t _frames_processed = 0;
    std::uint64_t _records_emitted = 0;
    std::deque<nlohmann::json> _recent_records;

    static std::mutex _global_mutex;
    static std::vector<chartsTraceabilityMetadata*> _instances;
    static bool _endpoints_registered;
};

#endif // CHARTS_TRACEABILITY_METADATA_STAGE_HPP
