#ifndef CHARTS_TRIGGERED_BASEBAND_READOUT_HPP
#define CHARTS_TRIGGERED_BASEBAND_READOUT_HPP

#include "Stage.hpp"
#include "basebandReadoutManager.hpp"
#include "json.hpp"

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <exception>
#include <map>
#include <memory>
#include <mutex>
#include <vector>

/**
 * @brief Retain CHARTS voltage history and extract REST-triggered intervals while correlating.
 *
 * Input buffers contain [time, frequency, raw element] packed complex bytes. Output buffers
 * contain selected logical antennas in request-independent chunks with BasebandMetadata.
 * One stage coordinates all frequency streams using a common spectrum counter. Modes next,
 * previous and spectrum copy one interval common to all frequencies; mode dispersed copies,
 * per channel, an interval of common length that follows the dispersion sweep of a burst.
 * See charts/triggered_baseband.md for configuration and API semantics.
 */
class chartsTriggeredBasebandReadout : public kotekan::Stage {
public:
    chartsTriggeredBasebandReadout(kotekan::Config&, const std::string&, kotekan::bufferContainer&);
    ~chartsTriggeredBasebandReadout() override;
    void main_thread() override;

    /// Submit a validated trigger. Also used by the REST callback.
    nlohmann::json trigger(const nlohmann::json& request);
    /// Return stream frontiers and event capture/disk-write status.
    nlohmann::json status();

    /**
     * @brief Copy selected antennas from consecutive [frequency, raw element] rows.
     *
     * Row r of @p dst holds `src[r * elements + elements - 1 - selected[a]]` for each a.
     * Uses AVX-512 VBMI byte permutes when built for it and @p elements is 64.
     */
    static void gather_antennas(uint8_t* dst, const uint8_t* src, size_t rows, int elements,
                                const std::vector<int>& selected);
    /// As above for @p spectra blocks of @p rows rows, starting every @p src_stride input
    /// bytes and every @p dst_stride output bytes.
    static void gather_antennas(uint8_t* dst, size_t dst_stride, const uint8_t* src,
                                size_t src_stride, size_t spectra, size_t rows, int elements,
                                const std::vector<int>& selected);

private:
    struct RetainedFrame {
        int id;
        int64_t start;
    };
    struct Stream {
        Buffer* input;
        Buffer* output;
        uint64_t freq_id;
        size_t frequencies;
        size_t input_stride;
        size_t output_stride;
        int output_id = 0;
        std::deque<RetainedFrame> frames;
        bool running = true;
        /// Input frame being copied without the lock; ingest defers releasing it.
        int copying = -1;
        bool release_copied = false;
    };

    void ingest(size_t stream);
    void release(Stream& stream, int frame_id);
    void readout();
    void extract(kotekan::basebandDumpStatus&, std::mutex&);
    void extract_stream(size_t index, kotekan::basebandDumpStatus& event, std::mutex& event_mutex,
                        std::chrono::steady_clock::time_point deadline, std::atomic<bool>& abort,
                        std::exception_ptr& error);
    void fail(kotekan::basebandDumpStatus&, std::mutex&, const std::string&);
    /// Validate a dispersed trigger and fill per-channel offsets. Called with the lock held.
    nlohmann::json dispersed_windows(const nlohmann::json& request, uint64_t event_id,
                                     int64_t& start, int64_t& length, double& wait_seconds,
                                     int64_t newest_end);

    int64_t samples_per_frame;
    int64_t output_spectra;
    int retained_frames;
    int elements;
    double spectrum_rate;
    double capture_timeout;
    int64_t max_capture_spectra;
    double freq_start_mhz;
    double freq_step_mhz;
    std::vector<int> selected_antennas;
    std::vector<Stream> streams;
    std::string endpoint;
    std::shared_ptr<kotekan::basebandReadoutManager> manager;
    std::mutex mutex;
    std::condition_variable data_ready;
    bool accepting = true;
    bool worker_busy = false;
    bool have_event = false;
    uint64_t last_event = 0;
    /// Window start of each local channel of the current event, relative to its start.
    std::vector<std::vector<int64_t>> event_offsets;
    /// Longest wait for the current event's data, in seconds after extraction starts.
    double event_wait_seconds = 0;
    std::map<uint64_t, std::string> event_modes;
};

#endif
