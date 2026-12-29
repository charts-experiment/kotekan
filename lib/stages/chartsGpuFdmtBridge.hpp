#ifndef CHARTS_GPU_FDMT_BRIDGE_HPP
#define CHARTS_GPU_FDMT_BRIDGE_HPP

#include "chartsFineDispersedTrigger.hpp"

#include "json.hpp"

#include <functional>
#include <map>
#include <mutex>
#include <string>
#include <vector>

namespace kotekan {

/**
 * @brief Lightweight thread-safe control & event bridge connecting GPU-resident
 *        ``cudaFineFdmtTriggerCommand`` to host-resident ``chartsBasebandTrigger``.
 *
 * Allows ``cudaFineFdmtTriggerCommand`` (chained directly after ``cudaBeamUpchannelizeCommand``
 * on GPU 0) to emit validated ``FineDispersedEvent`` descriptors straight into
 * ``chartsBasebandTrigger``'s bounded chunked ``BasebandHostRingBuffer`` dumper without any CPU
 * scanning of ``host_fine_filterbank_buffer``, while keeping all ``/transient_trigger`` REST
 * endpoints (``status``, ``beam_targets``, ``set_thresholds``, ``enable``, ``manual_trigger``)
 * synchronized.
 */
class ChartsGpuFdmtBridge {
public:
    using EventCallback = std::function<void(const FineDispersedEvent&, double latency_ms)>;
    using BeamTargetsCallback = std::function<void(const std::vector<FineBeamTargetSpec>&, bool)>;
    using ThresholdsCallback =
        std::function<void(float snr_th, float dm0_min, float max_vr, float veto_max, double cd_s)>;
    using EnabledCallback = std::function<void(bool enabled)>;
    using StatusCallback = std::function<nlohmann::json()>;

    struct EngineHooks {
        BeamTargetsCallback on_beam_targets;
        ThresholdsCallback on_thresholds;
        EnabledCallback on_enabled;
        StatusCallback on_status;
    };

    static ChartsGpuFdmtBridge& instance() {
        static ChartsGpuFdmtBridge bridge;
        return bridge;
    }

    void register_sink(const std::string& key, EventCallback cb) {
        std::lock_guard<std::mutex> lk(_mutex);
        _sinks[key] = std::move(cb);
    }

    void unregister_sink(const std::string& key) {
        std::lock_guard<std::mutex> lk(_mutex);
        _sinks.erase(key);
    }

    void register_engine(const std::string& key, EngineHooks hooks) {
        std::lock_guard<std::mutex> lk(_mutex);
        _engines[key] = std::move(hooks);
    }

    void unregister_engine(const std::string& key) {
        std::lock_guard<std::mutex> lk(_mutex);
        _engines.erase(key);
    }

    bool has_engine(const std::string& key) const {
        std::lock_guard<std::mutex> lk(_mutex);
        return _engines.find(key) != _engines.end();
    }

    void emit_event(const std::string& key, const FineDispersedEvent& ev, double latency_ms) const {
        EventCallback cb;
        {
            std::lock_guard<std::mutex> lk(_mutex);
            auto it = _sinks.find(key);
            if (it != _sinks.end()) {
                cb = it->second;
            }
        }
        if (cb) {
            cb(ev, latency_ms);
        }
    }

    bool push_beam_targets(const std::string& key, const std::vector<FineBeamTargetSpec>& specs,
                           bool reset_ema) const {
        BeamTargetsCallback cb;
        {
            std::lock_guard<std::mutex> lk(_mutex);
            auto it = _engines.find(key);
            if (it != _engines.end()) {
                cb = it->second.on_beam_targets;
            }
        }
        if (!cb) {
            return false;
        }
        cb(specs, reset_ema);
        return true;
    }

    bool push_thresholds(const std::string& key, float snr_th, float dm0_min, float max_vr,
                         float veto_max, double cd_s) const {
        ThresholdsCallback cb;
        {
            std::lock_guard<std::mutex> lk(_mutex);
            auto it = _engines.find(key);
            if (it != _engines.end()) {
                cb = it->second.on_thresholds;
            }
        }
        if (!cb) {
            return false;
        }
        cb(snr_th, dm0_min, max_vr, veto_max, cd_s);
        return true;
    }

    bool push_enabled(const std::string& key, bool enabled) const {
        EnabledCallback cb;
        {
            std::lock_guard<std::mutex> lk(_mutex);
            auto it = _engines.find(key);
            if (it != _engines.end()) {
                cb = it->second.on_enabled;
            }
        }
        if (!cb) {
            return false;
        }
        cb(enabled);
        return true;
    }

    nlohmann::json query_engine_status(const std::string& key) const {
        StatusCallback cb;
        {
            std::lock_guard<std::mutex> lk(_mutex);
            auto it = _engines.find(key);
            if (it != _engines.end()) {
                cb = it->second.on_status;
            }
        }
        if (!cb) {
            return nlohmann::json{};
        }
        return cb();
    }

private:
    ChartsGpuFdmtBridge() = default;
    mutable std::mutex _mutex;
    std::map<std::string, EventCallback> _sinks;
    std::map<std::string, EngineHooks> _engines;
};

} // namespace kotekan

#endif // CHARTS_GPU_FDMT_BRIDGE_HPP
