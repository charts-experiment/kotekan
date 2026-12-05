#include "chartsFastSlowBridge.hpp"

#include <cmath>
#include <utility>

namespace kotekan {
namespace charts_fast_slow {

namespace {

constexpr double kFreqMatchTolHz = 1.0e5;

bool freq_matches(double a, double b) {
    return std::abs(a - b) < kFreqMatchTolHz;
}

} // namespace

FastSlowBridge& FastSlowBridge::instance() {
    static FastSlowBridge bridge;
    return bridge;
}

FastSlowBridge::SpatialFilterSlot*
FastSlowBridge::find_or_create_spatial_slot(const std::string& rest_prefix, double freq_start_hz,
                                            int num_local_freq) {
    for (auto& slot : _spatial_slots) {
        if (slot->rest_prefix == rest_prefix && slot->num_local_freq == num_local_freq
            && freq_matches(slot->freq_start_hz, freq_start_hz)) {
            return slot.get();
        }
    }
    auto slot = std::make_unique<SpatialFilterSlot>();
    slot->rest_prefix = rest_prefix;
    slot->freq_start_hz = freq_start_hz;
    slot->num_local_freq = num_local_freq;
    auto* raw = slot.get();
    _spatial_slots.push_back(std::move(slot));
    return raw;
}

const FastSlowBridge::SpatialFilterSlot*
FastSlowBridge::find_spatial_slot(const std::string& rest_prefix, double freq_start_hz,
                                  int num_local_freq) const {
    for (const auto& slot : _spatial_slots) {
        if (slot->rest_prefix == rest_prefix && slot->num_local_freq == num_local_freq
            && freq_matches(slot->freq_start_hz, freq_start_hz)) {
            return slot.get();
        }
    }
    return nullptr;
}

FastSlowBridge::TrackedBeamsSlot*
FastSlowBridge::find_or_create_beams_slot(const std::string& rest_prefix) {
    for (auto& slot : _beams_slots) {
        if (slot->rest_prefix == rest_prefix) {
            return slot.get();
        }
    }
    auto slot = std::make_unique<TrackedBeamsSlot>();
    slot->rest_prefix = rest_prefix;
    auto* raw = slot.get();
    _beams_slots.push_back(std::move(slot));
    return raw;
}

const FastSlowBridge::TrackedBeamsSlot*
FastSlowBridge::find_beams_slot(const std::string& rest_prefix) const {
    for (const auto& slot : _beams_slots) {
        if (slot->rest_prefix == rest_prefix) {
            return slot.get();
        }
    }
    return nullptr;
}

FastSlowBridge::AntennaMaskSlot*
FastSlowBridge::find_or_create_mask_slot(const std::string& scope_key) {
    for (auto& slot : _mask_slots) {
        if (slot->scope_key == scope_key) {
            return slot.get();
        }
    }
    auto slot = std::make_unique<AntennaMaskSlot>();
    slot->scope_key = scope_key;
    auto* raw = slot.get();
    _mask_slots.push_back(std::move(slot));
    return raw;
}

const FastSlowBridge::AntennaMaskSlot*
FastSlowBridge::find_mask_slot(const std::string& scope_key) const {
    for (const auto& slot : _mask_slots) {
        if (slot->scope_key == scope_key) {
            return slot.get();
        }
    }
    return nullptr;
}

FastSlowBridge::SpatialManagedSlot*
FastSlowBridge::find_or_create_managed_slot(double freq_start_hz, int num_local_freq) {
    for (auto& slot : _managed_slots) {
        if (slot->num_local_freq == num_local_freq
            && freq_matches(slot->freq_start_hz, freq_start_hz)) {
            return slot.get();
        }
    }
    auto slot = std::make_unique<SpatialManagedSlot>();
    slot->freq_start_hz = freq_start_hz;
    slot->num_local_freq = num_local_freq;
    auto* raw = slot.get();
    _managed_slots.push_back(std::move(slot));
    return raw;
}

const FastSlowBridge::SpatialManagedSlot*
FastSlowBridge::find_managed_slot(double freq_start_hz, int num_local_freq) const {
    for (const auto& slot : _managed_slots) {
        if (slot->num_local_freq == num_local_freq
            && freq_matches(slot->freq_start_hz, freq_start_hz)) {
            return slot.get();
        }
    }
    return nullptr;
}

void FastSlowBridge::publish_spatial_filter(const std::string& rest_prefix, double freq_start_hz,
                                            int num_local_freq,
                                            std::shared_ptr<const SpatialFilterSnapshot> snapshot) {
    std::lock_guard<std::mutex> lk(_registry_mutex);
    auto* slot = find_or_create_spatial_slot(rest_prefix, freq_start_hz, num_local_freq);
    const std::uint64_t next_gen = slot->generation.load(std::memory_order_relaxed) + 1ULL;
    if (snapshot) {
        auto mutable_copy = std::make_shared<SpatialFilterSnapshot>(*snapshot);
        mutable_copy->generation = next_gen;
        std::atomic_store_explicit(&slot->snapshot,
                                   std::shared_ptr<const SpatialFilterSnapshot>(mutable_copy),
                                   std::memory_order_release);
    } else {
        std::atomic_store_explicit(&slot->snapshot, std::shared_ptr<const SpatialFilterSnapshot>(),
                                   std::memory_order_release);
    }
    slot->generation.store(next_gen, std::memory_order_release);
}

std::uint64_t FastSlowBridge::latest_spatial_filter_generation(const std::string& rest_prefix,
                                                               double freq_start_hz,
                                                               int num_local_freq) const {
    std::lock_guard<std::mutex> lk(_registry_mutex);
    const auto* slot = find_spatial_slot(rest_prefix, freq_start_hz, num_local_freq);
    return slot ? slot->generation.load(std::memory_order_acquire) : 0ULL;
}

std::shared_ptr<const SpatialFilterSnapshot>
FastSlowBridge::get_spatial_filter(const std::string& rest_prefix, double freq_start_hz,
                                   int num_local_freq) const {
    std::lock_guard<std::mutex> lk(_registry_mutex);
    const auto* slot = find_spatial_slot(rest_prefix, freq_start_hz, num_local_freq);
    if (!slot) {
        return {};
    }
    return std::atomic_load_explicit(&slot->snapshot, std::memory_order_acquire);
}

void FastSlowBridge::publish_tracked_beams(const std::string& rest_prefix,
                                           std::vector<TrackedBeamDirection> beams) {
    std::lock_guard<std::mutex> lk(_registry_mutex);
    auto* slot = find_or_create_beams_slot(rest_prefix);
    const std::uint64_t next_gen = slot->generation.load(std::memory_order_relaxed) + 1ULL;
    auto snap = std::make_shared<TrackedBeamsSnapshot>();
    snap->generation = next_gen;
    snap->beams = std::move(beams);
    std::atomic_store_explicit(&slot->snapshot,
                               std::shared_ptr<const TrackedBeamsSnapshot>(snap),
                               std::memory_order_release);
    slot->generation.store(next_gen, std::memory_order_release);
}

std::uint64_t
FastSlowBridge::latest_tracked_beams_generation(const std::string& rest_prefix) const {
    std::lock_guard<std::mutex> lk(_registry_mutex);
    const auto* slot = find_beams_slot(rest_prefix);
    return slot ? slot->generation.load(std::memory_order_acquire) : 0ULL;
}

std::shared_ptr<const TrackedBeamsSnapshot>
FastSlowBridge::get_tracked_beams(const std::string& rest_prefix) const {
    std::lock_guard<std::mutex> lk(_registry_mutex);
    const auto* slot = find_beams_slot(rest_prefix);
    if (!slot) {
        return {};
    }
    return std::atomic_load_explicit(&slot->snapshot, std::memory_order_acquire);
}

void FastSlowBridge::publish_antenna_mask(const std::string& scope_key,
                                          std::vector<std::uint8_t> mask) {
    std::lock_guard<std::mutex> lk(_registry_mutex);
    auto* slot = find_or_create_mask_slot(scope_key);
    const std::uint64_t next_gen = slot->generation.load(std::memory_order_relaxed) + 1ULL;
    auto snap = std::make_shared<AntennaMaskSnapshot>();
    snap->generation = next_gen;
    snap->mask = std::move(mask);
    std::atomic_store_explicit(&slot->snapshot,
                               std::shared_ptr<const AntennaMaskSnapshot>(snap),
                               std::memory_order_release);
    slot->generation.store(next_gen, std::memory_order_release);
}

std::uint64_t FastSlowBridge::latest_antenna_mask_generation(const std::string& scope_key) const {
    std::lock_guard<std::mutex> lk(_registry_mutex);
    const auto* slot = find_mask_slot(scope_key);
    return slot ? slot->generation.load(std::memory_order_acquire) : 0ULL;
}

std::shared_ptr<const AntennaMaskSnapshot>
FastSlowBridge::get_antenna_mask(const std::string& scope_key) const {
    std::lock_guard<std::mutex> lk(_registry_mutex);
    const auto* slot = find_mask_slot(scope_key);
    if (!slot) {
        return {};
    }
    return std::atomic_load_explicit(&slot->snapshot, std::memory_order_acquire);
}

void FastSlowBridge::publish_spatial_managed_channels(double freq_start_hz, int num_local_freq,
                                                      std::vector<std::uint8_t> managed_channels) {
    std::lock_guard<std::mutex> lk(_registry_mutex);
    auto* slot = find_or_create_managed_slot(freq_start_hz, num_local_freq);
    const std::uint64_t next_gen = slot->generation.load(std::memory_order_relaxed) + 1ULL;
    auto snap = std::make_shared<SpatialManagedSnapshot>();
    snap->generation = next_gen;
    snap->num_freq = num_local_freq;
    snap->managed_channels = std::move(managed_channels);
    std::atomic_store_explicit(&slot->snapshot,
                               std::shared_ptr<const SpatialManagedSnapshot>(snap),
                               std::memory_order_release);
    slot->generation.store(next_gen, std::memory_order_release);
}

std::uint64_t FastSlowBridge::latest_spatial_managed_generation(double freq_start_hz,
                                                                int num_local_freq) const {
    std::lock_guard<std::mutex> lk(_registry_mutex);
    const auto* slot = find_managed_slot(freq_start_hz, num_local_freq);
    return slot ? slot->generation.load(std::memory_order_acquire) : 0ULL;
}

std::shared_ptr<const SpatialManagedSnapshot>
FastSlowBridge::get_spatial_managed_channels(double freq_start_hz, int num_local_freq) const {
    std::lock_guard<std::mutex> lk(_registry_mutex);
    const auto* slot = find_managed_slot(freq_start_hz, num_local_freq);
    if (!slot) {
        return {};
    }
    return std::atomic_load_explicit(&slot->snapshot, std::memory_order_acquire);
}

} // namespace charts_fast_slow
} // namespace kotekan
