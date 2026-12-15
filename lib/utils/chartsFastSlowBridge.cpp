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

template <typename SlotT>
SlotT* find_slot_by_prefix_freq(std::vector<std::unique_ptr<SlotT>>& slots,
                                const std::string& rest_prefix, double freq_start_hz,
                                int num_local_freq) {
    for (auto& slot : slots) {
        if (slot->rest_prefix == rest_prefix && slot->num_local_freq == num_local_freq
            && freq_matches(slot->freq_start_hz, freq_start_hz)) {
            return slot.get();
        }
    }
    return nullptr;
}

template <typename SlotT>
const SlotT* find_slot_by_prefix_freq(const std::vector<std::unique_ptr<SlotT>>& slots,
                                      const std::string& rest_prefix, double freq_start_hz,
                                      int num_local_freq) {
    for (const auto& slot : slots) {
        if (slot->rest_prefix == rest_prefix && slot->num_local_freq == num_local_freq
            && freq_matches(slot->freq_start_hz, freq_start_hz)) {
            return slot.get();
        }
    }
    return nullptr;
}

} // namespace

float compute_beam_channel_weight_norm(const std::array<float, 3>& dir, double wavenumber,
                                       const float* ant_pos_xyz, const float* norm_taper,
                                       const float* cal_gains_re_im, const float* klt_op_re_im,
                                       float max_wng_linear, std::size_t num_elements) {
    if (num_elements == 0 || ant_pos_xyz == nullptr) {
        return 0.0f;
    }

    std::vector<float> vr(num_elements, 0.0f);
    std::vector<float> vi(num_elements, 0.0f);
    double base_norm_sq = 0.0;
    float snorm = 0.0f;

    for (std::size_t e = 0; e < num_elements; ++e) {
        const float amp = (norm_taper != nullptr) ? norm_taper[e] : 1.0f;
        if (amp <= 0.0f) {
            continue;
        }
        const double delay_m = static_cast<double>(ant_pos_xyz[3 * e + 0]) * dir[0]
                               + static_cast<double>(ant_pos_xyz[3 * e + 1]) * dir[1]
                               + static_cast<double>(ant_pos_xyz[3 * e + 2]) * dir[2];
        const float phase = static_cast<float>(wavenumber * delay_m);
        const float c0 = std::cos(phase);
        const float s0 = std::sin(phase);

        // Steering weight w = amp * (c0 + i s0); signal steering vector v = conj(w) = amp * (c0 - i s0)
        vr[e] = c0 * amp;
        vi[e] = -s0 * amp;
        snorm += amp * amp;

        float wr = c0 * amp;
        float wi = s0 * amp;
        if (cal_gains_re_im != nullptr) {
            const float gx = cal_gains_re_im[2 * e + 0];
            const float gy = cal_gains_re_im[2 * e + 1];
            const float cr = wr * gx - wi * gy;
            const float ci = wr * gy + wi * gx;
            wr = cr;
            wi = ci;
        }
        base_norm_sq += static_cast<double>(wr) * wr + static_cast<double>(wi) * wi;
    }

    if (klt_op_re_im == nullptr) {
        return static_cast<float>(std::sqrt(base_norm_sq));
    }

    std::vector<float> ur(num_elements, 0.0f);
    std::vector<float> ui(num_elements, 0.0f);
    float b_dr = 0.0f;
    float b_di = 0.0f;
    float unorm = 0.0f;

    for (std::size_t row = 0; row < num_elements; ++row) {
        if (vr[row] == 0.0f && vi[row] == 0.0f) {
            continue;
        }
        float acc_r = 0.0f;
        float acc_i = 0.0f;
        const std::size_t row_base = row * num_elements;
        for (std::size_t col = 0; col < num_elements; ++col) {
            const float kr = klt_op_re_im[2 * (row_base + col) + 0];
            const float ki = klt_op_re_im[2 * (row_base + col) + 1];
            const float vcr = vr[col];
            const float vci = vi[col];
            acc_r += kr * vcr - ki * vci;
            acc_i += kr * vci + ki * vcr;
        }
        ur[row] = acc_r;
        ui[row] = acc_i;
        b_dr += vr[row] * acc_r + vi[row] * acc_i;
        b_di += vr[row] * acc_i - vi[row] * acc_r;
        unorm += acc_r * acc_r + acc_i * acc_i;
    }

    const float denom_mag2 = b_dr * b_dr + b_di * b_di;
    bool ok = (snorm > 0.0f && b_dr > 1.0e-12f && denom_mag2 > 1.0e-24f);
    if (ok) {
        const float wng_amp = (snorm * unorm) / denom_mag2;
        ok = std::isfinite(wng_amp) && (wng_amp <= max_wng_linear);
    }
    if (!ok) {
        return static_cast<float>(std::sqrt(base_norm_sq));
    }

    const float sx = (snorm * b_dr) / denom_mag2;
    const float sy = -(snorm * b_di) / denom_mag2;
    double klt_norm_sq = 0.0;
    for (std::size_t row = 0; row < num_elements; ++row) {
        float wr = sx * ur[row] - sy * ui[row];
        float wi = -(sx * ui[row] + sy * ur[row]);
        if (cal_gains_re_im != nullptr) {
            const float gx = cal_gains_re_im[2 * row + 0];
            const float gy = cal_gains_re_im[2 * row + 1];
            const float cr = wr * gx - wi * gy;
            const float ci = wr * gy + wi * gx;
            wr = cr;
            wi = ci;
        }
        klt_norm_sq += static_cast<double>(wr) * wr + static_cast<double>(wi) * wi;
    }
    return static_cast<float>(std::sqrt(klt_norm_sq));
}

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

FastSlowBridge::RfiSummarySlot* FastSlowBridge::find_or_create_rfi_slot(double freq_start_hz,
                                                                        int num_local_freq) {
    for (auto& slot : _rfi_slots) {
        if (slot->num_local_freq == num_local_freq
            && freq_matches(slot->freq_start_hz, freq_start_hz)) {
            return slot.get();
        }
    }
    auto slot = std::make_unique<RfiSummarySlot>();
    slot->freq_start_hz = freq_start_hz;
    slot->num_local_freq = num_local_freq;
    auto* raw = slot.get();
    _rfi_slots.push_back(std::move(slot));
    return raw;
}

const FastSlowBridge::RfiSummarySlot* FastSlowBridge::find_rfi_slot(double freq_start_hz,
                                                                    int num_local_freq) const {
    for (const auto& slot : _rfi_slots) {
        if (slot->num_local_freq == num_local_freq
            && freq_matches(slot->freq_start_hz, freq_start_hz)) {
            return slot.get();
        }
    }
    return nullptr;
}

FastSlowBridge::BeamWeightNormsSlot*
FastSlowBridge::find_or_create_weight_norms_slot(const std::string& rest_prefix,
                                                 double freq_start_hz, int num_local_freq) {
    if (auto* existing = find_slot_by_prefix_freq(_weight_norms_slots, rest_prefix, freq_start_hz,
                                                  num_local_freq)) {
        return existing;
    }
    auto slot = std::make_unique<BeamWeightNormsSlot>();
    slot->rest_prefix = rest_prefix;
    slot->freq_start_hz = freq_start_hz;
    slot->num_local_freq = num_local_freq;
    auto* raw = slot.get();
    _weight_norms_slots.push_back(std::move(slot));
    return raw;
}

const FastSlowBridge::BeamWeightNormsSlot*
FastSlowBridge::find_weight_norms_slot(const std::string& rest_prefix, double freq_start_hz,
                                       int num_local_freq) const {
    return find_slot_by_prefix_freq(_weight_norms_slots, rest_prefix, freq_start_hz, num_local_freq);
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

void FastSlowBridge::publish_rfi_summary(double freq_start_hz, int num_local_freq,
                                         std::shared_ptr<const RfiSummarySnapshot> snapshot) {
    std::lock_guard<std::mutex> lk(_registry_mutex);
    auto* slot = find_or_create_rfi_slot(freq_start_hz, num_local_freq);
    const std::uint64_t next_gen = slot->generation.load(std::memory_order_relaxed) + 1ULL;
    if (snapshot) {
        auto copy = std::make_shared<RfiSummarySnapshot>(*snapshot);
        copy->generation = next_gen;
        std::atomic_store_explicit(&slot->snapshot,
                                   std::shared_ptr<const RfiSummarySnapshot>(copy),
                                   std::memory_order_release);
    } else {
        std::atomic_store_explicit(&slot->snapshot, std::shared_ptr<const RfiSummarySnapshot>(),
                                   std::memory_order_release);
    }
    slot->generation.store(next_gen, std::memory_order_release);
}

std::shared_ptr<const RfiSummarySnapshot>
FastSlowBridge::get_rfi_summary(double freq_start_hz, int num_local_freq) const {
    std::lock_guard<std::mutex> lk(_registry_mutex);
    const auto* slot = find_rfi_slot(freq_start_hz, num_local_freq);
    if (!slot) {
        return {};
    }
    return std::atomic_load_explicit(&slot->snapshot, std::memory_order_acquire);
}

void FastSlowBridge::publish_beam_weight_norms(
    const std::string& rest_prefix, double freq_start_hz, int num_local_freq,
    std::shared_ptr<const BeamWeightNormsSnapshot> snapshot) {
    std::lock_guard<std::mutex> lk(_registry_mutex);
    auto* slot = find_or_create_weight_norms_slot(rest_prefix, freq_start_hz, num_local_freq);
    const std::uint64_t next_gen = slot->generation.load(std::memory_order_relaxed) + 1ULL;
    if (snapshot) {
        auto copy = std::make_shared<BeamWeightNormsSnapshot>(*snapshot);
        copy->generation = next_gen;
        std::atomic_store_explicit(&slot->snapshot,
                                   std::shared_ptr<const BeamWeightNormsSnapshot>(copy),
                                   std::memory_order_release);
    } else {
        std::atomic_store_explicit(&slot->snapshot,
                                   std::shared_ptr<const BeamWeightNormsSnapshot>(),
                                   std::memory_order_release);
    }
    slot->generation.store(next_gen, std::memory_order_release);
}

std::shared_ptr<const BeamWeightNormsSnapshot>
FastSlowBridge::get_beam_weight_norms(const std::string& rest_prefix, double freq_start_hz,
                                      int num_local_freq) const {
    std::lock_guard<std::mutex> lk(_registry_mutex);
    const auto* slot = find_weight_norms_slot(rest_prefix, freq_start_hz, num_local_freq);
    if (!slot) {
        return {};
    }
    return std::atomic_load_explicit(&slot->snapshot, std::memory_order_acquire);
}

} // namespace charts_fast_slow
} // namespace kotekan
