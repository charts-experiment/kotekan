#ifndef CHARTS_DISPERSION_HPP
#define CHARTS_DISPERSION_HPP

#include "chartsConstants.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>

namespace kotekan::charts {

/// Spectrum interval [start, end) of one channel in a dispersed baseband capture.
struct DispersedWindow {
    int64_t start;
    int64_t end;
};

/**
 * @brief Window of one channel that contains a burst of the given DM.
 *
 * The burst reaches @p ref_freq_mhz at spectrum @p toa_spectrum. The window covers the
 * dispersion delay over the whole channel (centre @p freq_mhz, half-width @p half_width_mhz)
 * and over DM within @p dm_error (DM clipped at 0), widened by @p width_s at its end and by
 * @p toa_error_s and @p pad_s on both sides. Frequencies in MHz, times in seconds.
 * Arguments are not validated.
 */
inline DispersedWindow dispersed_window(double freq_mhz, double half_width_mhz, double dm,
                                        double dm_error, double ref_freq_mhz, int64_t toa_spectrum,
                                        double toa_error_s, double width_s, double pad_s,
                                        double spectra_per_second) {
    const double ref_term = 1.0 / (ref_freq_mhz * ref_freq_mhz);
    double lo = INFINITY;
    double hi = -INFINITY;
    for (double f : {freq_mhz - half_width_mhz, freq_mhz + half_width_mhz}) {
        for (double d : {std::max(0.0, dm - dm_error), dm + dm_error}) {
            const double delay = constants::k_dm * d * (1.0 / (f * f) - ref_term);
            lo = std::min(lo, delay);
            hi = std::max(hi, delay);
        }
    }
    const double R = spectra_per_second;
    return {toa_spectrum + static_cast<int64_t>(std::floor(R * (lo - toa_error_s - pad_s))),
            toa_spectrum
                + static_cast<int64_t>(std::ceil(R * (hi + width_s + toa_error_s + pad_s)))};
}

} // namespace kotekan::charts

#endif
