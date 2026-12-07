#define BOOST_TEST_MODULE "test_chartsDispersedBaseband"

#include "chartsConstants.hpp"
#include "chartsDispersion.hpp"

#include <algorithm>
#include <array>
#include <boost/test/included/unit_test.hpp>
#include <cmath>
#include <cstdint>

namespace {

using kotekan::charts::DispersedWindow;
using kotekan::charts::dispersed_window;
using kotekan::charts::constants::charts_channel_width_hz;
using kotekan::charts::constants::charts_frequency_start_hz;
using kotekan::charts::constants::charts_full_band_channels;
using kotekan::charts::constants::fpga_spectra_per_second;
using kotekan::charts::constants::k_dm;

DispersedWindow reference_window(double freq_mhz, double half_width_mhz, double dm, double dm_error,
                                 double ref_freq_mhz, int64_t toa_spectrum, double toa_error_s,
                                 double width_s, double pad_s, double spectra_per_second) {
    const std::array<double, 2> freqs = {freq_mhz - half_width_mhz, freq_mhz + half_width_mhz};
    const std::array<double, 2> dms = {std::max(0.0, dm - dm_error), dm + dm_error};
    double lo = 0.0;
    double hi = 0.0;
    bool first = true;
    for (double f : freqs) {
        for (double d : dms) {
            const double delay = k_dm * d * (1.0 / (f * f) - 1.0 / (ref_freq_mhz * ref_freq_mhz));
            if (first) {
                lo = delay;
                hi = delay;
                first = false;
            } else {
                lo = std::min(lo, delay);
                hi = std::max(hi, delay);
            }
        }
    }
    const int64_t start = toa_spectrum
                          + static_cast<int64_t>(
                              std::floor(spectra_per_second * (lo - toa_error_s - pad_s)));
    const int64_t end = toa_spectrum
                        + static_cast<int64_t>(
                            std::ceil(spectra_per_second * (hi + width_s + toa_error_s + pad_s)));
    return {start, end};
}

} // namespace

BOOST_AUTO_TEST_CASE(dm_zero_reduces_to_common_interval) {
    const double R = static_cast<double>(fpga_spectra_per_second);
    const double f0 = static_cast<double>(charts_frequency_start_hz) / 1e6;
    const double step = static_cast<double>(charts_channel_width_hz) / 1e6;
    const double half = std::abs(step) / 2.0;
    const int64_t toa = 92118550560LL;
    const double width_s = 0.073;
    const int64_t expected_len = static_cast<int64_t>(std::ceil(R * width_s));

    for (size_t q : {size_t(0), size_t(100), charts_full_band_channels - 1}) {
        const double f = f0 + static_cast<double>(q) * step;
        const auto w = dispersed_window(f, half, 0.0, 0.0, f0 + 100.0, toa, 0.0, width_s, 0.0, R);
        BOOST_CHECK_EQUAL(w.start, toa);
        BOOST_CHECK_EQUAL(w.end, toa + expected_len);
    }
}

BOOST_AUTO_TEST_CASE(four_corners_below_at_and_above_ref_freq) {
    const double R = static_cast<double>(fpga_spectra_per_second);
    const double f0 = static_cast<double>(charts_frequency_start_hz) / 1e6;
    const double step = static_cast<double>(charts_channel_width_hz) / 1e6;
    const double half = std::abs(step) / 2.0;
    const double f_top = f0 + static_cast<double>(charts_full_band_channels - 1) * step;
    const double f_mid = f0 + 336.0 * step;
    const int64_t toa = 92118550560LL;

    // Reference at top, middle, and bottom of band, checking channels below, equal to, and above
    // ref_freq_mhz. When f == ref_freq_mhz, delay changes sign across the channel so both extremes
    // occur at dm + dm_error.
    for (double ref_freq : {f_top, f_mid, f0}) {
        for (double f : {f0, f_mid, f_top}) {
            const auto got =
                dispersed_window(f, half, 1000.0, 1.6, ref_freq, toa, 0.016, 0.1, 0.05, R);
            const auto exp =
                reference_window(f, half, 1000.0, 1.6, ref_freq, toa, 0.016, 0.1, 0.05, R);
            BOOST_CHECK_EQUAL(got.start, exp.start);
            BOOST_CHECK_EQUAL(got.end, exp.end);
            BOOST_CHECK_GT(got.end, got.start);
        }
    }

    // With positive DM, lower frequencies arrive later than higher frequencies.
    const auto w_low = dispersed_window(f0, half, 1000.0, 1.6, f_top, toa, 0.016, 0.1, 0.05, R);
    const auto w_high =
        dispersed_window(f_top, half, 1000.0, 1.6, f_top, toa, 0.016, 0.1, 0.05, R);
    BOOST_CHECK_GT(w_low.start, w_high.start);
}

BOOST_AUTO_TEST_CASE(dm_error_clamped_at_zero_and_window_never_shrinks) {
    const double R = 1000.0;
    const int64_t toa = 500000;
    const double half = 10.0;

    // dm_error > dm clamps lower DM corner to 0, never negative.
    for (double ref_freq : {300.0, 400.0, 500.0}) {
        for (double f : {320.0, 400.0, 480.0}) {
            const auto got = dispersed_window(f, half, 5.0, 12.0, ref_freq, toa, 0.01, 0.05, 0.02, R);
            const auto exp = reference_window(f, half, 5.0, 12.0, ref_freq, toa, 0.01, 0.05, 0.02, R);
            BOOST_CHECK_EQUAL(got.start, exp.start);
            BOOST_CHECK_EQUAL(got.end, exp.end);
        }
    }

    // Increasing dm_error must only widen (never shrink) the window regardless of ref_freq.
    for (double ref_freq : {300.0, 400.0, 500.0}) {
        for (double f : {320.0, 400.0, 480.0}) {
            const auto w0 = dispersed_window(f, half, 50.0, 0.0, ref_freq, toa, 0.0, 0.05, 0.0, R);
            const auto w1 = dispersed_window(f, half, 50.0, 2.0, ref_freq, toa, 0.0, 0.05, 0.0, R);
            const auto w2 = dispersed_window(f, half, 50.0, 8.0, ref_freq, toa, 0.0, 0.05, 0.0, R);
            BOOST_CHECK_LE(w1.start, w0.start);
            BOOST_CHECK_GE(w1.end, w0.end);
            BOOST_CHECK_LE(w2.start, w1.start);
            BOOST_CHECK_GE(w2.end, w1.end);
        }
    }
}

BOOST_AUTO_TEST_CASE(large_64bit_toa_preserves_integer_precision) {
    // Values above 2^53 would lose precision if converted to double before adding the offset.
    const double f0 = static_cast<double>(charts_frequency_start_hz) / 1e6;
    const double step = static_cast<double>(charts_channel_width_hz) / 1e6;
    const double half = std::abs(step) / 2.0;
    const double f_top = f0 + static_cast<double>(charts_full_band_channels - 1) * step;
    const double R = static_cast<double>(fpga_spectra_per_second);
    const int64_t toa = (int64_t(1) << 55) + 12345;
    const auto got = dispersed_window(f0, half, 10.0, 0.5, f_top, toa, 0.001, 0.02, 0.005, R);
    const auto exp = reference_window(f0, half, 10.0, 0.5, f_top, toa, 0.001, 0.02, 0.005, R);
    BOOST_CHECK_EQUAL(got.start, exp.start);
    BOOST_CHECK_EQUAL(got.end, exp.end);
}
