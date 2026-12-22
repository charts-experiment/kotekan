#ifndef KOTEKAN_CHARTS_CONSTANTS_HPP
#define KOTEKAN_CHARTS_CONSTANTS_HPP

#include <cmath>
#include <cstddef>
#include <cstdint>

namespace kotekan {
namespace charts {
namespace constants {

// Instrument and site values. Don't edit them here: change charts-constants, then run
// charts/scripts/gen_charts_constants.py.
// BEGIN GENERATED from charts-constants

// Speed of light, and dispersion constant in MHz^2 s / (pc cm^-3)
inline constexpr double speed_of_light_m_per_s = 299792458.0;
inline constexpr double k_dm = 4148.741601;

// Sampling: FFT length, spectra per second and duration of a spectrum
inline constexpr std::size_t fpga_num_samp_fft = 8192;
inline constexpr std::uint64_t fpga_spectra_per_second = 300000;
inline constexpr double fpga_time_resolution_s = 3.3333333333333333e-06;

// Coarse channels: width, centre of channel 0 and number of channels
inline constexpr float charts_channel_width_hz = 300000.0F;
inline constexpr float charts_channel_width_mhz = 0.3F;
inline constexpr double coarse_channel_bw_hz = 300000.0;
inline constexpr float charts_frequency_start_hz = 300000000.0F;
inline constexpr double subband0_freq_start_hz = 300000000.0;
inline constexpr std::size_t charts_full_band_channels = 672;

// Array: nominal antenna spacing and design number of antennas
inline constexpr float charts_default_spacing_m = 0.6F;
inline constexpr std::size_t charts_total_antennas = 256;

// Caren station
inline constexpr double charts_caren_lat_deg = -33.4211146;
inline constexpr double charts_caren_lon_deg = -70.863471;
inline constexpr double charts_caren_alt_m = 458.0;

// Antenna 0, the origin of the array, about 30 m from the station coordinates above
inline constexpr double charts_antenna_ref_lat_deg = -33.4212167;
inline constexpr double charts_antenna_ref_lon_deg = -70.8637972;
inline constexpr double charts_antenna_ref_alt_m = 458.0;

// Calan observatory
inline constexpr double charts_calan_lat_deg = -33.39628;
inline constexpr double charts_calan_lon_deg = -70.536695;
inline constexpr double charts_calan_alt_m = 860.0;

// CPT dual-band packets
inline constexpr double cpt_sample_rate_mhz = 4915.2;
inline constexpr std::size_t cpt_spectra_per_packet = 4;

// END GENERATED

inline constexpr double two_pi = 6.283185307179586476925286766559;

// The band is split into two halves, one per network port of a node
inline constexpr std::size_t charts_shard_count = 2;
inline constexpr std::size_t charts_local_channels =
    charts_full_band_channels / charts_shard_count; // 336
inline constexpr double subband1_freq_start_hz = 400.8e6;

// Centre of the last coarse channel
inline constexpr double charts_frequency_end_hz =
    static_cast<double>(charts_frequency_start_hz)
    + static_cast<double>(charts_full_band_channels - 1U)
          * static_cast<double>(charts_channel_width_hz);

// East-west positions (m) of physical antennas 0, 5, 32 and 37 in the solar transit sub-array
inline constexpr float calibrated_antenna_positions_x[4] = {0.0F, 0.6F, 3.6F, 4.2F};

/// Convert an FPGA spectrum sequence number to UNIX UTC microseconds using a locked
/// (anchor_spec, anchor_total_specs) GPS reference where 1 spectrum = 10/3 us.
/// Rounds to the nearest integer microsecond; exact (0 us error) whenever the step
/// from anchor_spec is divisible by 3 spectra (10 us).
inline constexpr std::uint64_t fpga_spec_to_time0_us(std::uint64_t spec, std::uint64_t anchor_spec,
                                                     std::uint64_t anchor_total_specs) {
    const std::int64_t delta_specs =
        static_cast<std::int64_t>(spec) - static_cast<std::int64_t>(anchor_spec);
    const std::int64_t total_specs = static_cast<std::int64_t>(anchor_total_specs) + delta_specs;
    if (total_specs <= 0) {
        return 0;
    }
    return (static_cast<std::uint64_t>(total_specs) * 10ULL + 1ULL) / 3ULL;
}

// Astrometry & Earth Rotation Constants
inline constexpr double earth_rotation_rate_rad_per_s = 7.292115e-5;
inline constexpr double j2000_epoch_offset_days = 10957.5;
inline constexpr double gmst_base_hours = 18.697374558;
inline constexpr double gmst_rate_hours_per_day = 24.06570982441908;

inline double gmst_hours_from_unix(double unix_s) {
    const double d = unix_s / 86400.0 - j2000_epoch_offset_days;
    double gmst = std::fmod(gmst_base_hours + gmst_rate_hours_per_day * d, 24.0);
    if (gmst < 0.0) {
        gmst += 24.0;
    }
    return gmst;
}

inline double lst_hours_from_unix(double unix_s, double lon_deg = charts_caren_lon_deg) {
    double lst = std::fmod(gmst_hours_from_unix(unix_s) + lon_deg / 15.0, 24.0);
    if (lst < 0.0) {
        lst += 24.0;
    }
    return lst;
}

} // namespace constants
} // namespace charts
} // namespace kotekan

#endif // KOTEKAN_CHARTS_CONSTANTS_HPP
