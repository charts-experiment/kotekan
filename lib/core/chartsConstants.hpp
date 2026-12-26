#ifndef KOTEKAN_CHARTS_CONSTANTS_HPP
#define KOTEKAN_CHARTS_CONSTANTS_HPP

#include <cmath>
#include <cstddef>
#include <cstdint>

namespace kotekan {
namespace charts {
namespace constants {

// Physical and Astrophysical Constants
inline constexpr double speed_of_light_m_per_s = 299'792'458.0;
inline constexpr double c_light_m_per_s = speed_of_light_m_per_s;
inline constexpr double k_dm = 4148.741601; // MHz^2 s / (pc cm^-3)
inline constexpr double two_pi = 6.283185307179586476925286766559;

// Instrumental & Sampling Constants
inline constexpr double adc_sampling_freq_hz = 2457.6e6;
inline constexpr double adc_sampling_freq_mhz = 2457.6;
inline constexpr std::size_t fpga_num_samp_fft = 8192;
inline constexpr std::uint64_t fpga_spectra_per_second = 300'000ULL;
inline constexpr double fpga_time_resolution_s =
    8192.0 / 2457.6e6; // ~3.3333333333333335 us ((10.0 / 3.0) * 1e-6)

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

// Band & Channel Specifications
inline constexpr float charts_channel_width_hz = 300'000.0F;
inline constexpr float charts_channel_width_mhz = 0.3F;
inline constexpr double coarse_channel_bw_hz = 300'000.0;
inline constexpr float charts_frequency_start_hz = 300'000'000.0F;
inline constexpr double subband0_freq_start_hz = 300.0e6;
inline constexpr double subband1_freq_start_hz = 400.8e6;
inline constexpr float charts_design_frequency_hz = 400'000'000.0F;
inline constexpr std::size_t charts_full_band_channels = 672;
inline constexpr double charts_frequency_end_hz =
    static_cast<double>(charts_frequency_start_hz)
    + static_cast<double>(charts_full_band_channels - 1U)
          * static_cast<double>(charts_channel_width_hz);
inline constexpr std::size_t charts_shard_count = 2;
inline constexpr std::size_t charts_local_channels =
    charts_full_band_channels / charts_shard_count; // 336
inline constexpr std::size_t charts_upchannelized_factor = 32;
inline constexpr std::size_t charts_upchannelized_channels =
    charts_full_band_channels * charts_upchannelized_factor; // 21504

// Telescope Geometry & Array Defaults
inline constexpr float charts_default_spacing_m = 0.6F;
inline constexpr std::size_t charts_total_antennas = 256;

// 4-Element Calibrated Solar Transit East-West Sub-Array
// Physical antenna IDs {0, 5, 32, 37} mapped to 1D baseline grid slots {0, 1, 6, 7} * 0.6m
inline constexpr int calibrated_antennas_sun_transit[4] = {0, 5, 32, 37};
inline constexpr float calibrated_antenna_positions_x[4] = {0.0F, 0.6F, 3.6F, 4.2F};

// Site Coordinates (Carén Observatory Site - Primary)
inline constexpr double charts_caren_lat_deg = -33.4211146;
inline constexpr double charts_caren_lon_deg = -70.8634710;
inline constexpr double charts_caren_alt_m = 458.0;

// Antenna Array Reference Coordinates (Observatorio Carén Array Center)
// Note: Offset ~30m from the Carén main station entrance coordinates above
inline constexpr double charts_antenna_ref_lat_deg = -33.4212167;
inline constexpr double charts_antenna_ref_lon_deg = -70.8637972;
inline constexpr double charts_antenna_ref_alt_m = 458.0;

// Site Coordinates (Calán Observatory Site)
inline constexpr double charts_calan_lat_deg = -33.39628;
inline constexpr double charts_calan_lon_deg = -70.536695;
inline constexpr double charts_calan_alt_m = 860.0;

// CPT Dual-Band Networking Constants
inline constexpr double cpt_sample_rate_mhz = 4915.2;
inline constexpr double cpt_delta_time_s = (10.0 / 3.0) * 1e-6;
inline constexpr std::size_t cpt_spectra_per_packet = 4;
inline constexpr std::size_t cpt_header_bytes = 64;
inline constexpr std::size_t cpt_data_words = 84;
inline constexpr std::size_t cpt_word_bytes = 64;
inline constexpr std::size_t cpt_expected_payload_bytes = cpt_data_words * cpt_word_bytes; // 5376
inline constexpr std::size_t cpt_udp_payload_bytes =
    cpt_header_bytes + cpt_expected_payload_bytes; // 5440
inline constexpr std::size_t cpt_net_header_bytes = 42;
inline constexpr std::size_t cpt_total_raw_packet_bytes =
    cpt_net_header_bytes + cpt_udp_payload_bytes; // 5482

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
