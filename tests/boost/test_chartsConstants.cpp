#define BOOST_TEST_MODULE "test_chartsConstants"

#include "chartsConstants.hpp"

#include <boost/test/included/unit_test.hpp>
#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace c = kotekan::charts::constants;

#define CHECK_CONST(name, T, expected)                                                             \
    do {                                                                                           \
        static_assert(std::is_same_v<decltype(c::name), const T>,                                  \
                      #name " type mismatch");                                                     \
        BOOST_CHECK(c::name == (expected));                                                        \
    } while (0)

BOOST_AUTO_TEST_CASE(generated_constants_types_and_values) {
    CHECK_CONST(speed_of_light_m_per_s, double, 299792458.0);
    CHECK_CONST(k_dm, double, 4148.741601);
    CHECK_CONST(fpga_num_samp_fft, std::size_t, std::size_t{8192});
    CHECK_CONST(fpga_spectra_per_second, std::uint64_t, std::uint64_t{300000});
    CHECK_CONST(fpga_time_resolution_s, double, 8192.0 / 2457.6e6);
    CHECK_CONST(charts_channel_width_hz, float, 300000.0F);
    CHECK_CONST(charts_channel_width_mhz, float, 0.3F);
    CHECK_CONST(coarse_channel_bw_hz, double, 300000.0);
    CHECK_CONST(charts_frequency_start_hz, float, 300000000.0F);
    CHECK_CONST(subband0_freq_start_hz, double, 300.0e6);
    CHECK_CONST(charts_full_band_channels, std::size_t, std::size_t{672});
    CHECK_CONST(charts_default_spacing_m, float, 0.6F);
    CHECK_CONST(charts_total_antennas, std::size_t, std::size_t{256});

    CHECK_CONST(charts_caren_lat_deg, double, -33.4211146);
    CHECK_CONST(charts_caren_lon_deg, double, -70.8634710);
    CHECK_CONST(charts_caren_alt_m, double, 458.0);

    CHECK_CONST(charts_antenna_ref_lat_deg, double, -33.4212167);
    CHECK_CONST(charts_antenna_ref_lon_deg, double, -70.8637972);
    CHECK_CONST(charts_antenna_ref_alt_m, double, 458.0);

    CHECK_CONST(charts_calan_lat_deg, double, -33.39628);
    CHECK_CONST(charts_calan_lon_deg, double, -70.536695);
    CHECK_CONST(charts_calan_alt_m, double, 860.0);

    CHECK_CONST(cpt_sample_rate_mhz, double, 4915.2);
    CHECK_CONST(cpt_spectra_per_packet, std::size_t, std::size_t{4});
}

BOOST_AUTO_TEST_CASE(handwritten_constants_types_and_values) {
    CHECK_CONST(two_pi, double, 6.283185307179586476925286766559);
    CHECK_CONST(charts_shard_count, std::size_t, std::size_t{2});
    CHECK_CONST(charts_local_channels, std::size_t, std::size_t{336});
    CHECK_CONST(subband1_freq_start_hz, double, 400.8e6);
    CHECK_CONST(earth_rotation_rate_rad_per_s, double, 7.292115e-5);
    CHECK_CONST(j2000_epoch_offset_days, double, 10957.5);
    CHECK_CONST(gmst_base_hours, double, 18.697374558);
    CHECK_CONST(gmst_rate_hours_per_day, double, 24.06570982441908);

    static_assert(std::is_same_v<decltype(c::calibrated_antenna_positions_x), const float[4]>,
                  "calibrated_antenna_positions_x type mismatch");
    BOOST_CHECK(c::calibrated_antenna_positions_x[0] == 0.0F);
    BOOST_CHECK(c::calibrated_antenna_positions_x[1] == 0.6F);
    BOOST_CHECK(c::calibrated_antenna_positions_x[2] == 3.6F);
    BOOST_CHECK(c::calibrated_antenna_positions_x[3] == 4.2F);
}

BOOST_AUTO_TEST_CASE(helper_functions_available) {
    constexpr std::uint64_t t_us = c::fpga_spec_to_time0_us(300ULL, 0ULL, 0ULL);
    BOOST_CHECK_EQUAL(t_us, 1000ULL);

    const double gmst = c::gmst_hours_from_unix(1700000000.0);
    BOOST_CHECK_GE(gmst, 0.0);
    BOOST_CHECK_LT(gmst, 24.0);

    const double lst = c::lst_hours_from_unix(1700000000.0);
    BOOST_CHECK_GE(lst, 0.0);
    BOOST_CHECK_LT(lst, 24.0);
}
