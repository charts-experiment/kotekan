#define BOOST_TEST_MODULE "test_chartsMetadataGolden"

#include "chartsMetadata.hpp"
#include "kotekanLoggingFixture.hpp"

#include <boost/test/included/unit_test.hpp>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

BOOST_GLOBAL_FIXTURE(kotekan_logging_fixture);

namespace {

constexpr std::size_t kHeaderSizeBytes = 3032;
constexpr std::size_t kLengthPrefixBytes = 4;
constexpr std::size_t kFixtureSizeBytes = kLengthPrefixBytes + kHeaderSizeBytes;

std::vector<char> load_fixture() {
    const std::string path = std::string(TEST_DATA_DIR) + "/charts_corr_metadata_golden.bin";
    std::ifstream in(path, std::ios::binary);
    BOOST_REQUIRE_MESSAGE(in.is_open(), "Failed to open fixture: " << path);

    std::vector<char> data((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    BOOST_REQUIRE_EQUAL(data.size(), kFixtureSizeBytes);
    return data;
}

std::string dim_name_to_string(const char (&raw)[CHARTS_META_MAX_DIMNAME]) {
    return std::string(raw, strnlen(raw, CHARTS_META_MAX_DIMNAME));
}

} // namespace

BOOST_AUTO_TEST_CASE(charts_metadata_golden_round_trip) {
    const std::vector<char> raw = load_fixture();

    // Leading little-endian uint32 length prefix written by rawFileWrite.
    const std::uint32_t prefix_len =
        static_cast<std::uint32_t>(static_cast<unsigned char>(raw[0]))
        | (static_cast<std::uint32_t>(static_cast<unsigned char>(raw[1])) << 8)
        | (static_cast<std::uint32_t>(static_cast<unsigned char>(raw[2])) << 16)
        | (static_cast<std::uint32_t>(static_cast<unsigned char>(raw[3])) << 24);
    BOOST_REQUIRE_EQUAL(prefix_len, kHeaderSizeBytes);

    const char* payload = raw.data() + kLengthPrefixBytes;

    chartsMetadata meta;
    BOOST_CHECK_EQUAL(meta.get_serialized_size(), kHeaderSizeBytes);
    BOOST_REQUIRE_EQUAL(meta.set_from_bytes(payload, kHeaderSizeBytes), kHeaderSizeBytes);

    // Pre-fill with 0xFF so uninitialized padding bytes would cause a mismatch.
    std::vector<char> out(kHeaderSizeBytes, static_cast<char>(0xFF));
    BOOST_REQUIRE_EQUAL(meta.serialize(out.data()), kHeaderSizeBytes);
    BOOST_CHECK_EQUAL(std::memcmp(out.data(), payload, kHeaderSizeBytes), 0);

    // Verify decoded metadata fields.
    BOOST_CHECK_EQUAL(meta.get_fpga_seq_num(), 227389593600LL);
    BOOST_CHECK_EQUAL(meta.get_time0_fpga(), 1797947120312027LL);

    const timeval tv = meta.get_first_packet_recv_time();
    BOOST_CHECK_EQUAL(tv.tv_sec, 1797947120);
    BOOST_CHECK_EQUAL(tv.tv_usec, 317254);

    BOOST_CHECK_EQUAL(meta.get_time_downsampling_fpga(), 1);
    BOOST_CHECK_EQUAL(meta.get_lost_timesamples(), 0);
    BOOST_CHECK(!meta.has_frame_counter());

    const std::vector<int> freqs = meta.get_coarse_freq();
    BOOST_REQUIRE_EQUAL(freqs.size(), 336U);
    for (int i = 0; i < 336; ++i) {
        BOOST_CHECK_EQUAL(freqs[static_cast<std::size_t>(i)], i);
    }

    BOOST_REQUIRE_EQUAL(meta.dims, 3);
    BOOST_CHECK_EQUAL(dim_name_to_string(meta.dim_name[0]), "T");
    BOOST_CHECK_EQUAL(dim_name_to_string(meta.dim_name[1]), "F");
    BOOST_CHECK_EQUAL(dim_name_to_string(meta.dim_name[2]), "E");
}
