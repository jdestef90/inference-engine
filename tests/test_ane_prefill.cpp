// Static-shape bucketing for ANE prefill (ticket #214).
//
// Pure host-side logic: maps a prefill chunk length to the compiled ANE shape
// bucket and parses the default-off runtime switch. No Metal/ANE needed.

#include <m1infer/core/ane_prefill.hpp>

#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include <doctest/doctest.h>

#include <cstdint>
#include <stdexcept>
#include <vector>

using m1infer::core::AnePrefillConfig;
using m1infer::core::AneShapeBuckets;

TEST_CASE("default buckets are sorted powers of two up to the 2048 chunk") {
    const AneShapeBuckets b;
    CHECK(b.capacities() == std::vector<std::uint32_t>{64, 128, 256, 512, 1024, 2048});
    CHECK(b.max_capacity() == 2048);
}

TEST_CASE("constructor sorts and de-duplicates") {
    const AneShapeBuckets b(std::vector<std::uint32_t>{512, 64, 512, 128, 64});
    CHECK(b.capacities() == std::vector<std::uint32_t>{64, 128, 512});
}

TEST_CASE("constructor rejects empty and zero capacities") {
    CHECK_THROWS_AS(AneShapeBuckets(std::vector<std::uint32_t>{}), std::invalid_argument);
    CHECK_THROWS_AS(AneShapeBuckets(std::vector<std::uint32_t>{0, 128}), std::invalid_argument);
}

TEST_CASE("capacity_for rounds up to the smallest bucket") {
    const AneShapeBuckets b(std::vector<std::uint32_t>{64, 128, 256});
    CHECK(b.capacity_for(1) == 64);
    CHECK(b.capacity_for(64) == 64);
    CHECK(b.capacity_for(65) == 128);
    CHECK(b.capacity_for(128) == 128);
    CHECK(b.capacity_for(129) == 256);
    CHECK(b.capacity_for(256) == 256);
}

TEST_CASE("capacity_for rejects zero and out-of-range lengths") {
    const AneShapeBuckets b(std::vector<std::uint32_t>{64, 128});
    CHECK_THROWS_AS(b.capacity_for(0), std::invalid_argument);
    CHECK_THROWS_AS(b.capacity_for(129), std::out_of_range);
}

TEST_CASE("fits and padding_for agree with capacity_for") {
    const AneShapeBuckets b(std::vector<std::uint32_t>{64, 128, 256});
    CHECK_FALSE(b.fits(0));
    CHECK(b.fits(1));
    CHECK(b.fits(256));
    CHECK_FALSE(b.fits(257));
    CHECK(b.padding_for(64) == 0);
    CHECK(b.padding_for(65) == 63);
    CHECK(b.padding_for(200) == 56);
}

TEST_CASE("largest_fitting picks the biggest bucket not over the limit") {
    const AneShapeBuckets b(std::vector<std::uint32_t>{64, 128, 256, 512});
    CHECK(b.largest_fitting(0) == 0);
    CHECK(b.largest_fitting(63) == 0);
    CHECK(b.largest_fitting(64) == 64);
    CHECK(b.largest_fitting(300) == 256);
    CHECK(b.largest_fitting(100000) == 512);
}

TEST_CASE("config is off by default and accepts truthy enable values") {
    const AnePrefillConfig off = AnePrefillConfig::from_env("", "");
    CHECK_FALSE(off.enabled);
    CHECK(off.buckets.max_capacity() == 2048);

    for (const char* v : {"1", "true", "TRUE", "yes", "on", " on "}) {
        CHECK(AnePrefillConfig::from_env(v, "").enabled);
    }
    for (const char* v : {"0", "false", "no", "off", "maybe"}) {
        CHECK_FALSE(AnePrefillConfig::from_env(v, "").enabled);
    }
}

TEST_CASE("config parses a bucket override and rejects malformed lists") {
    const AnePrefillConfig cfg = AnePrefillConfig::from_env("1", "128, 512,1024");
    CHECK(cfg.enabled);
    CHECK(cfg.buckets.capacities() == std::vector<std::uint32_t>{128, 512, 1024});

    CHECK_THROWS_AS(AnePrefillConfig::from_env("1", "128,,0"), std::invalid_argument);
    CHECK_THROWS_AS(AnePrefillConfig::from_env("1", "abc"), std::invalid_argument);
    // A numeric overflow is reported as a malformed bucket, not std::out_of_range.
    CHECK_THROWS_AS(AnePrefillConfig::from_env("1", "999999999999999999999999"),
                    std::invalid_argument);
    // An empty override keeps the defaults.
    CHECK(AnePrefillConfig::from_env("1", "").buckets.max_capacity() == 2048);
}

TEST_CASE("config reads M1INFER_ANE_CACHE_DIR override") {
    const AnePrefillConfig dflt = AnePrefillConfig::from_env("0", "", "");
    CHECK(dflt.cache_dir.empty());

    const AnePrefillConfig custom =
        AnePrefillConfig::from_env("1", "64,128", "  /tmp/custom-ane-cache  ");
    CHECK(custom.enabled);
    CHECK(custom.cache_dir == "/tmp/custom-ane-cache");
    CHECK(custom.buckets.capacities() == std::vector<std::uint32_t>{64, 128});
}
