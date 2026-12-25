#include <m1infer/core/ane_prefill.hpp>

#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <stdexcept>
#include <string>

namespace m1infer::core {

namespace {

std::string lower(std::string s) {
    std::transform(s.begin(), s.end(), s.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return s;
}

std::string trim(const std::string& s) {
    const auto begin = s.find_first_not_of(" \t\r\n");
    if (begin == std::string::npos) {
        return {};
    }
    const auto end = s.find_last_not_of(" \t\r\n");
    return s.substr(begin, end - begin + 1);
}

} // namespace

AneShapeBuckets::AneShapeBuckets()
    : AneShapeBuckets(std::vector<std::uint32_t>(
          std::begin(kDefaultCapacities), std::end(kDefaultCapacities))) {}

AneShapeBuckets::AneShapeBuckets(std::vector<std::uint32_t> capacities) {
    if (capacities.empty()) {
        throw std::invalid_argument("AneShapeBuckets: at least one capacity is required");
    }
    for (const std::uint32_t c : capacities) {
        if (c == 0) {
            throw std::invalid_argument("AneShapeBuckets: capacities must be non-zero");
        }
    }
    std::sort(capacities.begin(), capacities.end());
    capacities.erase(std::unique(capacities.begin(), capacities.end()), capacities.end());
    capacities_ = std::move(capacities);
}

std::uint32_t AneShapeBuckets::capacity_for(std::uint32_t n_tokens) const {
    if (n_tokens == 0) {
        throw std::invalid_argument("AneShapeBuckets::capacity_for: n_tokens must be non-zero");
    }
    const auto it = std::lower_bound(capacities_.begin(), capacities_.end(), n_tokens);
    if (it == capacities_.end()) {
        throw std::out_of_range("AneShapeBuckets::capacity_for: n_tokens exceeds the largest bucket");
    }
    return *it;
}

bool AneShapeBuckets::fits(std::uint32_t n_tokens) const {
    return n_tokens != 0 && n_tokens <= capacities_.back();
}

std::uint32_t AneShapeBuckets::padding_for(std::uint32_t n_tokens) const {
    return capacity_for(n_tokens) - n_tokens;
}

std::uint32_t AneShapeBuckets::max_capacity() const {
    return capacities_.back();
}

std::uint32_t AneShapeBuckets::largest_fitting(std::uint32_t limit) const {
    std::uint32_t best = 0;
    for (const std::uint32_t c : capacities_) {
        if (c <= limit) {
            best = c;
        }
    }
    return best;
}

AnePrefillConfig AnePrefillConfig::from_env(const char* enable_value,
                                            const char* buckets_value,
                                            const char* cache_dir_value) {
    const char* enable_raw = enable_value != nullptr ? enable_value : std::getenv(kEnableEnv);
    const char* buckets_raw = buckets_value != nullptr ? buckets_value : std::getenv(kBucketsEnv);
    const char* cache_dir_raw =
        cache_dir_value != nullptr ? cache_dir_value : std::getenv(kCacheDirEnv);

    AnePrefillConfig cfg;
    if (enable_raw != nullptr) {
        const std::string v = lower(trim(enable_raw));
        cfg.enabled = v == "1" || v == "true" || v == "yes" || v == "on";
    }
    if (cache_dir_raw != nullptr) {
        cfg.cache_dir = trim(cache_dir_raw);
    }
    if (buckets_raw != nullptr) {
        const std::string raw = trim(buckets_raw);
        std::vector<std::uint32_t> buckets;
        std::size_t pos = 0;
        while (!raw.empty() && pos <= raw.size()) {
            const std::size_t comma = raw.find(',', pos);
            const std::string token =
                trim(raw.substr(pos, comma == std::string::npos ? std::string::npos : comma - pos));
            if (!token.empty()) {
                std::size_t consumed = 0;
                unsigned long value = 0;
                try {
                    value = std::stoul(token, &consumed, 10);
                } catch (const std::out_of_range&) {
                    throw std::invalid_argument("AnePrefillConfig: invalid bucket '" + token + "'");
                }
                if (consumed != token.size() || value == 0 || value > 0xFFFFFFFFul) {
                    throw std::invalid_argument("AnePrefillConfig: invalid bucket '" + token + "'");
                }
                buckets.push_back(static_cast<std::uint32_t>(value));
            }
            if (comma == std::string::npos) {
                break;
            }
            pos = comma + 1;
        }
        if (!buckets.empty()) {
            cfg.buckets = AneShapeBuckets(std::move(buckets));
        }
    }
    return cfg;
}

} // namespace m1infer::core
