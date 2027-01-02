// Unit tests for ANE Prefill Bundle cache keys, manifest round-trip,
// per-layer .mlpackage cleanup, and serve/bench compile-free invariant (#245).

#include <m1infer/core/ane_bundle.hpp>

#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include <doctest/doctest.h>

#include <cstdint>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unistd.h>
#include <vector>

using namespace m1infer::core;

namespace {

struct ScopedTempDir {
    std::filesystem::path path;
    explicit ScopedTempDir(const char* prefix) {
        path = std::filesystem::temp_directory_path() /
               (std::string(prefix) + "_" + std::to_string(getpid()));
        std::error_code ec;
        std::filesystem::remove_all(path, ec);
        std::filesystem::create_directories(path);
    }
    ~ScopedTempDir() {
        std::error_code ec;
        std::filesystem::remove_all(path, ec);
    }
};

AneGdnLayerSpec make_tiny_gdn_spec(std::uint32_t m = 8) {
    constexpr std::uint32_t D = 16;
    constexpr std::uint32_t F = 32;
    constexpr std::uint32_t Q = 32;
    constexpr std::uint32_t G = 16;
    constexpr std::uint32_t H = 4;

    auto mk_w = [](std::uint32_t n, std::uint32_t k) {
        std::vector<float> f32(static_cast<std::size_t>(n) * k, 0.01f);
        return quantize_linear_u8_per_channel(f32.data(), n, k);
    };

    AneGdnLayerSpec s;
    s.bucket_tokens = m;
    s.d_model = D;
    s.d_ff = F;
    s.qkv_dim = Q;
    s.gate_dim = G;
    s.ssm_heads = H;
    s.rms_norm_eps = 1e-6f;
    s.w_qkv = mk_w(Q, D);
    s.w_gate = mk_w(G, D);
    s.w_alpha = mk_w(H, D);
    s.w_beta = mk_w(H, D);
    s.w_ssm_out = mk_w(D, G);
    s.w_post_norm_f16.assign(D, 0x3C00u); // fp16 1.0
    s.w_ffn_gate = mk_w(F, D);
    s.w_ffn_up = mk_w(F, D);
    s.w_ffn_down = mk_w(D, F);
    return s;
}

std::string read_text(const std::filesystem::path& p) {
    std::ifstream in(p, std::ios::binary);
    REQUIRE_MESSAGE(in.good(), "failed to read " << p.string());
    std::ostringstream oss;
    oss << in.rdbuf();
    return oss.str();
}

void check_no_compile_tokens_in_dir(const std::filesystem::path& dir) {
    for (const auto& entry : std::filesystem::recursive_directory_iterator(dir)) {
        if (!entry.is_regular_file()) continue;
        const auto ext = entry.path().extension();
        if (ext != ".cpp" && ext != ".cc" && ext != ".mm" && ext != ".hpp" && ext != ".h") {
            continue;
        }
        const std::string text = read_text(entry.path());
        CHECK_MESSAGE(text.find("compileModelAtURL") == std::string::npos,
                      "unexpected compileModelAtURL in " << entry.path().string());
        CHECK_MESSAGE(text.find("ANECompilerService") == std::string::npos,
                      "unexpected ANECompilerService in " << entry.path().string());
    }
}

} // namespace

TEST_CASE("ANE cache key is deterministic and invalidates on every input dimension") {
    const AneCacheKeyInputs base{
        .model_fingerprint = "abc123model",
        .bucket_shapes = {64, 128, 256},
        .os_version = "Version 26.6.2 (Build 25G100)",
        .gpu_name = "Apple M1",
        .quant_scheme = "linear_u8_per_channel",
    };

    const std::string k0 = compute_ane_cache_key(base);
    CHECK(k0.size() == 32u);
    CHECK(compute_ane_cache_key(base) == k0);

    // Order-insensitive and deduplicated bucket list produces the same key.
    auto reordered = base;
    reordered.bucket_shapes = {256, 64, 128, 64};
    CHECK(compute_ane_cache_key(reordered) == k0);

    // Invalidations:
    auto diff_model = base;
    diff_model.model_fingerprint = "def456model";
    CHECK(compute_ane_cache_key(diff_model) != k0);

    auto diff_buckets = base;
    diff_buckets.bucket_shapes = {64, 128, 512};
    CHECK(compute_ane_cache_key(diff_buckets) != k0);

    auto diff_os = base;
    diff_os.os_version = "Version 27.0 (Build 26A1)";
    CHECK(compute_ane_cache_key(diff_os) != k0);

    auto diff_gpu = base;
    diff_gpu.gpu_name = "Apple M2";
    CHECK(compute_ane_cache_key(diff_gpu) != k0);

    auto diff_quant = base;
    diff_quant.quant_scheme = "palettize4_kmeans";
    CHECK(compute_ane_cache_key(diff_quant) != k0);
}

TEST_CASE("ANE bundle manifest round-trips and writes atomically") {
    AneBundleManifest m;
    m.schema_version = kAneBundleManifestSchemaVersion;
    m.cache_key = "0123456789abcdef0123456789abcdef";
    m.quant_scheme = std::string(kAneQuantSchemeU8PerChannel);
    m.architecture = "qwen35";
    m.model_fingerprint = "deadbeef";
    m.os_version = "Version 26.6.2 (Build 25G100)";
    m.gpu_name = "Apple M1";
    m.bucket_shapes = {64, 128};
    m.layers = {
        {0, "gdn", 64, true, "layers/blk_0_m64.mlmodelc", 1024},
        {0, "gdn", 128, true, "layers/blk_0_m128.mlmodelc", 2048},
        {3, "full_attn", 64, false, "", 0},
    };
    m.total_bytes = 3072;

    ScopedTempDir td("m1infer_test_ane_manifest");
    const auto manifest_path = td.path / "bundle" / "bundle_manifest.json";
    write_ane_bundle_manifest_atomic(manifest_path, m);

    CHECK(std::filesystem::exists(manifest_path));
    CHECK(!std::filesystem::exists(manifest_path.string() + ".tmp"));

    const AneBundleManifest round = parse_ane_bundle_manifest(read_text(manifest_path));
    CHECK(round.schema_version == m.schema_version);
    CHECK(round.cache_key == m.cache_key);
    CHECK(round.quant_scheme == m.quant_scheme);
    CHECK(round.architecture == m.architecture);
    CHECK(round.model_fingerprint == m.model_fingerprint);
    CHECK(round.os_version == m.os_version);
    CHECK(round.gpu_name == m.gpu_name);
    CHECK(round.bucket_shapes == m.bucket_shapes);
    CHECK(round.total_bytes == m.total_bytes);
    REQUIRE(round.layers.size() == 3u);
    CHECK(round.layers[0].layer_index == 0u);
    CHECK(round.layers[0].kind == "gdn");
    CHECK(round.layers[0].bucket_tokens == 64u);
    CHECK(round.layers[0].compiled == true);
    CHECK(round.layers[0].mlmodelc_path == "layers/blk_0_m64.mlmodelc");
    CHECK(round.layers[0].bytes == 1024u);
    CHECK(round.layers[2].layer_index == 3u);
    CHECK(round.layers[2].kind == "full_attn");
    CHECK(round.layers[2].compiled == false);
    CHECK(round.layers[2].bytes == 0u);

    CHECK_THROWS_AS(parse_ane_bundle_manifest("{}"), std::runtime_error);
}

TEST_CASE("Intermediate .mlpackage is deleted immediately after compile (success and error)") {
    ScopedTempDir td("m1infer_test_ane_cleanup");
    const AneGdnLayerSpec spec = make_tiny_gdn_spec(8);

    const auto pkg0 = td.path / "staging" / "blk_0_m8.mlpackage";
    const auto out0 = td.path / "layers" / "blk_0_m8.mlmodelc";
    bool existed_during_compile = false;
    const std::uint64_t bytes = emit_compile_and_cleanup_gdn_layer(
        spec, pkg0, out0,
        [&](const std::filesystem::path& pkg, const std::filesystem::path& dst) -> std::uint64_t {
            existed_during_compile = std::filesystem::exists(pkg / "Manifest.json");
            std::filesystem::create_directories(dst);
            std::ofstream f(dst / "weights.bin", std::ios::binary);
            f << "compiled";
            f.close();
            return directory_size_bytes(dst);
        });
    CHECK(existed_during_compile);
    CHECK(!std::filesystem::exists(pkg0));
    CHECK(std::filesystem::exists(out0 / "weights.bin"));
    CHECK(bytes == 8u);

    // Also deleted if compile callback throws.
    const auto pkg1 = td.path / "staging" / "blk_1_m8.mlpackage";
    const auto out1 = td.path / "layers" / "blk_1_m8.mlmodelc";
    CHECK_THROWS_AS(
        emit_compile_and_cleanup_gdn_layer(
            spec, pkg1, out1,
            [](const std::filesystem::path&, const std::filesystem::path&) -> std::uint64_t {
                throw std::runtime_error("simulated compile failure");
            }),
        std::runtime_error);
    CHECK(!std::filesystem::exists(pkg1));
}

TEST_CASE("ANE CSV list parsers normalize and reject invalid input") {
    CHECK(parse_bucket_shape_list("256, 64, 128, 64") == std::vector<std::uint32_t>{64, 128, 256});
    CHECK_THROWS_AS(parse_bucket_shape_list("0,64"), std::invalid_argument);
    CHECK_THROWS_AS(parse_bucket_shape_list("abc"), std::invalid_argument);

    CHECK(parse_layer_index_list("2,0,1,0") == std::vector<std::uint32_t>{0, 1, 2});
    CHECK_THROWS_AS(parse_layer_index_list("1,,2"), std::invalid_argument);
}

TEST_CASE("serve and bench libraries and sources contain no compileModelAtURL path") {
    const std::filesystem::path src_root = M1INFER_SOURCE_DIR "/src";
    check_no_compile_tokens_in_dir(src_root / "core");
    check_no_compile_tokens_in_dir(src_root / "metal");
    check_no_compile_tokens_in_dir(src_root / "server");

    for (const char* name : {"bench.hpp", "bench.cpp"}) {
        const std::string text = read_text(src_root / "cli" / name);
        CHECK(text.find("compileModelAtURL") == std::string::npos);
        CHECK(text.find("ANECompilerService") == std::string::npos);
    }

    // Confirm src/cli/main.cpp references ane_compile_mlpackage_offline only in run_pack.
    const std::string main_cpp = read_text(src_root / "cli" / "main.cpp");
    CHECK(main_cpp.find("compileModelAtURL") == std::string::npos);
    CHECK(main_cpp.find("ANECompilerService") == std::string::npos);
    const std::size_t serve_pos = main_cpp.find("int run_serve(");
    const std::size_t pack_pos = main_cpp.find("int run_pack(");
    REQUIRE(serve_pos != std::string::npos);
    REQUIRE(pack_pos != std::string::npos);
    REQUIRE(serve_pos < pack_pos);
    const std::string serve_body = main_cpp.substr(serve_pos, pack_pos - serve_pos);
    CHECK(serve_body.find("ane_compile") == std::string::npos);
    CHECK(serve_body.find("ane_offline_compile") == std::string::npos);
}

TEST_CASE("load_ane_bundle_manifest validates cache key, schema, quant, and .mlmodelc files") {
    ScopedTempDir td("m1infer_test_ane_bundle_load");
    const std::string cache_key = "0123456789abcdef0123456789abcdef";

    // Missing bundle dir.
    {
        const auto res = load_ane_bundle_manifest(td.path, cache_key);
        CHECK_FALSE(res.found);
        CHECK(!res.reason.empty());
    }

    const auto bundle_dir = td.path / cache_key;
    std::filesystem::create_directories(bundle_dir);

    // Missing manifest.
    {
        const auto res = load_ane_bundle_manifest(td.path, cache_key);
        CHECK_FALSE(res.found);
    }

    // Corrupt manifest.
    {
        std::ofstream out(bundle_dir / "bundle_manifest.json", std::ios::binary);
        out << "{not valid json";
        out.close();
        const auto res = load_ane_bundle_manifest(td.path, cache_key);
        CHECK_FALSE(res.found);
    }

    auto make_valid_manifest = [&]() {
        AneBundleManifest m;
        m.schema_version = kAneBundleManifestSchemaVersion;
        m.cache_key = cache_key;
        m.quant_scheme = std::string(kAneQuantSchemeU8PerChannel);
        m.architecture = "qwen35";
        m.model_fingerprint = "fp-test";
        m.os_version = "macOS 26.6.2";
        m.gpu_name = "Apple M1";
        m.bucket_shapes = {64};
        m.total_bytes = 24u * 1024u;
        for (std::uint32_t l = 0; l < 32; ++l) {
            AneBundleLayerEntry e;
            e.layer_index = l;
            const bool is_full = ((l + 1u) % 4u) == 0u;
            e.kind = is_full ? "full_attn" : "gdn";
            e.bucket_tokens = 64u;
            e.compiled = !is_full;
            if (e.compiled) {
                e.mlmodelc_path = "layers/blk_" + std::to_string(l) + "_m64.mlmodelc";
                e.bytes = 1024u;
            }
            m.layers.push_back(std::move(e));
        }
        return m;
    };

    // Cache key mismatch.
    {
        AneBundleManifest bad = make_valid_manifest();
        bad.cache_key = "ffffffffffffffffffffffffffffffff";
        write_ane_bundle_manifest_atomic(bundle_dir / "bundle_manifest.json", bad);
        const auto res = load_ane_bundle_manifest(td.path, cache_key);
        CHECK_FALSE(res.found);
    }

    // Schema version mismatch.
    {
        AneBundleManifest bad = make_valid_manifest();
        bad.schema_version = 999u;
        write_ane_bundle_manifest_atomic(bundle_dir / "bundle_manifest.json", bad);
        const auto res = load_ane_bundle_manifest(td.path, cache_key);
        CHECK_FALSE(res.found);
    }

    // Quant scheme mismatch.
    {
        AneBundleManifest bad = make_valid_manifest();
        bad.quant_scheme = "linear_u4_per_channel";
        write_ane_bundle_manifest_atomic(bundle_dir / "bundle_manifest.json", bad);
        const auto res = load_ane_bundle_manifest(td.path, cache_key);
        CHECK_FALSE(res.found);
    }

    // Missing compiled .mlmodelc directories on disk.
    const AneBundleManifest valid = make_valid_manifest();
    write_ane_bundle_manifest_atomic(bundle_dir / "bundle_manifest.json", valid);
    {
        const auto res = load_ane_bundle_manifest(td.path, cache_key);
        CHECK_FALSE(res.found);
    }

    // Populate all 24 GDN .mlmodelc fixture directories.
    for (const auto& entry : valid.layers) {
        if (entry.compiled) {
            std::filesystem::create_directories(bundle_dir / entry.mlmodelc_path);
        }
    }
    {
        const auto res = load_ane_bundle_manifest(td.path, cache_key);
        CHECK(res.found);
        CHECK(res.bundle_dir == bundle_dir);
        CHECK(res.manifest.layers.size() == 32u);
        CHECK(res.manifest.total_bytes == 24u * 1024u);
    }
}

namespace {

std::filesystem::path write_tiny_gdn_gguf(const std::filesystem::path& dir) {
    constexpr std::uint32_t D = 16;
    constexpr std::uint32_t F = 32;
    constexpr std::uint32_t Q = 32;
    constexpr std::uint32_t G = 16;
    constexpr std::uint32_t H = 4;

    struct TensorDef {
        std::string name;
        std::vector<std::uint64_t> dims;
    };
    const std::vector<TensorDef> tensors = {
        {"blk.0.attn_qkv.weight", {D, Q}},
        {"blk.0.attn_gate.weight", {D, G}},
        {"blk.0.ssm_alpha.weight", {D, H}},
        {"blk.0.ssm_beta.weight", {D, H}},
        {"blk.0.ssm_out.weight", {G, D}},
        {"blk.0.post_attention_norm.weight", {D}},
        {"blk.0.ffn_gate.weight", {D, F}},
        {"blk.0.ffn_up.weight", {D, F}},
        {"blk.0.ffn_down.weight", {F, D}},
        // blk.1 is full_attn (no attn_qkv / ssm_out)
        {"blk.1.attn_norm.weight", {D}},
    };

    std::vector<std::uint8_t> buf;
    auto append = [&](const void* p, std::size_t n) {
        const auto* b = static_cast<const std::uint8_t*>(p);
        buf.insert(buf.end(), b, b + n);
    };
    auto write_u32 = [&](std::uint32_t v) { append(&v, sizeof(v)); };
    auto write_u64 = [&](std::uint64_t v) { append(&v, sizeof(v)); };
    auto write_str = [&](std::string_view s) {
        write_u64(s.size());
        append(s.data(), s.size());
    };
    auto write_kv_str = [&](std::string_view k, std::string_view v) {
        write_str(k);
        write_u32(static_cast<std::uint32_t>(m1infer::weights::GgufKvType::String));
        write_str(v);
    };
    auto write_kv_u32 = [&](std::string_view k, std::uint32_t v) {
        write_str(k);
        write_u32(static_cast<std::uint32_t>(m1infer::weights::GgufKvType::Uint32));
        write_u32(v);
    };

    append("GGUF", 4);
    write_u32(3); // version
    write_u64(tensors.size());
    write_u64(2); // kv count
    write_kv_str("general.architecture", "qwen35");
    write_kv_u32("qwen35.block_count", 2);

    std::uint64_t offset = 0;
    std::uint64_t total_tensor_bytes = 0;
    for (const auto& t : tensors) {
        write_str(t.name);
        write_u32(static_cast<std::uint32_t>(t.dims.size()));
        std::uint64_t elems = 1;
        for (std::uint64_t d : t.dims) {
            write_u64(d);
            elems *= d;
        }
        write_u32(static_cast<std::uint32_t>(m1infer::weights::GgmlType::F32));
        write_u64(offset);
        const std::uint64_t bytes = elems * sizeof(float);
        offset += bytes;
        total_tensor_bytes += bytes;
    }
    while (buf.size() % 32 != 0) buf.push_back(0);
    buf.resize(buf.size() + static_cast<std::size_t>(total_tensor_bytes), 0);

    const auto gguf_path = dir / "tiny_gdn.gguf";
    std::ofstream out(gguf_path, std::ios::binary | std::ios::trunc);
    REQUIRE(out.good());
    out.write(reinterpret_cast<const char*>(buf.data()), static_cast<std::streamsize>(buf.size()));
    out.close();
    return gguf_path;
}

} // namespace

TEST_CASE("pack_ane_prefill_bundle warms each compiled layer after cleanup and on cache hit") {
    ScopedTempDir td("m1infer_test_ane_warmup");
    const auto gguf_path = write_tiny_gdn_gguf(td.path);

    AnePackOptions opts;
    opts.bucket_shapes = {8, 16};
    opts.cache_root = td.path / "cache";
    opts.os_version = "test-os";
    opts.gpu_name = "Apple M1";

    std::vector<std::string> events;
    auto compile_fn = [&](const std::filesystem::path& pkg,
                          const std::filesystem::path& dst) -> std::uint64_t {
        REQUIRE(std::filesystem::exists(pkg / "Manifest.json"));
        std::filesystem::create_directories(dst);
        std::ofstream f(dst / "weights.bin", std::ios::binary);
        f << "compiled";
        f.close();
        events.push_back("compile:" + dst.filename().string());
        return directory_size_bytes(dst);
    };

    auto warmup_fn = [&](const std::filesystem::path& modelc) {
        CHECK(std::filesystem::exists(modelc / "weights.bin"));
        // Verify intermediate .mlpackage was already deleted before warming.
        const std::string stem = modelc.stem().string();
        CHECK(!std::filesystem::exists(modelc.parent_path().parent_path() / "staging" /
                                       (stem + ".mlpackage")));
        events.push_back("warmup:" + modelc.filename().string());
    };

    // Cold pack: compiles and warms blk_0_m8 and blk_0_m16, skips blk_1 full_attn.
    const AnePackResult res = pack_ane_prefill_bundle(gguf_path, opts, compile_fn, warmup_fn);
    CHECK_FALSE(res.cache_hit);
    CHECK(res.compiled_layer_count == 2u);
    CHECK(res.skipped_layer_count == 2u);
    CHECK(res.warmed_layer_count == 2u);
    REQUIRE(events.size() == 4u);
    CHECK(events[0] == "compile:blk_0_m8.mlmodelc");
    CHECK(events[1] == "warmup:blk_0_m8.mlmodelc");
    CHECK(events[2] == "compile:blk_0_m16.mlmodelc");
    CHECK(events[3] == "warmup:blk_0_m16.mlmodelc");

    // Cache hit: skips compile, still warms compiled layers when warmup_fn is provided.
    events.clear();
    const AnePackResult hit = pack_ane_prefill_bundle(gguf_path, opts, compile_fn, warmup_fn);
    CHECK(hit.cache_hit);
    CHECK(hit.compiled_layer_count == 2u);
    CHECK(hit.warmed_layer_count == 2u);
    REQUIRE(events.size() == 2u);
    CHECK(events[0] == "warmup:blk_0_m8.mlmodelc");
    CHECK(events[1] == "warmup:blk_0_m16.mlmodelc");
}

namespace {

std::filesystem::path write_tiny_moe_gdn_gguf(const std::filesystem::path& dir) {
    constexpr std::uint32_t D = 16;
    constexpr std::uint32_t Q = 32;
    constexpr std::uint32_t G = 16;
    constexpr std::uint32_t H = 4;

    struct TensorDef {
        std::string name;
        std::vector<std::uint64_t> dims;
    };
    const std::vector<TensorDef> tensors = {
        // blk.0 is MoE GDN: no dense ffn_gate/ffn_up/ffn_down weights.
        {"blk.0.attn_qkv.weight", {D, Q}},
        {"blk.0.attn_gate.weight", {D, G}},
        {"blk.0.ssm_alpha.weight", {D, H}},
        {"blk.0.ssm_beta.weight", {D, H}},
        {"blk.0.ssm_out.weight", {G, D}},
        {"blk.0.ffn_gate_exps.weight", {D, 16, 4}},
        // blk.1 is full_attn (no attn_qkv / ssm_out).
        {"blk.1.attn_norm.weight", {D}},
    };

    std::vector<std::uint8_t> buf;
    auto append = [&](const void* p, std::size_t n) {
        const auto* b = static_cast<const std::uint8_t*>(p);
        buf.insert(buf.end(), b, b + n);
    };
    auto write_u32 = [&](std::uint32_t v) { append(&v, sizeof(v)); };
    auto write_u64 = [&](std::uint64_t v) { append(&v, sizeof(v)); };
    auto write_str = [&](std::string_view s) {
        write_u64(s.size());
        append(s.data(), s.size());
    };
    auto write_kv_str = [&](std::string_view k, std::string_view v) {
        write_str(k);
        write_u32(static_cast<std::uint32_t>(m1infer::weights::GgufKvType::String));
        write_str(v);
    };
    auto write_kv_u32 = [&](std::string_view k, std::uint32_t v) {
        write_str(k);
        write_u32(static_cast<std::uint32_t>(m1infer::weights::GgufKvType::Uint32));
        write_u32(v);
    };

    append("GGUF", 4);
    write_u32(3); // version
    write_u64(tensors.size());
    write_u64(2); // kv count
    write_kv_str("general.architecture", "qwen35moe");
    write_kv_u32("qwen35moe.block_count", 2);

    std::uint64_t offset = 0;
    std::uint64_t total_tensor_bytes = 0;
    for (const auto& t : tensors) {
        write_str(t.name);
        write_u32(static_cast<std::uint32_t>(t.dims.size()));
        std::uint64_t elems = 1;
        for (std::uint64_t d : t.dims) {
            write_u64(d);
            elems *= d;
        }
        write_u32(static_cast<std::uint32_t>(m1infer::weights::GgmlType::F32));
        write_u64(offset);
        const std::uint64_t bytes = elems * sizeof(float);
        offset += bytes;
        total_tensor_bytes += bytes;
    }
    while (buf.size() % 32 != 0) buf.push_back(0);
    buf.resize(buf.size() + static_cast<std::size_t>(total_tensor_bytes), 0);

    const auto gguf_path = dir / "tiny_moe_gdn.gguf";
    std::ofstream out(gguf_path, std::ios::binary | std::ios::trunc);
    REQUIRE(out.good());
    out.write(reinterpret_cast<const char*>(buf.data()), static_cast<std::streamsize>(buf.size()));
    out.close();
    return gguf_path;
}

} // namespace

TEST_CASE("Ticket 437: pack_ane_prefill_bundle emits gdn_proj for MoE GDN layers without dense FFN") {
    ScopedTempDir td("m1infer_test_ane_moe_pack");
    const auto gguf_path = write_tiny_moe_gdn_gguf(td.path);

    AnePackOptions opts;
    opts.bucket_shapes = {8, 16};
    opts.cache_root = td.path / "cache";
    opts.os_version = "test-os";
    opts.gpu_name = "Apple M1";

    auto compile_fn = [&](const std::filesystem::path& pkg,
                          const std::filesystem::path& dst) -> std::uint64_t {
        REQUIRE(std::filesystem::exists(pkg / "Manifest.json"));
        std::filesystem::create_directories(dst);
        std::ofstream f(dst / "weights.bin", std::ios::binary);
        f << "compiled";
        f.close();
        return directory_size_bytes(dst);
    };

    const AnePackResult res = pack_ane_prefill_bundle(gguf_path, opts, compile_fn);
    CHECK_FALSE(res.cache_hit);
    CHECK(res.compiled_layer_count == 2u);
    CHECK(res.skipped_layer_count == 2u);

    const AneBundleManifest manifest = parse_ane_bundle_manifest(read_text(res.manifest_path));
    CHECK(manifest.architecture == "qwen35moe");
    REQUIRE(manifest.layers.size() == 4u);
    CHECK(manifest.layers[0].layer_index == 0u);
    CHECK(manifest.layers[0].kind == "gdn_proj");
    CHECK(manifest.layers[0].compiled == true);
    CHECK(manifest.layers[1].layer_index == 0u);
    CHECK(manifest.layers[1].kind == "gdn_proj");
    CHECK(manifest.layers[1].compiled == true);
    CHECK(manifest.layers[2].layer_index == 1u);
    CHECK(manifest.layers[2].kind == "full_attn");
    CHECK(manifest.layers[2].compiled == false);

    const auto loaded = load_ane_bundle_manifest(opts.cache_root, res.cache_key);
    CHECK(loaded.found);
    CHECK(loaded.manifest.layers[0].kind == "gdn_proj");
}
