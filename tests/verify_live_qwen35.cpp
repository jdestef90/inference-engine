#include <m1infer/core/qwen35_tokenizer.hpp>
#include <m1infer/core/ram_resident_loader.hpp>

#include <chrono>
#include <cstdlib>
#include <iostream>
#include <mach/mach.h>
#include <string>
#include <vector>

namespace {

double phys_footprint_mib() {
    task_vm_info_data_t info{};
    mach_msg_type_number_t count = TASK_VM_INFO_COUNT;
    if (task_info(mach_task_self(), TASK_VM_INFO,
                  reinterpret_cast<task_info_t>(&info), &count) != KERN_SUCCESS) {
        return -1.0;
    }
    return static_cast<double>(info.phys_footprint) / (1024.0 * 1024.0);
}

void print_ids(const char* label, const std::vector<std::int32_t>& ids) {
    std::cout << label << "=[";
    for (std::size_t i = 0; i < ids.size(); ++i) {
        if (i > 0) std::cout << ", ";
        std::cout << ids[i];
    }
    std::cout << "]\n";
}

} // namespace

int main(int argc, char** argv) {
    const std::string model_path =
        (argc > 1) ? argv[1]
                   : "/Users/justin/models/gguf/Qwen3.5-4B-UD-Q4_K_XL.gguf";

    const double fp_before = phys_footprint_mib();
    const auto t0 = std::chrono::steady_clock::now();

    auto gguf = m1infer::weights::GgufFile::open(model_path);
    const auto t_parse = std::chrono::steady_clock::now();

    auto tok = m1infer::core::Qwen35Tokenizer::from_gguf(gguf);
    const auto t_tok = std::chrono::steady_clock::now();

    struct PromptCase {
        const char* name;
        std::string text;
    };
    const std::vector<PromptCase> prompts = {
        {"english", "Hello, world! I'm testing Qwen3.5's tokenizer: 1234567890."},
        {"code", "def fib(n: int) -> int:\n    return n if n <= 1 else fib(n - 1) + fib(n - 2)\n"},
        {"unicode", "こんにちは世界 🚀 café résumé — αβγ 123"},
        {"chat", "<|im_start|>system\nYou are helpful.<|im_end|>\n<|im_start|>user\nHi!<|im_end|>\n<|im_start|>assistant\n<think>\n</think>"},
        {"tool", "<tool_call>\n<function=read_file>\n<parameter=path>/tmp/a.txt</parameter>\n</function>\n</tool_call>"},
    };

    for (const auto& p : prompts) {
        const auto ids = tok.encode(p.text, true);
        const std::string decoded = tok.decode(ids, false);
        if (decoded != p.text) {
            std::cerr << "ROUNDTRIP MISMATCH for " << p.name << "\n";
            return 1;
        }
        print_ids(p.name, ids);
    }

    m1infer::core::MemoryLedger ledger(13.5);
    {
        auto pool = m1infer::core::RamResidentModelPool::load(gguf, ledger);
        const auto t_load = std::chrono::steady_clock::now();
        const double fp_loaded = phys_footprint_mib();

        std::cout << "arch=" << gguf.architecture()
                  << " tensors=" << pool.tensors().size()
                  << " skipped=" << gguf.skipped_tensor_count()
                  << " weights_bytes=" << pool.budget().weights_bytes
                  << " scratch_bytes=" << pool.budget().scratch_bytes
                  << " prefix_budget_bytes=" << pool.budget().prefix_state_budget_bytes
                  << " ledger_reserved=" << ledger.reserved_bytes()
                  << " fp_before_mib=" << fp_before
                  << " fp_loaded_mib=" << fp_loaded
                  << " parse_ms=" << std::chrono::duration<double, std::milli>(t_parse - t0).count()
                  << " tok_init_ms=" << std::chrono::duration<double, std::milli>(t_tok - t_parse).count()
                  << " load_ms=" << std::chrono::duration<double, std::milli>(t_load - t_tok).count()
                  << "\n";

        pool.unload();
        const double fp_unloaded = phys_footprint_mib();
        std::cout << "after_unload ledger_reserved=" << ledger.reserved_bytes()
                  << " pool_resident=" << pool.resident_bytes()
                  << " fp_unloaded_mib=" << fp_unloaded << "\n";

        if (ledger.reserved_bytes() != 0 || pool.resident_bytes() != 0) {
            std::cerr << "UNLOAD DID NOT RELEASE 100% OF LEDGER BYTES\n";
            return 1;
        }
    }
    return 0;
}
