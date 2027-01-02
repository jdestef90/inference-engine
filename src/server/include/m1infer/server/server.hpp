#pragma once

#include <m1infer/core/model_coordinator.hpp>
#include <m1infer/server/generation_engine.hpp>
#include <m1infer/server/model_registry.hpp>

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <span>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace httplib {
struct Request;
struct Response;
} // namespace httplib

namespace m1infer::server {

struct ApiError;
struct PreparedGeneration;

using core::CoordinatorState;
using core::ModelCoordinator;
using core::SwapOutcome;
using core::UnloadOptions;
using core::UnloadResult;

inline constexpr std::uint32_t kDefaultQueueMaxDepth = 8;

enum class LogLevel { Debug, Info, Warn, Error };
std::optional<LogLevel> parse_log_level(std::string_view text);
std::string_view to_string(LogLevel level);

// Single-line `key=value` stderr logging (ADR-0007).
class ServerLogger {
public:
    explicit ServerLogger(LogLevel level = LogLevel::Info) : level_(level) {}
    void log(LogLevel level, std::string_view message) const;
    void debug(std::string_view msg) const { log(LogLevel::Debug, msg); }
    void info(std::string_view msg) const { log(LogLevel::Info, msg); }
    void warn(std::string_view msg) const { log(LogLevel::Warn, msg); }
    void error(std::string_view msg) const { log(LogLevel::Error, msg); }
    LogLevel level() const { return level_; }

private:
    LogLevel level_;
};

// Bounded prefix-affinity queue (ADR-0007): one active turn, up to
// max_depth waiters. The next waiter prefers the longest common *token*
// prefix with the last completed prompt (finding #7: rendered-string LCP
// is not the token boundary the Prefix Cache reuses), bounded by max 2
// consecutive skips per waiter (starvation aging), FIFO tie-breaking.
// Explicit fallback: when tokenization is unavailable (empty token vectors
// for the last completed prompt or a candidate), selection is FIFO.
class PrefixAffinityQueue {
public:
    enum class Policy { PrefixAffinity, Fifo };

    explicit PrefixAffinityQueue(std::uint32_t max_depth = kDefaultQueueMaxDepth,
                                 Policy policy = Policy::PrefixAffinity);

    struct Ticket {
        std::uint64_t id = 0;
    };
    enum class WaitResult { Chosen, Aborted, Timeout };

    // False when the queue is full or shut down. `prompt_tokens` are the
    // candidate's token ids (engine tokenization of the rendered prompt);
    // empty = tokenization unavailable -> FIFO fallback for this waiter.
    bool try_enqueue(std::vector<std::int32_t> prompt_tokens, Ticket& out);
    WaitResult wait_turn(const Ticket& ticket,
                         const std::function<bool()>& should_abort = {});
    WaitResult wait_turn_for(const Ticket& ticket, std::chrono::milliseconds poll,
                             const std::function<bool()>& should_abort = {});
    void finish(const Ticket& ticket, std::vector<std::int32_t> completed_tokens);
    void cancel(const Ticket& ticket);
    void shutdown();

    std::uint32_t depth() const; // waiting (not active)
    std::uint32_t active_count() const;
    Policy policy() const { return policy_; }

    // Selection policy, exposed for tests: index into waiting token lists.
    // Token-level common prefix vs `last_completed_tokens`; FIFO when that
    // list is empty (tokenization unavailable / nothing completed yet).
    static std::size_t select_next_index(
        const std::vector<std::vector<std::int32_t>>& waiting_tokens,
        const std::vector<std::uint32_t>& skips,
        std::span<const std::int32_t> last_completed_tokens);

private:
    struct Waiter {
        std::uint64_t id = 0;
        std::vector<std::int32_t> prompt_tokens;
        std::uint32_t skips = 0;
    };
    void pick_next_locked();
    void erase_waiter_locked(std::uint64_t id);

    mutable std::mutex mutex_;
    std::condition_variable cv_;
    std::vector<Waiter> waiters_; // FIFO enqueue order
    std::optional<std::uint64_t> active_id_;
    std::optional<std::uint64_t> chosen_id_;
    std::vector<std::int32_t> last_completed_tokens_;
    std::uint32_t max_depth_ = kDefaultQueueMaxDepth;
    Policy policy_ = Policy::PrefixAffinity;
    std::uint64_t next_id_ = 1;
    bool shutting_down_ = false;
};

struct ServerConfig {
    std::string host = "127.0.0.1";
    int port = 8080;
    std::string api_key; // empty = auth disabled, dummy Bearer headers ignored
    LogLevel log_level = LogLevel::Info;
    ModelRegistry registry;
    std::uint32_t queue_max_depth = kDefaultQueueMaxDepth;
    // Queue ordering policy (PrefixAffinity per ADR-0007, or strict Fifo per #436).
    PrefixAffinityQueue::Policy queue_policy = PrefixAffinityQueue::Policy::PrefixAffinity;
    // Registry id to load at boot; empty = boot unloaded (ADR-0006).
    std::string preload_model;
    // Pluggable Expert Cache trim callback for the memory-pressure ladder.
    std::function<bool(std::size_t)> expert_cache_trim_callback;
};

// OpenAI-compatible HTTP/1.1 + SSE server (ADR-0007). Owns the generation
// engine. start() binds (port 0 = ephemeral, see actual_port()) and serves
// on a background thread; shutdown() stops HTTP and flushes eligible
// Prefix State through the engine before returning.
class HttpServer {
public:
    HttpServer(ServerConfig cfg, std::unique_ptr<GenerationEngine> engine);
    ~HttpServer();

    HttpServer(const HttpServer&) = delete;
    HttpServer& operator=(const HttpServer&) = delete;

    bool start();
    void stop();
    void shutdown();
    // Blocks serving until stop()/request_stop(), then shuts down (with
    // Prefix State flush). Returns 0 on clean shutdown, 1 if bind failed.
    int run();

    int actual_port() const;
    bool should_stop() const { return stop_requested_.load(); }
    void request_stop() { stop_requested_.store(true); }
    // SIGINT/SIGTERM set this server's stop flag (the run() loop performs
    // the orderly stop + flush on its own thread).
    void install_signal_handlers();

    std::uint32_t queue_depth() const;
    const ServerLogger& logger() const { return logger_; }

    // Zero-Overlap Model Coordinator owning residency/idle/unload/pressure.
    ModelCoordinator& coordinator();
    // Installs the live macOS memory-pressure listener (Darwin adapter from
    // m1infer::platform) on the coordinator. Returns false when installation
    // fails (pressure handling then stays manual/test-driven).
    bool install_memory_pressure_listener();

private:
    // Request handlers live on the server (not in start()'s stack frame), so
    // httplib worker threads can invoke them for as long as it serves.
    void send_error(const httplib::Request& req, httplib::Response& res, ApiError err);
    bool authorized(const httplib::Request& req) const;
    bool require_auth(const httplib::Request& req, httplib::Response& res);
    const ModelEntry* resolve_entry(const std::string& model_id, ApiError& err) const;
    bool prepare_generation(const httplib::Request& req, httplib::Response& res, bool is_chat,
                            PreparedGeneration& prep);
    void handle_generation(const httplib::Request& req, httplib::Response& res, bool is_chat);
    void handle_health(const httplib::Request& req, httplib::Response& res);
    void handle_models(const httplib::Request& req, httplib::Response& res);
    void handle_model(const httplib::Request& req, httplib::Response& res);
    void handle_status(const httplib::Request& req, httplib::Response& res);
    void handle_metrics(const httplib::Request& req, httplib::Response& res);
    void handle_chat_completions(const httplib::Request& req, httplib::Response& res);
    void handle_completions(const httplib::Request& req, httplib::Response& res);
    void handle_unload(const httplib::Request& req, httplib::Response& res);
    void handle_error(const httplib::Request& req, httplib::Response& res);
    void register_routes();

    struct Impl;
    ServerConfig cfg_;
    std::unique_ptr<GenerationEngine> engine_;
    ServerLogger logger_;
    std::unique_ptr<Impl> impl_;
    std::atomic<bool> stop_requested_{false};
    std::atomic<bool> started_{false};
    std::atomic<bool> shut_down_{false};
};

std::string_view version();

} // namespace m1infer::server
