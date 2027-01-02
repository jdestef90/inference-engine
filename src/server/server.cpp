#include <m1infer/server/server.hpp>

#include <m1infer/platform/memory_pressure.hpp>
#include <m1infer/server/chat_template.hpp>
#include <m1infer/server/json_support.hpp>
#include <m1infer/server/metrics.hpp>

#include "generation_request.hpp"

#include <httplib.h>

#include <algorithm>
#include <csignal>
#include <cstdio>
#include <functional>
#include <thread>

namespace m1infer::server {
namespace {

std::string sanitize_log_line(std::string_view s) {
    std::string out;
    out.reserve(s.size() + 8);
    for (char c : s) {
        if (c == '\n' || c == '\r') {
            out.push_back(' ');
        } else if (c == '"' || c == '\\') {
            out.push_back('\\');
            out.push_back(c);
        } else {
            out.push_back(c);
        }
    }
    return out;
}

bool prompt_ends_in_think(std::string_view prompt) {
    while (!prompt.empty() && (prompt.back() == ' ' || prompt.back() == '\n' || prompt.back() == '\r' ||
                              prompt.back() == '\t')) {
        prompt.remove_suffix(1);
    }
    return prompt.ends_with("<think>") || prompt.ends_with("<|channel>thought");
}

} // namespace

std::optional<LogLevel> parse_log_level(std::string_view text) {
    if (text == "debug") return LogLevel::Debug;
    if (text == "info") return LogLevel::Info;
    if (text == "warn") return LogLevel::Warn;
    if (text == "error") return LogLevel::Error;
    return std::nullopt;
}

std::string_view to_string(LogLevel level) {
    switch (level) {
        case LogLevel::Debug: return "debug";
        case LogLevel::Info: return "info";
        case LogLevel::Warn: return "warn";
        case LogLevel::Error: return "error";
    }
    return "info";
}

void ServerLogger::log(LogLevel level, std::string_view message) const {
    if (level < level_) return;
    std::fprintf(stderr, "level=%s msg=\"%s\"\n", std::string(to_string(level)).c_str(),
                 sanitize_log_line(message).c_str());
    std::fflush(stderr);
}

// ---------------------------------------------------------------------------
// PrefixAffinityQueue
// ---------------------------------------------------------------------------

PrefixAffinityQueue::PrefixAffinityQueue(std::uint32_t max_depth, Policy policy)
    : max_depth_(max_depth), policy_(policy) {}

std::size_t PrefixAffinityQueue::select_next_index(
    const std::vector<std::vector<std::int32_t>>& waiting_tokens,
    const std::vector<std::uint32_t>& skips,
    std::span<const std::int32_t> last_completed_tokens) {
    if (waiting_tokens.empty()) return 0;
    for (std::size_t i = 0; i < waiting_tokens.size() && i < skips.size(); ++i) {
        if (skips[i] >= 2) return i; // starvation aging bound
    }
    // Explicit fallback (finding #7): without last-completed tokens there is
    // no token boundary to match against -- FIFO, never string matching.
    if (last_completed_tokens.empty()) return 0;
    std::size_t best = 0;
    std::uint32_t best_lcp = common_token_prefix_len(waiting_tokens[0], last_completed_tokens);
    for (std::size_t i = 1; i < waiting_tokens.size(); ++i) {
        const std::uint32_t lcp =
            common_token_prefix_len(waiting_tokens[i], last_completed_tokens);
        if (lcp > best_lcp) {
            best_lcp = lcp;
            best = i;
        }
    }
    return best;
}

void PrefixAffinityQueue::pick_next_locked() {
    if (active_id_.has_value() || chosen_id_.has_value() || waiters_.empty()) return;
    std::size_t idx = 0;
    if (policy_ == Policy::PrefixAffinity) {
        std::vector<std::vector<std::int32_t>> prompts;
        std::vector<std::uint32_t> skips;
        prompts.reserve(waiters_.size());
        skips.reserve(waiters_.size());
        for (const auto& w : waiters_) {
            prompts.push_back(w.prompt_tokens);
            skips.push_back(w.skips);
        }
        idx = select_next_index(prompts, skips, last_completed_tokens_);
    }
    chosen_id_ = waiters_[idx].id;
    for (std::size_t i = 0; i < waiters_.size(); ++i) {
        if (i != idx) ++waiters_[i].skips;
    }
    cv_.notify_all();
}

void PrefixAffinityQueue::erase_waiter_locked(std::uint64_t id) {
    waiters_.erase(std::remove_if(waiters_.begin(), waiters_.end(),
                                   [id](const Waiter& w) { return w.id == id; }),
                   waiters_.end());
}

bool PrefixAffinityQueue::try_enqueue(std::vector<std::int32_t> prompt_tokens, Ticket& out) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (shutting_down_ || waiters_.size() >= max_depth_) return false;
    out.id = next_id_++;
    waiters_.push_back(Waiter{out.id, std::move(prompt_tokens), 0});
    pick_next_locked();
    return true;
}

PrefixAffinityQueue::WaitResult PrefixAffinityQueue::wait_turn_for(
    const Ticket& ticket, std::chrono::milliseconds poll,
    const std::function<bool()>& should_abort) {
    std::unique_lock<std::mutex> lock(mutex_);
    while (true) {
        if (shutting_down_ || (should_abort && should_abort())) {
            erase_waiter_locked(ticket.id);
            if (chosen_id_.has_value() && *chosen_id_ == ticket.id) {
                chosen_id_.reset();
                pick_next_locked();
            }
            lock.unlock();
            return WaitResult::Aborted;
        }
        if (chosen_id_.has_value() && *chosen_id_ == ticket.id) {
            chosen_id_.reset();
            active_id_ = ticket.id;
            erase_waiter_locked(ticket.id);
            return WaitResult::Chosen;
        }
        if (cv_.wait_for(lock, poll) == std::cv_status::timeout) {
            return WaitResult::Timeout;
        }
    }
}

PrefixAffinityQueue::WaitResult PrefixAffinityQueue::wait_turn(
    const Ticket& ticket, const std::function<bool()>& should_abort) {
    while (true) {
        const auto result =
            wait_turn_for(ticket, std::chrono::milliseconds(50), should_abort);
        if (result != WaitResult::Timeout) return result;
    }
}

void PrefixAffinityQueue::finish(const Ticket& ticket,
                                 std::vector<std::int32_t> completed_tokens) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (active_id_.has_value() && *active_id_ == ticket.id) {
        active_id_.reset();
        last_completed_tokens_ = std::move(completed_tokens);
        pick_next_locked();
    }
    cv_.notify_all();
}

void PrefixAffinityQueue::cancel(const Ticket& ticket) {
    std::lock_guard<std::mutex> lock(mutex_);
    erase_waiter_locked(ticket.id);
    if (chosen_id_.has_value() && *chosen_id_ == ticket.id) {
        chosen_id_.reset();
        pick_next_locked();
    }
    if (active_id_.has_value() && *active_id_ == ticket.id) {
        active_id_.reset();
        pick_next_locked();
    }
    cv_.notify_all();
}

void PrefixAffinityQueue::shutdown() {
    std::lock_guard<std::mutex> lock(mutex_);
    shutting_down_ = true;
    cv_.notify_all();
}

std::uint32_t PrefixAffinityQueue::depth() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return static_cast<std::uint32_t>(waiters_.size());
}

std::uint32_t PrefixAffinityQueue::active_count() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return active_id_.has_value() ? 1u : 0u;
}

// ---------------------------------------------------------------------------
// HttpServer
// ---------------------------------------------------------------------------

struct HttpServer::Impl {
    httplib::Server svr;
    PrefixAffinityQueue queue;
    ServerMetrics metrics;
    std::unique_ptr<ModelCoordinator> coordinator;
    std::thread listen_thread;
    std::thread idle_thread;
    std::atomic<bool> idle_stop{false};
    std::atomic<int> port{0};
    std::unique_ptr<GenerationRequestHandler> generation;

    Impl(std::uint32_t queue_depth, PrefixAffinityQueue::Policy queue_policy,
         GenerationEngine* engine)
        : queue(queue_depth, queue_policy),
          coordinator(std::make_unique<ModelCoordinator>(engine)) {}
};

std::string_view to_string(CoordinatorState state) {
    switch (state) {
    case CoordinatorState::Loaded: return "loaded";
    case CoordinatorState::Unloading: return "unloading";
    case CoordinatorState::Unloaded: return "unloaded";
    }
    return "unloaded";
}

namespace {

HttpServer* g_signal_target = nullptr;
void on_signal(int) {
    if (g_signal_target) g_signal_target->request_stop();
}

} // namespace

HttpServer::HttpServer(ServerConfig cfg, std::unique_ptr<GenerationEngine> engine)
    : cfg_(std::move(cfg)),
      engine_(std::move(engine)),
      logger_(cfg_.log_level),
      impl_(std::make_unique<Impl>(cfg_.queue_max_depth, cfg_.queue_policy, engine_.get())) {
    if (engine_) {
        impl_->generation = std::make_unique<GenerationRequestHandler>(
            *engine_, *impl_->coordinator, impl_->queue, impl_->metrics, logger_,
            [this] { return should_stop(); });
    }
    if (engine_ && cfg_.expert_cache_trim_callback) {
        engine_->set_expert_cache_trim_callback(cfg_.expert_cache_trim_callback);
    }
    if (engine_) {
        if (auto* ledger = engine_->memory_ledger(); ledger != nullptr) {
            std::filesystem::path margin_path;
            if (const char* home = std::getenv("HOME"); home != nullptr && home[0] != '\0') {
                margin_path =
                    std::filesystem::path(home) / ".cache" / "m1infer" / "host_headroom.txt";
            }
            impl_->coordinator->attach_memory_ledger(ledger, margin_path);
        }
    }
}

ModelCoordinator& HttpServer::coordinator() { return *impl_->coordinator; }

bool HttpServer::install_memory_pressure_listener() {
    if (!impl_->coordinator->install_memory_pressure_listener(
            platform::make_darwin_memory_pressure_listener())) {
        logger_.warn("memory-pressure listener unavailable; manual handling only");
        return false;
    }
    return true;
}

HttpServer::~HttpServer() {
    if (started_.load()) shutdown();
}

int HttpServer::actual_port() const { return impl_->port.load(); }
std::uint32_t HttpServer::queue_depth() const { return impl_->queue.depth(); }

void HttpServer::install_signal_handlers() {
    g_signal_target = this;
    struct sigaction sa {};
    sa.sa_handler = on_signal;
    sigemptyset(&sa.sa_mask);
    sa.sa_flags = 0;
    sigaction(SIGINT, &sa, nullptr);
    sigaction(SIGTERM, &sa, nullptr);
}

// ---------------------------------------------------------------------------
// Request handlers (members so they outlive start()'s stack frame)
// ---------------------------------------------------------------------------

void HttpServer::send_error(const httplib::Request& req, httplib::Response& res, ApiError err) {
    (void)req;
    res.status = err.status;
    if (err.retry_after) res.set_header("Retry-After", "1");
    res.set_content(err.to_json(), "application/json");
}

bool HttpServer::authorized(const httplib::Request& req) const {
    if (cfg_.api_key.empty()) return true; // dummy Bearer headers ignored
    const std::string want = "Bearer " + cfg_.api_key;
    return req.get_header_value("Authorization") == want;
}

bool HttpServer::require_auth(const httplib::Request& req, httplib::Response& res) {
    if (authorized(req)) return true;
    ApiError e;
    e.status = 401;
    e.type = "invalid_request_error";
    e.code = "invalid_api_key";
    e.message = "invalid API key";
    send_error(req, res, std::move(e));
    return false;
}

const ModelEntry* HttpServer::resolve_entry(const std::string& model_id, ApiError& err) const {
    if (cfg_.registry.empty()) {
        err.status = 503;
        err.code = "no_models_configured";
        err.type = "server_error";
        err.message = "no models configured (pass --config models.json or --model <path>)";
        err.retry_after = true;
        return nullptr;
    }
    if (model_id.empty()) {
        if (cfg_.registry.models().size() == 1) return &cfg_.registry.models().front();
        err.status = 400;
        err.code = "missing_model";
        err.message = "'model' is required";
        return nullptr;
    }
    const ModelEntry* entry = cfg_.registry.find(model_id);
    if (!entry) {
        err.status = 404;
        err.code = "model_not_found";
        err.type = "invalid_request_error";
        err.message = "model '" + model_id + "' not found";
        return nullptr;
    }
    return entry;
}

bool HttpServer::prepare_generation(const httplib::Request& req, httplib::Response& res,
                                    bool is_chat, PreparedGeneration& prep) {
    ParseResult parsed =
        is_chat ? parse_chat_request(req.body) : parse_completion_request(req.body);
    if (!parsed.ok) {
        send_error(req, res, std::move(parsed.error));
        return false;
    }
    prep.request = std::move(parsed.request);
    ApiError err;
    prep.entry = resolve_entry(prep.request.model, err);
    if (!prep.entry) {
        send_error(req, res, std::move(err));
        return false;
    }
    prep.sampling = resolve_sampling(prep.request.sampling, prep.entry->defaults);
    try {
        if (is_chat) {
            const std::string tmpl = engine_->chat_template(*prep.entry);
            std::string extra = "{}";
            const bool enable_thinking = prep.sampling.reasoning_budget != 0;
            const bool preserve_thinking = prep.request.has_assistant_reasoning;
            if (enable_thinking && preserve_thinking) {
                extra = R"({"enable_thinking": true, "preserve_thinking": true})";
            } else if (enable_thinking) {
                extra = R"({"enable_thinking": true})";
            } else if (preserve_thinking) {
                extra = R"({"enable_thinking": false, "preserve_thinking": true})";
            } else {
                extra = R"({"enable_thinking": false})";
            }
            prep.rendered_prompt = render_chat_template_or_fallback(
                tmpl, prep.request.messages_json, prep.request.tools_json, true, extra);
        } else {
            prep.rendered_prompt = prep.request.prompt_text;
        }
        prep.starts_in_reasoning = is_chat && prompt_ends_in_think(prep.rendered_prompt);
        // Token-level queue affinity (finding #7): tokenize the rendered
        // prompt at the engine seam; empty (unavailable) -> FIFO fallback
        // in PrefixAffinityQueue, never rendered-string matching.
        try {
            prep.prompt_tokens = engine_->tokenize_prompt(*prep.entry, prep.rendered_prompt);
        } catch (const std::exception&) {
            prep.prompt_tokens.clear();
        }
        const std::uint32_t prompt_tokens =
            !prep.prompt_tokens.empty()
                ? static_cast<std::uint32_t>(prep.prompt_tokens.size())
                : engine_->prompt_token_count(*prep.entry, prep.rendered_prompt);
        const std::uint32_t max_ctx = engine_->max_context_tokens(*prep.entry);
        if (prompt_tokens > max_ctx) {
            ApiError e;
            e.status = 400;
            e.code = "context_length_exceeded";
            e.type = "invalid_request_error";
            e.message = "prompt of " + std::to_string(prompt_tokens) +
                        " tokens exceeds maximum context of " + std::to_string(max_ctx);
            e.prompt_tokens = prompt_tokens;
            e.max_context_tokens = max_ctx;
            send_error(req, res, std::move(e));
            return false;
        }
        prep.max_tokens = prep.request.max_tokens.value_or(1024);
        if (prompt_tokens + prep.max_tokens > max_ctx && prep.request.max_tokens.has_value()) {
            const std::uint32_t room = max_ctx > prompt_tokens ? max_ctx - prompt_tokens : 0;
            prep.max_tokens = room;
        }
    } catch (const std::exception& e) {
        ApiError e2;
        e2.status = 500;
        e2.type = "server_error";
        e2.code = "internal_error";
        e2.message = e.what();
        send_error(req, res, std::move(e2));
        return false;
    }
    return true;
}

void HttpServer::handle_generation(const httplib::Request& req, httplib::Response& res,
                                   bool is_chat) {
    if (!require_auth(req, res)) return;
    PreparedGeneration prep;
    if (!prepare_generation(req, res, is_chat, prep)) return;
    if (!impl_->generation) {
        ApiError e;
        e.status = 503;
        e.type = "server_error";
        e.code = "engine_unavailable";
        e.message = "generation engine is not configured";
        e.retry_after = true;
        send_error(req, res, std::move(e));
        return;
    }
    impl_->generation->handle(req, res, std::move(prep));
}

void HttpServer::handle_health(const httplib::Request& req, httplib::Response& res) {
    if (!require_auth(req, res)) return;
    res.set_content(R"({"status":"ok"})", "application/json");
}

void HttpServer::handle_models(const httplib::Request& req, httplib::Response& res) {
    if (!require_auth(req, res)) return;
    res.set_content(models_list_json(cfg_.registry), "application/json");
}

void HttpServer::handle_model(const httplib::Request& req, httplib::Response& res) {
    if (!require_auth(req, res)) return;
    const std::string id = req.path_params.count("id") ? req.path_params.at("id") : "";
    const ModelEntry* entry = cfg_.registry.find(id);
    if (!entry) {
        ApiError e;
        e.status = 404;
        e.code = "model_not_found";
        e.type = "invalid_request_error";
        e.message = "model '" + id + "' not found";
        send_error(req, res, std::move(e));
        return;
    }
    res.set_content(model_object_json(*entry), "application/json");
}

void HttpServer::handle_status(const httplib::Request& req, httplib::Response& res) {
    if (!require_auth(req, res)) return;
    EngineStatus st;
    try {
        st = engine_->status();
    } catch (const std::exception&) {
    }
    ServerStatusPayload payload;
    payload.engine = st;
    payload.queue_depth = impl_->queue.depth();
    payload.active_requests = impl_->queue.active_count();
    payload.coordinator_state = to_string(impl_->coordinator->state());
    payload.coordinator_loaded = impl_->coordinator->loaded();
    const std::string coord_model =
        payload.coordinator_loaded ? impl_->coordinator->loaded_model_id() : std::string{};
    payload.coordinator_model = coord_model;
    payload.idle_evict_sec = impl_->coordinator->idle_evict_sec();
    payload.last_swap_ms = impl_->coordinator->last_swap_ms();
    payload.pressure_rung = impl_->coordinator->pressure_rung();
    payload.rejecting_new_turns = impl_->coordinator->rejecting_new_turns();
    payload.prefill_chunk_tokens = impl_->coordinator->prefill_chunk_tokens();
    payload.soft_ceiling_bytes = impl_->coordinator->soft_ceiling_bytes();
    payload.proactive_trims = impl_->coordinator->proactive_trim_count();
    payload.kv_quant = engine_ ? engine_->kv_quant_mode() : "q8_0";
    payload.swap_delta_bytes = impl_->coordinator->last_swap_delta_bytes();
    payload.phys_footprint_bytes = impl_->coordinator->last_phys_footprint_bytes();
    res.set_content(server_status_json(payload), "application/json");
}

void HttpServer::handle_metrics(const httplib::Request& req, httplib::Response& res) {
    if (!require_auth(req, res)) return;
    EngineStatus st;
    if (engine_) {
        try {
            st = engine_->status();
        } catch (const std::exception&) {
        }
    }
    const std::uint64_t phys_bytes = impl_->coordinator->last_phys_footprint_bytes();
    const std::uint64_t swap_delta = impl_->coordinator->last_swap_delta_bytes();
    impl_->metrics.update_memory_peaks(phys_bytes, swap_delta);

    MetricsContext ctx;
    ctx.active_requests = impl_->queue.active_count();
    ctx.queue_depth = impl_->queue.depth();
    ctx.has_sparse_indexer = st.has_sparse_indexer;
    ctx.sparse_indexer_enabled = st.sparse_indexer_enabled;
    ctx.pressure_rung = impl_->coordinator->pressure_rung();
    ctx.swap_delta_bytes = swap_delta;
    ctx.proactive_trims_total = impl_->coordinator->proactive_trim_count();

    const MetricsSnapshot snap = impl_->metrics.snapshot();
    if (req.has_param("format") && req.get_param_value("format") == "prom") {
        res.set_content(metrics_prometheus(snap, ctx), "text/plain; version=0.0.4; charset=utf-8");
        return;
    }
    res.set_content(metrics_json(snap, ctx), "application/json");
}

void HttpServer::handle_chat_completions(const httplib::Request& req, httplib::Response& res) {
    handle_generation(req, res, true);
}

void HttpServer::handle_completions(const httplib::Request& req, httplib::Response& res) {
    handle_generation(req, res, false);
}

void HttpServer::handle_unload(const httplib::Request& req, httplib::Response& res) {
    if (!require_auth(req, res)) return;
    bool force = req.has_param("force") && req.get_param_value("force") == "true";
    if (const auto parsed_force = parse_unload_force_json(req.body)) {
        force = *parsed_force;
    }
    // Synchronous unload through the coordinator: drains the active turn by
    // default, cancels it with force=true, rejects new turns with 503 while
    // unloading, and answers 200 only after resident bytes reach 0.
    try {
        const UnloadResult result = impl_->coordinator->unload(UnloadOptions{.force = force});
        res.set_content(unload_result_json(result.resident_bytes, result.flushed_segments),
                        "application/json");
    } catch (const ModelCoordinator::UnavailableError&) {
        send_error(req, res, reject_error(*impl_->coordinator));
    } catch (const std::exception& e) {
        ApiError e2;
        e2.status = 500;
        e2.type = "server_error";
        e2.code = "internal_error";
        e2.message = e.what();
        send_error(req, res, std::move(e2));
    }
}

void HttpServer::handle_error(const httplib::Request& req, httplib::Response& res) {
    if (res.status == 404 && res.body.empty()) {
        ApiError e;
        e.status = 404;
        e.code = "not_found";
        e.type = "invalid_request_error";
        e.message = "route not found: " + req.method + " " + req.path;
        res.set_content(e.to_json(), "application/json");
    }
}

void HttpServer::register_routes() {
    httplib::Server& svr = impl_->svr;
    svr.Get("/health", std::bind_front(&HttpServer::handle_health, this));
    svr.Get("/v1/models", std::bind_front(&HttpServer::handle_models, this));
    svr.Get("/v1/models/:id", std::bind_front(&HttpServer::handle_model, this));
    svr.Get("/status", std::bind_front(&HttpServer::handle_status, this));
    svr.Get("/metrics", std::bind_front(&HttpServer::handle_metrics, this));
    svr.Post("/v1/chat/completions", std::bind_front(&HttpServer::handle_chat_completions, this));
    svr.Post("/v1/completions", std::bind_front(&HttpServer::handle_completions, this));
    svr.Post("/unload", std::bind_front(&HttpServer::handle_unload, this));
    svr.set_error_handler(std::bind_front(&HttpServer::handle_error, this));
}

bool HttpServer::start() {
    if (started_.load()) return true;
    httplib::Server& svr = impl_->svr;
    svr.new_task_queue = []() -> httplib::TaskQueue* { return new httplib::ThreadPool(32); };
    svr.set_payload_max_length(64ULL * 1024ULL * 1024ULL);

    register_routes();
    int port = 0;
    if (cfg_.port == 0) {
        port = svr.bind_to_any_port(cfg_.host);
        if (port < 0) {
            logger_.error("bind failed host=" + cfg_.host + " port=0");
            return false;
        }
    } else {
        if (!svr.bind_to_port(cfg_.host, cfg_.port)) {
            logger_.error("bind failed host=" + cfg_.host + " port=" + std::to_string(cfg_.port));
            return false;
        }
        port = cfg_.port;
    }
    impl_->port.store(port);
    impl_->listen_thread = std::thread([this] { impl_->svr.listen_after_bind(); });
    svr.wait_until_ready();

    // Optional --preload: boot loaded instead of the ADR-0006 unloaded default.
    if (!cfg_.preload_model.empty()) {
        const ModelEntry* preload = cfg_.registry.find(cfg_.preload_model);
        if (!preload) {
            logger_.error("preload model '" + cfg_.preload_model + "' not found in registry");
            stop();
            return false;
        }
        try {
            impl_->coordinator->preload(*preload);
            logger_.info("preloaded model=" + preload->id);
        } catch (const std::exception& e) {
            logger_.error(std::string("preload failed: ") + e.what());
            stop();
            return false;
        }
    }

    impl_->idle_stop.store(false);
    impl_->idle_thread = std::thread([this] {
        auto last_pressure_check = std::chrono::steady_clock::now();
        while (!impl_->idle_stop.load()) {
            try {
                if (impl_->coordinator->tick_idle()) {
                    logger_.info("idle eviction unloaded the resident model");
                }
                const auto now = std::chrono::steady_clock::now();
                if (now - last_pressure_check >= std::chrono::seconds(5)) {
                    last_pressure_check = now;
                    if (impl_->coordinator->check_proactive_pressure()) {
                        logger_.info("proactive memory trim fired (swap growth or low headroom)");
                    }
                }
            } catch (const std::exception&) {
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(50));
        }
    });

    started_.store(true);
    logger_.info("listening host=" + cfg_.host + " port=" + std::to_string(port) +
                 " models=" + std::to_string(cfg_.registry.models().size()));
    return true;
}

void HttpServer::stop() {
    if (!impl_) return;
    impl_->idle_stop.store(true);
    if (impl_->idle_thread.joinable() &&
        impl_->idle_thread.get_id() != std::this_thread::get_id()) {
        impl_->idle_thread.join();
    }
    impl_->coordinator->cancel_memory_pressure_listener();
    try {
        impl_->svr.stop();
    } catch (const std::exception&) {
    }
    if (impl_->listen_thread.joinable() &&
        impl_->listen_thread.get_id() != std::this_thread::get_id()) {
        impl_->listen_thread.join();
    }
}

void HttpServer::shutdown() {
    if (shut_down_.exchange(true)) return;
    impl_->queue.shutdown();
    stop();
    if (engine_) {
        try {
            const std::size_t flushed = impl_->coordinator->flush_on_shutdown();
            logger_.info("shutdown flushed_segments=" + std::to_string(flushed));
        } catch (const std::exception& e) {
            logger_.warn(std::string("shutdown flush failed: ") + e.what());
        }
    }
    started_.store(false);
}

int HttpServer::run() {
    if (!start()) return 1;
    // Production serving path installs the live macOS memory-pressure
    // listener (embedders using start() directly may call
    // install_memory_pressure_listener() themselves).
    (void)install_memory_pressure_listener();
    while (!should_stop()) {
        std::this_thread::sleep_for(std::chrono::milliseconds(25));
    }
    shutdown();
    return 0;
}

std::string_view version() { return "m1infer server 0.1.0"; }

} // namespace m1infer::server
