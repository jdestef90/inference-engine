#include <m1infer/server/server.hpp>

#include <m1infer/metal/memory_pressure.hpp>
#include <m1infer/server/chat_template.hpp>
#include <m1infer/server/json_support.hpp>

#include <httplib.h>

#include <nlohmann/json.hpp>

#include <algorithm>
#include <csignal>
#include <cstdio>
#include <cstring>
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

bool write_str(httplib::DataSink& sink, const std::string& s) {
    return sink.write(s.data(), s.size());
}

std::string sse_data(const std::string& payload) { return "data: " + payload + "\n\n"; }

constexpr const char* kKeepAlive = ": keep-alive\n\n";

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

PrefixAffinityQueue::PrefixAffinityQueue(std::uint32_t max_depth) : max_depth_(max_depth) {}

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
    std::vector<std::vector<std::int32_t>> prompts;
    std::vector<std::uint32_t> skips;
    prompts.reserve(waiters_.size());
    skips.reserve(waiters_.size());
    for (const auto& w : waiters_) {
        prompts.push_back(w.prompt_tokens);
        skips.push_back(w.skips);
    }
    const std::size_t idx = select_next_index(prompts, skips, last_completed_tokens_);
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
    std::unique_ptr<ModelCoordinator> coordinator;
    std::thread listen_thread;
    std::thread idle_thread;
    std::atomic<bool> idle_stop{false};
    void* pressure_source = nullptr; // dispatch source, owned while serving
    std::atomic<int> port{0};
    std::shared_ptr<void> handler_keepalive; // owns HandlerFns while serving

    Impl(std::uint32_t queue_depth, GenerationEngine* engine)
        : queue(queue_depth), coordinator(std::make_unique<ModelCoordinator>(engine)) {}
};

std::string_view to_string(CoordinatorState state) {
    switch (state) {
    case CoordinatorState::Loaded: return "loaded";
    case CoordinatorState::Unloading: return "unloading";
    case CoordinatorState::Unloaded: return "unloaded";
    }
    return "unloaded";
}

ApiError reject_error(const ModelCoordinator& coordinator) {
    ApiError e;
    e.status = 503;
    e.type = "server_error";
    e.retry_after = true;
    if (coordinator.reject_reason() == ModelCoordinator::RejectReason::MemoryPressure) {
        e.code = "memory_pressure";
        e.message = "memory pressure: retry later";
    } else {
        e.code = "unloading";
        e.message = "model is unloading; retry shortly";
    }
    return e;
}

namespace {

HttpServer* g_signal_target = nullptr;
void on_signal(int) {
    if (g_signal_target) g_signal_target->request_stop();
}

struct PreparedGeneration {
    const ModelEntry* entry = nullptr;
    ParsedRequest request;
    ResolvedSampling sampling;
    std::string rendered_prompt;
    std::vector<std::int32_t> prompt_tokens; // tokenized rendered prompt (queue affinity)
    bool starts_in_reasoning = false;
    std::uint32_t max_tokens = 1024;
};

struct DriverOut {
    GenerationResult result;
    std::string reasoning;
    std::string content;
    std::string raw_text;
    std::vector<ToolCallDelta> tool_calls;
    std::string finish_reason;
};

// Heap-held handler lambdas: httplib stores them in the server and invokes
// them on worker threads after start()'s stack frame has unwound, so they
// must never capture start() locals by reference.
struct HandlerFns {
    std::function<void(const httplib::Request&, httplib::Response&, ApiError)> send_error;
    std::function<bool(const httplib::Request&)> authorized;
    std::function<bool(const httplib::Request&, httplib::Response&)> require_auth;
    std::function<const ModelEntry*(const std::string&, ApiError&)> resolve_entry;
    std::function<void(const PreparedGeneration&, const std::function<bool()>&,
                       const std::function<void()>&,
                       const std::function<void(const ParsedDelta&)>&,
                       const std::function<void(std::string_view)>&, DriverOut&)>
        run_generation;
    std::function<bool(const httplib::Request&, httplib::Response&, bool, PreparedGeneration&)>
        prepare;
    std::function<void(const httplib::Request&, httplib::Response&, bool)> handle_generation;
};

} // namespace

HttpServer::HttpServer(ServerConfig cfg, std::unique_ptr<GenerationEngine> engine)
    : cfg_(std::move(cfg)),
      engine_(std::move(engine)),
      logger_(cfg_.log_level),
      impl_(std::make_unique<Impl>(cfg_.queue_max_depth, engine_.get())) {
    if (engine_ && cfg_.expert_cache_trim_callback) {
        engine_->set_expert_cache_trim_callback(cfg_.expert_cache_trim_callback);
    }
}

ModelCoordinator& HttpServer::coordinator() { return *impl_->coordinator; }

void HttpServer::handle_memory_pressure(MemoryPressureLevel level) {
    impl_->coordinator->handle_memory_pressure(level);
}

bool HttpServer::install_memory_pressure_listener() {
    if (impl_->pressure_source) return true;
    auto callback = [](int level, void* user_ctx) {
        auto* self = static_cast<HttpServer*>(user_ctx);
        const MemoryPressureLevel parsed = level >= 2   ? MemoryPressureLevel::Critical
                                           : level == 1 ? MemoryPressureLevel::Warn
                                                      : MemoryPressureLevel::Normal;
        self->handle_memory_pressure(parsed);
    };
    impl_->pressure_source = ::m1infer::metal::install_memory_pressure_listener(callback, this);
    if (!impl_->pressure_source) {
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

bool HttpServer::start() {
    if (started_.load()) return true;
    httplib::Server& svr = impl_->svr;
    svr.new_task_queue = []() -> httplib::TaskQueue* { return new httplib::ThreadPool(32); };
    svr.set_payload_max_length(64ULL * 1024ULL * 1024ULL);

    auto fns = std::make_shared<HandlerFns>();
    impl_->handler_keepalive = fns;
    fns->send_error = [](const httplib::Request& req, httplib::Response& res, ApiError err) {
        (void)req;
        res.status = err.status;
        if (err.retry_after) res.set_header("Retry-After", "1");
        res.set_content(err.to_json(), "application/json");
    };
    fns->authorized = [this](const httplib::Request& req) {
        if (cfg_.api_key.empty()) return true; // dummy Bearer headers ignored
        const std::string want = "Bearer " + cfg_.api_key;
        return req.get_header_value("Authorization") == want;
    };
    fns->require_auth = [fns](const httplib::Request& req, httplib::Response& res) {
        if (fns->authorized(req)) return true;
        ApiError e;
        e.status = 401;
        e.type = "invalid_request_error";
        e.code = "invalid_api_key";
        e.message = "invalid API key";
        fns->send_error(req, res, std::move(e));
        return false;
    };
    fns->resolve_entry = [this](const std::string& model_id, ApiError& err) -> const ModelEntry* {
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
    };

    // Shared generation driver: on_delta is invoked per parsed token piece.
    fns->run_generation = [this](const PreparedGeneration& prep,
                                 const std::function<bool()>& should_abort,
                                 const std::function<void()>& on_keepalive,
                                 const std::function<void(const ParsedDelta&)>& on_delta,
                                 const std::function<void(std::string_view)>& on_raw_token,
                                 DriverOut& out) {
        StreamParserOptions popts;
        popts.reasoning_budget = prep.sampling.reasoning_budget;
        popts.parse_tool_calls = prep.request.parse_tool_calls;
        popts.starts_in_reasoning = prep.starts_in_reasoning;
        bool use_gemma4_parser = false;
        try {
            use_gemma4_parser = engine_->architecture(*prep.entry) == "gemma4";
        } catch (...) {
            use_gemma4_parser = false;
        }
        Qwen35StreamParser qwen_parser(popts);
        Gemma4StreamParser gemma_parser(popts);
        GenerationCallbacks cbs;
        cbs.should_abort = [this, should_abort]() {
            return (should_abort && should_abort()) || impl_->coordinator->cancel_requested();
        };
        cbs.on_keepalive = on_keepalive;
        cbs.on_token = [&](std::string_view piece) {
            if (prep.request.is_chat) {
                ParsedDelta d = use_gemma4_parser ? gemma_parser.push_token(piece)
                                                  : qwen_parser.push_token(piece);
                out.raw_text.append(piece);
                if (!d.reasoning_content.empty() || !d.content.empty() || !d.tool_calls.empty()) {
                    on_delta(d);
                }
            } else {
                out.raw_text.append(piece);
                on_raw_token(piece);
            }
        };
        // Coordinator turn lease: performs the zero-overlap load/swap protocol
        // before generation and reports swap timings back to the caller.
        auto lease = impl_->coordinator->acquire_turn(*prep.entry, on_keepalive);
        out.result = engine_->generate(*prep.entry, prep.rendered_prompt, prep.sampling,
                                       prep.max_tokens, prep.request.seed, cbs);
        if (lease.outcome().swapped) {
            out.result.swapped = true;
            out.result.timings.swap_ms = lease.outcome().swap_ms;
        } else if (lease.outcome().alias_same_weight) {
            out.result.timings.swap_ms = 0.0; // 0 ms same-weight alias switch
        }
        if (prep.request.is_chat) {
            if (out.result.stop != StopKind::Aborted) {
                // On abort the incomplete assistant tail is discarded:
                // neither flushed through the parser nor emitted downstream.
                ParsedDelta tail = use_gemma4_parser ? gemma_parser.flush() : qwen_parser.flush();
                if (!tail.reasoning_content.empty() || !tail.content.empty() || !tail.tool_calls.empty()) {
                    on_delta(tail);
                }
            }
            out.reasoning = use_gemma4_parser ? gemma_parser.reasoning_text()
                                              : qwen_parser.reasoning_text();
            out.content = use_gemma4_parser ? gemma_parser.content_text()
                                            : qwen_parser.content_text();
            out.tool_calls = use_gemma4_parser ? gemma_parser.tool_calls()
                                               : qwen_parser.tool_calls();
            out.finish_reason = use_gemma4_parser
                                    ? gemma_parser.finish_reason(out.result.stop == StopKind::Length)
                                    : qwen_parser.finish_reason(out.result.stop == StopKind::Length);
        } else {
            out.content = out.raw_text;
            out.finish_reason = out.result.stop == StopKind::Length ? "length" : "stop";
        }
        if (out.result.timings.prompt_n == 0) {
            out.result.timings.prompt_n =
                static_cast<std::int64_t>(out.result.prompt_tokens) - out.result.timings.cache_n;
        }
    };

    fns->prepare = [fns, this](const httplib::Request& req, httplib::Response& res, bool is_chat,
                               PreparedGeneration& prep) -> bool {
        (void)req;
        ParseResult parsed =
            is_chat ? parse_chat_request(req.body) : parse_completion_request(req.body);
        if (!parsed.ok) {
            fns->send_error(req, res, std::move(parsed.error));
            return false;
        }
        prep.request = std::move(parsed.request);
        ApiError err;
        prep.entry = fns->resolve_entry(prep.request.model, err);
        if (!prep.entry) {
            fns->send_error(req, res, std::move(err));
            return false;
        }
        prep.sampling = resolve_sampling(prep.request.sampling, prep.entry->defaults);
        try {
            if (is_chat) {
                const std::string tmpl = engine_->chat_template(*prep.entry);
                std::string extra = "{}";
                if (prep.sampling.reasoning_budget != 0) {
                    extra = R"({"enable_thinking": true})";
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
                engine_->prompt_token_count(*prep.entry, prep.rendered_prompt);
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
                fns->send_error(req, res, std::move(e));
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
            fns->send_error(req, res, std::move(e2));
            return false;
        }
        return true;
    };

    fns->handle_generation = [fns, this](const httplib::Request& req, httplib::Response& res, bool is_chat) {
        if (!fns->require_auth(req, res)) return;
        PreparedGeneration prep;
        if (!fns->prepare(req, res, is_chat, prep)) return;
        const std::string completion_id = make_completion_id(is_chat);
        const std::string model_id = prep.entry->id;
        auto disconnect_probe = [fn = req.is_connection_closed]() { return fn && fn(); };

        // New turns are rejected (retryable 503) while an unload is in
        // progress or the memory-pressure ladder is at its final rung.
        if (!impl_->coordinator->accepting_turns()) {
            fns->send_error(req, res, reject_error(*impl_->coordinator));
            return;
        }

        if (!prep.request.stream) {
            PrefixAffinityQueue::Ticket ticket;
            if (!impl_->queue.try_enqueue(prep.prompt_tokens, ticket)) {
                ApiError e;
                e.status = 503;
                e.type = "server_error";
                e.code = "queue_full";
                e.message = "request queue is full";
                e.retry_after = true;
                fns->send_error(req, res, std::move(e));
                return;
            }
            auto waited = impl_->queue.wait_turn(ticket, [&] {
                return disconnect_probe() || should_stop() ||
                       !impl_->coordinator->accepting_turns();
            });
            if (waited != PrefixAffinityQueue::WaitResult::Chosen) {
                if (!impl_->coordinator->accepting_turns() && !disconnect_probe()) {
                    fns->send_error(req, res, reject_error(*impl_->coordinator));
                }
                return;
            }
            DriverOut out;
            int status = 200;
            std::string body;
            try {
                fns->run_generation(prep, [&] { return disconnect_probe() || should_stop(); }, [] {},
                               [](const ParsedDelta&) {}, [](std::string_view) {}, out);
                const std::string usage = usage_json(
                    out.result.prompt_tokens, out.result.timings.cache_n,
                    static_cast<std::int64_t>(out.result.timings.predicted_n));
                const std::string timings = timings_json(out.result.timings);
                body = is_chat ? chat_completion_json(completion_id, model_id, out.reasoning,
                                                      out.content, out.tool_calls, out.finish_reason,
                                                      usage, timings)
                               : completion_json(completion_id, model_id, out.content,
                                                 out.finish_reason, usage, timings);
            } catch (const ModelCoordinator::UnavailableError&) {
                status = 503;
                body = reject_error(*impl_->coordinator).to_json();
            } catch (const std::exception& e) {
                status = 500;
                ApiError e2;
                e2.status = 500;
                e2.type = "server_error";
                e2.code = "internal_error";
                e2.message = e.what();
                body = e2.to_json();
            }
            impl_->queue.finish(ticket, prep.prompt_tokens);
            res.status = status;
            if (status == 503) res.set_header("Retry-After", "1");
            res.set_content(body, "application/json");
            logger_.info("request method=" + req.method + " path=" + req.path +
                         " model=" + model_id);
            return;
        }

        // Streaming: generation runs inside the chunked content provider so
        // keep-alives and deltas share the response stream.
        PrefixAffinityQueue::Ticket ticket;
        if (!impl_->queue.try_enqueue(prep.prompt_tokens, ticket)) {
            ApiError e;
            e.status = 503;
            e.type = "server_error";
            e.code = "queue_full";
            e.message = "request queue is full";
            e.retry_after = true;
            fns->send_error(req, res, std::move(e));
            return;
        }
        res.set_chunked_content_provider(
            "text/event-stream",
            [this, fns, prep, ticket, completion_id, model_id, disconnect_probe](
                std::size_t, httplib::DataSink& sink) {
                auto emit_chunk = [&](const std::string& reasoning, const std::string& content,
                                      const std::vector<ToolCallDelta>& tcs,
                                      const std::string& finish, const std::string& usage,
                                      const std::string& timings) {
                    const std::string payload = stream_chunk_json(
                        completion_id, model_id, prep.request.is_chat, reasoning, content, tcs,
                        finish, usage, timings);
                    return write_str(sink, sse_data(payload));
                };
                // Leading role chunk.
                if (prep.request.is_chat) {
                    if (!emit_chunk("", "", {}, "", "", "")) return false;
                }
                // Wait for our queue turn, heartbeating meanwhile.
                while (true) {
                    auto waited = impl_->queue.wait_turn_for(
                        ticket, std::chrono::milliseconds(100), [&] {
                            return disconnect_probe() || should_stop() ||
                                   !impl_->coordinator->accepting_turns();
                        });
                    if (waited == PrefixAffinityQueue::WaitResult::Timeout) {
                        if (!write_str(sink, kKeepAlive)) return false;
                        continue;
                    }
                    if (waited != PrefixAffinityQueue::WaitResult::Chosen) {
                        return false;
                    }
                    break;
                }
                DriverOut out;
                bool stream_ok = true;
                try {
                    fns->run_generation(
                        prep, [&] { return disconnect_probe() || should_stop(); },
                        [&] { stream_ok = write_str(sink, kKeepAlive); },
                        [&](const ParsedDelta& d) {
                            if (!stream_ok) return;
                            stream_ok = emit_chunk(d.reasoning_content, d.content, d.tool_calls,
                                                   "", "", "");
                        },
                        [&](std::string_view piece) {
                            if (!stream_ok) return;
                            stream_ok = emit_chunk("", std::string(piece), {}, "", "", "");
                        },
                        out);
                } catch (const ModelCoordinator::UnavailableError&) {
                    const ApiError e2 = reject_error(*impl_->coordinator);
                    (void)write_str(sink, sse_data(e2.to_json()));
                    (void)write_str(sink, sse_data("[DONE]"));
                    sink.done();
                    impl_->queue.finish(ticket, prep.prompt_tokens);
                    return true;
                } catch (const std::exception& e) {
                    ApiError e2;
                    e2.status = 500;
                    e2.type = "server_error";
                    e2.code = "internal_error";
                    e2.message = e.what();
                    (void)write_str(sink, sse_data(e2.to_json()));
                    (void)write_str(sink, sse_data("[DONE]"));
                    sink.done();
                    impl_->queue.finish(ticket, prep.prompt_tokens);
                    return true;
                }
                if (out.result.stop == StopKind::Aborted) {
                    // Client disconnected (or shutdown): discard the tail,
                    // emit no finish/[DONE] chunk into the dead stream.
                    sink.done();
                    impl_->queue.finish(ticket, prep.prompt_tokens);
                    return false;
                }
                const std::string usage = prep.request.include_usage
                                              ? usage_json(out.result.prompt_tokens,
                                                           out.result.timings.cache_n,
                                                           out.result.timings.predicted_n)
                                              : "";
                const std::string timings = timings_json(out.result.timings);
                stream_ok = emit_chunk("", "", {}, out.finish_reason, usage, timings) && stream_ok;
                stream_ok = write_str(sink, sse_data("[DONE]")) && stream_ok;
                sink.done();
                impl_->queue.finish(ticket, prep.prompt_tokens);
                logger_.info("request method=stream path=/v1/" +
                             std::string(prep.request.is_chat ? "chat/completions" : "completions") +
                             " model=" + model_id);
                return stream_ok;
            });
    };

    svr.Get("/health", [fns](const httplib::Request& req, httplib::Response& res) {
        if (!fns->require_auth(req, res)) return;
        res.set_content(R"({"status":"ok"})", "application/json");
    });
    svr.Get("/v1/models", [this, fns](const httplib::Request& req, httplib::Response& res) {
        if (!fns->require_auth(req, res)) return;
        res.set_content(models_list_json(cfg_.registry), "application/json");
    });
    svr.Get("/v1/models/:id", [this, fns](const httplib::Request& req, httplib::Response& res) {
        if (!fns->require_auth(req, res)) return;
        const std::string id = req.path_params.count("id") ? req.path_params.at("id") : "";
        const ModelEntry* entry = cfg_.registry.find(id);
        if (!entry) {
            ApiError e;
            e.status = 404;
            e.code = "model_not_found";
            e.type = "invalid_request_error";
            e.message = "model '" + id + "' not found";
            fns->send_error(req, res, std::move(e));
            return;
        }
        res.set_content(model_object_json(*entry), "application/json");
    });
    svr.Get("/status", [this, fns](const httplib::Request& req, httplib::Response& res) {
        if (!fns->require_auth(req, res)) return;
        EngineStatus st;
        try {
            st = engine_->status();
        } catch (const std::exception&) {
        }
        nlohmann::json body{
            {"status", "ok"},
            {"active_model", st.loaded ? nlohmann::json(st.model_id) : nlohmann::json(nullptr)},
            {"residency_mode", st.loaded ? nlohmann::json(st.residency_mode) : nlohmann::json(nullptr)},
            {"memory_ledger",
             {{"ceiling_bytes", st.ledger_ceiling_bytes},
              {"reserved_bytes", st.ledger_reserved_bytes},
              {"weights_bytes", st.ledger_weights_bytes},
              {"caches_bytes", st.ledger_caches_bytes},
              {"scratch_bytes", st.ledger_scratch_bytes},
              {"prefix_state_bytes", st.ledger_prefix_state_bytes}}},
            {"prefix_store",
             {{"segments", st.prefix_store_segments},
              {"total_disk_bytes", st.prefix_store_bytes},
              {"sync_flushes", st.prefix_store_sync_flushes}}},
            {"queue_depth", impl_->queue.depth()},
            {"active_requests", impl_->queue.active_count()},
            {"coordinator_state", std::string(to_string(impl_->coordinator->state()))},
            {"coordinator_model",
             impl_->coordinator->loaded() ? nlohmann::json(impl_->coordinator->loaded_model_id())
                                          : nlohmann::json(nullptr)},
            {"idle_evict_sec", impl_->coordinator->idle_evict_sec()},
            {"last_swap_ms", impl_->coordinator->last_swap_ms()},
            {"memory_pressure",
             {{"rung", impl_->coordinator->pressure_rung()},
              {"rejecting_new_turns", impl_->coordinator->rejecting_new_turns()},
              {"prefill_chunk_tokens", impl_->coordinator->prefill_chunk_tokens()}}},
        };
        res.set_content(body.dump(), "application/json");
    });
    svr.Post("/v1/chat/completions",
             [fns](const httplib::Request& req, httplib::Response& res) { fns->handle_generation(req, res, true); });
    svr.Post("/v1/completions",
             [fns](const httplib::Request& req, httplib::Response& res) { fns->handle_generation(req, res, false); });
    svr.Post("/unload", [this, fns](const httplib::Request& req, httplib::Response& res) {
        if (!fns->require_auth(req, res)) return;
        bool force = req.has_param("force") && req.get_param_value("force") == "true";
        if (!req.body.empty()) {
            try {
                auto j = nlohmann::json::parse(req.body);
                if (j.is_object() && j.contains("force") && j["force"].is_boolean()) {
                    force = j["force"].get<bool>();
                }
            } catch (const std::exception&) {
            }
        }
        // Synchronous unload through the coordinator: drains the active turn
        // by default, cancels it with force=true, rejects new turns with 503
        // while unloading, and answers 200 only after resident bytes reach 0.
        try {
            const UnloadResult result = impl_->coordinator->unload(UnloadOptions{.force = force});
            nlohmann::json body{{"unloaded", true},
                                {"resident_bytes", result.resident_bytes},
                                {"flushed_segments", result.flushed_segments}};
            res.set_content(body.dump(), "application/json");
        } catch (const ModelCoordinator::UnavailableError&) {
            fns->send_error(req, res, reject_error(*impl_->coordinator));
        } catch (const std::exception& e) {
            ApiError e2;
            e2.status = 500;
            e2.type = "server_error";
            e2.code = "internal_error";
            e2.message = e.what();
            fns->send_error(req, res, std::move(e2));
        }
    });
    svr.set_error_handler([](const httplib::Request& req, httplib::Response& res) {
        if (res.status == 404 && res.body.empty()) {
            ApiError e;
            e.status = 404;
            e.code = "not_found";
            e.type = "invalid_request_error";
            e.message = "route not found: " + req.method + " " + req.path;
            res.set_content(e.to_json(), "application/json");
        }
    });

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
        while (!impl_->idle_stop.load()) {
            try {
                if (impl_->coordinator->tick_idle()) {
                    logger_.info("idle eviction unloaded the resident model");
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
    if (impl_->pressure_source) {
        ::m1infer::metal::cancel_memory_pressure_listener(impl_->pressure_source);
        impl_->pressure_source = nullptr;
    }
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
    impl_->handler_keepalive.reset(); // break HandlerFns self-reference cycle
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
