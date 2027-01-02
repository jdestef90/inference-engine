#include "generation_request.hpp"

#include <m1infer/server/stream_parser.hpp>

#include <chrono>
#include <cstddef>
#include <cstdio>
#include <exception>
#include <utility>

namespace m1infer::server {
namespace {

bool write_str(httplib::DataSink& sink, const std::string& s) {
    return sink.write(s.data(), s.size());
}

std::string sse_data(const std::string& payload) { return "data: " + payload + "\n\n"; }

constexpr const char* kKeepAlive = ": keep-alive\n\n";

ApiError queue_full_error() {
    ApiError e;
    e.status = 503;
    e.type = "server_error";
    e.code = "queue_full";
    e.message = "request queue is full";
    e.retry_after = true;
    return e;
}

ApiError internal_error(const std::exception& cause) {
    ApiError e;
    e.status = 500;
    e.type = "server_error";
    e.code = "internal_error";
    e.message = cause.what();
    return e;
}

void write_error(httplib::Response& res, const ApiError& err) {
    res.status = err.status;
    if (err.retry_after) res.set_header("Retry-After", "1");
    res.set_content(err.to_json(), "application/json");
}

std::string format_request_log(std::string_view method, std::string_view path,
                               std::string_view model_id, const GenerationResult& result,
                               std::string_view finish_reason) {
    char buf[512];
    const int n = std::snprintf(
        buf, sizeof(buf),
        "request method=%.*s path=%.*s model=%.*s prompt_tokens=%u prompt_n=%lld "
        "cache_n=%lld prompt_ms=%.1f prefix_restore_ms=%.1f predicted_n=%lld finish=%.*s",
        static_cast<int>(method.size()), method.data(),
        static_cast<int>(path.size()), path.data(),
        static_cast<int>(model_id.size()), model_id.data(),
        result.prompt_tokens,
        static_cast<long long>(result.timings.prompt_n),
        static_cast<long long>(result.timings.cache_n),
        result.timings.prompt_ms,
        result.timings.prefix_restore_ms,
        static_cast<long long>(result.timings.predicted_n),
        static_cast<int>(finish_reason.size()), finish_reason.data());
    return n > 0 ? std::string(buf, static_cast<std::size_t>(std::min<int>(n, sizeof(buf) - 1)))
                 : std::string("request");
}

} // namespace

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

GenerationRequestHandler::GenerationRequestHandler(GenerationEngine& engine,
                                                   ModelCoordinator& coordinator,
                                                   PrefixAffinityQueue& queue,
                                                   ServerMetrics& metrics,
                                                   ServerLogger logger,
                                                   std::function<bool()> should_stop)
    : engine_(engine),
      coordinator_(coordinator),
      queue_(queue),
      metrics_(metrics),
      logger_(std::move(logger)),
      should_stop_(std::move(should_stop)) {}

void GenerationRequestHandler::handle(const httplib::Request& req, httplib::Response& res,
                                      PreparedGeneration prep) {
    const std::string completion_id = make_completion_id(prep.request.is_chat);
    const std::string model_id = prep.entry->id;
    const DisconnectProbe disconnect_probe = [fn = req.is_connection_closed]() {
        return fn && fn();
    };

    // New turns are rejected (retryable 503) while an unload is in progress
    // or the memory-pressure ladder is at its final rung.
    if (!coordinator_.accepting_turns()) {
        metrics_.record_rejected();
        write_error(res, reject_error(coordinator_));
        return;
    }

    PrefixAffinityQueue::Ticket ticket;
    if (!queue_.try_enqueue(prep.prompt_tokens, ticket)) {
        metrics_.record_rejected();
        write_error(res, queue_full_error());
        return;
    }

    metrics_.on_request_queued(static_cast<std::uint64_t>(prep.prompt_tokens.size()));

    if (prep.request.stream) {
        serve_stream(req, res, std::move(prep), ticket, completion_id, model_id, disconnect_probe);
    } else {
        serve_json(req, res, prep, ticket, completion_id, model_id, disconnect_probe);
    }
}

void GenerationRequestHandler::run_generation(
    const PreparedGeneration& prep, const std::function<bool()>& should_abort,
    const std::function<void()>& on_keepalive,
    const std::function<void(const ParsedDelta&)>& on_delta,
    const std::function<void(std::string_view)>& on_raw_token, DriverOut& out) {
    StreamParserOptions popts;
    popts.reasoning_budget = prep.sampling.reasoning_budget;
    popts.parse_tool_calls = prep.request.parse_tool_calls;
    popts.starts_in_reasoning = prep.starts_in_reasoning;
    const StreamGrammar* grammar = &qwen35_stream_grammar();
    try {
        const std::string arch = engine_.architecture(*prep.entry);
        if (arch == "gemma4") {
            grammar = &gemma4_stream_grammar();
        }
    } catch (...) {
        grammar = &qwen35_stream_grammar();
    }
    StreamParser parser(*grammar, popts);
    GenerationCallbacks cbs;
    cbs.should_abort = [this, should_abort]() {
        return (should_abort && should_abort()) || coordinator_.cancel_requested();
    };
    cbs.on_keepalive = on_keepalive;
    const auto req_start = std::chrono::steady_clock::now();
    bool first_token_seen = false;
    double ttft_ms = 0.0;
    cbs.on_phase = [this](GenerationPhase phase, std::uint64_t cached_tokens) {
        switch (phase) {
        case GenerationPhase::PrefixRestore:
            metrics_.set_phase(RequestPhase::PrefixRestore, cached_tokens);
            break;
        case GenerationPhase::Prefill:
            metrics_.set_phase(RequestPhase::Prefill, cached_tokens);
            break;
        case GenerationPhase::Decode:
            metrics_.set_phase(RequestPhase::Decode, cached_tokens);
            break;
        }
    };
    bool inject_close_pending = false;
    cbs.on_token = [&](std::string_view piece) {
        if (!first_token_seen) {
            first_token_seen = true;
            ttft_ms = std::chrono::duration<double, std::milli>(
                          std::chrono::steady_clock::now() - req_start)
                          .count();
            metrics_.set_phase(RequestPhase::Decode);
        }
        if (prep.request.is_chat) {
            const bool was_budget_exhausted = parser.budget_exhausted();
            ParsedDelta d = parser.push_token(piece);
            const bool now_budget_exhausted = parser.budget_exhausted();
            if (!was_budget_exhausted && now_budget_exhausted) {
                inject_close_pending = true;
            }
            out.raw_text.append(piece);
            if (!d.reasoning_content.empty() || !d.content.empty() || !d.tool_calls.empty()) {
                on_delta(d);
            }
        } else {
            out.raw_text.append(piece);
            on_raw_token(piece);
        }
    };
    cbs.should_inject_reasoning_close = [&]() {
        if (!inject_close_pending) return false;
        inject_close_pending = false;
        return true;
    };
    cbs.pretokenized_prompt = prep.prompt_tokens;
    // Coordinator turn lease: performs the zero-overlap load/swap protocol
    // before generation and reports swap timings back to the caller.
    metrics_.set_phase(RequestPhase::Prefill);
    auto lease = coordinator_.acquire_turn(*prep.entry, on_keepalive);
    out.result = engine_.generate(*prep.entry, prep.rendered_prompt, prep.sampling, prep.max_tokens,
                                  prep.request.seed, cbs);
    if (out.result.prompt_tokens > 0) {
        metrics_.set_in_flight_prompt_tokens(out.result.prompt_tokens);
    }
    if (out.result.timings.cache_n > 0) {
        metrics_.set_phase(RequestPhase::Decode,
                           static_cast<std::uint64_t>(out.result.timings.cache_n));
    }
    if (ttft_ms <= 0.0 && out.result.timings.prompt_ms > 0.0) {
        ttft_ms = out.result.timings.prompt_ms;
    }
    if (out.result.timings.prompt_n == 0) {
        out.result.timings.prompt_n =
            static_cast<std::int64_t>(out.result.prompt_tokens) - out.result.timings.cache_n;
    }
    const bool cancelled = out.result.stop == StopKind::Aborted;
    const bool preempted = cancelled && coordinator_.cancel_requested();
    metrics_.record_completion(out.result, ttft_ms, /*errored=*/false, cancelled,
                               /*timed_out=*/false, preempted);
    metrics_.update_memory_peaks(coordinator_.last_phys_footprint_bytes(),
                                 coordinator_.last_swap_delta_bytes());
    if (lease.outcome().swapped) {
        out.result.swapped = true;
        out.result.timings.swap_ms = lease.outcome().swap_ms;
    } else if (lease.outcome().alias_same_weight) {
        out.result.timings.swap_ms = 0.0; // 0 ms same-weight alias switch
    }
    if (prep.request.is_chat) {
        if (out.result.stop != StopKind::Aborted) {
            // On abort the incomplete assistant tail is discarded: neither
            // flushed through the parser nor emitted downstream.
            ParsedDelta tail = parser.flush();
            if (!tail.reasoning_content.empty() || !tail.content.empty() ||
                !tail.tool_calls.empty()) {
                on_delta(tail);
            }
        }
        out.reasoning = parser.reasoning_text();
        out.content = parser.content_text();
        out.tool_calls = parser.tool_calls();
        out.finish_reason = parser.finish_reason(out.result.stop == StopKind::Length);
    } else {
        out.content = out.raw_text;
        out.finish_reason = out.result.stop == StopKind::Length ? "length" : "stop";
    }
}

class QueueTicketGuard {
public:
    QueueTicketGuard(PrefixAffinityQueue& queue, PrefixAffinityQueue::Ticket ticket) noexcept
        : queue_(&queue), ticket_(ticket), active_(ticket.id != 0) {}
    ~QueueTicketGuard() noexcept {
        if (active_ && queue_) {
            queue_->cancel(ticket_);
        }
    }
    QueueTicketGuard(const QueueTicketGuard&) = delete;
    QueueTicketGuard& operator=(const QueueTicketGuard&) = delete;

    void finish(std::vector<std::int32_t> completed_tokens) {
        if (!active_ || !queue_) return;
        active_ = false;
        queue_->finish(ticket_, std::move(completed_tokens));
    }
    void cancel() noexcept {
        if (!active_ || !queue_) return;
        active_ = false;
        queue_->cancel(ticket_);
    }

private:
    PrefixAffinityQueue* queue_ = nullptr;
    PrefixAffinityQueue::Ticket ticket_{};
    bool active_ = false;
};

void GenerationRequestHandler::serve_json(const httplib::Request& req, httplib::Response& res,
                                          const PreparedGeneration& prep,
                                          const PrefixAffinityQueue::Ticket& ticket,
                                          const std::string& completion_id,
                                          const std::string& model_id,
                                          const DisconnectProbe& disconnect_probe) {
    QueueTicketGuard ticket_guard(queue_, ticket);
    auto waited = queue_.wait_turn(ticket, [&] {
        return disconnect_probe() || should_stop_() || !coordinator_.accepting_turns();
    });
    if (waited != PrefixAffinityQueue::WaitResult::Chosen) {
        ticket_guard.cancel();
        metrics_.record_completion(GenerationResult{}, 0.0, /*errored=*/false,
                                   /*cancelled=*/true, /*timed_out=*/false,
                                   /*preempted=*/!coordinator_.accepting_turns());
        if (!coordinator_.accepting_turns() && !disconnect_probe()) {
            write_error(res, reject_error(coordinator_));
        }
        return;
    }
    DriverOut out;
    int status = 200;
    std::string body;
    try {
        run_generation(prep, [&] { return disconnect_probe() || should_stop_(); }, [] {},
                       [](const ParsedDelta&) {}, [](std::string_view) {}, out);
        const std::string usage =
            usage_json(out.result.prompt_tokens, out.result.timings.cache_n,
                       static_cast<std::int64_t>(out.result.timings.predicted_n));
        const std::string timings = timings_json(out.result.timings);
        body = prep.request.is_chat
                   ? chat_completion_json(completion_id, model_id, out.reasoning, out.content,
                                          out.tool_calls, out.finish_reason, usage, timings)
                   : completion_json(completion_id, model_id, out.content, out.finish_reason,
                                     usage, timings);
    } catch (const ModelCoordinator::UnavailableError&) {
        metrics_.record_completion(GenerationResult{}, 0.0, /*errored=*/true,
                                   /*cancelled=*/false, /*timed_out=*/false,
                                   /*preempted=*/true);
        status = 503;
        body = reject_error(coordinator_).to_json();
    } catch (const std::exception& e) {
        metrics_.record_completion(GenerationResult{}, 0.0, /*errored=*/true,
                                   /*cancelled=*/false, /*timed_out=*/false,
                                   /*preempted=*/false);
        status = 500;
        body = internal_error(e).to_json();
    }
    ticket_guard.finish(prep.prompt_tokens);
    res.status = status;
    if (status == 503) res.set_header("Retry-After", "1");
    res.set_content(body, "application/json");
    logger_.info(format_request_log(req.method, req.path, model_id, out.result,
                                    out.finish_reason.empty() ? "error" : out.finish_reason));
}

void GenerationRequestHandler::serve_stream(
    const httplib::Request& req, httplib::Response& res, PreparedGeneration prep,
    const PrefixAffinityQueue::Ticket& ticket, const std::string& completion_id,
    const std::string& model_id, const DisconnectProbe& disconnect_probe) {
    (void)req;
    res.set_chunked_content_provider(
        "text/event-stream",
        [this, prep = std::move(prep), ticket, completion_id, model_id, disconnect_probe](
            std::size_t, httplib::DataSink& sink) {
            QueueTicketGuard ticket_guard(queue_, ticket);
            auto emit_chunk = [&](const std::string& reasoning, const std::string& content,
                                  const std::vector<ToolCallDelta>& tcs,
                                  const std::string& finish, const std::string& usage,
                                  const std::string& timings) {
                const std::string payload =
                    stream_chunk_json(completion_id, model_id, prep.request.is_chat, reasoning,
                                      content, tcs, finish, usage, timings);
                return write_str(sink, sse_data(payload));
            };
            // Leading role chunk.
            if (prep.request.is_chat) {
                if (!emit_chunk("", "", {}, "", "", "")) return false;
            }
            // Wait for our queue turn, heartbeating meanwhile.
            while (true) {
                auto waited = queue_.wait_turn_for(ticket, std::chrono::milliseconds(100), [&] {
                    return disconnect_probe() || should_stop_() ||
                           !coordinator_.accepting_turns();
                });
                if (waited == PrefixAffinityQueue::WaitResult::Timeout) {
                    if (!write_str(sink, kKeepAlive)) return false;
                    continue;
                }
                if (waited != PrefixAffinityQueue::WaitResult::Chosen) {
                    metrics_.record_completion(GenerationResult{}, 0.0, /*errored=*/false,
                                               /*cancelled=*/true, /*timed_out=*/false,
                                               /*preempted=*/!coordinator_.accepting_turns());
                    return false;
                }
                break;
            }
            DriverOut out;
            bool stream_ok = true;
            try {
                run_generation(
                    prep, [&] { return disconnect_probe() || should_stop_(); },
                    [&] { stream_ok = write_str(sink, kKeepAlive); },
                    [&](const ParsedDelta& d) {
                        if (!stream_ok) return;
                        stream_ok = emit_chunk(d.reasoning_content, d.content, d.tool_calls, "",
                                               "", "");
                    },
                    [&](std::string_view piece) {
                        if (!stream_ok) return;
                        stream_ok = emit_chunk("", std::string(piece), {}, "", "", "");
                    },
                    out);
            } catch (const ModelCoordinator::UnavailableError&) {
                metrics_.record_completion(GenerationResult{}, 0.0, /*errored=*/true,
                                           /*cancelled=*/false, /*timed_out=*/false,
                                           /*preempted=*/true);
                const ApiError e2 = reject_error(coordinator_);
                (void)write_str(sink, sse_data(e2.to_json()));
                (void)write_str(sink, sse_data("[DONE]"));
                sink.done();
                ticket_guard.finish(prep.prompt_tokens);
                return true;
            } catch (const std::exception& e) {
                metrics_.record_completion(GenerationResult{}, 0.0, /*errored=*/true,
                                           /*cancelled=*/false, /*timed_out=*/false,
                                           /*preempted=*/false);
                const ApiError e2 = internal_error(e);
                (void)write_str(sink, sse_data(e2.to_json()));
                (void)write_str(sink, sse_data("[DONE]"));
                sink.done();
                ticket_guard.finish(prep.prompt_tokens);
                return true;
            }
            if (out.result.stop == StopKind::Aborted) {
                // Client disconnected (or shutdown): discard the tail, emit
                // no finish/[DONE] chunk into the dead stream.
                sink.done();
                ticket_guard.finish(prep.prompt_tokens);
                logger_.info(format_request_log(
                    "stream",
                    prep.request.is_chat ? "/v1/chat/completions" : "/v1/completions",
                    model_id, out.result, "aborted"));
                return false;
            }
            const std::string timings = timings_json(out.result.timings);
            stream_ok = emit_chunk("", "", {}, out.finish_reason, "", timings) && stream_ok;
            if (prep.request.include_usage) {
                const std::string usage = usage_json(out.result.prompt_tokens,
                                                     out.result.timings.cache_n,
                                                     out.result.timings.predicted_n);
                stream_ok = emit_chunk("", "", {}, "", usage, "") && stream_ok;
            }
            stream_ok = write_str(sink, sse_data("[DONE]")) && stream_ok;
            sink.done();
            ticket_guard.finish(prep.prompt_tokens);
            logger_.info(format_request_log(
                "stream",
                prep.request.is_chat ? "/v1/chat/completions" : "/v1/completions",
                model_id, out.result,
                out.finish_reason.empty() ? "stop" : out.finish_reason));
            return stream_ok;
        });
}

} // namespace m1infer::server
