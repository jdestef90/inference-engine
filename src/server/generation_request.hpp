#pragma once

// Generation request module: the HTTP layer hands over one prepared request
// and gets back either a JSON body or an SSE chunk stream. Queue admission,
// the coordinator turn lease, family stream parsing, the abort contract and
// generation error envelopes all live behind this interface (ADR-0007).

#include <m1infer/server/generation_engine.hpp>
#include <m1infer/server/json_support.hpp>
#include <m1infer/server/metrics.hpp>
#include <m1infer/server/server.hpp>

#include <httplib.h>

#include <cstdint>
#include <functional>
#include <string>
#include <string_view>
#include <vector>

namespace m1infer::server {

// Validated request prepared by the HTTP layer: model resolved, prompt
// rendered and tokenized, sampling and context budget settled.
struct PreparedGeneration {
    const ModelEntry* entry = nullptr;
    ParsedRequest request;
    ResolvedSampling sampling;
    std::string rendered_prompt;
    std::vector<std::int32_t> prompt_tokens; // tokenized rendered prompt (queue affinity)
    bool starts_in_reasoning = false;
    std::uint32_t max_tokens = 1024;
};

// Everything one generate() call produced, parsed into the pieces the JSON
// and SSE writers need.
struct DriverOut {
    GenerationResult result;
    std::string reasoning;
    std::string content;
    std::string raw_text;
    std::vector<ToolCallDelta> tool_calls;
    std::string finish_reason;
};

// Retryable 503 envelope for an unload in progress or the memory-pressure
// ladder's final rung (shared with POST /unload).
ApiError reject_error(const ModelCoordinator& coordinator);

// One prepared request in, JSON body or SSE chunks out. Deep module: the
// non-streaming path is queue -> lease -> JSON, the streaming path is
// queue -> lease -> SSE, and both share one generation driver.
class GenerationRequestHandler {
public:
    GenerationRequestHandler(GenerationEngine& engine, ModelCoordinator& coordinator,
                             PrefixAffinityQueue& queue, ServerMetrics& metrics,
                             ServerLogger logger, std::function<bool()> should_stop);

    GenerationRequestHandler(const GenerationRequestHandler&) = delete;
    GenerationRequestHandler& operator=(const GenerationRequestHandler&) = delete;

    // Serves one prepared chat/completions or completions request. Writes the
    // response (JSON or SSE) to `res`; never throws.
    void handle(const httplib::Request& req, httplib::Response& res, PreparedGeneration prep);

private:
    using DisconnectProbe = std::function<bool()>;

    // Shared generation driver: on_delta is invoked per parsed token piece.
    void run_generation(const PreparedGeneration& prep, const std::function<bool()>& should_abort,
                        const std::function<void()>& on_keepalive,
                        const std::function<void(const ParsedDelta&)>& on_delta,
                        const std::function<void(std::string_view)>& on_raw_token, DriverOut& out);

    // Non-streaming: wait for the queue turn, generate, write one JSON body.
    void serve_json(const httplib::Request& req, httplib::Response& res,
                    const PreparedGeneration& prep, const PrefixAffinityQueue::Ticket& ticket,
                    const std::string& completion_id, const std::string& model_id,
                    const DisconnectProbe& disconnect_probe);

    // Streaming: generation runs inside the chunked content provider so
    // keep-alives and deltas share the response stream.
    void serve_stream(const httplib::Request& req, httplib::Response& res,
                      PreparedGeneration prep, const PrefixAffinityQueue::Ticket& ticket,
                      const std::string& completion_id, const std::string& model_id,
                      const DisconnectProbe& disconnect_probe);

    GenerationEngine& engine_;
    ModelCoordinator& coordinator_;
    PrefixAffinityQueue& queue_;
    ServerMetrics& metrics_;
    ServerLogger logger_;
    std::function<bool()> should_stop_;
};

} // namespace m1infer::server
