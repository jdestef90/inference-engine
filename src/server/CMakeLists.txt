# server — cpp-httplib HTTP/1.1 + SSE, FIFO queue, models.json, minja +
# streaming parsers (ticket #23 lands the real server; this is the stub).
add_library(m1infer_server STATIC)
add_library(m1infer::server ALIAS m1infer_server)

target_sources(m1infer_server
  PRIVATE
    server.cpp
    generation_request.cpp
    metrics.cpp
    json_support.cpp
    chat_template.cpp
    stream_parser.cpp
    model_registry.cpp
    real_engine.cpp)

target_include_directories(m1infer_server
  PUBLIC include)

target_link_libraries(m1infer_server
  PUBLIC
    m1infer_flags
    m1infer::core
  PRIVATE
    m1infer::platform
    m1infer::httplib
    m1infer::nlohmann_json
    m1infer::minja)