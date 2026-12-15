# server — cpp-httplib HTTP/1.1 + SSE, FIFO queue, models.json, minja +
# streaming parsers (ticket #23 lands the real server; this is the stub).
add_library(m1infer_server STATIC)
add_library(m1infer::server ALIAS m1infer_server)

target_sources(m1infer_server
  PRIVATE
    server.cpp
    json_support.cpp
    chat_template.cpp
    stream_parser.cpp
    model_registry.cpp
    model_coordinator.cpp
    real_engine.cpp)

target_include_directories(m1infer_server
  PUBLIC include)

target_link_libraries(m1infer_server
  PUBLIC m1infer_flags
  PRIVATE m1infer::httplib
  PRIVATE m1infer::nlohmann_json
  PRIVATE m1infer::minja
  PRIVATE m1infer::core
  PRIVATE m1infer::metal)