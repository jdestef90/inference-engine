# m1infer — single native CLI binary (ADR-0005).
#
# Subcommands: serve | pack | bench. Ticket #16 lands the bootstrap CLI
# (argument parsing + --help); the subcommands are stubs until tickets
# #23 (serve), #28 (pack), and #32 (bench).
add_executable(m1infer main.cpp bench.cpp)

target_link_libraries(m1infer
  PRIVATE
    m1infer_flags
    m1infer::core
    m1infer::weights
    m1infer::metal
    m1infer::server)