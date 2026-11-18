# Cpp Nano vLLM

This project is a C++ implementation of a lightweight inference engine for LLMs, v1 supporting following features:
- [x] support cpu, metal backend
- [x] Basic Tensor Implementation (reshape, permute, etc), Buffer provides raw bytes management, while tensor provides type, shape, and strides interpretation.
- [] gpu memory allocation at startup, and divide into block tables
- [] Virtual KV block table in cpu side
- [] Scheduler handling request scheduling
- [] Continuous batching
- etc

## How to compile
- Build compile command, build project into build directory
```bash
cmake -S . -B build
cmake --build build
```
- run executable
```bash
./build/hello_world
```
- tests are built by default
```bash
# check tests
ctest --test-dir build -N

# run with
ctest --test-dir build -R add_basic --output-on-failure
# or
./build/tests/test_add
```

## TODOs
