# cpp-nano-vllm

A simple, mostly handwritten C++20 inference engine, friendly to beginners. It runs Qwen3-0.6B locally on macOS using Metal.

## Modules

| Module | Features |
| --- | --- |
| [Tensor library](include/compute/tensor.hpp) | CPU and Metal buffers, shapes, strides, and shared views for reshaping, slicing, and permuting tensors |
| [Custom Metal kernels](backends/metal/kernels) | Matrix multiplication, RMSNorm, RoPE, SwiGLU, and paged attention |
| [Qwen3 model](src/model_impls/qwen3.cpp) | SafeTensors weight loading and an FP32 forward pass |
| [Paged KV cache](src/kv_cache.cpp) | GPU block allocation, per-request block tables, and shared prefix reuse |
| [vLLM-style scheduler](src/scheduler.cpp) | Continuous batching, chunked prefill, preemption, and recomputation |
| [Tokenizer](rust/tokenizer_bridge/src/lib.rs) | Hugging Face Tokenizers and MiniJinja chat templates through a Rust bridge |
| [Inference engine](src/engine.cpp) | Batched generation, greedy decoding, and stopping at EOS or token limits |
| [HTTP server](src/server.cpp) | Synchronous chat completions, one request at a time |

## How to run

Install Xcode with the Metal toolchain, CMake, Rust with Cargo, and the Hugging Face CLI (`hf`).
Run these commands from the repository root.

```bash
hf download Qwen/Qwen3-0.6B config.json model.safetensors tokenizer.json tokenizer_config.json \
  --local-dir .cache/weights/qwen3-0.6b

cmake -S . -B build
cmake --build build
```

Launch server and send a chat request.

```bash
./build/src/server examples/config_template.yaml

curl http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"What is the capital of France?"}],"max_tokens":32}'
```

Edit [examples/config_template.yaml](examples/config_template.yaml) to change the model path, server address, or engine settings.

## Offline inference benchmark

```bash
cmake -S . -B build
cmake --build build
caffeinate -i ./build/examples/inference_benchmark
```

| Cache | Batch | Input tokens | Output tokens | Prefill (tok/s) | Decode (tok/s) | TTFT (ms) | Runs |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Cold | 1 | 32 | 128 | 134.73 | 4.28 | 237.52 | 5 |
| Warm | 1 | 32 | 128 | 136.69 | 4.28 | 234.10 | 5 |
| Cold | 1 | 256 | 128 | 170.90 | 4.12 | 1497.95 | 5 |
| Warm | 1 | 256 | 128 | 1010.42 | 4.12 | 253.36 | 5 |
| Cold | 1 | 1024 | 128 | 131.05 | 3.63 | 7814.05 | 5 |
| Warm | 1 | 1024 | 128 | 3225.94 | 3.63 | 317.43 | 5 |
| Cold | 4 | 256 | 128 | 176.38 | 16.43 | 5805.61 | 5 |
| Warm | 4 | 256 | 128 | 2184.04 | 16.43 | 468.86 | 5 |
| Cold | 8 | 256 | 128 | 176.10 | 32.25 | 11629.84 | 5 |
| Warm | 8 | 256 | 128 | 2388.15 | 32.13 | 857.57 | 5 |
| Cold | 16 | 256 | 128 | 175.55 | 61.10 | 23332.17 | 5 |
| Warm | 16 | 256 | 128 | 2480.30 | 61.18 | 1651.41 | 5 |

Each row shows the median of five runs with Qwen3-0.6B on Metal (FP32, Release build).

The reason why prefill throughput when Batch = 1, Input tokens = 256 is higher than when Input tokens = 32 or 1024. 
Input tokens = 256 launches 8x blocks of input tokens = 32 case, thus higher gpu utilization accelerate the prefill. On the other hand, the chunked prefill is limited to 256 tokens per chunk, so Input tokens = 1024 case requires 4 prefill loops, each loop computes heavier attention kernel than the Input tokens = 256 case. 

## Next milestones

### Optimize the Metal kernels
