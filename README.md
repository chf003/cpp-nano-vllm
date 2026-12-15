# cpp-nano-vllm

A simple, mostly handwritten C++20 inference engine for learning how LLMs generate
text and how vLLM schedules requests. It runs Qwen3-0.6B locally on macOS using Metal.

## Modules

| Module | Features |
| --- | --- |
| [Tensor library](include/compute/tensor.hpp) | CPU and Metal buffers, shapes, strides, and shared views for reshaping, slicing, and permuting tensors |
| [Custom Metal kernels](backends/metal/kernels) | Matrix multiplication, RMSNorm, RoPE, SwiGLU, and paged attention |
| [Qwen3 model](src/model_impls/qwen3.cpp) | BF16 SafeTensors weight loading and an FP32 forward pass |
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

## Next milestones

### Numerical correctness

Compare prefill and cached decode logits against Hugging Face Transformers in FP32
using the same weights and token IDs at every step. Measure mean and maximum absolute
error and top-1 agreement.

### Benchmark matrix

Benchmark the engine directly. Measure prefill and decode throughput (tokens/s)
and time to first token (ms) with cold and warm prefix caches.

| Batch size | Prompt tokens per request | Output tokens per request |
| --- | --- | --- |
| 1 | 32, 256, 1024 | 128 |
| 4, 8, 16 | 256 | 128 |
