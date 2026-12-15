#pragma once

#include "compute/backend.hpp"
#include "compute/dtype.hpp"
#include "engine/engine_spec.hpp"
#include "kv_cache/kv_cache.hpp"
#include "model/model_runner.hpp"
#include "model/tokenizer.hpp"
#include "scheduler/request.hpp"
#include "scheduler/scheduler.hpp"
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace engine {

struct RequestIDGenerator {
    scheduler::RequestID get_id(const std::string &prompt) { return nxt++; }

  private:
    scheduler::RequestID nxt = 0;
};

// v1 engine is synchronous
// input std::vector<Request> and wait for completions
class LLMEngine {
  public:
    LLMEngine(std::string config_path);
    std::optional<scheduler::RequestID> add_request(const std::string &prompt);
    std::vector<scheduler::FinishedRequest> step();
    std::vector<std::string> generate(const std::vector<std::string> &prompts);

  private:
    std::unique_ptr<compute::Backend> _backend;
    std::unique_ptr<kv_cache::KVCacheManager> _kv_cache_manager;
    std::unique_ptr<scheduler::Scheduler> _scheduler;
    std::unique_ptr<model::ModelRunner> _model_runner;
    EngineSpec _engine_spec;
    RequestIDGenerator _id_generator;
    std::unique_ptr<model::HFTokenizer> _tokenizer;
};

} // namespace engine
