// authorized by codex

#include "engine/engine.hpp"
#include <cstdint>
#include <ctime>
#include <filesystem>
#include <functional>
#include <httplib.h>
#include <iostream>
#include <nlohmann/json.hpp>
#include <set>
#include <stdexcept>
#include <string>
#include <yaml-cpp/yaml.h>

namespace {

using json = nlohmann::json;

// Run each connection on the listening thread. The engine has a single owner.
class SynchronousQueue final : public httplib::TaskQueue {
  public:
    bool enqueue(std::function<void()> task) override {
        task();
        return true;
    }
    void shutdown() override {}
};

void reply(httplib::Response &res, const json &body, int status = 200) {
    res.status = status;
    res.set_content(body.dump(), "application/json");
}

void error(httplib::Response &res, int status, const std::string &message) {
    const auto type = status >= 500 ? "server_error" : "invalid_request_error";
    reply(res, {{"error", {{"message", message}, {"type", type}}}}, status);
}

engine::InputRequest parse_request(const json &body, const std::string &model) {
    if (!body.is_object() || !body.contains("messages") ||
        !body["messages"].is_array() || body["messages"].empty()) {
        throw std::invalid_argument("messages must be a nonempty array");
    }
    static const std::set<std::string> fields{"model",
                                              "messages",
                                              "stream",
                                              "temperature",
                                              "enable_thinking",
                                              "max_tokens",
                                              "max_completion_tokens",
                                              "max_new_tokens"};
    for (auto it = body.begin(); it != body.end(); ++it) {
        if (!fields.contains(it.key())) {
            throw std::invalid_argument("Unsupported field " + it.key());
        }
    }
    if (body.contains("model") && body["model"] != model) {
        throw std::invalid_argument("Expected model " + model);
    }
    if (body.value("stream", false)) {
        throw std::invalid_argument("Streaming is unsupported");
    }
    if (body.contains("temperature") && body["temperature"] != 0) {
        throw std::invalid_argument(
            "Only greedy decoding (temperature 0) is supported");
    }

    engine::InputRequest input;
    for (const auto &message : body["messages"]) {
        const auto role = message.at("role").get<std::string>();
        if (role != "system" && role != "user" && role != "assistant") {
            throw std::invalid_argument("Unsupported message role");
        }
        input.messages.push_back(
            {role, message.at("content").get<std::string>()});
    }

    auto &config = input.generation_config;
    config.enable_thinking = body.value("enable_thinking", false);
    for (const auto key :
         {"max_tokens", "max_completion_tokens", "max_new_tokens"}) {
        if (!body.contains(key)) {
            continue;
        }
        if (config.max_new_tokens) {
            throw std::invalid_argument("Specify only one token limit");
        }
        if (!body[key].is_number_unsigned() || body[key] == 0) {
            throw std::invalid_argument(
                "Token limit must be a positive integer");
        }
        config.max_new_tokens = body[key].get<size_t>();
    }
    return input;
}

void serve(const std::string &path) {
    const auto root = YAML::LoadFile(path);
    const auto server = root["server"];
    if (!server.IsMap()) {
        throw std::invalid_argument("Missing server configuration");
    }
    const auto host = server["host"].as<std::string>();
    const auto port = server["port"].as<int>();
    if (host.empty() || port < 1 || port > 65535) {
        throw std::invalid_argument("Invalid server host or port");
    }

    const auto spec = engine::EngineSpec::from_yaml(root["engine"]);
    if (spec.backend_spec.kind != compute::BackendKind::Metal ||
        spec.kv_cache_spec.dtype != compute::DType::Float32) {
        throw std::invalid_argument("Expected Metal with f32 KV cache");
    }
    if (!(spec.kv_cache_memory_utilization > 0 &&
          spec.kv_cache_memory_utilization <= 1)) {
        throw std::invalid_argument(
            "kv_cache_memory_utilization must be in (0, 1]");
    }
    if (spec.model_spec.model_weight_path.empty()) {
        throw std::invalid_argument("Missing engine.model.model_weight_path");
    }
    if (spec.tokenizer_path.empty() &&
        !std::filesystem::path(spec.model_spec.model_weight_path)
             .has_parent_path()) {
        throw std::invalid_argument(
            "Use ./ before the weight filename or set engine.tokenizer_path");
    }
    const auto model = root["engine"]["model"]["model_name"].as<std::string>();
    std::cout << "Loading " << model << std::endl;
    engine::LLMEngine llm(path);
    const auto started = std::time(nullptr);
    std::uint64_t next_id = 1;

    httplib::Server http;
    http.new_task_queue = [] { return new SynchronousQueue; };
    http.set_keep_alive_max_count(1);
    http.set_payload_max_length(1024 * 1024);
    http.set_error_handler(
        [](const httplib::Request &, httplib::Response &res) {
            if (res.body.empty()) {
                error(res, res.status, httplib::status_message(res.status));
            }
        });
    http.Get("/health", [](const httplib::Request &, httplib::Response &res) {
        reply(res, {{"status", "ok"}});
    });
    http.Get(
        "/v1/models", [&](const httplib::Request &, httplib::Response &res) {
            const json entry = {{"id", model},
                                {"object", "model"},
                                {"created", started},
                                {"owned_by", "local"}};
            reply(res, {{"object", "list"}, {"data", json::array({entry})}});
        });
    http.Post("/v1/chat/completions", [&](const httplib::Request &req,
                                          httplib::Response &res) {
        try {
            const auto input = parse_request(json::parse(req.body), model);
            const auto outputs = llm.generate({input});
            const json message = {{"role", "assistant"},
                                  {"content", outputs.at(0)}};
            const json choice = {{"index", 0}, {"message", message}};
            reply(res, {{"id", "chatcmpl-" + std::to_string(next_id++)},
                        {"object", "chat.completion"},
                        {"created", std::time(nullptr)},
                        {"model", model},
                        {"choices", json::array({choice})}});
        } catch (const json::exception &) {
            error(res, 400, "Invalid JSON or message fields");
        } catch (const std::invalid_argument &e) {
            error(res, 400, e.what());
        } catch (const std::exception &e) {
            std::cerr << "Generation failed: " << e.what() << '\n';
            error(res, 500, "Generation failed");
        }
    });

    if (!http.bind_to_port(host, port)) {
        throw std::runtime_error("Failed to bind " + host + ":" +
                                 std::to_string(port));
    }
    std::cout << "Listening on http://" << host << ':' << port << std::endl;
    if (!http.listen_after_bind()) {
        throw std::runtime_error("HTTP server failed");
    }
}

} // namespace

int main(int argc, char **argv) {
    if (argc > 2 || (argc == 2 && std::string(argv[1]) == "--help")) {
        std::cerr << "Usage: " << argv[0] << " [config.yaml]\n";
        return argc > 2 ? 1 : 0;
    }
    try {
        serve(argc == 2 ? argv[1] : "examples/config_template.yaml");
    } catch (const std::exception &e) {
        std::cerr << "Server failed: " << e.what() << '\n';
        return 1;
    }
    return 0;
}
