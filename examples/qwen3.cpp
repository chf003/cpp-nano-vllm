#include "compute/metal_backend.hpp"
#include "model/model_impls/qwen3.hpp"
#include "model/model_spec.hpp"
#include "model/safe_tensor.hpp"
#include <exception>
#include <filesystem>
#include <iostream>
#include <string>
#include <string_view>

namespace {

void print_metadata(std::string_view name, const compute::Tensor &tensor) {
    std::cout << name << ": dtype=" << compute::dtype_name(tensor.dtype())
              << ", shape=[";
    for (size_t i = 0; i < tensor.ndim(); ++i) {
        if (i != 0) {
            std::cout << ", ";
        }
        std::cout << tensor.size(i);
    }
    std::cout << "], bytes=" << tensor.nbytes() << '\n';
}

} // namespace

int main(int argc, char **argv) {
    try {
        std::filesystem::path checkpoint =
            argc > 1 ? argv[1]
                     : ".cache/weights/qwen3-0.6b/model.safetensors";
        model::SafeTensorReader reader(checkpoint);

        model::ModelSpec spec;
        spec.model_name = "qwen/qwen3-0.6b";
        spec.load_model_config();

        compute::MetalBackend backend(compute::BackendSpec{
            .kind = compute::BackendKind::Metal,
            .metallib_path = std::filesystem::path{METALLIB_PATH},
        });

        std::cout << "Checkpoint: " << checkpoint << '\n'
                  << "Checkpoint dtype: "
                  << reader.metadata("model.embed_tokens.weight").dtype << '\n'
                  << "Loading weights as FP32..." << std::endl;
        auto weights =
            model::Qwen3ModelWeight::load_from_weight(reader, backend, spec);

        print_metadata("embedding", weights.weight_embedding);
        for (size_t i = 0; i < weights.decoder_block_weights.size(); ++i) {
            const auto prefix = "layers." + std::to_string(i) + ".";
            const auto &layer = weights.decoder_block_weights[i];
            print_metadata(prefix + "norm_1", layer.weight_norm_1);
            print_metadata(prefix + "norm_2", layer.weight_norm_2);
            print_metadata(prefix + "qkv", layer.weight_qkv);
            print_metadata(prefix + "qk_norm", layer.weight_rms_qk);
            print_metadata(prefix + "out", layer.weight_out);
            print_metadata(prefix + "gate_up", layer.weight_up);
            print_metadata(prefix + "down", layer.weight_down);
        }
        print_metadata("final_norm", weights.weight_final_rms_norm);
        print_metadata("output", weights.weight_output);
        std::cout << "Loaded " << weights.decoder_block_weights.size()
                  << " decoder layers.\n"
                  << "Embedding/output share storage: " << std::boolalpha
                  << (&weights.weight_embedding.data() ==
                      &weights.weight_output.data())
                  << '\n';
    } catch (const std::exception &error) {
        std::cerr << "Failed to load Qwen3 weights: " << error.what() << '\n';
        return 1;
    }
}
