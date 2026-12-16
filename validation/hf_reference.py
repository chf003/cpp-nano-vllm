"""Read raw prompts and save Hugging Face greedy predictions and FP32 logits."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from transformers import AutoTokenizer, Qwen3ForCausalLM

HERE = Path(__file__).resolve().parent


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=HERE / "input/val_data.json")
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument(
        "--model-dir", type=Path, default=HERE.parent / ".cache/weights/qwen3-0.6b"
    )
    parser.add_argument("--output-dir", type=Path, default=HERE / "outputs")
    args = parser.parse_args()
    if args.max_new_tokens < 1:
        parser.error("--max-new-tokens must be positive")
    try:
        prompts = json.loads(args.input.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        parser.error(str(error))
    if not isinstance(prompts, list) or not prompts or any(not isinstance(p, str) for p in prompts):
        parser.error(f"{args.input} must contain a nonempty JSON array of strings")

    tokenizer = AutoTokenizer.from_pretrained(
        args.model_dir, local_files_only=True, padding_side="left"
    )
    # Match LLMEngine::add_request for every request.
    inputs = tokenizer.apply_chat_template(
        [[{"role": "user", "content": text}] for text in prompts],
        add_generation_prompt=True,
        enable_thinking=False,
        tokenize=True,
        padding=True,
        return_dict=True,
        return_tensors="pt",
    )
    model = Qwen3ForCausalLM.from_pretrained(
        args.model_dir,
        local_files_only=True,
        dtype=torch.float32,
        attn_implementation="eager",
    ).cpu().eval()

    output = model.generate(
        **inputs,
        max_new_tokens=args.max_new_tokens,
        do_sample=False,
        use_cache=True,
        eos_token_id=tokenizer.eos_token_id,
        pad_token_id=tokenizer.pad_token_id,
        return_dict_in_generate=True,
        output_logits=True,
    )

    generated_ids = output.sequences[:, inputs.input_ids.shape[1] :].numpy()
    # Include the first EOS, then ignore padding while other requests finish.
    eos = generated_ids == tokenizer.eos_token_id
    lengths = np.where(eos.any(axis=1), eos.argmax(axis=1) + 1, generated_ids.shape[1])
    logits = torch.stack(output.logits, dim=1).numpy()  # [request, step, vocab]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    np.savez(
        args.output_dir / "hf_reference.npz",
        input_ids=inputs.input_ids.numpy(),
        attention_mask=inputs.attention_mask.numpy(),
        generated_ids=generated_ids,
        generated_lengths=lengths,
        logits=logits,
    )

    requests = []
    for i, prompt in enumerate(prompts):
        ids = generated_ids[i, : lengths[i]].tolist()
        requests.append(
            {
                "request_id": i,
                "prompt": prompt,
                "generated_text": tokenizer.decode(ids, skip_special_tokens=True),
                "generated_ids": ids,
            }
        )
    (args.output_dir / "hf_result.json").write_text(
        json.dumps({"requests": requests}, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(f"Saved {len(requests)} generations and {logits.shape} FP32 logits in {args.output_dir}")


if __name__ == "__main__":
    main()
