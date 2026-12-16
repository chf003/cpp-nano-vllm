#!/usr/bin/env python3
"""Generate Top1 continuations and FP32 logits on Metal from raw prompts."""

import argparse
import json
import subprocess
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=HERE / "input/val_data.json")
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--model-dir", type=Path, default=ROOT / ".cache/weights/qwen3-0.6b")
    parser.add_argument("--output-dir", type=Path, default=HERE / "outputs")
    parser.add_argument("--build-dir", type=Path, default=ROOT / "build")
    args = parser.parse_args()

    if args.max_new_tokens < 1:
        parser.error("--max-new-tokens must be positive")
    if not args.input.is_file():
        parser.error(f"Missing input file {args.input}")
    vocab = json.loads((args.model_dir / "config.json").read_text())["vocab_size"]

    runner = args.build_dir / "validation" / "cpp_reference"
    if not runner.is_file():
        subprocess.run(["cmake", "-S", ROOT, "-B", args.build_dir], check=True)
    subprocess.run(
        ["cmake", "--build", args.build_dir, "--target", "cpp_reference"], check=True
    )

    # Leave the previous export intact if Metal fails.
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.output_dir) as tmp:
        subprocess.run(
            [runner, args.model_dir, args.input, tmp, str(args.max_new_tokens)], check=True
        )
        binary = Path(tmp) / "cpp_logits.bin"
        result = Path(tmp) / "cpp_result.json"
        requests = json.loads(result.read_text(encoding="utf-8"))["requests"]
        rows = sum(len(r["generated_ids"]) for r in requests)
        if binary.stat().st_size != rows * vocab * 4:
            raise SystemExit("Unexpected FP32 logit file size.")
        binary.replace(args.output_dir / binary.name)
        result.replace(args.output_dir / result.name)

    print(f"Saved {len(requests)} generations and {rows} × {vocab} FP32 logits in {args.output_dir}")


if __name__ == "__main__":
    try:
        main()
    except subprocess.CalledProcessError as error:
        raise SystemExit(error.returncode) from None
