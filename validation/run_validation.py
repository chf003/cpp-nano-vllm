#!/usr/bin/env python3
"""Generate Hugging Face and Metal predictions, then compare their logits."""

import argparse
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input", type=Path, default=HERE / "input/val_data.json",
        help="JSON array of raw prompts (default validation/input/val_data.json)",
    )
    parser.add_argument(
        "--max-new-tokens", type=int, default=128, help="Per-request limit (default 128)"
    )
    parser.add_argument(
        "--model-dir", type=Path, default=HERE.parent / ".cache/weights/qwen3-0.6b"
    )
    parser.add_argument("--build-dir", type=Path, default=HERE.parent / "build")
    parser.add_argument(
        "--output-dir", type=Path, default=HERE / "outputs",
        help="Save both sets of predictions and logits here (default validation/outputs)",
    )
    parser.add_argument("--details", action="store_true", help="Show metrics for each prediction")
    args = parser.parse_args()

    # Separate processes release the CPU model before Metal loads its weights.
    def run(script, *options):
        print(f"\n=== {script} ===", flush=True)
        command = ["uv", "run", "--project", HERE, HERE / script]
        subprocess.run([*command, "--output-dir", args.output_dir, *options], check=True)

    inference_args = [
        "--model-dir", args.model_dir, "--input", args.input,
        "--max-new-tokens", str(args.max_new_tokens),
    ]
    run("hf_reference.py", *inference_args)
    run("cpp_reference.py", *inference_args, "--build-dir", args.build_dir)
    run("compare.py", *(["--details"] if args.details else []))


if __name__ == "__main__":
    try:
        main()
    except subprocess.CalledProcessError as error:
        raise SystemExit(error.returncode) from None
