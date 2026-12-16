"""Compare saved C++ Metal logits with Hugging Face, aligned by request and step."""

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass
class Metrics:
    max_abs: float
    max_token: int
    mean_abs: float
    mse: float
    cosine: float
    top1: bool
    top10: float


def compare_row(hf, cpp):
    # Accumulate in FP64 to resolve small differences between FP32 logits.
    hf = hf.astype(np.float64)
    cpp = cpp.astype(np.float64)
    error = np.abs(hf - cpp)
    worst = error.argmax()
    norm = np.linalg.norm(hf) * np.linalg.norm(cpp)
    k = min(10, hf.size)
    hf_top = np.argpartition(hf, -k)[-k:]
    cpp_top = np.argpartition(cpp, -k)[-k:]
    return Metrics(
        max_abs=error[worst],
        max_token=worst,
        mean_abs=error.mean(),
        mse=np.mean(error**2),
        cosine=np.dot(hf, cpp) / norm if norm else np.nan,
        top1=hf.argmax() == cpp.argmax(),
        top10=np.intersect1d(hf_top, cpp_top).size / k,
    )


def load_requests(path, count):
    requests = json.loads(path.read_text(encoding="utf-8"))["requests"]
    by_id = {r["request_id"]: r for r in requests}
    if (
        len(requests) != count
        or any(type(i) is not int for i in by_id)
        or set(by_id) != set(range(count))
    ):
        raise ValueError(f"Missing, duplicate, or unexpected request IDs in {path.name}")
    return by_id


def load_cpp_logits(path, predictions, vocab):
    # Validate all rows, including predictions made after the histories diverge.
    rows = []
    for i, pred in predictions.items():
        indices = pred["logit_rows"]
        if not indices or len(indices) != len(pred["generated_ids"]):
            raise ValueError(f"Wrong number of C++ logit rows for request {i}")
        if any(type(row) is not int for row in indices):
            raise ValueError(f"Invalid logit row for request {i}")
        rows.extend(indices)
    if sorted(rows) != list(range(len(rows))):
        raise ValueError("Missing, duplicate, or unexpected C++ logit rows")
    if path.stat().st_size != len(rows) * vocab * 4:
        raise ValueError("C++ binary size does not match result rows and vocabulary size")
    return np.memmap(path, dtype="<f4", mode="r", shape=(len(rows), vocab))


def compare(out):
    with np.load(out / "hf_reference.npz") as data:
        hf = data["logits"]
        inputs = data["input_ids"]
        masks = data["attention_mask"].astype(bool)
        lengths = data["generated_lengths"]
        generated = data["generated_ids"]

    if hf.ndim != 3 or not hf.size or lengths.shape != (len(hf),):
        raise ValueError("Inconsistent Hugging Face array shapes")
    if inputs.ndim != 2 or len(inputs) != len(hf) or masks.shape != inputs.shape:
        raise ValueError("Inconsistent Hugging Face prompt shapes")
    if generated.shape != hf.shape[:2]:
        raise ValueError("Invalid Hugging Face generated_ids shape")
    if lengths.dtype.kind not in "iu" or np.any(lengths < 1) or np.any(lengths > hf.shape[1]):
        raise ValueError("Invalid Hugging Face generation lengths")

    reference = load_requests(out / "hf_result.json", len(hf))
    predictions = load_requests(out / "cpp_result.json", len(hf))
    cpp = load_cpp_logits(out / "cpp_logits.bin", predictions, hf.shape[-1])
    results = {}
    token_matches = 0
    text_matches = 0
    for i, length in enumerate(lengths):
        ref, pred = reference[i], predictions[i]
        ids = generated[i, :length].tolist()
        if ref["generated_ids"] != ids:
            raise ValueError(f"HF result and logits archive disagree for request {i}")
        if pred["prompt"] != ref["prompt"]:
            raise ValueError(f"Different raw prompts for request {i}")
        if pred["prompt_ids"] != inputs[i, masks[i]].tolist():
            raise ValueError(f"Different prompt token IDs for request {i}")
        text_matches += ref["generated_text"] == pred["generated_text"]

        # The first different prediction still has identical inputs. Later ones do not.
        cpp_ids = pred["generated_ids"]
        for step, (hf_id, cpp_id) in enumerate(zip(ids, cpp_ids)):
            a, b = hf[i, step], cpp[pred["logit_rows"][step]]
            if not np.isfinite(a).all() or not np.isfinite(b).all():
                raise ValueError(f"Non-finite logits at request {i}, step {step}")
            results[i, step] = compare_row(a, b)
            if hf_id != cpp_id:
                print(f"Request {i} diverged at step {step} (HF {hf_id}, C++ {cpp_id})")
                break
            token_matches += 1
        else:
            if len(ids) != len(cpp_ids):
                print(f"Request {i} stopped at different lengths (HF {len(ids)}, C++ {len(cpp_ids)})")

    if len(results) != lengths.sum() or len(results) != len(cpp):
        print(f"Compared {len(results)} aligned steps (HF {lengths.sum()}, C++ {len(cpp)} total)")
    return results, token_matches, text_matches, len(hf)


def print_metrics(label, rows):
    if not rows:
        return
    # Every prediction has the same vocabulary size. Pool MSE before taking the root.
    agreement = f"{sum(row.top1 for row in rows)}/{len(rows)}"
    print(
        f"{label:<14} {len(rows):>5} {max(r.max_abs for r in rows):11.4e} "
        f"{np.mean([r.mean_abs for r in rows]):11.4e} "
        f"{np.sqrt(np.mean([r.mse for r in rows])):11.4e} "
        f"{np.mean([r.cosine for r in rows]):16.13f} "
        f"{agreement:>9} {np.mean([r.top10 for r in rows]):9.2%}"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir", type=Path, default=Path(__file__).resolve().parent / "outputs"
    )
    parser.add_argument(
        "--details", action="store_true", help="Show each request and step"
    )
    args = parser.parse_args()
    try:
        results, token_matches, text_matches, count = compare(args.output_dir)
    except (OSError, KeyError, IndexError, TypeError, ValueError) as error:
        parser.error(str(error))

    print(
        f"{'Request/step':<14} {'Rows':>5} {'Max abs':>11} {'Mean abs':>11} "
        f"{'RMSE':>11} {'Cosine':>16} {'Top-1':>9} {'Top-10':>9}"
    )
    if args.details:
        for (request, step), row in sorted(results.items()):
            print_metrics(f"{request}/{step}", [row])
    print_metrics("Prefill", [r for (_, t), r in results.items() if t == 0])
    print_metrics("Decode", [r for (_, t), r in results.items() if t > 0])
    print_metrics("Overall", list(results.values()))
    request, step = max(results, key=lambda key: results[key].max_abs)
    token = results[request, step].max_token
    print(f"Largest absolute error at request {request}, step {step}, token ID {token}")
    print(f"Matching sampled token IDs: {token_matches}/{len(results)}")
    print(f"Exact decoded text matches: {text_matches}/{count} requests")


if __name__ == "__main__":
    main()
