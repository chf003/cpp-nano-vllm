# Qwen3 numerical validation

## 1. Run validation

Install `uv` and follow the [project setup](../README.md#how-to-run) to get
the Metal toolchain and local Qwen3-0.6B checkpoint. Run the following command
from the repository root.

```bash
./validation/run_validation.py
```

Hugging Face on CPU and C++ on Metal independently generate up to 128 new
tokens per prompt using the same weights in FP32. The script saves logits
and decoded text in `validation/outputs/` and prints the comparison.

## 2. Change the validation dataset

Edit [input/val_data.json](input/val_data.json) or pass `--input prompts.json`.
Use a nonempty JSON array of raw prompt strings. Both runners apply the chat
template automatically.

```json
[
  "What is the capital of France?",
  "计算 17 × 6 − 9，只输出最终的数字。"
]
```

## 3. Current results

The default dataset contains 20 English and Chinese prompts. Prefill predicts
the first token of each response. Cached decode predicts the remaining tokens.

| Metric | Prefill | Cached decode | Overall |
| --- | ---: | ---: | ---: |
| Maximum absolute error | 1.0872e-04 | 4.5681e-04 | 4.5681e-04 |
| Mean absolute error | 1.0742e-05 | 9.6730e-06 | 9.7059e-06 |
| RMSE | 1.3708e-05 | 1.3514e-05 | 1.3520e-05 |
| Cosine similarity | 0.9999999999953 | 0.9999999999968 | 0.9999999999967 |
| Top-1 agreement | 20/20 | 630/630 | 650/650 |
| Top-10 overlap | 100% | 100% | 100% |

The small logit differences never changed the selected token. Both runners
produced identical text for all 20 prompts. Two responses reached the
128-token limit and the other 18 ended at EOS.
