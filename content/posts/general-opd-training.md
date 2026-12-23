---
title: "Datawhale Agentic RL Task05 | Ten DeepMath updates compared with Vision-GRPO"
date: 2026-11-27T21:30:00+08:00
summary: "What KL and the length cap show across 160 completions."
tags: ["reinforcement-learning", "knowledge-distillation", "on-policy-distillation", "PyTRIO", "SwanLab", "study-notes"]
categories: ["Study Notes"]
series: ["Agentic RL Lab"]
series_order: 5
ShowPostNavLinks: false
math: true
ShowToc: true
---

Vision-GRPO used reward differences among answers to one question. Equal group rewards removed that relative signal. Here Qwen3.8-27B scored each token sampled by Qwen3.5-4B. Four samples yield more trajectories, while even one permits an update. The comparison concerns feedback, since the tasks differ.

[Task04](/posts/general-opd/) · [SwanLab](https://swanlab.cn/@jokerxuxu/agentic-rl-lab-opd/runs/b9myg8ou)

## What exactly was run

| Item | Value |
|---|---|
| Data | DeepMath-103K, first parquet shard, shuffled with seed=42, first 100 problems, **`question` field only** |
| student | `Qwen3.5-4B` + rank-32 LoRA, lr $4\times10^{-5}$; teacher `Qwen3.8-27B` (frozen) |
| Sampling | `temperature=1.0`, `max_tokens=512`, `enable_thinking=false`, $\beta=1.0$ |
| Scale | 10 steps x 4 problems x 4 answers = 160 answers |


## What changes when we sample four answers per question?

Suppose all four answers are wrong and earn the same format score. Subtracting the group mean in Vision-GRPO gives four zero advantages. In OPD each sampled token can still receive a signed signal, even if every trajectory ends with the same wrong answer.

| Question | Vision-GRPO | General OPD |
|---|---|---|
| What supplies feedback? | A scoring rule applied to GeoQA answers | A frozen teacher scoring DeepMath completions |
| Where is credit assigned? | A completion receives an advantage relative to its group | Each sampled token receives an advantage at its own prefix |
| Why sample several answers? | Differences in reward allow within-question comparisons | More trajectories expose the teacher to more student prefixes |

A teacher can favor a plausible continuation of an incorrect derivation. Measuring mathematical accuracy therefore requires a separate evaluation. [Vision-GRPO experiment](/posts/vision-grpo/)

## Reading the ten updates

| Step | Reverse KL | Loss mean | Seconds |
|---|---|---|---|
| 1 | 0.1508 | 0.1336 | 44.55 |
| 2 | 0.1503 | 0.1193 | 45.74 |
| 3 | 0.1086 | 0.0943 | 39.55 |
| 4 | 0.1036 | 0.0888 | 100.15 |
| 5 | 0.1311 | 0.1024 | 40.03 |
| 6 | 0.1388 | 0.1194 | 43.52 |
| 7 | 0.1218 | 0.1014 | 38.5 |
| 8 | 0.1080 | 0.0923 | 38.51 |
| 9 | 0.1276 | 0.1021 | 40.75 |
| 10 | 0.1233 | 0.1066 | 44.44 |

![Reverse KL](/images/agentic-rl/opd-reverse-kl-en.png)

KL started at 0.1508 and ended at 0.1233. Step four had the lowest KL and took the longest at 100.15 seconds. Changing batches complicate convergence claims. All 160 completions reached the 512-token cap, giving 81,920 generated tokens and 8,192 completion targets per batch. Length alone cannot tell us whether a final answer appeared. Accuracy and answer extraction need a matched evaluation on held-out questions.

## Reproducing it

Reading the raw metrics beats scraping the SwanLab web page (the `.swanlab` file is a record stream, and swanlab's own reader gives back every scalar of every step):

```python
from swanlab.sdk.internal.core_python.store import DataStoreReader
from swanlab.proto.swanlab.record.v1 import record_pb2

reader = DataStoreReader()
reader.open("swanlog/run-20261125_174153-b9myg8ou/run-b9myg8ou.swanlab")
for blob in reader:
    rec = record_pb2.Record(); rec.ParseFromString(blob)
    if rec.HasField("scalar"):
        print(rec.scalar.key, rec.scalar.step, rec.scalar.value.number)
```

```bash
uv run python experiments/general-opd/01-demo-sync.py \
  --teacher-base-model Qwen/Qwen3.8-27B \
  --steps 10 --batch-size 4 --group-size 4 \
  --max-tokens 512 --sample-size 100 --swanlab-mode online
```

The snag I hit: the first run already printed `Loaded 20 DeepMath prompts` and then failed with `model_not_found` while creating the teacher client. I had written `Qwen3.6-27B` from older docs, but the account only exposes `Qwen3.8-27B`. This one line lists the models available to the current account:

```bash
uv run python -c 'import pytrio; print(*pytrio.ServiceClient().get_supported_models(), sep="\n")'
```

## References

- [Datawhale · General OPD tutorial](https://datawhalechina.github.io/agentic-rl-lab/experiments/general-opd/)
- [Sync training script](https://github.com/datawhalechina/agentic-rl-lab/blob/main/experiments/general-opd/01-demo-sync.py) · [async training script](https://github.com/datawhalechina/agentic-rl-lab/blob/main/experiments/general-opd/02-demo-async.py)
- [Generalized Knowledge Distillation](https://arxiv.org/abs/2306.13649)
- [MiniLLM: Knowledge Distillation of Large Language Models](https://arxiv.org/abs/2306.08543)
- [DeepMath-103K dataset](https://modelscope.cn/datasets/AI-ModelScope/DeepMath-103K)
