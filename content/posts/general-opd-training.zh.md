---
title: "Datawhale Agentic RL Task05｜DeepMath 上的 10 步蒸馏与 Vision-GRPO 对比"
date: 2026-11-27T21:30:00+08:00
summary: "从 160 条回答解读训练指标与长度上限。"
tags: ["强化学习", "知识蒸馏", "on-policy distillation", "PyTRIO", "SwanLab", "学习笔记"]
categories: ["学习笔记"]
series: ["Agentic RL Lab"]
series_order: 5
ShowPostNavLinks: false
math: true
ShowToc: true
---

上一次 Vision-GRPO 用同题多条回答的奖励差构造优势，同分时组内信号消失。这次用 Qwen3.8-27B 给 Qwen3.5-4B 采样出的每枚 token 打分。一题采四条回答增加了老师看到的轨迹数；单步试跑已经验证，采一条也能更新。两次实验使用不同任务，这里比较的是反馈机制。

[Task04](/zh/posts/general-opd/) · [SwanLab](https://swanlab.cn/@jokerxuxu/agentic-rl-lab-opd/runs/b9myg8ou)

## 这次跑的到底是什么

| 项 | 值 |
|---|---|
| 数据 | DeepMath-103K 第 1 个 parquet 分片，seed=42 打乱取前 100 题，**只读 `question`** |
| student | `Qwen3.5-4B` + rank 32 LoRA，lr $4\times10^{-5}$；teacher `Qwen3.8-27B`（冻结） |
| 采样 | `temperature=1.0`，`max_tokens=512`，`enable_thinking=false`，$\beta=1.0$ |
| 规模 | 10 步 × 4 题 × 4 条回答 = 160 条回答 |


## 同一道题采四次，两种算法分别学到了什么？

假设四条解法都算错，而且格式得分也相同。在之前的 Vision-GRPO 实验里，四条轨迹的奖励减去组均值后全为零，这一组就没有由奖励差产生的更新信号。在这次 OPD 实验里，即使四条解法最终写出同一个错误答案，老师仍会分别评价每条解法中实际出现的 token。

| 对比项 | Vision-GRPO | General OPD |
|---|---|---|
| 训练时用到的数据 | GeoQA 图文题和用于判分的答案 | DeepMath 题面和冻结的教师模型 |
| 优势怎么来 | 用整条回答的奖励与同题组内奖励比较 | 在学生生成的每个位置比较师生对该 token 的对数概率 |
| 多采几条有什么用 | 同题回答有奖励差时，可以比较相对好坏 | 覆盖更多推理前缀，每条回答都可以单独获得反馈 |
| 指标能回答什么 | reward 描述训练判分规则给了多少分 | Reverse KL 估计学生采到的 token 与教师偏好之间的差距 |

老师可能偏好某个写法，也可能认可错误推导的下一步。因此我把“学生更接近老师”和“学生更会做题”当作两个需要分别验证的问题。[Vision-GRPO 实验记录](/zh/posts/vision-grpo/)

## 十步日志能看出什么？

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

![Reverse KL](/images/agentic-rl/opd-reverse-kl.png)

首步 0.1508，末步 0.1233，最低值却在第 4 步。同一步也最慢，用了 100.15 秒。每批都换了题和轨迹，单看这十个点很难判断是否收敛。每步 16 条回答平均都是 512 token，等于生成上限，因此全部 160 条都用满预算，共生成 81,920 个 token。每步有 8,192 个回答目标，其中包括每条回答的最后一枚 token。长度不能告诉我最终答案是否出现。要判断数学能力是否改善，还需要在固定留出题上用相同解码参数比较训练前后的正确率与答案可提取率。

## 复现

读原始指标比看 SwanLab 网页方便（`.swanlab` 是记录流，用 swanlab 自带的 reader 就能解出每一步的每个标量）：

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

踩到的坑：第一次运行已打印 `Loaded 20 DeepMath prompts`，却在创建 teacher client 时报 `model_not_found`——我按旧文档写了 `Qwen3.6-27B`，账号里可见的是 `Qwen3.8-27B`。这一行能列出当前账号可用的模型：

```bash
uv run python -c 'import pytrio; print(*pytrio.ServiceClient().get_supported_models(), sep="\n")'
```

## 参考资料

- [Datawhale · General OPD 实验教程](https://datawhalechina.github.io/agentic-rl-lab/experiments/general-opd/)
- [同步训练脚本](https://github.com/datawhalechina/agentic-rl-lab/blob/main/experiments/general-opd/01-demo-sync.py) · [异步训练脚本](https://github.com/datawhalechina/agentic-rl-lab/blob/main/experiments/general-opd/02-demo-async.py)
- [Generalized Knowledge Distillation](https://arxiv.org/abs/2306.13649)
- [MiniLLM: Knowledge Distillation of Large Language Models](https://arxiv.org/abs/2306.08543)
- [DeepMath-103K 数据集](https://modelscope.cn/datasets/AI-ModelScope/DeepMath-103K)
