---
title: "Datawhale Agentic RL Task04｜General OPD 原理与代码解读"
date: 2026-11-25T21:30:00+08:00
summary: "从单步试跑理解教师打分和目标对齐。"
tags: ["强化学习", "知识蒸馏", "on-policy distillation", "PyTRIO", "SwanLab", "学习笔记"]
categories: ["学习笔记"]
series: ["Agentic RL Lab"]
series_order: 4
ShowPostNavLinks: false
math: true
ShowToc: true
---

DeepMath 的脚本只读取题目。我想弄清楚，没有标准答案，一条回答怎么产生训练信号？

## 学生写回答，老师怎样逐 token 打分？

![一次 OPD 迭代：学生采样，老师在同一批 token 上打分，学生被拉过去](/images/agentic-rl/opd-loop.png)

学生在自己会走的路上，被老师逐 token 纠正。核心就两行：

```python
reverse_kl = np.asarray(student_lps) - np.asarray(teacher_lps)
advantages = -args.kl_penalty_coef * reverse_kl
```

$$r_t^{\mathrm{KL}} = \log \pi_\theta(y_t \mid x, y_{\lt t}) - \log \pi_T(y_t \mid x, y_{\lt t}),\qquad A_t = -\beta\, r_t^{\mathrm{KL}}$$

取 $\beta=1$。学生给某 token 0.2、老师给 0.4，则 $r_t=\ln 0.2-\ln 0.4\approx-0.693$，$A_t=+0.693$，正优势把这个 token 的概率往上推。**信号是逐 token 的，不是整条回答一个数。**

老师这一步不生成新答案，只是把学生写出来的 token 重新打一遍分：

```python
all_logprobs = teacher_client.compute_logprobs(trio.ModelInput.from_ints(prompt_ids + completion_ids)).result()
teacher_lps = all_logprobs[len(prompt_ids):]
```

一次传入整段序列，因果模型只能看到前文，所以切掉题面之后第一个数恰好对应学生生成的第一个 token——**老师评价的是学生实际走到的位置，哪怕学生前面已经算错了**。前提是 student 和 teacher 共享兼容的 tokenizer，因为同一组 token ID 要同时喂给两者。

### 为什么单枚 token 的 Reverse KL 可以是负数？

我在这里容易把两个量混在一起。固定前缀后，代码只取学生刚抽中的那个 token，计算学生与老师对它的对数概率差。上例中老师更偏好这个 token，所以差值为负。把词表里所有可能的下一枚 token 都考虑进来，按学生分布加权求和，才得到这个前缀上的 KL 散度，理论上大于等于零。日志用采样结果估计这个期望，因此读数还受本批题目和生成内容影响。

代码里还有两次容易混淆的比较。**旧学生和老师**对同一枚 token 的打分决定优势的正负。**当前学生和旧学生**的概率比则出现在更新目标里。刚采完样时两版学生参数相同，比值为 1，但分子仍随可训练参数变化，非零优势依然能产生梯度。

## 最后一个 token 在哪里参加训练？

| | 1 | 2 | 3 | 4 |
|---|---|---|---|---|
| input | P1 | P2 | P3 | Y1 |
| target | 0 | 0 | Y1 | Y2 |
| advantage | 0 | 0 | A1 | A2 |

最后一个题目 token P3 预测 Y1，Y1 预测 Y2。输入端切掉 Y2，目标端仍保留 Y2。旧学生的 logprob 还会用第二次：当前学生与旧学生的概率比乘上固定的优势值，再通过 forward_backward 和 optim_step 更新 LoRA。

## 单步试跑与心得

~~~text
step 000/1 | datums 1 | completion tokens mean 128.0 | tokens/s 9.4 | reverse_kl 0.1947 | time 13.55s
Saved weights: trio://run_gv45lfc63oxt/sampler_weights/opd-deepmath-qwen35-4b-sync
# all done
~~~

我原以为老师要先解一遍题，再和学生对答案。读到切片才发现，老师始终站在学生已经写到的位置上。即使前一步算错，下一枚 token 依然能得到反馈。这也解释了为什么只采一条回答就可以更新，以及为什么题面必须传给老师，训练时却要把对应的优势置零。

[Task05](/zh/posts/general-opd-training/)

## 参考资料

- [Datawhale · General OPD 实验教程](https://datawhalechina.github.io/agentic-rl-lab/experiments/general-opd/)
- [同步训练脚本](https://github.com/datawhalechina/agentic-rl-lab/blob/main/experiments/general-opd/01-demo-sync.py) · [异步训练脚本](https://github.com/datawhalechina/agentic-rl-lab/blob/main/experiments/general-opd/02-demo-async.py)
- [Generalized Knowledge Distillation](https://arxiv.org/abs/2306.13649)
- [MiniLLM: Knowledge Distillation of Large Language Models](https://arxiv.org/abs/2306.08543)
- [DeepMath-103K 数据集](https://modelscope.cn/datasets/AI-ModelScope/DeepMath-103K)
