---
title: "Datawhale Agentic RL Task04 | How General OPD scores a sampled token"
date: 2026-11-25T21:30:00+08:00
summary: "Teacher scoring and shifted targets in a single update."
tags: ["reinforcement-learning", "knowledge-distillation", "on-policy-distillation", "PyTRIO", "SwanLab", "study-notes"]
categories: ["Study Notes"]
series: ["Agentic RL Lab"]
series_order: 4
ShowPostNavLinks: false
math: true
ShowToc: true
---

The script reads only the question. How can a single sampled answer train the student without an answer key?

## One OPD iteration

![One OPD iteration: the student writes, the teacher scores the same tokens, the student is pulled over](/images/agentic-rl/opd-loop-en.png)

The student gets corrected token by token, on the paths it actually walks. The core is two lines:

```python
reverse_kl = np.asarray(student_lps) - np.asarray(teacher_lps)
advantages = -args.kl_penalty_coef * reverse_kl
```

$$r_t^{\mathrm{KL}} = \log \pi_\theta(y_t \mid x, y_{\lt t}) - \log \pi_T(y_t \mid x, y_{\lt t}),\qquad A_t = -\beta\, r_t^{\mathrm{KL}}$$

By hand: if the student puts 0.2 on a token and the teacher puts 0.4, then $r_t=\ln 0.2-\ln 0.4\approx-0.693$ and $A_t=+0.693$, a positive advantage that pushes the token's probability up. **The signal is per token, not one number per answer.**

The teacher generates nothing new; it just re-scores the tokens the student wrote:

```python
all_logprobs = teacher_client.compute_logprobs(trio.ModelInput.from_ints(prompt_ids + completion_ids)).result()
teacher_lps = all_logprobs[len(prompt_ids):]
```

The whole sequence goes in at once, and a causal model only sees the text before it, so after slicing off the prompt the teacher's first number corresponds to the student's first generated token — **the teacher judges the position the student actually reached, even when the student already went wrong earlier**. The student and the teacher must share a compatible tokenizer, since the same token IDs go to both.

### Why can one token have a negative log ratio?

For a fixed prefix, the code reads the log ratio for the token the student actually sampled. It can be negative when the teacher assigns that token more probability. Averaging over the whole vocabulary under the student distribution gives the nonnegative reverse KL at that prefix. A logged sample estimate also depends on the questions and completions in the batch.

Two comparisons appear in the update. The sampling student and teacher determine the signed advantage. The current student and sampling student determine the importance ratio. Immediately after sampling this ratio can equal one while its numerator still has a gradient with respect to the trainable parameters.

## Where does the last token train?

| | 1 | 2 | 3 | 4 |
|---|---|---|---|---|
| input | P1 | P2 | P3 | Y1 |
| target | 0 | 0 | Y1 | Y2 |
| advantage | 0 | 0 | A1 | A2 |

P3 predicts Y1 and Y1 predicts Y2. Both answer tokens are targets. The old student probability also enters the importance ratio. PyTRIO weights this ratio by the fixed advantage, then computes gradients and updates the LoRA.

## One-step run

~~~text
step 000/1 | datums 1 | completion tokens mean 128.0 | tokens/s 9.4 | reverse_kl 0.1947 | time 13.55s
Saved weights: trio://run_gv45lfc63oxt/sampler_weights/opd-deepmath-qwen35-4b-sync
# all done
~~~

Following the slice clarified why one sample suffices. Even after a mistaken step, the teacher scores the next token at the prefix the student actually reached. The question supplies context while its own prediction positions carry zero advantage.

[Task05](/posts/general-opd-training/)

## References

- [Datawhale · General OPD tutorial](https://datawhalechina.github.io/agentic-rl-lab/experiments/general-opd/)
- [Sync training script](https://github.com/datawhalechina/agentic-rl-lab/blob/main/experiments/general-opd/01-demo-sync.py) · [async training script](https://github.com/datawhalechina/agentic-rl-lab/blob/main/experiments/general-opd/02-demo-async.py)
- [Generalized Knowledge Distillation](https://arxiv.org/abs/2306.13649)
- [MiniLLM: Knowledge Distillation of Large Language Models](https://arxiv.org/abs/2306.08543)
- [DeepMath-103K dataset](https://modelscope.cn/datasets/AI-ModelScope/DeepMath-103K)
