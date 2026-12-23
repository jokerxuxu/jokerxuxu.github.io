---
title: "MicroDuck 03｜换一双脚：高跷行走的接触、课程与 PPO 续训"
date: 2026-12-22T00:00:00+08:00
summary: "把 2 cm 平台换成 2 m 高跷，61→14 的接口没变，支撑范围、惯量和末端速度全变了。读完公开的形态课程，再从 25 cm Actor 热启动 100 轮 PPO：Critic 损失和回合长度变了，但续训是否让行走更好，这次还不能下结论。"
tags: ["强化学习", "MuJoCo", "PPO", "形态课程", "高跷", "学习笔记"]
categories: ["学习笔记"]
series: ["MicroDuck 学习笔记"]
series_order: 3
ShowPostNavLinks: false
math: true
ShowToc: true
mermaid: true
---

> 本文是 Datawhale《every-embodied》MicroDuck 与 Jumper 联合组队学习中 Task 03「高跷行走」的工程笔记。教程见 [MicroDuck 高跷行走：从逐级课程学习到 2 m 仿真复现](https://github.com/datawhalechina/every-embodied/blob/main/16-专题组队学习/05-MicroDuck运动策略与任务开发专题/01-任务资料/03-MicroDuck高跷行走强化学习复现/README.md)[1]，配套 Notebook 见[这里](https://github.com/datawhalechina/every-embodied/blob/main/16-专题组队学习/05-MicroDuck运动策略与任务开发专题/03-Notebook/03_高跷行走_课程与ONNX_BPU.ipynb)[2]，课程安排见[学习指南](https://github.com/datawhalechina/every-embodied/blob/main/16-专题组队学习/08-MicroDuck与Jumper联合组队学习/学习指南.md)[3]；公开高跷策略来自 [HannesVonEssen/microduck-stilts](https://huggingface.co/HannesVonEssen/microduck-stilts)[4]。前两篇：[MicroDuck 01｜篮球平衡](/zh/posts/microduck-basketball/)、[MicroDuck 02｜拖住一只小鸭子](/zh/posts/microduck-browser-perturbation/)。本文代码固定在 `c5fcc50`[5]，25 cm / 2 m 回放与本地续训材料见文末[14]。

上一篇里，鼠标可以把正在走路的鸭子拖歪；这一篇直接把它的脚换掉。高跷装上后，控制接口仍是 61 维观测、14 维动作，但真正的支撑点成了两根杆的末端：25 cm 时落脚范围已经明显变窄，2 m 时身体的每次晃动都会被更长的力臂放大。

我原以为这个任务只是把腿画长，再换一个权重。读进去才发现难点是三件事同时变了：接触几何、质量和惯量、足端参考点。策略看不到高跷高度，只能从每一步的机身和关节反馈里感受到后果。

下面按我实际走过的链路来记：高跷怎么进入 MuJoCo，61 → 14 的接口和奖励怎样约束动作，公开课程如何从 2 cm 长到 2 m，25 cm / 2 m 策略回放看到了什么，以及我用 25 cm Actor 续训 100 轮后能确认到什么。

## 高跷不是把腿画长

给 MicroDuck 装高跷，不是把渲染模型的脚拉长，也不是把地面往下移。真正承重的几何、质量和足端参考点必须重新写进 MuJoCo 模型；否则策略看到的仍然是原来的脚底，奖励也会落在错误的位置。

代码在 [stilt_constants.py](https://github.com/Vottivott/microduck-playground/blob/c5fcc50219fef01ac9931d0079c583ccbb29b689/src/mjlab_microduck/robot/stilt_constants.py)[7] 和 [microduck_stilt_env_cfg.py](https://github.com/Vottivott/microduck-playground/blob/c5fcc50219fef01ac9931d0079c583ccbb29b689/src/mjlab_microduck/tasks/microduck_stilt_env_cfg.py)[7] 中。`make_stilt_walk_robot_cfg()` 用 `partial` 绑定高度、形状和质量，mjlab 构建场景时才调用 `spec_fn()`，生成网格并在 `MjSpec` 中加入左右高跷刚体[7][13]。

{{< mermaid >}}
flowchart TD
    A["height_cm、blend、mass_kg"] --> B["生成上下截面与 Mesh"]
    B --> C["注册左右共享网格"]
    C --> D["左右踝下添加 stilt body"]
    D --> E["承重碰撞 Geom、可视 Geom、末端 Site"]
    F["原足底碰撞 Geom"] --> G["改名 *_original_sole_disabled"]
    G --> H["退出 .*_collision 的碰撞与摩擦匹配"]
    E --> I["feet_ground_contact / foot_height_scan / foot_slip"]
{{< /mermaid >}}

### 一根高跷的截面与质量

`blend` 在两种截面之间插值：0 是宽平台，1 是接近圆形的支撑杆。上截面 `root` 与踝部连接，下截面 `tip` 朝向地面；每个截面是圆角矩形，由宽度 $W$、长度 $L$ 和圆角半径 $R$ 定义，高度 $h$ 只决定两截面之间的间距。六个尺寸都按同一个系数线性插值：

$$
f(\beta)=(1-\beta)f_0+\beta f_1,\qquad 0\leq\beta\leq1.
$$

圆角矩形的名义面积是 $A=WL-(4-\pi)R^2$。下表长度单位为 mm，面积单位为 mm²：

| blend | root 宽 × 长 | root 半径 | tip 宽 × 长 | tip 半径 | tip 名义面积 |
|---:|---:|---:|---:|---:|---:|
| 0 | 23 × 41 | 4.5 | 22 × 32 | 3.5 | 693.48 |
| 0.5 | 22.5 × 31.5 | 7.75 | 17 × 22 | 4.75 | 354.63 |
| 1 | 22 × 22 | 11 | 12 × 12 | 6 | 113.10 |

公开策略使用 `blend=0.5`：末端约为 17 mm × 22 mm、圆角半径 4.75 mm，名义面积只有 `blend=0` 时的 **51.1%**。实际仿真使用离散网格，接触点的分布还会受足端姿态、网格近似和接触求解器影响；倾斜时可能只有边缘先接地，名义面积不等于真实接触面积。

单根高跷的质量也有一个简单的审计公式：基础 12 g，每厘米增加 1 g，即 `0.012 + 0.001 × height_cm` kg。25 cm 的高跷名义质量为 37 g，200 cm 为 212 g；固定高度、只改 `blend` 时，默认质量不变[4][7]。这个公式是仿真训练的形态参数，不是打印件的实际称重结果。

从二维截面到三维网格的代码并不复杂：每个圆角默认取 8 个点，一圈 32 个点，上下两圈加两个中心点，得到 66 个顶点、128 个三角面；左右脚共享同一份网格，但各自保留独立的刚体和质量[7]。

### 旧鞋底退出碰撞，新末端接管反馈

只把高跷模型加进画面不够。原来脚底 `*_foot_collision` 的碰撞几何仍然在承重，策略就还在面对旧问题。装配代码做了两件事：把旧足底改名，退出按名称匹配的碰撞与摩擦配置；再把新的承重碰撞、零质量可视几何和末端 Site 放到左右踝下。简化后的骨架是：

```python
for side in ("left", "right"):
    old_collision = spec.geom(f"{side}_foot_collision")
    old_collision.name = f"{side}_original_sole_disabled"

    old_site = spec.site(f"{side}_foot")
    site_pos = old_site.pos.copy()
    site_quat = old_site.quat.copy()
    # ...
    stilt_body = spec.body(f"ankle_{side}").add_body(
        name=f"stilt_{side}", pos=site_pos, quat=site_quat,
    )
```

命名在这里有实际作用：机器人碰撞配置按 `.*_collision` 匹配，并为左右脚指定摩擦参数；旧鞋底改名后退出匹配，新碰撞体继续沿用 `left_foot_collision` / `right_foot_collision`。单独在 MuJoCo 里改名并不会关闭碰撞，真正起作用的是随后按名称筛选的那套配置。

新高跷刚体没有独立关节，因此与踝部刚性连接，控制接口仍然是 14 维。它包含三类对象：承重碰撞 Geom 携带质量、决定接触；视觉 Geom 质量为零、`contype` 和 `conaffinity` 都为零，只负责显示；末端 Site 放在 $(0,0,-h)$，为高度扫描和滑移计算提供参考。

| 反馈 | 读取对象 | 用途 |
|---|---|---|
| `feet_ground_contact` | 左右脚的 `*_foot_collision` 与地形 | 检测高跷与地面的接触 |
| `foot_height_scan` | 左右脚的 `*_foot` Site | 估计新末端相对地面的高度 |
| `foot_slip` | 左右脚的 `*_foot` Site 与接触信息 | 惩罚支撑期的足端滑移 |

环境的 reset 高度区间也同步抬升了 $h$，保持末端与地面的初始间隙[7]。检查模型时，我会先暂停在初始帧，确认碰撞几何、可视几何和 Site 的位置，再开始步进；如果第一帧就明显弹跳，先查初始穿透和高度单位。

需要记住的是：高跷高度没有作为独立标量输入策略。61 维观测的接口保持不变，但 25 cm 和 2 m 的权重各自对应自己的形态，张量形状相同不代表可以互换[1][4]。

## 接口没变，变的是动作的物理后果

任务注册名是 `Mjlab-Stilt-Flat-MicroDuck`。公开 Actor 的接口为：

| 项 | 约定 |
|---|---|
| 观测 | `float32 [1, 61]` |
| 动作 | `float32 [1, 14]` |
| 控制频率 | 50 Hz |
| 动作含义 | 以 HOME 关节角为中心的关节位置增量，缩放 1.0 rad |
| 默认命令 | `twist=[0.15, 0, 0]`，头部和身体命令置零 |
| 观测归一化 | 已经烘焙在 ONNX 中 |

61 维可以拆成：机体角速度 3、投影重力 3、关节位置 14、关节速度 14、上一步动作 14、速度命令 3、头部与身体姿态命令 4 + 6[1][4]。Actor 看到的是本体感觉和命令，没有相机图像，也没有高跷高度；训练时 Critic 还可以看到接触力、足端高度等额外状态，部署时只需要 Actor。

动作经过缩放和关节顺序映射后交给执行器。它描述的是关节目标，不是脚在世界坐标里的落点；高跷的长度、质量和接触面最终决定同一个动作会带来什么物理后果。这也是为什么“改了形态却继续用旧权重”很容易在第一步就失衡。

奖励关注的是控制结果，不是逐帧模仿某个步态。高跷环境沿用基础行走任务，并调整了部分权重：

| 奖励项 | 权重 | 对应行为 |
|---|---:|---|
| `upright` | 3.0 | 维持机体直立 |
| `track_linear_velocity` | 2.5 | 跟踪平面速度命令 |
| `track_angular_velocity` | 1.0 | 跟踪转向命令 |
| `air_time` | 2.0 | 鼓励摆动脚离地 |
| `foot_slip` | −0.1 − 0.1 × blend | 抑制支撑脚滑移 |
| `action_rate_l2` | 初始 −0.02 | 抑制相邻控制周期的动作突变 |

当 `blend=0.5` 时，滑移惩罚权重为 −0.15。只看速度奖励，拖脚也可能产生前向位移；加上离地时间、滑移、直立和动作变化惩罚后，策略才有动力去寻找可以反复交换支撑的动作。

以左脚支撑、右脚摆动为例，一次支撑交换包含几个可观察的环节：

| 阶段 | 物理过程 | 可验证的信号 |
|---|---|---|
| 左侧承重 | 身体向左侧转移负载，为右脚离地创造条件 | 左侧法向力增大，右侧减小 |
| 右腿摆动 | 左脚维持支撑，右脚离地向前运动 | 右脚离地高度、左脚切向速度 |
| 右脚着地 | 接触冲量改变机体运动，策略依据新观测调整关节目标 | 右脚接触力、机体角速度、投影重力 |
| 交换支撑 | 右脚逐渐承重，左脚进入下一摆动期 | 左右接触时序与前向速度 |

训练时没有逐帧指定抬脚高度或左右顺序。交替步态来自左右腿的近似对称、速度跟踪奖励、离地时间奖励，以及滑移、自碰撞和关节限制的约束。

训练由 mjlab 提供环境，rsl_rl 执行 PPO[10]。一次右脚落地可能同时改善前进速度、让支撑脚滑移并造成机体倾斜：即时奖励给出当前评价，Critic 用更完整的状态估计后续回报[11][12]。在未终止的轨迹内，先算时序差分残差，再用广义优势估计汇总：

$$
\delta_t=r_t+\gamma V_\phi(x_{t+1})-V_\phi(x_t),\qquad
\hat A_t=\sum_{l=0}^{T-t-1}(\gamma\lambda)^l\delta_{t+l}.
$$

默认 $\gamma=0.99$、$\lambda=0.95$。PPO 的裁剪目标为

$$
L^{\mathrm{CLIP}}(\theta)=\mathbb{E}_t\left[
\min\left(\rho_t\hat A_t,\,
\mathrm{clip}(\rho_t,1-\epsilon,1+\epsilon)\hat A_t\right)\right],
$$

其中 $\rho_t$ 是新旧策略对同一采样动作的概率密度比，默认 $\epsilon=0.2$。这个式子限制了策略目标继续沿有利方向更新的收益，也不保证训练后的概率比仍落在裁剪区间内。对高跷这种接触敏感的任务，一次落脚之后的几步反馈同样重要：落地后一度前进较快、但随后失衡的轨迹，后续残差会压低那次动作的优势。

{{< mermaid >}}
flowchart TD
    S["状态与命令"] --> O["61 维观测"]
    O --> A["Actor"]
    A --> Q["14 维动作"]
    Q --> E["执行器 + 接触动力学"]
    E --> S
    E --> R["奖励与终止"]
    R --> P["PPO 更新"]
    C["Critic（训练时的额外状态）"] --> P
    P --> A
{{< /mermaid >}}

## 课程：先学会走，再长高

如果直接从 2 m、`blend=0.5` 开始随机探索，很多回合会在完成一次支撑交换之前就结束。每步仍有姿态和速度奖励，但可用于学习连续步态的样本很少。公开训练先在 2 cm 的平台上把 `blend` 从 0 收到 0.25，再收到公开策略使用的 0.5；支撑形状确定后，才逐级增加高跷高度，并始终加载上一阶段选出的 checkpoint[6]。

公开训练记录里的前几个节点是：400 轮时 2 cm、`blend=0`；500 轮时 `blend=0.25`；600 轮时 `blend=0.5`，对应约 17 mm × 22 mm 的末端；之后 2,000 轮在 5 cm 上巩固步态，再以 2.5 cm 的小步长往上加。最终发布的高度与迭代编号是[4][6]：

| 高度 | 迭代编号 |
|---:|---:|
| 10 cm | 2,200 |
| 15 cm | 2,400 |
| 20 cm | 2,600 |
| 25 cm | 2,800 |
| 50 cm | 3,400 |
| 1.0 m | 4,000 |
| 1.4 m | 4,300 |
| 2.0 m | 6,500 |

公开模型卡还特别说明：3.0 m 的片段是未改动的 2.0 m 策略做 zero-shot 测试时的失败，并不存在一个单独训练好的 3 m 策略。50 cm 到 2.0 m 的这些变体也是极端的控制器研究结果，不是整体打印的硬件建议[4]。

同一任务还定义了另一条阶段内的奖励调度：动作变化惩罚权重在 0、1,000、2,500、4,000 轮依次为 −0.02、−0.05、−0.10、−0.20。它和“2 cm → 2 m”的形态课程不是同一回事：前者改变一次训练里对动作变化的容忍度，后者改变物理形态。单次训练命令的默认 4,000 轮上限，也不等于累计到 6,500 轮的课程链；执行一次默认训练不会自动完成 2 m 课程[4][6]。

还有一件事决定了“续训”到底在续什么。公开的 `checkpoint.pt` 保存了与发布 ONNX 精确对应的 Actor 和观测归一化，但原始高跷训练的 Critic 和优化器快照没有保留[4][6]：

| 内容 | 公开 checkpoint 的状态 | 对实验的影响 |
|---|---|---|
| Actor 与观测归一化 | 与发布 ONNX 的权重和归一化参数对应 | 可以复现已发布的控制策略 |
| Critic | 形状兼容、但新建 | 需要重新拟合回报 |
| 优化器 | 历史矩估计已清空 | 后续更新路径与原始训练不同 |
| 学习率与探索标准差 | 重建默认值分别为 $10^{-5}$ 和 0.1 | 影响续训初期的更新和探索幅度 |
| 迭代号与课程计数 | 按发布阶段设置 | 保留课程所在阶段的信息 |

所以公开资料把它称为 **actor-exact warm start**，而不是从原始 PPO 状态逐位续跑[4][6]。本文后面做的也是“先回放公开策略，再从公开 Actor 热启动续训”，不是从零重跑一条 2 m 课程。

## 公开策略回放：25 cm 与 2 m

我先把代码固定在教程给出的 `c5fcc50`，避免上游后续提交改变任务配置[5]；环境与权重下载分别用 uv 和 Hugging Face Hub CLI 完成[15]。这一讲不要和第一讲的 `93a94d4` 混用，高跷任务应按教程版本重新检出。

```bash
git clone https://github.com/Vottivott/microduck-playground.git
cd microduck-playground
git checkout c5fcc50219fef01ac9931d0079c583ccbb29b689
uv sync
mkdir -p policies/stilts artifacts

uv run hf download HannesVonEssen/microduck-stilts \
  25cm/policy.onnx 25cm/checkpoint.pt 25cm/manifest.json config.json \
  --local-dir policies/stilts
```

在下载权重前，我先用 `list-envs` 和仓库测试确认任务注册、训练入口与 ONNX 合约可用：

```bash
uv run list-envs | grep Stilt
uv run --with pytest pytest tests/test_stilt_cfg.py tests/test_train_cli.py tests/test_onnx_policy_contract.py -q
```

这些检查只能说明配置能编译、策略接口能加载，不能说明 PPO 已经收敛。ONNX 的零输入烟测也一样：确认输入输出形状是 `[1, 61] → [1, 14]`、输出是有限值；零输入并不代表真实的站立姿态。

25 cm 的回放命令如下。`export.py` 加载下载的 PyTorch 权重，在匹配高度的仿真形态中运行单环境，并顺带导出一份 ONNX：

```bash
export MICRODUCK_STILT_HEIGHT_CM=25
export MICRODUCK_STILT_BLEND=0.5

uv run python scripts/export.py Mjlab-Stilt-Flat-MicroDuck \
  --checkpoint-file policies/stilts/25cm/checkpoint.pt \
  --device cpu --num-envs 1 \
  --video True --video-length 200 \
  --video-height 720 --video-width 1280 \
  --viewer auto --running-speed 0.15 \
  --onnx-file artifacts/stilts_25cm.onnx
```

200 个控制步按 50 Hz 对应 4 s。25 cm 片段适合看高跷交替支撑、头部俯仰和末端接触；下面的视频就是这次本地回放：

<video controls playsinline preload="metadata" width="720" style="max-width:100%;height:auto" src="/images/microduck/stilt/stilts-25cm.mp4"></video>

*视频 1　公开 25 cm 策略 · 200 步 / 4 s，1280 × 720，50 FPS* · [打开 MP4](/images/microduck/stilt/stilts-25cm.mp4)

2 m 版本保持末端形状不变，把高度、权重和录制长度一起换掉：

```bash
export MICRODUCK_STILT_HEIGHT_CM=200
export MICRODUCK_STILT_BLEND=0.5

uv run hf download HannesVonEssen/microduck-stilts \
  200cm/policy.onnx 200cm/checkpoint.pt 200cm/manifest.json \
  --local-dir policies/stilts

uv run python scripts/export.py Mjlab-Stilt-Flat-MicroDuck \
  --checkpoint-file policies/stilts/200cm/checkpoint.pt \
  --device cpu --num-envs 1 \
  --video True --video-length 500 \
  --video-height 720 --video-width 1280 \
  --viewer auto --running-speed 0.15 \
  --onnx-file artifacts/stilts_200cm.onnx
```

500 步对应 10 s。高度增加后摄像机会拉远，鸭子本体在画面里会变小；25 cm 片段适合看腿部细节，2 m 片段适合看整体姿态：

<video controls playsinline preload="metadata" width="720" style="max-width:100%;height:auto" src="/images/microduck/stilt/stilts-200cm.mp4"></video>

*视频 2　公开 2 m 策略 · 500 步 / 10 s，1280 × 720，50 FPS* · [打开 MP4](/images/microduck/stilt/stilts-200cm.mp4)

两段视频里都能看到高跷分开、靠拢和交替支撑；我抽查起始、中间和末尾画面时没有看到机器人跌倒[14]。但这两次回放同时换了高跷高度和策略权重，录像时长也不同，所以它们只能说明“各自形态下能迈步”，不能直接比较稳定性，也不能判断策略能否跨高度泛化。

## 25 cm Actor 的 100 轮 warm start

在正式续训前，我先在 2 cm、`blend=0` 的形态上做了一次很小的 CPU 测试：4 个环境各采样 24 步，共 96 条 transition，日志出现有限的 value loss 和 surrogate loss，保存了 `model_0.pt`；随后从该文件恢复两轮，索引从 0 到 1，生成了 `model_1.pt`。它验证的是环境编译、采样、更新、保存和加载链路，不是步态。

正式实验固定 25 cm、`blend=0.5`，把公开的 `checkpoint.pt` 放进 rsl_rl 的运行目录，作为 `model_2800.pt`。用 256 个并行环境、100 轮 PPO、学习率 $10^{-5}$、每 25 轮保存一次，种子 42：

```bash
mkdir -p logs/rsl_rl/stilt_locomotion/release-25cm
cp policies/stilts/25cm/checkpoint.pt \
  logs/rsl_rl/stilt_locomotion/release-25cm/model_2800.pt

unset MICRODUCK_STILT_MASS_KG
export MICRODUCK_STILT_HEIGHT_CM=25
export MICRODUCK_STILT_BLEND=0.5

uv run train Mjlab-Stilt-Flat-MicroDuck \
  --gpu-ids '[0]' --env.scene.num-envs 256 \
  --agent.resume True \
  --agent.load-run release-25cm \
  --agent.load-checkpoint model_2800.pt \
  --agent.max-iterations 100 --agent.save-interval 25 \
  --agent.algorithm.learning-rate 1e-5 \
  --agent.logger tensorboard --agent.run-name warm25 --agent.seed 42
```

本地运行目录是 `logs/rsl_rl/stilt_locomotion/2026-12-22_01-43-05_warm25`。256 个环境 × 每环境 24 步 × 100 轮，共采集 614,400 条转移；迭代编号从 2800 到 2899，最终权重是 `model_2899.pt`。训练日志没有随博客公开，下面保留 TensorBoard 指标图和足端接触数据。

![warm25 续训期间的价值损失与平均回合长度](/images/microduck/stilt/warm25-metrics.png)

*图 1　续训期间的 `Loss/value` 与平均回合长度；虚线对应迭代 2809。前、后 10 轮分别取 2800–2809 和 2890–2899 的标量算术平均值。*

| 指标 | 前 10 轮均值 | 第 2809 轮 | 后 10 轮均值 | 第 2899 轮 |
|---|---:|---:|---:|---:|
| 价值损失 `Loss/value` | 1.1442 | 0.9672 | 0.0446 | 0.0340 |
| 平均回合长度（步） | 70.02 | 144.24 | 500.00 | 500.00 |
| 平均回合回报 | 10.44 | 21.65 | 72.10 | 71.62 |
| 平均腾空时间（s） | 0.1208 | 0.1231 | 0.1411 | 0.1448 |
| 平均滑移速度（m/s） | 0.0249 | 0.0245 | 0.0276 | 0.0265 |

这张表最容易被读成“策略明显变好了”，但它至少受三个因素影响：

- **Critic 是新建的。** 价值损失从 1.14 降到 0.04，说明它对新回报目标的拟合变好，不能直接等价于 Actor 的控制能力提高。
- **初始回合进度是随机的。** 训练入口启用了 `init_at_random_ep_len=True`，各环境从随机的回合进度开始计时，第一批回合的剩余步数本来就短；前期回合长度和回报的增长有一部分来自这个设置。
- **末段滑移速度略高。** 0.0249 → 0.0276 m/s 的上升需要单独检查足端运动，不能因为其他指标变好就忽略。

终止统计也容易误读。100 轮里 `fell_over`、`out_of_terrain_bounds` 和 `nan_state` 均为 0，记录到的终止全部来自 `time_out`，异常终止占比为 0%。末轮 `time_out=1.125` 是 mjlab 在重置时统计的环境计数均值，不是 112.5%。末段回合长度达到 500 步，也就是 500 × 0.02 s = 10 s 的回合上限。

为了确认接触对象真的换到了高跷末端，我用 `model_2899.pt` 在 25 cm、`blend=0.5`、0.15 m/s 下补录了 4 s，每个控制步读取一次 `feet_ground_contact` 传感器，共 200 个样本，期间没有回合重置[14]：

<video controls playsinline preload="metadata" width="720" style="max-width:100%;height:auto" src="/images/microduck/stilt/warm25-2899.mp4"></video>

*视频 3　续训后的 `model_2899` · 25 cm / 4 s，1280 × 720，50 FPS* · [打开 MP4](/images/microduck/stilt/warm25-2899.mp4) · [下载逐步接触数据](/files/microduck/stilt/warm25-contact.csv)

![左右高跷与地面的接触合力模长](/images/microduck/stilt/warm25-contact-force.png)

*图 2　续训后 200 个控制步的左右足端接触合力模长。`found > 0` 判定接触；仅左足接触 98 步，仅右足接触 89 步，双足同时接触 11 步，双足均未检测到接触 2 步。*

两侧合力的峰值交替出现，与视频里的迈步过程一致。图中的力是合力模长，包含切向分量；`found > 0` 只表示检测到接触，接触点数量也不能直接代表承重大小。至少可以确认：接触传感器没有继续追踪已禁用的旧鞋底，续训后的策略在 25 cm 形态下仍然保持着交替支撑。

但这还不能回答“续训是否提高了速度跟踪精度或降低了滑移”。公开权重和续训权重没有在同一组随机初态下做配对测试；要比较，应固定形态、速度指令和随机种子集合，分别加载 `model_2800.pt` 与 `model_2899.pt`，逐回合计算前向速度均方根误差 $e_v=\sqrt{\frac{1}{N}\sum_{t=1}^N(v_{x,t}-0.15)^2}$，同时报告异常终止回合占比和接触期滑移速度。

## 这次实验能说到哪一步

- **2 m 是极端仿真结果。** 公开模型卡明确把这些策略标为 simulation-only；50 cm 到 2 m 的高跷文件是参考几何，不是可以直接整体打印、装上真机的建议[4][8]。
- **不同高度不是同一个策略。** Actor 的 61 维观测里没有高度参数；25 cm 和 2 m 是分别发布的权重。它们的张量形状相同，但不能互换形态使用。
- **两次回放不是对照实验。** 25 cm 和 2 m 的回放同时改变了高度和策略权重，而且录像时长不同，因此不能据此比较稳定性或跨高度泛化。
- **续训不是原始 PPO 状态的恢复。** 公开 checkpoint 的 Critic 和优化器是重建的；本次 warm start 的曲线可以说明训练流程和接触对象正常，但没有证明续训后的策略在速度跟踪或滑移指标上更好。
- **没有跑完整的 2 m 课程。** 我做的是 25 cm 的 100 轮 warm start；从 2 cm 逐级到 2 m 的完整重现需要按公开训练记录运行更多阶段，模型卡也没有给出一条自动晋级阈值。
- **没有做硬件与 BPU 验证。** 视频来自仿真；Notebook 里的 RDK X5 / BPU 闭环是另一条链路，本文没有执行[2]。把 2 m 高跷直接打印、安装到真实 MicroDuck 上的载荷、扭矩和跌倒保护都需要重新验证。

这次真正学到的，是“接口相同”不等于“问题相同”。61 → 14 的契约让策略可以复用代码，但接触点、质量和力臂一变，同一个动作的意义就变了。形态课程解决的是如何把已有策略安全地送到新形态上，而不是教它记住一个高度。

## 放回 MicroDuck 系列

| 任务 | 策略与环境的交互 | 主要控制问题 |
|---|---|---|
| 01 篮球平衡 | 本体感觉 + 自由滚动球面的接触反馈 | 支撑面在动时如何恢复平衡 |
| 02 浏览器扰动 | 本体感觉 + 速度指令 + 鼠标外力 | 外力进入 MuJoCo 后策略如何闭环响应 |
| 03 高跷行走 | 本体感觉 + 速度指令，但接触几何、质量和惯量被重新编译 | 形态改变后如何迁移步态 |

高跷任务保留了 61 → 14 的控制接口，却没有改变 Actor 的输入维度。它把问题推到了更前面：先问清楚机器人站在什么上面，再问策略能看到什么、动作能改变什么、奖励在鼓励什么。再往后接入足球任务时，还需要视觉和规划模块生成运动目标，不能靠一个高跷策略直接补上。

## 附录｜从训练命令到 PPO 源码

想顺着代码读，可以从命令入口一直追到 PPO 更新：

| 阅读顺序 | 文件与入口 | 重点 |
|---|---|---|
| 1 | [pyproject.toml](https://github.com/Vottivott/microduck-playground/blob/c5fcc50219fef01ac9931d0079c583ccbb29b689/pyproject.toml) → [train_cli.py](https://github.com/Vottivott/microduck-playground/blob/c5fcc50219fef01ac9931d0079c583ccbb29b689/src/mjlab_microduck/train_cli.py) | 本地 `train` 命令转交给 `mjlab.scripts.train.main` |
| 2 | [tasks/__init__.py](https://github.com/Vottivott/microduck-playground/blob/c5fcc50219fef01ac9931d0079c583ccbb29b689/src/mjlab_microduck/tasks/__init__.py) | 按任务名找到训练环境、回放环境和 Runner |
| 3 | [microduck_stilt_env_cfg.py](https://github.com/Vottivott/microduck-playground/blob/c5fcc50219fef01ac9931d0079c583ccbb29b689/src/mjlab_microduck/tasks/microduck_stilt_env_cfg.py) | 读取形态参数，调整奖励和命令 |
| 4 | [microduck_velocity_env_cfg.py](https://github.com/Vottivott/microduck-playground/blob/c5fcc50219fef01ac9931d0079c583ccbb29b689/src/mjlab_microduck/tasks/microduck_velocity_env_cfg.py) | 查 `MicroduckRlCfg`、网络、观测归一化和 PPO 超参数 |
| 5 | [mjlab](https://github.com/mujocolab/mjlab) → [RSL-RL](https://github.com/leggedrobotics/rsl_rl) | 创建环境、加载权重、执行 `learn()` |
| 6 | [rsl_rl/algorithms/ppo.py](https://github.com/leggedrobotics/rsl_rl/blob/main/rsl_rl/algorithms/ppo.py) | 对照 `compute_returns()` 和 `update()` |

一轮训练的骨架可以简化成：

```python
start_it = self.current_learning_iteration
for it in range(start_it, start_it + num_learning_iterations):
    with torch.inference_mode():
        for _ in range(self.cfg["num_steps_per_env"]):
            actions = self.alg.act(obs)
            obs, rewards, dones, extras = self.env.step(
                actions.to(self.env.device)
            )
            self.alg.process_env_step(obs, rewards, dones, extras)
        self.alg.compute_returns(obs)
    loss_dict = self.alg.update()
```

本地默认每个环境采集 24 步，一批轨迹分成 4 个小批次，重复优化 5 轮。以 64 个环境为例，一轮采集 `64 × 24 = 1536` 条转移，每个小批次在数据增强前包含 384 条，通常执行 `4 × 5 = 20` 次优化器更新；每个环境只经历 0.48 s，轨迹可以跨训练轮次延续[7][10]。所以“一轮”不是让策略完整走完一个 10 s 回合。

## 素材与许可

MicroDuck Playground 的代码按 [Apache-2.0](https://github.com/Vottivott/microduck-playground/blob/c5fcc50219fef01ac9931d0079c583ccbb29b689/LICENSE) 发布；高跷硬件文件（STL 等）按 [LICENSE-HARDWARE](https://github.com/Vottivott/microduck-playground/blob/c5fcc50219fef01ac9931d0079c583ccbb29b689/LICENSE-HARDWARE) 声明为 CC BY-NC-SA 4.0；Hugging Face 上的高跷策略模型卡声明为 Apache-2.0[4][5][8]。

MicroDuck 本体的 3D 模型来自 Pollen Robotics，使用和再分发时请保留署名，并遵循其 CC BY-NC-SA 说明[9]。本文的 25 cm / 2 m / warm25 视频由本地 MuJoCo 重新渲染，不是官方硬件演示；截图与视频引用时请标注来源与许可。2 m 及其以上的高跷几何只用于仿真研究，不应直接视为可打印、可承载的硬件方案[4][8]。

## 参考资料

以下链接按 2026-12-22 的上游版本核对；`microduck-playground` 在本文固定为 `c5fcc50`，主分支之后可能变化。

1. Datawhale. [MicroDuck 高跷行走：从逐级课程学习到 2 m 仿真复现](https://github.com/datawhalechina/every-embodied/blob/main/16-专题组队学习/05-MicroDuck运动策略与任务开发专题/01-任务资料/03-MicroDuck高跷行走强化学习复现/README.md)。*every-embodied* Task 03 教程。
2. Datawhale. [03_高跷行走_课程与ONNX_BPU.ipynb](https://github.com/datawhalechina/every-embodied/blob/main/16-专题组队学习/05-MicroDuck运动策略与任务开发专题/03-Notebook/03_高跷行走_课程与ONNX_BPU.ipynb)。Task 03 配套 Notebook。
3. Datawhale. [MicroDuck 与 Jumper 联合组队学习指南](https://github.com/datawhalechina/every-embodied/blob/main/16-专题组队学习/08-MicroDuck与Jumper联合组队学习/学习指南.md)。课程安排与任务说明。
4. HannesVonEssen. [microduck-stilts](https://huggingface.co/HannesVonEssen/microduck-stilts)。Hugging Face 模型集合，Apache-2.0；含 10 cm 到 2 m 的 8 个策略、checkpoint、manifest 与说明。
5. Vottivott. [microduck-playground @ `c5fcc50`](https://github.com/Vottivott/microduck-playground/tree/c5fcc50219fef01ac9931d0079c583ccbb29b689)。本文固定的源码版本，Apache-2.0。
6. Vottivott. [Stilt training and continuation](https://github.com/Vottivott/microduck-playground/blob/c5fcc50219fef01ac9931d0079c583ccbb29b689/experiments/stilts/TRAINING.md)。形态课程、发布里程碑与 checkpoint 状态说明。
7. Vottivott. 高跷相关实现：[stilt_constants.py](https://github.com/Vottivott/microduck-playground/blob/c5fcc50219fef01ac9931d0079c583ccbb29b689/src/mjlab_microduck/robot/stilt_constants.py)、[microduck_stilt_env_cfg.py](https://github.com/Vottivott/microduck-playground/blob/c5fcc50219fef01ac9931d0079c583ccbb29b689/src/mjlab_microduck/tasks/microduck_stilt_env_cfg.py)、[microduck_velocity_env_cfg.py](https://github.com/Vottivott/microduck-playground/blob/c5fcc50219fef01ac9931d0079c583ccbb29b689/src/mjlab_microduck/tasks/microduck_velocity_env_cfg.py)、[reconstruct_stilt_continuation.py](https://github.com/Vottivott/microduck-playground/blob/c5fcc50219fef01ac9931d0079c583ccbb29b689/scripts/reconstruct_stilt_continuation.py)、[export.py](https://github.com/Vottivott/microduck-playground/blob/c5fcc50219fef01ac9931d0079c583ccbb29b689/scripts/export.py)、[train_cli.py](https://github.com/Vottivott/microduck-playground/blob/c5fcc50219fef01ac9931d0079c583ccbb29b689/src/mjlab_microduck/train_cli.py)、[tasks/__init__.py](https://github.com/Vottivott/microduck-playground/blob/c5fcc50219fef01ac9931d0079c583ccbb29b689/src/mjlab_microduck/tasks/__init__.py) 与 [pyproject.toml](https://github.com/Vottivott/microduck-playground/blob/c5fcc50219fef01ac9931d0079c583ccbb29b689/pyproject.toml)。
8. Vottivott. [高跷硬件说明](https://github.com/Vottivott/microduck-playground/blob/c5fcc50219fef01ac9931d0079c583ccbb29b689/hardware/stilts/README.md) 与 [LICENSE-HARDWARE](https://github.com/Vottivott/microduck-playground/blob/c5fcc50219fef01ac9931d0079c583ccbb29b689/LICENSE-HARDWARE)。硬件参考几何与 CC BY-NC-SA 4.0 许可。
9. Pollen Robotics. [MicroDuck](https://github.com/pollen-robotics/microduck) 与 [microduck_rl](https://github.com/pollen-robotics/microduck_rl)。机器人与训练环境；代码与模型/硬件设计文件的许可说明见 [microduck_rl 的 License](https://github.com/pollen-robotics/microduck_rl#license)。
10. [mjlab](https://github.com/mujocolab/mjlab) 与 [RSL-RL](https://github.com/leggedrobotics/rsl_rl)。训练环境与 PPO 实现。
11. Schulman, J., Wolski, F., Dhariwal, P., Radford, A., & Klimov, O. [Proximal Policy Optimization Algorithms](https://arxiv.org/abs/1707.06347). 2017.
12. Schulman, J., Moritz, P., Levine, S., Jordan, M., & Abbeel, P. [High-Dimensional Continuous Control Using Generalized Advantage Estimation](https://arxiv.org/abs/1506.02438). 2016.
13. [MuJoCo](https://github.com/google-deepmind/mujoco)、[MuJoCo Warp](https://github.com/google-deepmind/mujoco_warp) 与 [MuJoCo 文档](https://mujoco.readthedocs.io/en/stable/)。物理引擎、`MjSpec` 与接触计算。
14. 本文实验材料：[25 cm 回放](/images/microduck/stilt/stilts-25cm.mp4)、[2 m 回放](/images/microduck/stilt/stilts-200cm.mp4)、[warm25 回放](/images/microduck/stilt/warm25-2899.mp4)、[续训指标图](/images/microduck/stilt/warm25-metrics.png)、[接触合力图](/images/microduck/stilt/warm25-contact-force.png) 与[逐步接触数据](/files/microduck/stilt/warm25-contact.csv)。均为本次本地实验材料。
15. [uv](https://docs.astral.sh/uv/)、[Hugging Face Hub CLI](https://huggingface.co/docs/huggingface_hub/guides/cli) 与 [TensorBoard](https://www.tensorflow.org/tensorboard)。环境、权重下载与日志工具。
