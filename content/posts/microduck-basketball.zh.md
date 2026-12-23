---
title: "MicroDuck 01｜篮球平衡：物理仿真、强化学习环境与 PPO 续训"
date: 2026-12-16
summary: "从篮球建模、61 维观测与 14 维动作，到 b11 检查点续训 500 轮并导出 ONNX：一篇把 MuJoCo、mjlab 与 PPO 串起来的工程笔记。"
tags: ["强化学习", "MuJoCo", "mjlab", "PPO", "LSTM", "ONNX", "学习笔记"]
categories: ["学习笔记"]
series: ["MicroDuck 学习笔记"]
series_order: 1
ShowPostNavLinks: false
math: true
ShowToc: true
mermaid: true
---

> 本文是 Datawhale《every-embodied》MicroDuck 与 Jumper 联合组队学习的工程笔记，课程安排见[学习指南](https://github.com/datawhalechina/every-embodied/blob/main/16-专题组队学习/08-MicroDuck与Jumper联合组队学习/学习指南.md)。课程资料、代码与模型出处见文末「参考资料」。第 3 节的权重、日志与部分本地脚本属于个人实验记录，未随博客公开；仓库链接指向公开上游的对应文件。

> **任务定义**　MicroDuck 在自由滚动的篮球上保持动态平衡，同时跟踪前向、横向和偏航速度指令。策略输入不包含篮球的位置和速度，训练阶段可利用仿真器提供的球体状态计算奖励和估计价值。

| 层次 | 核心工作 | 工程入口 |
|---|---|---|
| 1. Simulator | 机器人与球体建模、接触定义、场景装配、物理步进 | MuJoCo、MuJoCo Warp |
| 2. RL Environment | 任务注册、观测与动作接口、奖励、终止及重置 | mjlab |
| 3. 本地训练 | 从 b11 检查点继续优化策略，分析日志、回放和导出 | RSL-RL、PyTorch |

本文命令使用 Bash，工作目录统一为 `microduck-playground`。请先按课程中的[小鸭子最小环境说明](https://github.com/datawhalechina/every-embodied/blob/main/16-专题组队学习/05-MicroDuck运动策略与任务开发专题/02-可运行代码/hello-world/README.md)准备环境，并克隆本文对应的上游版本；新开终端时需重新设置相关路径变量。

```bash
git clone https://github.com/Vottivott/microduck-playground.git
cd microduck-playground
git checkout 93a94d4
```

## 1. Simulator｜物理仿真环境搭建

### 1.1 机器人模型与资源组织

MicroDuck 的模型资源位于 [src/mjlab_microduck/robot/](https://github.com/Vottivott/microduck-playground/tree/93a94d4/src/mjlab_microduck/robot/)。MJCF 是 MuJoCo 的 XML 模型描述格式，包含刚体树、关节、几何体、执行器和传感器等定义。

```text
robot/
├── microduck/
│   ├── assets/                          # 零部件网格
│   ├── robot_walk.xml                   # 行走模型
│   ├── robot_allcollisions.xml          # 篮球任务采用的完整碰撞模型
│   ├── robot_allcollisions_backlash.xml # 含传动间隙的模型
│   ├── joints_properties.xml
│   ├── sensors.xml
│   ├── scene.xml
│   ├── scene_walk.xml
│   ├── scene_ball.xml
│   └── ball.xml
├── assets/basketball/
│   ├── basketball.obj
│   └── basketball.png
├── microduck_constants.py
└── basketball.py
```

| 模型组成 | 对应文件 |
|---|---|
| 机器人装配、碰撞几何 | [robot_allcollisions.xml](https://github.com/Vottivott/microduck-playground/blob/93a94d4/src/mjlab_microduck/robot/microduck/robot_allcollisions.xml) |
| 关节属性和传感器 | [joints_properties.xml](https://github.com/Vottivott/microduck-playground/blob/93a94d4/src/mjlab_microduck/robot/microduck/joints_properties.xml)、[sensors.xml](https://github.com/Vottivott/microduck-playground/blob/93a94d4/src/mjlab_microduck/robot/microduck/sensors.xml) |
| 机器人模型加载 | [microduck_constants.py](https://github.com/Vottivott/microduck-playground/blob/93a94d4/src/mjlab_microduck/robot/microduck_constants.py) 中的 `get_standup_spec` |
| 篮球网格与贴图 | [basketball 资源目录](https://github.com/Vottivott/microduck-playground/tree/93a94d4/src/mjlab_microduck/robot/assets/basketball/) 中的 OBJ 和 PNG |
| 球的质量、半径与碰撞 | [篮球环境配置](https://github.com/Vottivott/microduck-playground/blob/93a94d4/src/mjlab_microduck/tasks/microduck_basketball_env_cfg.py) 中的 `_ball_spec` |

篮球任务采用完整碰撞模型。仅保留足底碰撞几何时，躯干与球体在失衡过程中可能发生非物理穿透，影响跌倒过程和接触响应。

### 1.2 篮球建模与接触参数

[环境配置文件](https://github.com/Vottivott/microduck-playground/blob/93a94d4/src/mjlab_microduck/tasks/microduck_basketball_env_cfg.py)中的 `_ball_spec()` 使用 `mujoco.MjSpec` 构建球体。`MjSpec` 是 MuJoCo 编译前可编辑的模型描述，支持从 MJCF 读取已有模型，也支持在 Python 中增添刚体、关节和几何体。

以下摘录保留与动力学相关的定义，省略纹理、材质和网格加载过程。

```python
spec = mujoco.MjSpec()
spec.modelname = "ball"
body = spec.worldbody.add_body(name="ball", pos=[0.0, 0.0, BALL_RADIUS])
body.add_freejoint()
g = body.add_geom(name="ball_sphere", type=mujoco.mjtGeom.mjGEOM_SPHERE)
g.size = [BALL_RADIUS, 0.0, 0.0]
g.mass = BALL_MASS
g.friction = list(BALL_FRICTION)
g.priority = 1
g.condim = 4
```

| 属性 | 模型设置 | 物理含义 |
|---|---|---|
| 自由度 | `freejoint` | 3 个平动、3 个转动自由度，无固定连接 |
| 半径与质量 | 0.12 m，0.62 kg | 初始球心高度为一个球半径 |
| 碰撞几何 | `ball_sphere` | 不可见球体承担质量及接触计算 |
| 视觉几何 | `ball_visual` | 网格质量为零，`contype` 和 `conaffinity` 均为零，不参与碰撞 |
| 接触维数 | `condim = 4` | 法向约束、两个切向摩擦方向及绕接触法线的扭转摩擦 |

球面接缝属于视觉细节。足底与球、球与地面之间的接触均基于球形碰撞几何计算。将视觉网格和碰撞几何分开，便于独立修改外观与接触参数。

### 1.3 场景装配与仿真步长

`make_microduck_basketball_env_cfg()` 复用[平地行走环境](https://github.com/Vottivott/microduck-playground/blob/93a94d4/src/mjlab_microduck/tasks/microduck_velocity_env_cfg.py)的基础配置。以下代码指定机器人和篮球的模型构造函数，mjlab 在创建环境时调用这些函数完成装配。**这是在工程中常见但也非常值得学习的做法**

```python
cfg = make_microduck_velocity_env_cfg(play=play, rough=False)
robot_cfg = deepcopy(cfg.scene.entities["robot"])
robot_cfg.spec_fn = get_standup_spec
cfg.scene.entities = {
    "robot": basketball_robot_cfg(robot_cfg),
    "ball": EntityCfg(spec_fn=_ball_spec),
}
```

{{< mermaid >}}
flowchart TD
    A[robot_allcollisions.xml] --> B[get_standup_spec]
    B --> C[机器人 MjSpec]
    D[球体几何与接触参数] --> E[_ball_spec]
    F[OBJ 网格和 PNG 纹理] --> E
    E --> G[篮球 MjSpec]
    C --> H[mjlab Scene]
    G --> H
    I[基础环境中的地面] --> H
    H --> J[编译模型并初始化仿真状态]
{{< /mermaid >}}

物理步长 $\Delta t_p=0.005\,\mathrm{s}$，对应 200 Hz。`decimation = 4` 表示一个控制周期包含 4 个物理子步，因此 $\Delta t_c=4\Delta t_p=0.02\,\mathrm{s}$，对应 50 Hz。后文的采样长度、奖励积分和回放时长均按控制周期计算。

### 1.4 MuJoCo Viewer 与模型检查

对于`XML`文件，**MuJoCo** 提供`viewer`来查看建模。以下命令分别加载基础场景、行走场景和现有球类场景。关闭当前窗口后再执行下一条命令。

```bash
uv run python -m mujoco.viewer \
  --mjcf=src/mjlab_microduck/robot/microduck/scene.xml

uv run python -m mujoco.viewer \
  --mjcf=src/mjlab_microduck/robot/microduck/scene_walk.xml

uv run python -m mujoco.viewer \
  --mjcf=src/mjlab_microduck/robot/microduck/scene_ball.xml
```

![MuJoCo Viewer 中的基础模型](/images/microduck/microduck_mujoco_viewer.png)

| 检查对象 | 操作 |
|---|---|
| 几何装配与运动范围 | 左键旋转、右键平移、滚轮缩放，在 Joint 面板调整关节位置 |
| 执行器响应 | 在 Control 面板修改输入，观察关节运动 |
| 碰撞与接触 | 在可视化选项中切换几何分组、接触点、接触力和坐标系 |
| 外部扰动 | 双击选中刚体，Ctrl + 右键拖动施加平移扰动，Ctrl + 左键拖动施加旋转扰动 |
| 时间控制 | Space 暂停或继续 |

`scene_ball.xml` 可用于单独检查已有场景。完整篮球平衡任务依赖第 1.3 节的动态装配和第 2 节的任务配置，需通过 `uv run play` 入口加载。

## 2. RL Environment｜强化学习环境构建

### 2.1 任务注册与配置继承

```bash
TASK=Mjlab-Basketball-MicroDuck
uv run list-envs
```

![mjlab 任务注册列表](/images/microduck/task_register.png)

[任务注册表](https://github.com/Vottivott/microduck-playground/blob/93a94d4/src/mjlab_microduck/tasks/__init__.py)将任务 ID 与环境配置、算法配置和训练执行器关联。

```python
register_mjlab_task(
    task_id="Mjlab-Basketball-MicroDuck",
    env_cfg=make_microduck_basketball_env_cfg(), # 环境配置
    play_env_cfg=make_microduck_basketball_env_cfg(play=True),
    rl_cfg=MicroduckBasketballRlCfg,
    runner_cls=MicroduckOnPolicyRunner,
)
```

常规训练和演示分别读取 `env_cfg` 与 `play_env_cfg`。篮球任务沿用行走任务的关节位置控制、基础观测和速度指令，移除摆腿高度、足端离地时间等步态奖励，新增球面接触、居中与相对高度约束。具体计算函数主要位于 [mdp.py](https://github.com/Vottivott/microduck-playground/blob/93a94d4/src/mjlab_microduck/tasks/mdp.py) MDP。

| 配置字段 | 对应任务定义 | 篮球任务中的实现 |
|---|---|---|
| `scene` | 物理实体及状态访问 | 机器人与篮球的位姿、速度、接触信息 |
| `commands` | 任务目标 | `twist` 生成平面线速度与偏航角速度指令 |
| `observations` | 策略和价值网络输入 | 分别配置 Actor 与 Critic 的观测项 |
| `actions` | 策略输出到控制输入的映射 | `joint_pos` 与辅助项 `ball_hold` |
| `rewards` | 优化目标 | 跟踪、平衡、足部几何与动作正则 |
| `terminations` | 回合结束条件 | 摔倒、超时、越界及数值异常 |
| `events` | 状态初始化及扰动 | 联合重置、速度扰动和参数随机化 |
| `curriculum` | 随训练进度调整任务参数 | 球体辅助支撑、动作变化惩罚等 |

### 2.2 状态空间、观测空间与动作空间

物理状态包含机器人与篮球的广义位置、广义速度等。`scene` 提供对物理实体的访问，策略只接收从状态中选取或计算得到的观测。篮球任务采用非对称 Actor–Critic 结构，训练时 Critic 可使用额外的球体信息，Actor 在训练与部署时均不直接观测球体状态。

| 索引（左闭右开） | 维度 | Actor 输入 |
|---|---:|---|
| `0:3` | 3 | 机身角速度 |
| `3:6` | 3 | 机身坐标系下的重力方向 |
| `6:20` | 14 | 关节位置 |
| `20:34` | 14 | 关节速度 |
| `34:48` | 14 | 上一次策略动作 |
| `48:51` | 3 | 目标前进速度、横向速度和偏航角速度 |
| `51:55` | 4 | 头部指令占位，置零 |
| `55:61` | 6 | 身体指令占位，盲策略下置零 |

在 `blind=True` 时，Actor 的 `body_command` 绑定到 `basketball_body_pad`，Critic 的同名字段绑定到 `basketball_state`。因此，比较两组观测时还需核对各字段绑定的函数。`history=1` 表示输入端不显式堆叠多帧，时序信息由循环策略维护，见附录 A。

动作空间为 14 维连续空间。`joint_pos` 生成关节位置目标，`ball_hold` 的 `action_dim` 为 0，仅用于环境内部的辅助支撑。动作映射与动力学方程见附录 B。

### 2.3 奖励函数与权重

本次配置启用 `scale_rewards_by_dt`。记第 $i$ 项原始奖励为 $f_i$、权重为 $w_i$，单步奖励为

$$
r_t=\Delta t_c\sum_i w_i f_i(s_t,a_t,u_t),
$$

其中 $u_t$ 表示速度指令。下表列出主要奖励项。

| 控制目标 | 对应奖励项 | 评价依据 |
|---|---|---|
| 跟随指令 | `track_linear_velocity`、`track_angular_velocity` | 实际速度与目标速度的差距 |
| 保持姿态 | `upright`、`height` | 身体倾斜和根链接相对球心的高度 |
| 保持居中 | `centered` | 根链接与球心的水平距离 |
| 脚贴近球面 | `feet_on_ball` | 脚部参考点到球心的距离，属于几何近似 |
| 限制多余运动 | `ball_speed`、`action_rate_l2` | 球速和相邻动作的变化幅度 |

以 [mdp.py](https://github.com/Vottivott/microduck-playground/blob/93a94d4/src/mjlab_microduck/tasks/mdp.py) 中的 `basketball_centered` 为例，记根链接与球心的水平距离为 $d$，单位为米。该项原始奖励为

$$
r_{\mathrm{centered}}=\exp\left[-\left(\frac{d}{0.04}\right)^2\right].
$$

当偏移从 0 增加到 4 cm、8 cm 时，原始奖励从 1 降到约 0.368、0.018。本次训练中该项权重为 2。这里用根链接位置近似描述身体是否居中，严格计算整机质心还需要各连杆的质量和位置。

当 $d=0$ 时，居中奖励对单步总奖励的贡献为 $0.02\times 2\times 1=0.04$。分析日志时需区分原始函数值、加权单步奖励与回合累计奖励。

### 2.4 终止判据、重置与扰动

`basketball_fell` 以根链接相对球心的高度 $\Delta z$、水平距离 $d$ 及机身倾角 $\theta$ 判定摔倒。以下任一条件成立即触发 `fell`。

$$
\Delta z < R+0.05\,\mathrm{m}=0.17\,\mathrm{m}
\quad\lor\quad d>0.16\,\mathrm{m}
\quad\lor\quad \theta>55^\circ .
$$

`centered` 在偏移过程中提供连续奖励，`fell` 给出离散终止边界。回合达到 10 s 上限属于时间截断，评估摔倒率时应与失衡终止分开统计。

- **联合重置**　`reset_basketball` 替换独立的基座和关节重置项，统一设置球体与机器人初始状态。配置包含 0.01 m 水平位置噪声参数、2° 倾角噪声参数及关节扰动。
- **外部扰动**　本地续训每隔 1.5–3 s 调用 `push_by_setting_velocity`，基座水平速度的两个分量分别在 ±0.09 m/s 范围内采样。该实现直接设置速度，与施加规定时程的外力有区别。
- **课程学习**　基础任务可通过 `basketball_hold` 逐步降低球体辅助支撑。本次续训移除该课程，全程采用自由球，同时将动作变化惩罚固定为 −0.2。

### 2.5 环境步进与接口检查

mjlab 的 `ManagerBasedRlEnv.step()` 将上述配置组织为一次环境转移。以下为执行顺序的简化表示。

{{< mermaid >}}
flowchart TD
    A[处理策略动作] --> B[施加控制并推进物理仿真]
    B -->|共 4 个物理子步| C[计算终止标记与奖励]
    C --> D{是否触发自动重置}
    D -->|是| E[重置对应环境]
    D -->|否| F[更新派生状态]
    E --> F
    F --> G[更新指令并执行事件]
    G --> H[读取传感器并生成观测]
    H --> I[返回观测、奖励及终止与截断标记]
{{< /mermaid >}}

自动重置开启时，终止步返回的观测可能已对应下一回合的初始状态。分析跌倒瞬间的位姿和接触数据时，应在重置前记录。

在加载训练权重前，可分别运行**零动作**与**随机动作**，检查初始化、动作映射和自动重置。零动作对应默认关节目标，执行器仍可能输出力矩。

```bash
uv run play Mjlab-Basketball-MicroDuck --agent zero --num-envs 1 --viewer native
uv run play Mjlab-Basketball-MicroDuck --agent random --num-envs 1 --viewer native
```

## 3. 本地实验｜PPO 续训与策略验证

### 3.1 权重来源与训练方式

2026 年 12 月 14 日的本地实验以公开的 **b11 第 6999 轮检查点**为初始条件，在本机执行 500 轮 PPO 更新，最终保存 `model_7498.pt`。本次训练属于检查点续训。

判定依据为 `logs/rsl_rl/basketball/2026-12-14_09-37-34_basketball-resume/manifest.json` 中的 `source_iteration=6999`、与上游 b11 一致的 SHA-256，以及[续训脚本](https://github.com/Vottivott/microduck-playground/blob/93a94d4/scripts/finetune_basketball.py)中的 `runner.load()`。虽然 `agent.yaml` 中通用的 `resume` 字段为 `false`，独立脚本仍显式载入网络和优化器状态。

### 3.2 训练配置与复现命令

先用 64 个并行环境进行 5 轮短程测试，检查权重加载和更新流程。正式训练以 512 个环境运行 500 轮。两次均从同一份 b11 权重启动。以下命令按本地记录还原，需使用 CUDA。

```bash
BASE=artifacts/basketball/checkpoint.pt
COMMON=(--learning-rate 2e-5 --action-rate-weight -0.2 --command-scale 1
        --episode-seconds 10 --seed 42 --push-interval-s 1.5 3.0)

uv run python scripts/finetune_basketball.py "$BASE" "${COMMON[@]}" \
  --run-name basketball-resume-smoke --num-envs 64 --iterations 5 --save-interval 5

uv run python scripts/finetune_basketball.py "$BASE" "${COMMON[@]}" \
  --run-name basketball-resume --num-envs 512 --iterations 500 --save-interval 125
```

| 训练设置 | 本次取值 | 作用 |
|---|---|---|
| 采样 | 512 个环境，每个采 24 步 | 每轮收集 12,288 条状态转移 |
| PPO 更新 | 5 个训练周期，每个周期 4 个小批次 | 对同一批轨迹做多次更新 |
| 优化器 | Adam，固定学习率 $2\times10^{-5}$ | 在已有策略上小步更新 |
| PPO 与 GAE | 裁剪参数 0.2，$\gamma=0.99$，$\lambda=0.95$ | 限制策略更新幅度，估计动作优势 |
| 速度指令 | 前后 ±0.15 m/s，横向 ±0.10 m/s，偏航 ±0.5 rad/s | 在跟踪指令的同时维持平衡 |
| 推扰与平滑 | 每 1.5–3 s 推扰一次，动作变化惩罚权重 −0.2 | 练习恢复平衡，同时约束动作突变 |

每轮每个环境连续采样 $24\times0.02=0.48$ s，短于 10 s 的回合上限。RSL-RL 将并行采样得到的轨迹用于广义优势估计（GAE），再按小批次更新 Actor 和 Critic。一次 PPO 迭代可以跨越回合边界。

### 3.3 训练结果与评价范围

本地事件文件记录了 6999 至 7498 共 500 个迭代编号，合计采集 614.4 万条状态转移。保存的检查点依次为 7000、7125、7250、7375 和 7498。下面比较前后各 50 个日志点的算术平均值。

| TensorBoard 指标 | 前 50 轮（6999–7048） | 后 50 轮（7449–7498） |
|---|---:|---:|
| 平均回合奖励 `Train/mean_reward` | 34.12 | 39.78 |
| 平均回合长度 `Train/mean_episode_length` | 350.26 步 | 425.99 步 |
| 按 50 Hz 换算的时长 | 7.01 s | 8.52 s |

后 50 轮的平均回合时长增加约 1.51 s。累计奖励也随之增加，但回合长度会直接影响累计值，且训练启动时启用了初始回合进度随机化。上述统计反映同一次训练中两个时间窗口的差异，不能直接用于比较原始 b11 与最终检查点的闭环性能。

独立评估需固定随机种子、速度指令范围、扰动条件和环境数量，比较 60 s 存活率及速度跟踪误差。当前未将该对照实验计入训练结果。

### 3.4 策略加载与交互仿真

```bash
TASK=Mjlab-Basketball-MicroDuck
RUN=logs/rsl_rl/basketball/2026-12-14_09-37-34_basketball-resume
CKPT="$RUN/model_7498.pt"
uv run play "$TASK" --checkpoint-file "$CKPT" --num-envs 1 --viewer native
```

Native Viewer 支持实时扰动与单步观察。手动拖动躯干可用于定性分析失衡恢复过程，定量实验需固定扰动方向、幅值与时刻。

| 操作 | 功能 |
|---|---|
| 左键拖动、右键拖动、滚轮 | 旋转、平移、缩放视角 |
| 选中刚体后 Ctrl + 右键或左键拖动 | 施加平移或旋转扰动 |
| Space、Enter、右方向键 | 暂停或继续、重置、暂停时单步推进 |
| `-`、`=` | 减速、加速 |
| `P`、`R` | 切换曲线、调试可视化 |
| `A`、逗号、句号 | 显示全部环境、上一个环境、下一个环境 |

远程运行时可改用浏览器查看器，打开终端打印的网址。

```bash
uv run play "$TASK" --checkpoint-file "$CKPT" --num-envs 1 --viewer viser
```

![Viser 浏览器中的篮球平衡仿真](/images/microduck/mjlab_webviewer.png)

### 3.5 仿真录制与回放

<video controls preload="metadata" src="/images/microduck/duck_basketball.mp4" title="MicroDuck 篮球平衡策略 model_7498"></video>

[打开回放 MP4](/images/microduck/duck_basketball.mp4)

```bash
uv run play "$TASK" --checkpoint-file "$CKPT" --num-envs 1 \
  --viewer native --video True --video-length 500 \
  --video-width 1280 --video-height 720
xdg-open "$RUN/videos/play/"
```

本机版本要求显式传入 `--video True`。500 帧约为 10 秒仿真时间，原文件为 `$RUN/videos/play/rl-video-step-0.mp4`。重复录制前先另存文件，避免覆盖。录制期间如果发生重置，一段完整视频也可能包含多个回合。

### 3.6 ONNX 导出与数值一致性

导出时保留观测归一化与循环状态接口。连续推理时将 `h_out`、`c_out` 传入下一步的 `h_in`、`c_in`，回合重置时清零。下例另存为 `model_7498.onnx`，保留已验证的 `output.onnx`。

```bash
MICRODUCK_BB_BLIND=1 MICRODUCK_BB_HISTORY=1 \
uv run python scripts/export.py "$TASK" \
  --checkpoint-file "$CKPT" --onnx-file "$RUN/model_7498.onnx"
uv run python scripts/verify_basketball_onnx_parity.py "$CKPT" "$RUN/model_7498.onnx"

# 复核原有导出文件
uv run python scripts/verify_basketball_onnx_parity.py "$CKPT" output.onnx
```

原有 `output.onnx` 的验证序列包含 40 步，第 20 步重置记忆。PyTorch 与 ONNX 输出的最大绝对误差约为 $1.19\times10^{-6}$。该测试验证给定输入序列下的动作一致性，不涉及闭环稳定性或真机迁移性能。

---

## 附录 A｜部分可观测性与 LSTM 策略

Actor 的观测不含球心位置和球速。相近的机身姿态与关节状态可能对应不同的球体运动状态，因而单帧观测未必满足马尔可夫性。循环策略通过历史观测与动作响应保留控制所需的时序信息。

长短期记忆网络（LSTM）在循环神经网络中引入细胞状态和门控机制。遗忘门调节旧信息的保留比例，输入门控制新信息写入，输出门调节当前隐藏状态。其递推形式为

$$
(a_t,h_t,c_t)=\pi_\theta(o_t,h_{t-1},c_{t-1}).
$$

此处 $h_t$ 为隐藏状态，$c_t$ 为细胞状态。二者均为 256 维。隐状态用于策略决策，缺少独立的状态估计误差验证时，不能将其直接解释为球速或球心位置估计值。

{{< mermaid >}}
flowchart TD
    A[61 维观测] --> B[观测归一化]
    B --> C[单层 LSTM 256]
    C --> D[隐藏状态与细胞状态]
    D -->|下一控制步| C
    C --> E[ELU 全连接网络 512、256、128]
    E --> F[14 维动作]
{{< /mermaid >}}

LSTM 以固定维数递推状态。Transformer 可通过注意力访问历史序列，推理成本取决于上下文长度及缓存方式。本实验仅采用 LSTM，未进行两类网络的性能对照。

## 附录 B｜14 维动作映射与系统动力学

本次 `joint_pos` 配置为 `scale=1.0`、`use_default_offset=true`。在动作映射层，受控关节的位置目标可写为 $q_{\mathrm{ref}}=q_{\mathrm{default}}+a_t$。执行器根据位置目标和当前状态产生力矩，机器人再通过接触作用改变球体运动。

$$
M(q)\ddot q+C(q,\dot q)\dot q+g(q)=B\tau+J_c^\mathsf{T}\lambda .
$$

$q$ 包含机器人和球的广义坐标，$B\tau$ 表示驱动力，$J_c^\mathsf{T}\lambda$ 表示接触力映射到广义坐标后的贡献。策略只能通过关节动作和接触间接影响球的运动。

## 附录 C｜工具链与实验命令

| 环节 | 工具 | 在这个实验中的作用 |
|---|---|---|
| 运行与记录 | Python、uv、Jupyter | uv 选择工程环境，Python 执行脚本，Notebook 分步验证结果 |
| 物理仿真 | MuJoCo、MuJoCo Warp | 计算关节运动和接触，训练时在 GPU 上并行推进多个环境 |
| 任务组织 | mjlab | 组装场景，管理动作、观测、奖励、扰动和重置 |
| 策略学习 | PyTorch、RSL-RL | 定义神经网络，采样轨迹，用 PPO 更新策略和价值网络 |
| 结果分析 | TensorBoard、W&B | 查看训练曲线。本次分析使用本地 TensorBoard 事件文件 |
| 导出与推理 | ONNX、ONNX Runtime | 保存策略的计算图，在训练框架之外执行推理。BPU 端侧部署留到后续课程 |

### C.1 随机初始化训练与检查点评估

以下为独立实验入口。第一条在默认配置下从随机初始化开始短流程测试，未用于生成本文的 `model_7498.pt`。第二组命令使用相同评估参数比较源权重与续训权重，需 CUDA。

```bash
uv run train Mjlab-Basketball-MicroDuck \
  --env.scene.num-envs 64 --agent.max_iterations 5

RUN=logs/rsl_rl/basketball/2026-12-14_09-37-34_basketball-resume
OUT=$(mktemp -d "$RUN/eval.XXXXXX")
uv run python scripts/eval_basketball_long.py artifacts/basketball/checkpoint.pt \
  "$OUT/b11.json" --seed 101 --seconds 60 --num-envs 64
uv run python scripts/eval_basketball_long.py "$RUN/model_7498.pt" \
  "$OUT/7498.json" --seed 101 --seconds 60 --num-envs 64
```

### C.2 录像编码与物理轨迹

若系统无法找到 FFmpeg，可在本工程中使用 `imageio_ffmpeg` 自带的可执行文件。以下设置仅对当前终端及其子进程生效，执行后重新运行第 3.5 节录制命令。

```bash
BIN=$(mktemp -d)
ln -s "$(uv run python -c 'import imageio_ffmpeg; print(imageio_ffmpeg.get_ffmpeg_exe())')" "$BIN/ffmpeg"
export PATH="$BIN:$PATH"
```

- **MP4** 保存固定视角的画面，适合展示恢复动作。
- **物理轨迹** 用于事后换视角、画关节曲线或排查摔倒。建议同步记录时间、`qpos`、`qvel`、`ctrl`、动作、观测、指令、奖励、接触力和回合边界。当前录制命令只保存视频。
- **策略权重** 用于重新决策。同一份权重遇到不同扰动会产生不同轨迹。要从某一帧继续仿真，还需恢复控制器记忆、仿真内部状态及随机化条件。

以下为轨迹记录字段示例。mjlab 的 `--video True` 仅生成 MP4，物理轨迹需在环境步进时单独采集。

```python
trajectory = {
    "time": [], "qpos": [], "qvel": [], "ctrl": [],
    "actions": [], "observations": [], "rewards": [],
    "contact_forces": [], "commands": [], "done": [],
}
```

## 参考资料

1. Datawhale，《[MicroDuck 篮球平衡强化学习](https://github.com/datawhalechina/every-embodied/blob/main/16-专题组队学习/05-MicroDuck运动策略与任务开发专题/01-任务资料/01-MicroDuck篮球平衡强化学习/README.md)》与[配套 Notebook](https://github.com/datawhalechina/every-embodied/blob/main/16-专题组队学习/05-MicroDuck运动策略与任务开发专题/03-Notebook/01_篮球平衡_PPO_ONNX_BPU_MuJoCo.ipynb)。任务背景与课程流程。
2. [MicroDuck Playground 源码](https://github.com/Vottivott/microduck-playground/tree/93a94d4)、[篮球任务说明](https://github.com/Vottivott/microduck-playground/blob/93a94d4/experiments/basketball/README.md)与[训练历程](https://github.com/Vottivott/microduck-playground/blob/93a94d4/experiments/basketball/TRAINING.md)。模型结构、观测接口与 b11 来源。
3. HannesVonEssen，[microduck-basketball](https://huggingface.co/HannesVonEssen/microduck-basketball)。续训所用的公开检查点。
4. 本地实验记录（未公开）：`logs/rsl_rl/basketball/2026-12-14_09-19-29_basketball-resume-smoke/` 与 `logs/rsl_rl/basketball/2026-12-14_09-37-34_basketball-resume/` 下的运行清单、`params/` 配置与 TensorBoard 事件文件。第 3.3 节数据取自本地日志。
5. 本地实现（上游对应文件）：[续训配置](https://github.com/Vottivott/microduck-playground/blob/93a94d4/src/mjlab_microduck/basketball_finetune.py)、[ONNX 导出](https://github.com/Vottivott/microduck-playground/blob/93a94d4/scripts/export.py)、[一致性验证](https://github.com/Vottivott/microduck-playground/blob/93a94d4/scripts/verify_basketball_onnx_parity.py)。
