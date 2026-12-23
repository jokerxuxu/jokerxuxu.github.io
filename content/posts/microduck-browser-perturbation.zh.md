---
title: "MicroDuck 02｜拖住一只小鸭子：浏览器里的 MuJoCo 物理扰动"
date: 2026-12-19T00:00:00+08:00
summary: "把 Walk 策略和 MuJoCo 一起搬进浏览器，再用鼠标给行走中的鸭子一个外力。29.53 秒录像里它侧倾、补步、继续走，却没有倒地；拖拽是引擎级扰动，不是策略动作。"
tags: ["强化学习", "MuJoCo", "mjswan", "ONNX", "物理仿真", "学习笔记"]
categories: ["学习笔记"]
series: ["MicroDuck 学习笔记"]
series_order: 2
ShowPostNavLinks: false
math: true
ShowToc: true
mermaid: true
---

> 本文是 Datawhale《every-embodied》MicroDuck 与 Jumper 联合组队学习中 Task 02「浏览器物理扰动」的工程笔记。教程见 [mjswan + MicroDuck：把策略搬到浏览器里，并用真实物理外力把鸭子甩倒](https://github.com/datawhalechina/every-embodied/blob/main/16-专题组队学习/05-MicroDuck运动策略与任务开发专题/01-任务资料/02-mjswan-MicroDuck浏览器物理扰动/README.md)[1]，配套 Notebook 见[这里](https://github.com/datawhalechina/every-embodied/blob/main/16-专题组队学习/05-MicroDuck运动策略与任务开发专题/03-Notebook/02_浏览器物理扰动_回放与接口.ipynb)[2]，课程安排见[学习指南](https://github.com/datawhalechina/every-embodied/blob/main/16-专题组队学习/08-MicroDuck与Jumper联合组队学习/学习指南.md)[4]。上一篇：[MicroDuck 01｜篮球平衡](/zh/posts/microduck-basketball/)。文中的截图、录像与 [record_walk.py](/files/microduck/record_walk.py) 来自本次本地实验[12]；模型素材的许可见文末。

教程的本地复核记录中，拖拽后观察到鸭子受力并倒地[1]。我这次在 Duck / Walk 场景里录了 29.53 秒，多次拖拽后它还在迈步，没有观察到完全倒地。

教程的复核与这次的拖拽强度、时长、作用点和初始步态都没有统一，因此结果先摆在这里，不急着比较。比“倒没倒”更值得弄清楚的是：鼠标力到底从哪里进入动力学，松开以后留下了什么，以及画面里的哪些动作能归因于策略。

## 浏览器里跑的是什么

第一讲在 MuJoCo 的并行环境里训练和续训。这一讲换了一个运行位置：场景、策略、物理引擎和渲染都进入浏览器，服务器只负责分发静态文件。这里直接使用 mjswan 提供的 Walk 策略，验证的是已有策略在浏览器中的闭环执行与受扰响应，不是重新训练，也不是真机部署。示例里的 Ball 场景是踢球任务，本文只看 Duck / Walk。

构建阶段由 mjswan 的 Builder 在 Python 里完成。它把机器人 MJCF、网格、ONNX 策略和前端运行时打进一个静态目录 `dist/microduck/`；浏览器打开页面后，再按 `manifest.json` 的清单加载场景和策略。浏览器加载完成后，MuJoCo WASM 负责动力学与接触，ONNX Runtime Web 执行策略前向推理，Three.js 负责渲染[1][5][10]。

{{< mermaid >}}
flowchart TD
    A["MJCF、网格与 ONNX 策略"] --> B["mjswan Builder"]
    B --> C["静态目录：manifest.json、场景资源与策略"]
    C --> D["浏览器加载资源"]
    D --> E["MuJoCo WASM：动力学与接触"]
    D --> F["ONNX Runtime Web：策略推理"]
    D --> G["Three.js / WebGL：渲染"]
{{< /mermaid >}}

“观测到底接了什么”可以顺着一个控制周期看：

{{< mermaid >}}
flowchart TD
    A["状态与速度指令"] --> B["61 维观测"]
    B --> C["ONNX 策略"]
    C --> D["14 维动作 → 位置执行器目标"]
    D --> E["MuJoCo 动力学积分"]
    F["鼠标拖拽的等效力"] --> E
    E --> G["位姿、速度与接触状态"]
    G --> A
    G --> H["Three.js 渲染"]
{{< /mermaid >}}

本地 `manifest.json` 中 Duck 场景的 `control_dt` 为 0.02 s，对应仿真时间下 50 Hz 的控制频率。录像的 30 FPS 是视频采样频率，无法据此判断控制器在实际时间中是否达到 50 Hz。

Walk 的 61 维观测由以下部分组成：机体角速度 3、重力投影 3、关节位置 14、关节速度 14、上一次动作 14、速度指令 3，以及其他机体指令或填充 10[6]。动作是 14 维关节位置增量，经过缩放和关节顺序映射后形成位置执行器目标[6]。这里最容易混淆的是：观测里的速度和“给策略看的速度指令”不是同一件事；前者是当前状态，后者是目标。

## 鼠标力从哪里进入动力学

Forward 和拖拽是两条不同的入口。Forward 改的是策略输入的速度指令；拖拽直接改变刚体的受力。用广义速度 $v$ 表示系统运动，可以把两条路径写进同一个动力学方程：

$$
M(q)\dot v+h(q,v)
=\tau_{\mathrm{act}}+\tau_{\mathrm{passive}}
+J_c^\top\lambda+J_p^\top F_{\mathrm{drag}} .
$$

其中 $h$ 包含重力及速度相关偏置项；前两项广义力来自执行器和被动元件，$J_c^\top\lambda$ 表示接触等约束的贡献，$J_p$ 为拖拽点的平移雅可比矩阵。若作用点 $p$ 偏离刚体质心 $c$，拖拽力还会产生绕质心的力矩 $(p-c)\times F_{\mathrm{drag}}$。

在当前 mjswan 的实现里，Pull 模式不是一个恒定的推力。抓取时先记录抓取点在刚体坐标系中的位置，以及该点当前姿态下的等效质量；拖动过程中，指针射线和抓取点之间的偏差形成弹簧牵引，程序再调用 MuJoCo 的 `mjv_applyPerturbForce` 把等效力与力矩写入 `mjData.xfrc_applied`[5][9]。也就是说，同一段屏幕位移对应的力并不是常数，它会随抓取点、机器人姿态和每个控制步变化。这也是手动拖拽的屏幕距离无法直接换算成冲量的原因。

松手之后，外力只是被撤去。**速度、姿态和接触状态仍然是下一步积分的初值。** 页面上的 Reset 按钮则会把这些状态直接恢复。因此，观察窗口应该放在松手之后、下一次 Reset 之前；如果画面前后跳回初始姿态，那是 Reset，不是策略自己重新站起来。

## 29.53 秒的录像

下面先打开 [mjswan Cloud · DOGILsh](https://mjswan.com/s/DOGILsh)[11] 的 Duck / Walk / Pull，建立无扰动行走的参照；手动录像用的是本地构建的同一场景。本地构建与录制方法放在后面。

### 先看无扰动的行走

下面两张图分别是场景与策略选择，以及速度控制面板。5.4 s 录像约 2 s 处的面板显示 Forward 0.30 m/s、Sideways 0.00 m/s、Turn 0.45 rad/s；右侧静态截图记录的是另一组设置，Sideways 为 0.17 m/s。

| 场景与策略 | 速度与姿态指令 |
|:---:|:---:|
| ![Duck 场景与 Walk 策略](/images/microduck/web/duck-scene.png) | ![前进、侧移与转向](/images/microduck/web/duck-commands.png) |

[![MicroDuck 前进与转向](/images/microduck/web/walk-turn-preview.webp)](/images/microduck/web/baseline-walk-turn.mp4)

*视频 1　前进与转向 · 5.4 s，原速* · [打开完整 MP4](/images/microduck/web/baseline-walk-turn.mp4)

<details>
<summary>展开播放器</summary>
<video controls playsinline preload="none" width="720" style="max-width:100%;height:auto" src="/images/microduck/web/baseline-walk-turn.mp4"></video>
</details>

录像里，机器人在迈步的同时改变朝向。它的姿态变化由当前策略、接触和速度指令共同决定；截下来的速度面板只能说明那一刻的指令，不能说明整个录像过程中指令都保持不变。

### 首次拖拽与松手之后

[![首次拖拽及卸载后的步态变化](/images/microduck/web/manual-drag-preview.webp)](/images/microduck/web/walk-demo.mp4)

*视频 2　手动扰动 · 原速预览 8–13 s，完整录像 29.53 s* · [打开完整 MP4](/images/microduck/web/walk-demo.mp4)

<details>
<summary>展开播放器</summary>
<video controls playsinline preload="none" width="480" style="max-width:100%;height:auto" src="/images/microduck/web/walk-demo.mp4"></video>
</details>

本次分析使用同一次实验的[无标注原速版](/images/microduck/web/walk-clean.mp4)。本地脚本把 Forward 的默认值设为 0.20 m/s；录像只采集仿真画布，没有同步保存指令时程。为减少不同速度设置的影响，这里取同一段录像开头的行走状态作为参照。

![首次拖拽前、受力、侧倾与卸载后的四帧](/images/microduck/web/walk-sequence.jpg)

*图 1　从左至右为 9.00、9.87、10.10 和 11.27 s。红色箭头表示施加的外力。不同帧的相机视角有变化，图中方向按屏幕坐标描述。*

| 录像时间 | 可见现象 | 力学解释 |
|---|---|---|
| 0–9.45 s | 双足交替迈步，未见明显外力箭头 | 可用于辨认正常步态中的周期性摆动 |
| 9.45–10.25 s | 箭头朝画面右侧延伸，随后躯干倾斜，两足姿态出现明显差异 | 外力改变机体动量，偏心载荷还可能引起转动 |
| 10.25–15 s | 箭头消失，约 11.27 s 时躯干已较直立，双足继续交替运动 | 卸载后仍有惯性响应，后续姿态由驱动、重力与接触共同决定 |
| 15–27.35 s | 多次出现方向不同的箭头，约 27 s 时可见明显侧倾 | 受力方向、作用部位及步态相位均可能影响响应 |
| 27.35–29.53 s | 最后一次拖拽结束，机器人保持直立并继续迈步 | 在剩余观察时间内未见倒地 |

表里最能说明问题的是 10.25–15 s 这一段：外力箭头已经消失，机器人在约 11.27 s 时回到较直立的状态，并且还在继续迈步。它说明卸载后系统没有立刻静止，也说明后续运动是惯性、驱动、重力和接触共同作用的结果。但仅凭画面，仍不足以把主动补步与正常摆腿、接触反力区分开。

### 一次“没有倒”的观察能说明什么

这段录像直接支持的事实是：在多次短时扰动后，机器人在剩余观察时间内仍能迈步，未观察到完全倒地。首次拖拽中，侧倾与双足姿态变化在时间上相继出现；但这只是时间顺序，画面还不足以把主动补步与正常摆腿、接触反力区分开。录像也没有覆盖完全倒地后的起身过程。

如果要把它变成可比较的抗扰指标，至少需要固定相机、拖拽点、速度指令和初始支撑相位，并在仿真端同步记录外力时程、机体横滚角、质心速度和双足接触状态。一种可行的定义是：以扰动前若干步态周期的横滚角范围为基准，统计松手后重新进入该范围并持续一个步态周期所需的时间，同时报告外力冲量。手动拖拽的屏幕距离不能直接当作冲量，原因就在前面的弹簧牵引和等效质量。

### 自动录制的那段

[![预设轨迹下的自动拖拽](/images/microduck/web/auto-drag-preview.webp)](/images/microduck/web/auto-drag.mp4)

*视频 3　自动拖拽 · 50–86 s 片段加速 6 倍，完整录像 5 分 33.72 秒* · [打开完整 MP4](/images/microduck/web/auto-drag.mp4)

<details>
<summary>展开播放器</summary>
<video controls playsinline preload="none" width="720" style="max-width:100%;height:auto" src="/images/microduck/web/auto-drag.mp4"></video>
</details>

官方录制脚本用 Playwright 按预设轨迹拖拽，三段动作之间会重置场景[3]。我这次保存的自动录像里，Forward 的初值为 0，画面有卡顿，也没有下发前进指令。所以它更适合核对拖拽链路是否工作，不适合用来分析行走中的受扰响应。加速预览只用于定位片段，观察响应时间要使用原速视频。本文的 `auto-drag.mp4` 与课程原文件名 `mjswan_microduck_manual_drag_demo.mp4` 内容相同。

## 把实验重跑一遍

下面按本次用过的命令整理，路径做了通用化处理。环境需要 uv、Python 和支持 WebGL / WebAssembly 的现代浏览器；mjswan 的安装说明见[文档](https://mjswan.readthedocs.io/en/latest/getting-started/installation/)。

### 先跑官方示例

```bash
git clone https://github.com/ttktjmt/mjswan_playground.git
cd mjswan_playground
uv sync --all-extras
uv run msp list
uv run msp run microduck --port 8092
```

`msp list` 正常会列出 microduck、husky、pacman 和 wbc 等示例。`msp run` 启动后，在浏览器打开 `http://127.0.0.1:8092/`，选择 Duck / Walk 并调高 Forward，确认鸭子能够行走。切换前先在原终端按 `Ctrl+C` 停止服务。

### 保存构建产物并用静态服务器打开

若想保留构建产物、重复回放，可以先生成静态目录：

```bash
uv run msp build microduck --output-dir dist/microduck
```

构建成功后，`dist/microduck/index.html` 及场景、策略资源已经就位。不要直接双击 `index.html`：浏览器会限制模块脚本、WASM 和 worker 的加载，页面可能黑屏或停在 Loading。课程提供的 [serve_mjswan.py](https://github.com/datawhalechina/every-embodied/blob/main/16-专题组队学习/05-MicroDuck运动策略与任务开发专题/01-任务资料/02-mjswan-MicroDuck浏览器物理扰动/serve_mjswan.py) 补了常见资源的 MIME 类型，并设置跨源隔离响应头[3]。把它放到 `mjswan_playground` 的上一级目录，然后在该目录执行：

```bash
python3 serve_mjswan.py \
  --directory mjswan_playground/dist/microduck \
  --host 127.0.0.1 --port 8092
```

终端打印 `Serving ... at http://127.0.0.1:8092/` 后，保持终端运行，打开 [MicroDuck 本地页面](http://127.0.0.1:8092/)。服务器只用于本机教学验证，保留回环地址，不要直接暴露到公网。

课程脚本显式指定的类型是[3]：

| 资源 | Content-Type |
|---|---|
| `.js`、`.mjs` | `text/javascript; charset=utf-8` |
| `.wasm` | `application/wasm` |
| `.json` | `application/json; charset=utf-8` |
| `.onnx`、`.mjz`、`.bin` | `application/octet-stream` |

它还会设置 `Cross-Origin-Opener-Policy: same-origin` 和 `Cross-Origin-Embedder-Policy: require-corp`，为多线程 WebAssembly 使用共享内存提供跨源隔离条件[3]。部分 Windows 环境的 Python 静态服务器会把 JavaScript 模块返回成 `text/plain`，浏览器随后拒绝执行，这正是需要这个脚本的原因。

### 录一段自己的手动扰动

本次使用的 [record_walk.py](/files/microduck/record_walk.py) 是在官方构建上再套一层：它读取 `dist/microduck/manifest.json`，把 Walk 的 `lin_vel_x` 默认值改为 0.2 m/s，关掉反射和阴影，并在页面注入一个只录制画布的按钮。脚本自带 8093 端口的静态服务，不需要同时开 8092。

脚本用 `Path(__file__).resolve().parents[2]` 定位课程根目录，因此放回课程目录的 `notebooks/02/` 最省事；如果目录不同，改这一行即可。

```bash
python3 notebooks/02/record_walk.py
```

1. 打开 [本地录像页面](http://127.0.0.1:8093/)，确认 Duck / Walk 已加载、Forward 为 0.20 m/s。
2. 点击左上角“开始录像”，先保留 5–10 秒无扰动行走。按住机器人实体短距离拖动，出现红色箭头后松手；等待数秒，再施加下一次扰动。
3. 点击“停止并下载”。浏览器保存 `duck_walk_时间戳.webm`，文件只包含画布。若需要保留实际指令，另行截取控制面板或记录参数。

下载的是 WebM。要转成网页和社交平台更容易播放的 MP4，可以沿用第一讲环境中的 FFmpeg：

```bash
FFMPEG=$(microduck-playground/.venv/bin/python -c 'import imageio_ffmpeg as f; print(f.get_ffmpeg_exe())')
src="duck_walk_时间戳.webm"
"$FFMPEG" -n -i "$src" -vf 'pad=ceil(iw/2)*2:ceil(ih/2)*2' \
  -c:v libx264 -crf 18 -pix_fmt yuv420p -movflags +faststart "${src%.webm}.mp4"
```

如果系统里已有 ffmpeg，把 `$FFMPEG` 换成 `ffmpeg` 即可。只改扩展名不会改变容器或编码。

### 遇到问题先看哪里

| 现象 | 先检查什么 |
|---|---|
| MP4 无法播放 | 用 `file 视频文件名.mp4` 检查容器；若实际是 WebM，按上面的命令转码 |
| 页面一直 Loading | 确认通过 HTTP 访问，在开发者工具 Network 中检查 JS、WASM、MJZ 和 ONNX 是否加载成功 |
| 模型可见但静止 | 确认 Walk 已加载且 Forward 非零，再检查 Console 中的 ONNX Runtime 报错及 `manifest.json` 的策略路径 |
| 需要自动录制 | 参考课程的[录制脚本](https://github.com/datawhalechina/every-embodied/blob/main/16-专题组队学习/05-MicroDuck运动策略与任务开发专题/01-任务资料/02-mjswan-MicroDuck浏览器物理扰动/record_mjswan_drag_demo.py)，脚本依赖 Playwright；自动拖拽后仍需回看是否命中机器人 |

## 这次的边界

- **拖拽是引擎级扰动。** 它直接改写刚体受力，不是策略动作头生成的甩动；不能据此说策略学会了“被甩倒后恢复”。
- **没有证明恢复能力。** 录像覆盖的是多次短时扰动后继续行走，不是完全倒地后的起身；没有重复同一扰动，也没有给出力与姿态的同步数据。
- **没有证明真机安全。** 浏览器端的执行频率、接触参数和执行器模型都与 RDK X5 上的真实执行器不同，看到网页里的动作不等于真机可以安全执行。
- **没有重新训练。** 本文用的是 mjswan 提供的已有 Walk 策略，只验证浏览器端的加载、推理、物理步进和交互链路。

这次真正留下来的，不是“鸭子没倒”，而是把观测、策略动作和鼠标外力放回了同一条执行链路。等相机、拖拽点、指令和初始步态都能固定下来，再谈抗扰能力会更稳妥。

## 素材与许可

MicroDuck 的代码与策略按 Apache-2.0 发布，3D 模型（STL 网格）按 CC BY-NC-SA 4.0 发布[7][8]；mjswan_playground 的 MicroDuck 示例目录里单独附了 [LICENSE.3d-models](https://github.com/ttktjmt/mjswan_playground/blob/main/src/mjswan_playground/microduck/LICENSE.3d-models) 说明这一区分。mjswan 与 mjswan_playground 的代码为 Apache-2.0[5][6]。

本文的截图和录像包含 MicroDuck 的 3D 模型，使用和再分发时请保留 Pollen Robotics 的署名、注明来源与许可，并遵循 CC BY-NC-SA 4.0 的非商业与相同方式共享条件[8]。课程教程、上游代码和模型的版权归各自作者所有。

## 参考资料

以下链接按 2026-12-19 的上游版本核对；mjswan 与 mjswan_playground 的主分支之后可能继续变化。

1. Datawhale. [mjswan + MicroDuck：把策略搬到浏览器里，并用真实物理外力把鸭子甩倒](https://github.com/datawhalechina/every-embodied/blob/main/16-专题组队学习/05-MicroDuck运动策略与任务开发专题/01-任务资料/02-mjswan-MicroDuck浏览器物理扰动/README.md). *every-embodied* Task 02 教程。
2. Datawhale. [02_浏览器物理扰动_回放与接口.ipynb](https://github.com/datawhalechina/every-embodied/blob/main/16-专题组队学习/05-MicroDuck运动策略与任务开发专题/03-Notebook/02_浏览器物理扰动_回放与接口.ipynb). Task 02 配套 Notebook。
3. Datawhale. [serve_mjswan.py](https://github.com/datawhalechina/every-embodied/blob/main/16-专题组队学习/05-MicroDuck运动策略与任务开发专题/01-任务资料/02-mjswan-MicroDuck浏览器物理扰动/serve_mjswan.py) 与 [record_mjswan_drag_demo.py](https://github.com/datawhalechina/every-embodied/blob/main/16-专题组队学习/05-MicroDuck运动策略与任务开发专题/01-任务资料/02-mjswan-MicroDuck浏览器物理扰动/record_mjswan_drag_demo.py). Task 02 的静态服务器与自动录制脚本。
4. Datawhale. [MicroDuck 与 Jumper 联合组队学习指南](https://github.com/datawhalechina/every-embodied/blob/main/16-专题组队学习/08-MicroDuck与Jumper联合组队学习/学习指南.md). 课程安排与任务说明。
5. ttktjmt. [mjswan](https://github.com/ttktjmt/mjswan)（Apache-2.0）与 [mjswan 文档](https://mjswan.readthedocs.io/en/latest/)，其中 [Installation](https://mjswan.readthedocs.io/en/latest/getting-started/installation/) 与 [Examples](https://mjswan.readthedocs.io/en/latest/getting-started/examples/) 对应本文的环境和示例。浏览器端 MuJoCo WASM、ONNX Runtime Web 与 Three.js 的封装；拖拽实现见 commit [`470120a`](https://github.com/ttktjmt/mjswan/tree/470120ace8de2ef058b563d537bc416db1078fe4) 中的 [pull.ts](https://github.com/ttktjmt/mjswan/blob/470120ace8de2ef058b563d537bc416db1078fe4/src/mjswan/template/src/core/interaction/modes/pull.ts) 与 [perturbForce.ts](https://github.com/ttktjmt/mjswan/blob/470120ace8de2ef058b563d537bc416db1078fe4/src/mjswan/template/src/core/interaction/perturbForce.ts)。
6. ttktjmt. [mjswan_playground](https://github.com/ttktjmt/mjswan_playground) 与 [MicroDuck 示例源码](https://github.com/ttktjmt/mjswan_playground/tree/main/src/mjswan_playground/microduck)、[示例说明](https://github.com/ttktjmt/mjswan_playground/blob/main/src/mjswan_playground/microduck/README.md). Walk 等策略、场景、61→14 接口和 Builder 的入口。
7. Pollen Robotics. [MicroDuck](https://github.com/pollen-robotics/microduck) 与 [microduck_rl](https://github.com/pollen-robotics/microduck_rl). 机器人与策略来源；代码按 Apache-2.0 发布，许可证见 [microduck/LICENSE](https://github.com/pollen-robotics/microduck/blob/main/LICENSE) 与 [microduck_rl/LICENSE](https://github.com/pollen-robotics/microduck_rl/blob/main/LICENSE)。
8. mjswan_playground. [LICENSE.3d-models](https://github.com/ttktjmt/mjswan_playground/blob/main/src/mjswan_playground/microduck/LICENSE.3d-models). MicroDuck 3D 模型的 CC BY-NC-SA 4.0 说明；许可证原文见 [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/)。
9. Google DeepMind. [MuJoCo](https://github.com/google-deepmind/mujoco) 与 [MuJoCo WASM](https://github.com/google-deepmind/mujoco/tree/main/wasm). 参考 [Simulation：Auxiliary Controls](https://mujoco.readthedocs.io/en/stable/programming/simulation.html) 中的 `xfrc_applied`，以及 [mjv_applyPerturbForce](https://mujoco.readthedocs.io/en/stable/APIreference/APIfunctions.html#mjv-applyperturbforce) 与 [`mjData`](https://mujoco.readthedocs.io/en/stable/APIreference/APItypes.html#mjdata) 的定义。
10. [ONNX Runtime Web](https://onnxruntime.ai/docs/tutorials/web/)、[Three.js](https://threejs.org/)、[Playwright](https://playwright.dev/python/)、[uv](https://docs.astral.sh/uv/) 与 [imageio-ffmpeg](https://github.com/imageio/imageio-ffmpeg). 浏览器端推理、渲染与复现工具。
11. [mjswan Cloud 在线示例](https://mjswan.com/s/DOGILsh). Duck / Walk / Pull。
12. 本文实验材料：[record_walk.py](/files/microduck/record_walk.py)、[walk-demo.mp4](/images/microduck/web/walk-demo.mp4)、[walk-clean.mp4](/images/microduck/web/walk-clean.mp4)、[baseline-walk-turn.mp4](/images/microduck/web/baseline-walk-turn.mp4) 与 [auto-drag.mp4](/images/microduck/web/auto-drag.mp4). 文中的截图与视频均来自本次实验；模型许可见第 8 条。
