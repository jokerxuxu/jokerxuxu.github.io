---
title: "Datawhale Hello Robot Task03｜规划与导航：从代价地图到关节轨迹"
date: 2026-12-23T22:45:00+08:00
summary: "底盘用 Nav2 在代价地图上搜索并持续更新速度，机械臂用 MoveIt 2 在关节空间采样并下发带时间的轨迹。记录 Task03 的两次实验、FreeGPU 复现和一次关节反馈排障。"
tags: ["机器人", "ROS 2", "Nav2", "MoveIt 2", "Isaac Sim", "规划与导航", "学习笔记"]
categories: ["学习笔记"]
series: ["Hello Robot"]
series_order: 3
ShowPostNavLinks: false
math: true
ShowToc: true
mermaid: true
---

> 本文是 Datawhale《Hello Robot：从零入门机器人开发与具身智能》组队学习 Task03 的工程笔记。任务要求跑通第 10 章底盘规划与第 11 章机械臂规划的基础实验，并比较 Nav2 与 MoveIt 2 的规划流程。教程见[课程仓库](https://github.com/datawhalechina/hello-robot)，代码见 [code_chapter10_2](https://github.com/datawhalechina/hello-robot/tree/main/code/code_chapter10_2) 和 [code_chapter11_2](https://github.com/datawhalechina/hello-robot/tree/main/code/code_chapter11_2)。记录于 2026-12-23。


G2 底盘绕障和机械臂抓取都需要求解无碰撞路径。两者的主要区别在于**如何描述机器人构型、如何判定碰撞，以及规划结果如何转化为执行指令**。

| 比较维度 | 移动底盘 · Nav2 | 机械臂 · MoveIt 2 |
|---|---|---|
| 任务目标 | 到达指定位置并对准航向 | 绕过黄色阻挡物，抓取并抬升红色物块 |
| 配置变量 | 平面位姿 $(x,y,\theta)$ | 关节角向量 $\mathbf q$ |
| 本例搜索空间 | NavFn 在二维代价栅格上搜索 | RRT-Connect 在右臂关节空间中采样 |
| 碰撞约束 | 底盘占地范围与周围障碍物 | 各连杆与环境、连杆之间的碰撞 |
| 执行接口 | 通过 `/cmd_vel` 持续发布速度 | 通过 `FollowJointTrajectory` 下发带时间的关节轨迹 |
| 状态反馈 | 里程计、激光扫描和坐标变换 | 关节状态、连杆位姿和控制器执行结果 |

## 1. 从几何路径到可执行运动

**路径** $\mathbf q(s)$ 描述机器人依次经过哪些构型，$s\in[0,1]$ 表示路径进度。引入时间规律 $s(t)$ 后得到**轨迹** $\mathbf q(t)=\mathbf q(s(t))$。由链式法则，

$$
\dot{\mathbf q}=\mathbf q'(s)\dot s,\qquad
\ddot{\mathbf q}=\mathbf q''(s)\dot s^2+\mathbf q'(s)\ddot s.
$$

即使几何路径保持不变，通过弯道时提高速度也会放大曲率项引起的加速度。因此，几何无碰撞只解决了路径可行性的一部分。底盘还要根据实时障碍调整速度，机械臂还要满足各关节的速度和加速度限制。

## 2. 移动底盘规划与 Nav2

### 2.1 导航闭环

第 10 章包含自编导航器 `code_chapter10_1` 和标准 Nav2 工程 `code_chapter10_2`。前者用于理解各算法的输入与输出，本次实验运行后者。课程场景使用预先生成的地图，由仿真桥提供位姿与传感器信息。

![移动底盘导航闭环（课程原图，联网加载）](https://datawhalechina.github.io/hello-robot/assets/mobile_base_navigation_closed_loop.CYXUPWEa.svg)

| 层级 | 主要输入 | 输出及用途 |
|---|---|---|
| 地图与代价地图 | 静态地图、激光扫描、机器人尺寸 | 栅格通行代价，供路径搜索和局部避障使用 |
| 全局规划 | 当前位姿、目标位姿、全局代价地图 | 全局参考路径 `/plan` |
| 路径优化（可选） | 栅格折线、碰撞约束 | 减小折角或重采样，修改后仍需校验碰撞 |
| 局部规划 | 当前速度、全局路径、局部代价地图 | 候选速度对应的短时预测轨迹 |
| 轨迹跟踪 | 路径偏差、目标偏差、可行速度 | 当前周期的底盘速度指令 |
| 底盘控制 | 纵向、横向和偏航速度 | 各轮转向角与驱动角速度 |

表中按功能分层。实验中的 DWB 在同一次候选轨迹评价中兼顾局部避障和路径跟踪。控制器每周期重新决策，实际运动又通过里程计和传感器反馈到下一周期。

### 2.2 占据栅格与代价地图

占据栅格描述某个位置是否被障碍物占据。代价地图进一步给出通过该区域的代价。例如，底盘中心可以通过一条狭缝，但车体边缘可能与墙壁干涉，因此需要结合机器人尺寸评估净空。

- **静态层**从已知地图读取墙体和固定障碍物。
- **障碍层**根据激光扫描标记障碍物，并沿可见射线清除过期观测。
- **膨胀层**使靠近障碍物的栅格具有较高代价，引导规划路径保留安全间距。

全局代价地图用于选择绕行方向，局部代价地图随机器人移动而更新。以周期移动的蓝色障碍物为例，激光扫描更新的是当前观测，DWB 向前推演的是机器人运动。仅凭这两步无法推断障碍物未来的完整运动轨迹。

### 2.3 全局路径搜索与 A*

课程仓库的 NavFn 配置启用了 `use_astar: true`。底盘实际位姿包含偏航角，但该全局规划器主要在二维栅格上搜索。目标朝向还需要在执行阶段满足。

A* 按估计总代价选择待扩展节点：

$$
f(n)=g(n)+h(n).
$$

其中 $g(n)$ 为从起点到节点 $n$ 的累计代价，$h(n)$ 为从该节点到目标的启发式估计。计算边代价时计入栅格代价后，较长但远离障碍物的路线也可能更优。令 $h=0$ 即得到 Dijkstra 的搜索顺序。

搜索时维护待扩展节点集合。对当前节点的邻居计算候选累计代价，若更低则更新代价和前驱。标准图搜索可沿前驱回溯路径，NavFn 则利用栅格势场提取路径。两种表达都将离散地图上的代价传播转化为连续运动可参考的路线。

### 2.4 局部控制与 DWB

DWB 在速度约束下采样候选指令 $\mathbf u=(v_x,v_y,\omega)$。若线速度在车体坐标系中表示，底盘在地图坐标系中的运动学关系为

$$
\begin{bmatrix}\dot x\\\dot y\\\dot\theta\end{bmatrix}
=
\begin{bmatrix}
\cos\theta&-\sin\theta&0\\
\sin\theta&\cos\theta&0\\
0&0&1
\end{bmatrix}
\begin{bmatrix}v_x\\v_y\\\omega\end{bmatrix}.
$$

1. 根据当前速度和加速度限制筛选可达速度。
2. 从当前位姿出发，数值积分得到各候选速度对应的短时轨迹。
3. 排除碰撞等非法轨迹，对其余轨迹计算加权代价 $J(\tau)=\sum_k w_k C_k(\tau)$。
4. 输出最优候选的当前速度，收到新观测后重新评价。

课程配置中，控制频率为 20 Hz，预测时域为 1.5 s。即每隔约 0.05 s 更新一次决策，每次向前评估 1.5 s 的运动。评分项包括障碍代价、路径与目标的距离和朝向、振荡抑制及终点转向。以上为仓库配置值，实际运行频率受仿真步进与计算负载影响。

### 2.5 从底盘速度到轮组指令

第 10 章复用了第 4 章的四轮独立转向模型。设第 $i$ 个轮心相对底盘参考点的位置为 $(x_i,y_i)$，由刚体速度关系可得

$$
\mathbf v_i=
\begin{bmatrix}v_x-\omega y_i\\v_y+\omega x_i\end{bmatrix},\qquad
\delta_i=\operatorname{atan2}(v_{iy},v_{ix}),\qquad
\dot\phi_i=\frac{\lVert\mathbf v_i\rVert}{r}.
$$

这里 $r$ 为轮半径。理想纯滚动条件下，轮组方向与轮心速度一致。实际控制中可将转角调整 $\pi$ 并反转驱动方向，以缩短转向行程。轮心速度接近零时应避免由方向不定引起的转向抖动。

### 2.6 实验结果

底盘从约 $(-3.6,-3.3)$ m 出发，目标为 $(3.6,3.2)$ m，目标偏航角为 $1.57$ rad。场景中包含三个固定障碍物和一个周期运动的障碍物。

![Nav2 绕障过程](/images/hello-robot/task03/nav2.png)

*图 1　底盘绕障。绿色线表示全局参考路径，红色扫描线反映激光观测，障碍物周围的彩色区域表示代价分布。*

![Nav2 到达终点](/images/hello-robot/task03/arrival.png)

*图 2　底盘到达目标区域后的 RViz 画面。*

导航客户端返回状态码 4，行为树日志记录 `Goal succeeded`。最后一次反馈的剩余距离为 0.12 m，恢复次数为 0。该距离是最后一次反馈值，不能直接作为最终定位误差。恢复次数为零也不代表途中没有更新路径。

## 3. 机械臂规划与 MoveIt 2

### 3.1 从末端目标到关节配置

右臂以 $\mathbf q=[q_1,\ldots,q_n]^\mathsf T$ 描述关节构型。给定末端期望位姿 $T_d$，逆运动学求解满足正运动学关系的关节配置：

$$
T_{\mathrm{base}}^{\mathrm{ee}}(\mathbf q_g)=T_d,\qquad
\mathbf q_{\min}\leq\mathbf q_g\leq\mathbf q_{\max}.
$$

逆运动学求得一个可达终点后，还需要从当前关节状态规划到该终点。即使起点与终点均无碰撞，直接插值仍可能使肘部扫过黄色阻挡物。为此，MoveIt 2 通过 Planning Scene 统一维护机器人状态、环境几何及允许碰撞关系。

| 组件 | 实验中的职责 |
|---|---|
| URDF / SRDF | 描述连杆、关节、碰撞几何、规划组和语义信息 |
| KDL | 根据末端位姿求解候选关节配置 |
| Planning Scene | 维护场景并支持自碰撞及环境碰撞检测 |
| OMPL / RRT-Connect | 在关节空间搜索可行路径 |
| Move Group | 组织规划请求、轨迹处理与执行 |
| 控制器桥接节点 | 接收轨迹执行请求，将指令传给 Isaac Sim 并转发状态 |

### 3.2 RRT-Connect 双向采样规划

RRT-Connect 分别从起始构型与目标构型建立两棵树。每次向随机采样点扩展一棵树，再尝试让另一棵树连续向新节点靠近。

1. **采样与最近邻搜索**　在关节限位内采样 $\mathbf q_r$，从树中寻找最近节点 $\mathbf q_n$。
2. **单步扩展**　沿采样方向移动不超过步长 $\eta$。对普通欧氏关节坐标，令 $\mathbf d=\mathbf q_r-\mathbf q_n$，当 $\lVert\mathbf d\rVert>0$ 时，

   $$
   \mathbf q_{\mathrm{new}}=\mathbf q_n+
   \min\left(1,\frac{\eta}{\lVert\mathbf d\rVert}\right)\mathbf d.
   $$

3. **边有效性检测**　检查扩展段的中间构型。离散检查分辨率过低时，窄小障碍可能被跳过。
4. **双树连接**　另一棵树向新节点反复扩展，直至连接成功或被障碍阻挡。若受阻则交换两棵树的角色继续搜索。
5. **轨迹生成**　连接后拼接两条分支，经过路径简化和时间参数化，生成带时间戳的关节轨迹。

RRT-Connect 通常以快速获得可行解为目标，不保证路径最短。比较不同规划结果时，应同时考虑规划时间、关节路径长度、最小碰撞间距和执行时间。

### 3.3 关节反馈与轨迹执行

{{< mermaid >}}
flowchart TD
    A[Isaac Sim] -->|/chapter11/isaac_joint_states| B[控制器桥接节点]
    B -->|/joint_states| C[Move Group]
    B -->|/joint_states| D[Robot State Publisher]
    D -->|连杆 TF| E[RViz]
    C -->|规划场景与轨迹| E
    C -->|FollowJointTrajectory| B
    B -->|关节指令| A
{{< /mermaid >}}

执行前，MoveIt 2 需要用最新关节反馈检查机器人当前状态与规划轨迹起点是否一致。若反馈缺失，规划器仍可能生成路径，但执行管理器会中止下发。本次调试中曾出现 24 个轨迹点已生成、执行却返回 `ABORTED` 的情况。

### 3.4 实验结果

抓取任务采用已知的红色物块位姿。头部深度信息用于更新环境占据信息，本次结果不用于评价视觉识别精度。

| 阶段 | 规划目标 | 本次轨迹点数 |
|---|---|---:|
| 回到 HOME | 建立统一初始构型 | 24 |
| 绕障接近 | 绕过黄色阻挡物，运动至预抓取位姿 | 139 |
| 进入抓取点 | 根据物块位姿完成末端接近 | 13 |
| 夹持后抬升 | 保持夹持并抬升物体 | 16 |

![MoveIt 2 机械臂规划](/images/hello-robot/task03/moveit2.png)

*图 3　右臂绕障与抓取规划。检查整条运动链与障碍物的相对位置，尤其是末端接近目标时的前臂姿态。*

![机械臂抬升](/images/hello-robot/task03/lift.png)

*图 4　夹持后抬升。任务日志确认红色物体抓取完成，规划轨迹避开黄色阻挡物。*

四个阶段均使用 `RRTConnectkConfigDefault`。绕障接近阶段的输出点数最多，但轨迹点数受插值和后处理影响，不能据此推断采样树节点数或计算耗时。

## 4. FreeGPU 云端复现

本次运行环境为 Ubuntu 22.04、ROS 2 Humble、Isaac Sim 和 NVIDIA L40。通过 JupyterLab 终端运行程序，Isaac Sim 使用无头模式，RViz 显示在 FreeGPU Desktop。以下命令按独立终端整理，适用于该实例已构建的工程。

### 4.1 环境与构建

每个新终端先执行：

```bash
cd /root/hello-robot
export ISAAC_SIM_ROOT=/root/isaacsim
export RMW_IMPLEMENTATION=rmw_fastrtps_cpp
export ROS_DOMAIN_ID=0
N=code/code_chapter10_2
A=code/code_chapter11_2
```

本次桌面为 `:20`，新实例需在桌面终端用 `echo "$DISPLAY"` 确认。首次构建或修改配置后，在独立构建终端执行对应脚本：

```bash
bash "$N/build_nav2.sh"
bash "$A/build_moveit.sh"
```

仿真终端使用 Isaac Sim 自带的 Python 环境。将系统 ROS 2 的环境加载限制在构建、规划和检查终端，减少 Python 依赖冲突。

### 4.2 底盘导航

```bash
# 终端 1，等待 Nav2 Bridge 开始发布传感器数据
bash "$N/run_nav2_bridge.sh" --headless

# 终端 2，启动 Nav2 和 RViz
export DISPLAY=:20
bash "$N/run_nav2.sh"

# 终端 3，确认节点为 active 后发送目标
source /opt/ros/humble/setup.bash
bash "$N/check_nav2.sh"
ros2 lifecycle get /bt_navigator
bash "$N/send_goal.sh" --x 3.6 --y 3.2 --yaw 1.57 --startup-timeout 60
```

若地图加载后机器人不动，按 `/clock`、`/odom`、`/scan`、`map → base_link`、`/plan`、`/cmd_vel` 的顺序检查。结束后在对应终端按 Ctrl+C 停止导航和仿真，再切换章节。

### 4.3 机械臂抓取

```bash
# 终端 1，等待出现“等待 MoveIt 2 规划和执行命令”
bash "$A/run_moveit_bridge.sh" --headless

# 终端 2
export DISPLAY=:20
bash "$A/run_moveit.sh"

# 终端 3，检查关节反馈与末端坐标变换
source /opt/ros/humble/setup.bash
bash "$A/check_moveit.sh"
timeout 8 ros2 topic echo /joint_states --once
timeout 5 ros2 run tf2_ros tf2_echo arm_base_link gripper_r_center_link

# 确认收到完整关节数据、TF 连通后执行
bash "$A/run_pick.sh"
```

### 4.4 本次故障定位

| 现象 | 检查依据 | 处理方法 |
|---|---|---|
| 能规划但无法执行 | 启动的是第 10 章底盘桥，无法提供机械臂关节反馈 | 切换到第 11 章仿真桥 |
| 同名节点各出现两次 | 两个 MoveIt 启动器和两个 RViz 窗口同时存在 | 核对进程号，停止旧启动器，保留一套 |
| 静态 TF 正常，夹爪与基座不连通 | 原始关节话题发布者数量为 0，仿真停在初始化阶段 | 在独立环境中重启仿真，确认原始话题有发布者后再检查转发 |
| 桌面卡顿、反复重连 | 仿真、可视化和远程桌面同时运行 | 仿真使用无头模式，保留单个 RViz，通过网页终端运行和截图 |

```bash
ros2 node list | sort | uniq -c
ros2 topic info /chapter11/isaac_joint_states -v
ros2 topic info /joint_states -v
ros2 action info /right_arm_controller/follow_joint_trajectory
```

当原始话题没有发布者时，优先检查 Isaac Sim 是否已完成初始化。若原始话题有数据而标准话题为空，再检查转发节点。两者均有数据时，再核对关节名称、时间戳和轨迹起点。此次重启后反馈恢复，尚未单独验证导致首次初始化停滞的具体原因。

## 5. 本章小结

底盘导航将全局路径作为持续更新速度的参考，机械臂规划则将关节路径转化为带时间约束的轨迹。两者都依赖实时状态反馈。实验中应分别核验**规划是否成功、控制器是否执行、任务目标是否完成**。本次导航以目标成功回执为依据，抓取以四段轨迹执行结果及物体抬升状态为依据。

## 参考资料与实验记录

- [第 10 章　移动底盘规划基础与 Nav2 框架](https://datawhalechina.github.io/hello-robot/chapter10/)
- [第 11 章　机械臂规划与 MoveIt 2](https://datawhalechina.github.io/hello-robot/chapter11/)
- [Nav2 参数配置](https://github.com/datawhalechina/hello-robot/blob/main/code/code_chapter10_2/config/nav2_params.yaml)
- [机械臂仿真与桥接源码](https://github.com/datawhalechina/hello-robot/tree/main/code/code_chapter11_2)
- [本次实验日志摘录](/files/hello-robot/task03-results.txt) · [打卡简版](/files/hello-robot/task03-checkin.md) · [系列目录](/zh/series/hello-robot/)
