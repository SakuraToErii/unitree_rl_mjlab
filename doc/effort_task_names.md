# Effort 任务命名

任务 ID 逐项写明训练默认配置，格式为：

`Unitree-G1-Effort-0PD-{地形}-{IMU}-{关节位置}-{关节速度}-{相位}[-HeightScan]-{历史}-{编码器}-{奖励}-{命令课程}[-TerrainCurr]`

每个字段都显式写出取值，没有“省略即默认”的字段。所有 effort 任务都输出绝对力矩动作，
Actor 均包含速度命令和上一策略动作；观测字段只描述 Actor，Critic 仍使用完整的特权观测。
所有任务的 Actor 和 Critic 都启用 EmpiricalNormalization，因此不再写进 ID。
`tests/test_effort_task.py` 会逐个解析任务 ID，并核对它和实际配置一致。

| 字段 | 取值 | 含义 |
| --- | --- | --- |
| `0PD` | — | 主动控制增益 `Kp = Kd = 0`；被动关节阻尼仍按机器人配置保留 |
| 地形 | `Flat` / `Rough` | 平地 / 随机地形 |
| IMU | `IMU` / `NoIMU` | Actor 保留 / 移除机身角速度与投影重力 |
| 关节位置 | `JPos` / `JPosNoAnkle` | Actor 观测全部 / 除四个踝关节外的受控关节相对位置；踝关节仍受控 |
| 关节速度 | `JVel` / `NoJVel` | Actor 保留 / 移除关节速度 |
| 相位 | `Phase` / `NoPhase` | Actor 保留 / 移除步态相位 |
| `HeightScan` | 仅 `Rough` | Actor 包含地形高度扫描 |
| 历史 | `H1` / `H5` | Actor 和 Critic 使用一帧 / 五帧观测（含当前帧） |
| 编码器 | `MLP` / `TimeMHA` | 展平历史 MLP / 过去帧时间自注意力加当前帧编码 |
| 奖励 | `L1Pose` | 姿态项用 L1 偏离加 `stand_still` |
| 命令课程 | `CmdCurr` / `NoCurr` | 启用命令速度课程 / 速度命令从第 0 步起使用满量程 |
| `TerrainCurr` | 仅 `Rough` | 启用地形难度课程 |

`effort-speed-posture` 分支另有 `SpeedPose` 任务，采用按速度平滑放宽的分组高斯姿态奖励。

Play 模式按原有配置关闭课程；CLI 覆盖观测、归一化或课程后，应以该次运行保存的
`params/env.yaml` 和 `params/agent.yaml` 为准。

实验目录由完整任务 ID 去掉 `Unitree-` 前缀、转小写、将连字符换成下划线得到，
每个任务独立一个目录，自动选择 checkpoint 时不会混入其他任务的运行。

任务变体在 [G1 注册入口](../src/tasks/effort/config/g1/__init__.py) 中声明。
每个 `G1EffortTask` 同时决定任务 ID、训练与 Play 观测布局，以及 PPO 的 Actor 配置。
力矩上限和站姿由 [G1 力矩配置](../src/tasks/effort/config/g1/g1_constants.py) 定义。

## 当前任务

| 任务 ID | Actor 观测项 |
| --- | --- |
| `Unitree-G1-Effort-0PD-Flat-IMU-JPos-JVel-Phase-H5-MLP-L1Pose-CmdCurr` | `base_ang_vel`, `projected_gravity`, `command`, `phase`, `joint_pos`, `joint_vel`, `actions` |
| `Unitree-G1-Effort-0PD-Flat-IMU-JPos-JVel-Phase-H5-TimeMHA-L1Pose-CmdCurr` | `base_ang_vel`, `projected_gravity`, `command`, `phase`, `joint_pos`, `joint_vel`, `actions` |
| `Unitree-G1-Effort-0PD-Flat-IMU-JPosNoAnkle-NoJVel-NoPhase-H1-MLP-L1Pose-NoCurr` | `base_ang_vel`, `projected_gravity`, `command`, `joint_pos`, `actions` |
| `Unitree-G1-Effort-0PD-Flat-IMU-JPosNoAnkle-NoJVel-NoPhase-H5-MLP-L1Pose-CmdCurr` | `base_ang_vel`, `projected_gravity`, `command`, `joint_pos`, `actions` |
| `Unitree-G1-Effort-0PD-Flat-IMU-JPosNoAnkle-NoJVel-NoPhase-H5-MLP-L1Pose-NoCurr` | `base_ang_vel`, `projected_gravity`, `command`, `joint_pos`, `actions` |
| `Unitree-G1-Effort-0PD-Flat-IMU-JPosNoAnkle-NoJVel-NoPhase-H5-TimeMHA-L1Pose-CmdCurr` | `base_ang_vel`, `projected_gravity`, `command`, `joint_pos`, `actions` |
| `Unitree-G1-Effort-0PD-Flat-IMU-JPosNoAnkle-NoJVel-NoPhase-H5-TimeMHA-L1Pose-NoCurr` | `base_ang_vel`, `projected_gravity`, `command`, `joint_pos`, `actions` |
| `Unitree-G1-Effort-0PD-Flat-NoIMU-JPos-NoJVel-NoPhase-H5-MLP-L1Pose-CmdCurr` | `command`, `joint_pos`, `actions` |
| `Unitree-G1-Effort-0PD-Flat-NoIMU-JPos-NoJVel-NoPhase-H5-TimeMHA-L1Pose-CmdCurr` | `command`, `joint_pos`, `actions` |
| `Unitree-G1-Effort-0PD-Rough-IMU-JPos-JVel-Phase-HeightScan-H5-MLP-L1Pose-CmdCurr-TerrainCurr` | `base_ang_vel`, `projected_gravity`, `command`, `phase`, `joint_pos`, `joint_vel`, `actions`, `height_scan` |
| `Unitree-G1-Effort-0PD-Rough-IMU-JPos-JVel-Phase-HeightScan-H5-TimeMHA-L1Pose-CmdCurr-TerrainCurr` | `base_ang_vel`, `projected_gravity`, `command`, `phase`, `joint_pos`, `joint_vel`, `actions`, `height_scan` |

## 无命令课程的任务

`NoCurr` 任务从第 0 步起使用 `lin_vel_x=(-2, 2)`、`lin_vel_y=(-1, 1)`、`ang_vel_z=(-1, 1)`。
三种配置都保留 IMU、隐藏四个踝关节位置，并省略关节速度和步态相位。
五帧版本可选 MLP 或 TimeMHA，单帧版本的 Actor 和 Critic 都只读取当前帧。

`train_effort_h5_mlp.sh` 启动五帧 MLP，`train_effort_h1_mlp_2cards.sh` 启动双卡单帧 MLP。

## 运行

```bash
uv run python scripts/list_envs.py --keyword Effort
```

每次训练或续训会在本次运行目录的 `training_metrics.csv` 里按进度采集最多 200 个样本。
`iteration` 沿用 checkpoint 的迭代编号，`episode_length` 和 `cumulative_reward` 分别记录 RSL-RL 最近回合的平均长度与平均回报。

## 旧名称迁移表

旧日志、checkpoint 和导出文件保留在原实验目录。兼容的 checkpoint 可用 `--checkpoint-file` 指定。
Go2、G1-23Dof 和逐关节注意力任务（JointXAttn、JointSharedXAttn、GroupTime、GroupTimeFusion）均已移除。
使用旧版逐关节注意力 checkpoint 时，请使用训练时对应的代码版本。

| 旧任务 ID | 当前任务 ID |
| --- | --- |
| `Unitree-G1-23Dof-Effort-0PD-Flat-IMU-JPos-JVel-Phase-H5-MLP-CmdCurr-ObsNorm` | 已移除，不再注册 |
| `Unitree-G1-23Dof-Effort-0PD-Flat-IMU-JPos-JVel-Phase-H5-TimeMHA-CmdCurr-ObsNorm` | 已移除，不再注册 |
| `Unitree-G1-23Dof-Effort-0PD-Rough-IMU-JPos-JVel-Phase-HeightScan-H5-MLP-CmdCurr-TerrainCurr-ObsNorm` | 已移除，不再注册 |
| `Unitree-G1-23Dof-Effort-0PD-Rough-IMU-JPos-JVel-Phase-HeightScan-H5-TimeMHA-CmdCurr-TerrainCurr-ObsNorm` | 已移除，不再注册 |
| `Unitree-G1-Effort-0PD-Flat-IMU-JPos-JVel-Phase-H5-MLP-CmdCurr-ObsNorm` | `Unitree-G1-Effort-0PD-Flat-IMU-JPos-JVel-Phase-H5-MLP-L1Pose-CmdCurr` |
| `Unitree-G1-Effort-0PD-Flat-IMU-JPos-JVel-Phase-H5-TimeMHA-CmdCurr-ObsNorm` | `Unitree-G1-Effort-0PD-Flat-IMU-JPos-JVel-Phase-H5-TimeMHA-L1Pose-CmdCurr` |
| `Unitree-G1-Effort-0PD-Flat-IMU-JPosNoAnkle-NoJVel-H1-MLP-NoCurr-ObsNorm` | `Unitree-G1-Effort-0PD-Flat-IMU-JPosNoAnkle-NoJVel-NoPhase-H1-MLP-L1Pose-NoCurr` |
| `Unitree-G1-Effort-0PD-Flat-IMU-JPosNoAnkle-NoJVel-H5-MLP-CmdCurr-ObsNorm` | `Unitree-G1-Effort-0PD-Flat-IMU-JPosNoAnkle-NoJVel-NoPhase-H5-MLP-L1Pose-CmdCurr` |
| `Unitree-G1-Effort-0PD-Flat-IMU-JPosNoAnkle-NoJVel-H5-MLP-NoCurr-ObsNorm` | `Unitree-G1-Effort-0PD-Flat-IMU-JPosNoAnkle-NoJVel-NoPhase-H5-MLP-L1Pose-NoCurr` |
| `Unitree-G1-Effort-0PD-Flat-IMU-JPosNoAnkle-NoJVel-H5-TimeMHA-CmdCurr-ObsNorm` | `Unitree-G1-Effort-0PD-Flat-IMU-JPosNoAnkle-NoJVel-NoPhase-H5-TimeMHA-L1Pose-CmdCurr` |
| `Unitree-G1-Effort-0PD-Flat-IMU-JPosNoAnkle-NoJVel-H5-TimeMHA-NoCurr-ObsNorm` | `Unitree-G1-Effort-0PD-Flat-IMU-JPosNoAnkle-NoJVel-NoPhase-H5-TimeMHA-L1Pose-NoCurr` |
| `Unitree-G1-Effort-0PD-Flat-NoIMU-JPos-NoJVel-H5-MLP-CmdCurr-ObsNorm` | `Unitree-G1-Effort-0PD-Flat-NoIMU-JPos-NoJVel-NoPhase-H5-MLP-L1Pose-CmdCurr` |
| `Unitree-G1-Effort-0PD-Flat-NoIMU-JPos-NoJVel-H5-TimeMHA-CmdCurr-ObsNorm` | `Unitree-G1-Effort-0PD-Flat-NoIMU-JPos-NoJVel-NoPhase-H5-TimeMHA-L1Pose-CmdCurr` |
| `Unitree-G1-Effort-0PD-Rough-IMU-JPos-JVel-Phase-HeightScan-H5-MLP-CmdCurr-TerrainCurr-ObsNorm` | `Unitree-G1-Effort-0PD-Rough-IMU-JPos-JVel-Phase-HeightScan-H5-MLP-L1Pose-CmdCurr-TerrainCurr` |
| `Unitree-G1-Effort-0PD-Rough-IMU-JPos-JVel-Phase-HeightScan-H5-TimeMHA-CmdCurr-TerrainCurr-ObsNorm` | `Unitree-G1-Effort-0PD-Rough-IMU-JPos-JVel-Phase-HeightScan-H5-TimeMHA-L1Pose-CmdCurr-TerrainCurr` |
| `Unitree-Go2-Effort-0PD-Flat-IMU-JPos-JVel-Phase-H5-MLP-CmdCurr-ObsNorm` | 已移除，不再注册 |
| `Unitree-Go2-Effort-0PD-Flat-IMU-JPos-JVel-Phase-H5-TimeMHA-CmdCurr-ObsNorm` | 已移除，不再注册 |
| `Unitree-Go2-Effort-0PD-Rough-IMU-JPos-JVel-Phase-HeightScan-H5-MLP-CmdCurr-TerrainCurr-ObsNorm` | 已移除，不再注册 |
| `Unitree-Go2-Effort-0PD-Rough-IMU-JPos-JVel-Phase-HeightScan-H5-TimeMHA-CmdCurr-TerrainCurr-ObsNorm` | 已移除，不再注册 |
| `Unitree-G1-Effort-Flat` | `Unitree-G1-Effort-0PD-Flat-IMU-JPos-JVel-Phase-H5-MLP-L1Pose-CmdCurr` |
| `Unitree-G1-Effort-Flat-MHA` | `Unitree-G1-Effort-0PD-Flat-IMU-JPos-JVel-Phase-H5-TimeMHA-L1Pose-CmdCurr` |
| `Unitree-G1-Effort-Rough` | `Unitree-G1-Effort-0PD-Rough-IMU-JPos-JVel-Phase-HeightScan-H5-MLP-L1Pose-CmdCurr-TerrainCurr` |
| `Unitree-G1-Effort-Rough-MHA` | `Unitree-G1-Effort-0PD-Rough-IMU-JPos-JVel-Phase-HeightScan-H5-TimeMHA-L1Pose-CmdCurr-TerrainCurr` |
| `Unitree-G1-23Dof-Effort-Flat` | 已移除，不再注册 |
| `Unitree-G1-23Dof-Effort-Flat-MHA` | 已移除，不再注册 |
| `Unitree-G1-23Dof-Effort-Rough` | 已移除，不再注册 |
| `Unitree-G1-23Dof-Effort-Rough-MHA` | 已移除，不再注册 |
| `Unitree-Go2-Effort-Flat` | 已移除，不再注册 |
| `Unitree-Go2-Effort-Flat-MHA` | 已移除，不再注册 |
| `Unitree-Go2-Effort-Rough` | 已移除，不再注册 |
| `Unitree-Go2-Effort-Rough-MHA` | 已移除，不再注册 |
| `Unitree-G1-Effort-Flat-Partial` | `Unitree-G1-Effort-0PD-Flat-NoIMU-JPos-NoJVel-NoPhase-H5-MLP-L1Pose-CmdCurr` |
| `Unitree-G1-Effort-Flat-Partial-MHA` | `Unitree-G1-Effort-0PD-Flat-NoIMU-JPos-NoJVel-NoPhase-H5-TimeMHA-L1Pose-CmdCurr` |
| `Unitree-G1-Effort-Flat-Partial-XAttn` | 已移除，不再注册 |
| `Unitree-G1-Effort-Flat-Partial-Phase1` | `Unitree-G1-Effort-0PD-Flat-IMU-JPosNoAnkle-NoJVel-NoPhase-H5-MLP-L1Pose-CmdCurr` |
| `Unitree-G1-Effort-Flat-Partial-Phase1-MHA` | `Unitree-G1-Effort-0PD-Flat-IMU-JPosNoAnkle-NoJVel-NoPhase-H5-TimeMHA-L1Pose-CmdCurr` |
| `Unitree-G1-Effort-Flat-Partial-Phase1-XAttn` | 已移除，不再注册 |
| `Unitree-G1-Effort-Flat-Partial-NoAnkle-XAttn` | 已移除，不再注册 |
| `Unitree-G1-Effort-Flat-Partial-Phase1-XAttn-NoCurriculum-FP32` | 已移除，不再注册 |
