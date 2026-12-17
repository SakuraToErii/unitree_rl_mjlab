# Unitree RL Mjlab

基于 [mjlab](https://github.com/mujocolab/mjlab.git) 与 MuJoCo 的机器人强化学习框架，支持 Unitree Go2、G1、G1-23Dof 与 Tiangong3（TK3）。

## 安装

环境安装与依赖配置见 [doc/setup.md](doc/setup.md)。

## 常用命令

列出全部已注册任务（含速度跟踪、动作模仿、0-PD effort）：

```bash
uv run python scripts/list_envs.py
uv run python scripts/list_envs.py --keyword Effort
```

### 训练与回放

```bash
# 速度跟踪
uv run python scripts/train.py Unitree-G1-Flat --env.scene.num-envs=4096
uv run python scripts/train.py Unitree-G1-Flat --gpu-ids '[0,1]' --env.scene.num-envs=4096
uv run python scripts/play.py Unitree-G1-Flat --checkpoint_file=logs/rsl_rl/<exp>/<run>/model_xx.pt

# 动作模仿（先用 scripts/csv_to_npz.py 生成 npz）
uv run python scripts/csv_to_npz.py \
  --input-file src/assets/motions/g1/dance1_subject2.csv \
  --output-name dance1_subject2.npz --input-fps 30 --output-fps 50 --robot g1
uv run python scripts/train.py Unitree-G1-Tracking-No-State-Estimation \
  --motion_file=src/assets/motions/g1/dance1_subject2.npz --env.scene.num-envs=4096
uv run python scripts/play.py Unitree-G1-Tracking-No-State-Estimation \
  --motion_file=src/assets/motions/g1/dance1_subject2.npz --checkpoint_file=logs/rsl_rl/<exp>/<run>/model_xx.pt
```

- 完整 CLI 参数请运行 `uv run python scripts/train.py Unitree-G1-Flat --help`。
- 本地默认 TensorBoard：`uv run tensorboard --logdir logs/rsl_rl`（W&B 使用 `--agent.logger wandb`）。
- 速度和 effort 任务在 checkpoint 同级导出 `<run_dir>.onnx`；tracking 在同级 `exported/policy.onnx` 导出。

## 实物与 MuJoCo C++ 部署

前置依赖：[cyclonedds](https://github.com/eclipse-cyclonedds/cyclonedds.git)、[unitree_sdk2](https://github.com/unitreerobotics/unitree_sdk2.git)。

> [!WARNING]
> `deploy/` C++ 控制器目前仅支持 `JointPositionAction`（PD 位置策略）；0-PD effort 导出的力矩 ONNX 不可直接部署到实机。

1. 吊装启动机器人至 `零力矩模式`，遥控器按 `L2+R2` 进入 `调试模式`（阻尼态）。
2. 网线直连主机并配置静态 IP：`192.168.123.222 / 255.255.255.0`，用 `ifconfig` 确认网卡名。
3. 将 `policy.onnx` 放入 `deploy/robots/g1/config/policy/velocity/v0/exported`，编译：
   ```bash
   cd deploy/robots/g1 && mkdir -p build && cd build && cmake .. && make
   ```
4. 仿真验证（需先编译 `simulate/` 并连接手柄）：
   ```bash
   ./simulate/build/unitree_mujoco
   ./deploy/robots/g1/build/g1_ctrl --network=lo
   ```
5. 实物运行：`./deploy/robots/g1/build/g1_ctrl --network=<nic>`。

## 测试与检查

```bash
uv run pytest -q
ruff check src/ scripts/ tests/
```
