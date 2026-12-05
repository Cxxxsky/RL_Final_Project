# Robust Reinforcement Learning for Nero Manipulation
**Observation History and Delay Randomization for Sim-to-Real Transfer**

*Reinforcement Learning Course Final Project*  
**Team Members**: Yuxuan Yang (`260010062`), Shuguo Hu (`260010019`), Zhiqi Zhang (`260010129`), Xinzhe Du (`260010166`), Zhanhong Lin (`260010153`)

<!-- RELAY_STATUS_START -->

### 📡 实时接龙进度看板（进度：`████████░░░░` 4/6 · 67%｜最近更新：`2026-12-05 17:15 (UTC+8)`）

> 🔥 **当前持棒：第 4 棒 · Xinzhe Du (`260010166`)** — 四维未见扰动评测、统计出图与本地 4090 感知推理封装  
> 📂 专属目录：`eval/, report/figures/, deploy/perception_inference.py` ｜ ⏰ 建议窗口：周六 13:30 – 周日 08:30  
> 💻 **完成后一键交棒**：`python scripts/handoff.py --stage 4 --note "填写你的完成备注" --push`

| 阶段 | 负责人 | 状态 | Git Tag | 更新时间 | 交棒备注 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **第 1 棒** | Yuxuan Yang | ✅ 已完成 | `stage-1-env-ready` | `2026-12-03 22:05` | 完成全局配置、8维/2维冻结接口、MuJoCo/MJX双后端推块环境与报告2.1节，verify_stage1全项通过。 |
| **第 2 棒** | Zhiqi Zhang | ✅ 已完成 | `stage-2-ppo-ready` | `2026-12-03 23:07` | Group A 3 seeds × 20M steps 全部完成；PPO 管线+容量对齐网络+verify_stage2 6/6 通过；奖励权重已冻结并写入 configs/default.yaml，B/C/D 必须沿用；导出 checkpoints/group_A/seed_0-2.npz 与训练曲线，确定性成功率 75/56/40%（均值57%）；报告2.2已填；详见 train/README.md 与 checkpoints/group_A/README.md。 |
| **第 3 棒** | Zhanhong Lin | ✅ 已完成 | `stage-3-ablation-ready` | `2026-12-04 01:21` | Zhanhong Lin完成延迟/噪声/域随机化与K5历史包装；B/C/D共9个模型各20,029,440步；RTX5060本地CUDA训练；verify_stage3通过，报告2.3与复现记录已补齐。 |
| **第 4 棒** | Xinzhe Du | 🏃 进行中 (当前持棒) | `stage-4-eval-4090-ready` | `2026-12-04 01:21` | 待第 3 棒完成后接力：跑完四类未见扰动测试集出图，并在 RTX 4090 封装相机定位与本地推理。 |
| **第 5 棒** | Shuguo Hu | ✅ 已完成 | `stage-5-hardware-ready` | `2026-12-05 17:15` | 按负责人要求标注完成。pyAgxArm 真机控制代码已提交并通过离线验证。仓库尚无延迟实测与 A/B/C/D 四组重复真机测试记录。 |
| **终棒统合** | Yuxuan Yang | ⏳ 待接力 | `v1.0-final-submission` | `-` | 待第 5 棒完成后收官：整合全文报告、图表与展示文稿并完成课程提交。 |

*💡 交互式可视化网页看板：克隆仓库后可直接用浏览器打开 [`docs/index.html`](docs/index.html)（若已开启 GitHub Pages 则每次 Push 自动发布在线网页）。*
<!-- RELAY_STATUS_END -->

---

## 1. 项目核心目标与四组消融矩阵

本项目围绕 AgileX **Nero** 机械臂固定末端高度与姿态的二维平面推块任务（Planar Cube Pushing），系统性验证**短窗口观测-动作历史（Observation-Action History）**与**训练期延迟/动力学随机化（Training-Time Randomization）**在面对未见传感器/执行器延迟与感知偏置时的鲁棒性及交互增益。

四个实验组严格保持**相同的交互步数预算（`20M` steps）**、**完全一致的奖励函数**与**参数量匹配的网络容量（~69K 参数）**，每组独立训练 **3 个随机种子（`seeds = [0, 1, 2]`）**：

| 实验组 | 短历史上下文 (`K=5`) | 训练期随机化 (延迟 + 噪声 + 动力学) | 实验目的 |
| :--- | :---: | :---: | :--- |
| **Group A** | 否 (`8-dim` Current MLP) | 否 | 名义环境 PPO 基准参照 (Nominal Reference) |
| **Group B** | 否 (`8-dim` Current MLP) | 是 | 单独评估训练期随机化的效果 |
| **Group C** | 是 (`40-dim` History MLP) | 否 | 单独评估时序历史记忆的效果 |
| **Group D** | 是 (`40-dim` History MLP) | 是 | 评估历史记忆与随机化的联合鲁棒性与交互效应 |

---

## 2. 72 小时“五棒单线接龙” GitHub 协作总方案

为避免多人同时修改同一分支引发的代码冲突与接口不一致，全组采用**单线接龙（Sequential Relay）**开发模式：
- **唯一主分支写入锁**：同一时间窗口仅由当前持棒成员修改仓库并推送至 `main` 分支。
- **模块目录解耦**：每一棒拥有明确的专属写入目录，不破坏前序已冻结代码。
- **交棒自检制**：每一棒推送前必须运行对应的 `scripts/verify_stageX.py` 通过验证，打上指定 `git tag` 后在群内通知下一棒执行 `git pull`。
- **报告随棒同步撰写**：第 2–5 棒在提交代码时，同步将本模块对应的半页方法或实验结果填入 `report/REPORT_DRAFT.md` 预留位置，最后统一合成终稿。

### 五棒接力时刻表与职责分工

| 棒次 | 负责人 | 建议时间窗口 | Git Tag | 专属目录 | 核心交付物与随棒报告章节 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **第 1 棒** | **Yuxuan Yang** | 周四 22:00 – 周五 09:00 | `stage-1-env-ready` | `configs/`, `env/`, `report/`框架 | 仓库架构初始化、全局配置与冻结接口契约 (`interface_spec.py`)、MuJoCo/MJX 平面推块基础环境 (`nero_push_base_env.py` / `mjx_nero_push_env.py`)、`verify_stage1.py` 及报告第 2.1 节 |
| **第 2 棒** | **Zhiqi Zhang** | 周五 09:00 – 周五 22:30 | `stage-2-ppo-ready` | `train/`, `checkpoints/group_A/` | 云端 H100 PPO 并行训练脚本、共享奖励确认、容量对齐的 `CurrentMLP` 与 `HistoryMLP` 定义、`.npz` 权重导出、**Group A（3 seeds）** 收敛权重与训练曲线、报告第 2.2 节 |
| **第 3 棒** | **Zhanhong Lin** | 周五 22:30 – 周六 13:30 | `stage-3-ablation-ready` | `wrappers/`, `checkpoints/group_{B,C,D}/` | 观测延迟缓冲 (`ObservationBuffer`)、执行动作队列 (`ActionQueue`)、感知噪声、固定分布域随机化与 `HistoryStack` (`K=5`) Wrapper；在 H100 上完成 **Group B / C / D × 3 seeds（共 9 个模型）** 训练入库、报告第 2.3 节 |
| **第 4 棒** | **Xinzhe Du** | 周六 13:30 – 周日 08:30 | `stage-4-eval-4090-ready` | `eval/`, `report/figures/`, `deploy/`(感知推理) | 四大未见测试集（`nominal`, `unseen_delays`, `sensing_bias`, `combined_perturbations`）批量评测、带单种子散点与分布区间的统计图表、Failure Analysis、生成 `checkpoints/best_for_real.json`、在 **RTX 4090** 上完成本地可视化与相机感知/策略推理模块 (`deploy/perception_inference.py`)、报告第 3 节 |
| **第 5 棒** | **Shuguo Hu** | 周日 08:30 – 周日 19:30 | `stage-5-hardware-ready` | `deploy/`(硬件控制), `results/hardware/` | **Nero 实体机械臂** `pyAgxArm` 20Hz 安全控制回路搭建、硬件通信延迟实测记录、与第 4 棒感知推理模块联调并在统一初始位下完成 A/B/C/D 代表性冻结策略重复推块试验与 Demo 视频录制（含 Proposal 预设的仿真兜底保护）、报告第 4 节 |
| **终棒统合** | **Yuxuan Yang** | 周日 19:30 – 周日 21:30 | `v1.0-final-submission` | `report/` | 全文统稿（撰写摘要、引言、结论，统一图表与引用格式）、展示文稿（Slides）汇总与最终提交核验 |

---

## 3. 本地 RTX 4090（Xinzhe Du）与 Nero 机械臂（Shuguo Hu）协同说明

> 第四棒相机回放与感知推理实际在云端 RTX 5090 验证。评测、选模和复现材料见[第四棒评测与交付索引](results/stage4/README.md)。

针对本地 **RTX 4090 主机（Xinzhe Du 处）** 与 **Nero 机械臂硬件（Shuguo Hu 处）** 的物理分布，第 4 棒与第 5 棒采用标准解耦接口 `deploy/perception_inference.py`（输入相机图像/方块坐标，调用 `FrozenMLPPolicy` 输出受限平面位移 `delta_xy`），支持以下两种无缝衔接方式：

1. **同场联调模式（优先推荐）**：周日早第 4 棒交棒后，在机械臂所在场地将相机与 Nero 控制器接入 4090 主机（或局域网低延迟直连），直接运行完整的“4090 相机定位 + 策略推理 + `pyAgxArm` 平面步进”闭环完成每组 5 次重复测试与视频录制。
2. **轻量跨机协同模式（免搬运备选）**：由于第 2/3 棒统一采用 `env.interface_spec.save_policy_npz` 导出纯 NumPy 权重（单次前向推理耗时 `< 0.2 ms`，零深度学习框架依赖），Xinzhe Du 在第 4 棒用 RTX 4090 完成高保真可视化渲染回放与 OpenCV/AprilTag 定位标定代码验证并推上 GitHub；Shuguo Hu 在第 5 棒 `git pull` 后，直接在连接机械臂与相机的控制机上零配置运行同一套轻量感知+推理闭环驱动 `pyAgxArm`。
3. **风险兜底机制**：严格遵循 Proposal 第 40 行约定，若真机联调遇到突发硬件通信/固件异常，立即将单独标注的仿真对比演示与真机已测通信延迟数据并列呈现，确保按时高质量交付。

---

### 在 Windows 上运行 Nero 真机试验

将本仓库克隆到 `nero_gpt_control` 目录下，或将 `NERO_CONTROL_ROOT` 指向已有的 `nero_gpt_control` 工作区。入口复用该工作区的 `.venv-act`、官方 `pyAgxArm`、`agx_cando` 和七轴安全检查。

1. 执行 `./run.ps1 --hardware-check` 查看关节、夹爪和法兰反馈。该命令只读反馈。
2. 将推头和方块放在各组共用的初始位置。推头须处在 `configs/default.yaml` 的 `init_ee_*` 范围内，方块距目标至少 8 cm。使用现场已有的推块姿态和几何参数。
3. 在第 4 棒感知模块中提供一个无参数、非阻塞的读取函数。函数返回 `((cube_x, cube_y), capture_monotonic_s)`。坐标是 Nero 基座坐标系下的米值，时间来自采图时的 `time.monotonic()`。`--perception` 接受 `模块:函数`。
4. 每次运行一个试验，随后重新摆放推头和方块。替换下列参数占位符，再对选定的 A、B、C、D 组权重各运行 5 次。

```powershell
./run.ps1 --checkpoint checkpoints/group_A/seed_0.npz --perception deploy.perception_inference:read_cube `
    --target-xy TARGET_X TARGET_Y --flange-plane FLANGE_Z ROLL PITCH YAW `
    --pusher-offset-xy OFFSET_X OFFSET_Y
```

`--flange-plane` 指定法兰在 Nero 基座坐标系下的固定高度与欧拉角，单位为米和弧度。`--pusher-offset-xy` 指定该姿态下从法兰原点指向推头的平面偏移，单位为米。

每次试验在 `results/hardware/nero_*.json` 保存首次进入目标区域的时间、末帧误差和逐步反馈。`sdk_send_ms` 记录 `move_l` 调用耗时，`flange_feedback_age_ms` 记录读取时反馈已有多久。两项的测量范围均在本机一侧。

## 4. 冻结版技术接口契约（全组严格对齐，禁止私改）

所有常量与工具函数已封装在 `env/interface_spec.py` 与 `configs/default.yaml` 中：

- **控制频率与回合长度**：`20 Hz`（`dt = 0.05 s`，内部物理子步 `10 × 0.005 s`），单回合 `max_episode_steps = 100`（`5.0 s`）。
- **单帧观测向量 `obs`（`shape=(8,)`, `float32`）**：
  - `obs[0:2]`：`ee_rel_ws_xy` = `ee_xy - [0.45, 0.00]`（末端相对工作空间中心坐标，单位 `m`）
  - `obs[2:4]`：`cube_rel_ee_xy` = `cube_xy - ee_xy`（方块相对末端推头位置，单位 `m`）
  - `obs[4:6]`：`target_rel_cube_xy` = `target_xy - cube_xy`（目标中心相对方块位置，单位 `m`）
  - `obs[6:8]`：`last_action_xy` $\in [-1, 1]^2$（上一时刻已发送的归一化平面位移指令）
- **历史拼接观测（Group C & D）**：最近 `K = 5` 帧单帧观测按时间顺序拼接，`shape=(40,)`，初始帧复制首帧观测填充。
- **动作空间 `action`（`shape=(2,)`, `float32`）**：归一化平面位移指令 $\in [-1, 1]^2$，映射为单步位移 `delta_xy = action * 0.020 m`（单步最大 $\pm 2.0\text{ cm}$），工作空间硬限位 `x ∈ [0.25, 0.65] m`, `y ∈ [-0.25, 0.25] m`，末端高度固定为 `z0 = 0.025 m`。
- **判定成功标准**：方块中心与目标中心平面欧氏距离 `<= 0.040 m`（`4.0 cm`）。
- **统一权重保存与加载**：
  - 第 2/3 棒保存：`save_policy_npz("checkpoints/group_A/seed_0.npz", weights, biases, group="group_A", seed=0, use_history=False)`
  - 第 4/5 棒加载推理：`policy = FrozenMLPPolicy.from_npz("checkpoints/group_A/seed_0.npz"); action = policy.act(obs)`

---

## 5. 快速上手与各阶段交棒验证命令

```bash
# 1. 安装依赖（本地轻量验证仅需 numpy + PyYAML，可选装 mujoco；云端 H100 安装完整 requirements.txt）
pip install -r requirements.txt

# 2. 运行第 1 棒交棒验证（检查配置、XML、参数量对齐、1000步稳定性及推块任务可解性）
python scripts/verify_stage1.py

# 3. 运行第 2 棒交棒验证（PPO 网络容量、批量环境一致性、Group A 3 个种子的 .npz 与闭环成功率）
python scripts/verify_stage2.py

# 4. 复现 Group A 训练（云端 H100 将 --device cpu 换成 --device cuda）
python -m train.train_ppo --device cpu
```

### 第 3 棒训练与验证

第 3 棒已补齐非侵入式包装层与 B/C/D 九个完整预算模型。复现及接口细节见 [`wrappers/README.md`](wrappers/README.md)，各组完整训练记录位于 `checkpoints/group_{B,C,D}/`；实际使用本地 RTX 5060 + NumPy/PyTorch CUDA 后端。

```bash
python -m pip install -r wrappers/requirements.txt
python -m wrappers.train_ablation --groups group_B group_C group_D --device cuda --torch-threads 1 --skip-completed
python scripts/verify_stage3.py
```

### 标准 GitHub 一键交棒命令（自动同步更新全组看板！）

每一棒完成开发并填写完对应的 `report/REPORT_DRAFT.md` 小节后，**无需手动改表格**，直接在根目录运行下面这一行命令，即可**自动运行校验、自动更新 `README.md` 实时进度栏与 `docs/index.html` 网页看板、自动提交打 Tag 并推送到 GitHub**：

```bash
# 示例：第 2 棒完成后一键交棒推送（将 2 换成你的棒次编号 2/3/4/5/6）
python scripts/handoff.py --stage 2 --note "Group A 3个种子训练收敛，报告2.2节已填" --push
```

*(如果只想先在本地更新看板再手动提交 git，去掉末尾的 `--push` 即可；随时可用浏览器双击打开 `docs/index.html` 查看交互式可视化看板。)*
