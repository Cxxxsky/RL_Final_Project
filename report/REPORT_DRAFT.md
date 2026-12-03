# Robust Reinforcement Learning for Nero Manipulation: Observation History and Delay Randomization for Sim-to-Real Transfer

**Authors**: Yuxuan Yang (260010062), Shuguo Hu (260010019), Zhiqi Zhang (260010129), Xinzhe Du (260010166), Zhanhong Lin (260010153)

---

## Abstract
> **[终棒统合 — Yuxuan Yang 填写]**  
> *(待第 4、5 棒实验与真机数据入库后，在此汇总研究问题、四组受控消融设置、核心定量发现与 Sim-to-Real 结论，约 150–200 词。)*

---

## 1. Introduction & Research Question
> **[终棒统合 — Yuxuan Yang 完善]**  
> *(围绕 Proposal 核心问题展开：短窗口观测-动作历史在与训练期延迟/动力学随机化结合时，能否在固定仿真交互预算下提升机械臂平面推块对未见传感器与执行器延迟的鲁棒性？)*

---

## 2. Task Formulation & Methodology

### 2.1 Planar Pushing Environment & Interface Specification *(Completed in Stage 1 — Yuxuan Yang)*
We study non-prehensile planar cube pushing on an AgileX Nero manipulator operating over a $0.40\text{ m} \times 0.50\text{ m}$ tabletop workspace ($x \in [0.25, 0.65]\text{ m}, y \in [-0.25, 0.25]\text{ m}$ in the robot base frame). Following our controlled transfer study design, the end-effector tool height ($z_0 = 0.025\text{ m}$) and downward orientation ($q_0 = [0, 1, 0, 0]$) are locked throughout execution, isolating contact dynamics, sensing noise, and control latency from 6-DoF postureredundancy.

At each $20\text{ Hz}$ control step ($\Delta t = 0.05\text{ s}$, integrated over $10$ physics substeps of $5\text{ ms}$), the policy receives an $8$-dimensional base observation vector:
$$o_t = \big[\, p^{\text{ee}}_t - p^{\text{ws}}, \; p^{\text{cube}}_t - p^{\text{ee}}_t, \; p^{\text{target}} - p^{\text{cube}}_t, \; a_{t-1} \,\big] \in \mathbb{R}^8,$$
where planar coordinates are expressed in meters and $a_{t-1} \in [-1, 1]^2$ denotes the previously issued normalized command. The policy outputs bounded planar displacements $\Delta p_t = \Delta_{\max} \cdot \mathrm{clip}(a_t, -1, 1)$ with $\Delta_{\max} = 2.0\text{ cm}$ per step. To eliminate mesh-to-mesh compilation bottlenecks in GPU-vectorized MuJoCo MJX while preserving contact fidelity, the scene (`nero_push_scene.xml`, illustrated in `figures/stage1_env_preview.png`) pairs a $1.5\text{ cm}$ spherical pusher tip with a $5.0\text{ cm}$, $80\text{ g}$ cube under Coulomb sliding friction ($\mu_0 = 0.35$). An episode runs for $T = 100$ steps ($5.0\text{ s}$) and achieves autonomous success when $\|p^{\text{cube}}_t - p^{\text{target}}\|_2 \le 4.0\text{ cm}$.

![Stage 1 MuJoCo Planar Pushing Environment (Left: Isometric View; Right: Overhead Camera View)](figures/stage1_env_preview.png)

All four ablation groups share the exact same dense-plus-sparse reward structure:
$$r_t = -w_{\text{reach}}\|p^{\text{cube}}_t - p^{\text{ee}}_t\|_2 - w_{\text{push}}\|p^{\text{target}} - p^{\text{cube}}_t\|_2 + w_{\text{prog}}\big(d_{t-1} - d_t\big) - w_{\text{act}}\|a_t - a_{t-1}\|_2^2 + b_{\text{succ}}\mathbb{I}[\text{success}],$$
and export frozen actor parameters into a framework-agnostic `.npz` format for zero-overhead evaluation and local real-robot execution.

---

### 2.2 PPO Baseline & Capacity-Matched Policy Networks
> **[第 2 棒 — Zhiqi Zhang 在交棒前填写]**  
> - 说明云端 H100 上的 PPO 超参数与并行环境配置（`num_envs = 2048`, `total_env_steps = 20M`）。  
> - 记录容量匹配细节：`CurrentMLP` (`8 -> 256 -> 256 -> 2`, `68,610` 参数) vs. `HistoryMLP` (`40 -> 242 -> 242 -> 2`, `69,214` 参数，差异 `< 0.9%`)。  
> - 汇报 Group A（3 个独立种子）在名义环境下的收敛表现与最终选用的奖励权重。

---

### 2.3 Observation History, Delay Queues & Training-Time Randomization
> **[第 3 棒 — Zhanhong Lin 在交棒前填写]**  
> - 说明 `ObservationDelayWrapper`（环形缓冲区）与 `ActionQueueWrapper`（FIFO 队列）如何模拟传感器与执行器延迟。  
> - 列出训练期随机化采样范围（延迟 `0–3` 步、感知高斯噪声 $\sigma = 3\text{ mm}$、摩擦缩放 `[0.65, 1.35]`、质量缩放 `[0.70, 1.30]`）以及 `K=5` 短历史堆叠方式。  
> - 汇总 Group B、C、D 各 3 个独立随机种子在 H100 上的训练耗时与训练期学习曲线特征。

---

## 3. Simulation Evaluation, Statistical Spread & Failure Analysis
> **[第 4 棒 — Xinzhe Du 在交棒前填写]**  
> - 展示 A/B/C/D 四组在四大 Held-out 测试条件（`nominal`, `unseen_delays`, `sensing_bias`, `combined_perturbations`）下的四项指标对比（自主成功率、最终位置误差、完成时间、学习效率），引用 `report/figures/` 中的统计图（含 3 seeds 独立散点与区间分布）。  
> - 定量回答核心科学问题：单独随机化（B vs A）、单独历史（C vs A）、以及两者结合的交互效应（D vs B/C）。  
> - **Failure Analysis**：归纳未见大延迟与感知偏置下的典型失败模式（如推过头振荡、侧面滑脱、静态偏置停滞）。

---

## 4. Local Perception & Nero Hardware Evaluation
> **[第 5 棒 — Shuguo Hu（协同 Xinzhe Du）在交棒前填写]**  
> - 记录本地相机定位方案（AprilTag / OpenCV 单应性标定）、RTX 4090 本地可视化/推理闭环与 `pyAgxArm` 20Hz 控制回路的实测通信延迟（ms）。  
> - 汇报在共享初始摆位下，A/B/C/D 代表性冻结策略（见 `checkpoints/best_for_real.json`）重复真机推块试验的成功率、终点误差与完成耗时对比表（若包含仿真兜底对照数据，按 Proposal 规范单独标注说明）。

---

## 5. Conclusion & Limitations
> **[终棒统合 — Yuxuan Yang 填写]**  
> *(总结历史上下文与延迟随机化在 Sim-to-Real 平面操作中的互补机制、局限性及未来可扩展方向如自适应域随机化。)*

---

## References
1. S. Ramstedt et al., "Reinforcement Learning with Random Delays," *ICLR*, 2021.
2. X. B. Peng et al., "Sim-to-Real Transfer of Robotic Control with Dynamics Randomization," *ICRA*, 2018.
3. L. Meng, R. Gorbet, and D. Kulic, "Memory-based Deep Reinforcement Learning for POMDPs," *IROS*, 2021.
4. K. Zakka et al., "MuJoCo Playground," *arXiv:2502.08844*, 2025.
5. J. Schulman et al., "Proximal Policy Optimization Algorithms," *arXiv:1707.06347*, 2017.
6. A. Curtis et al., "Flow-based Domain Randomization for Learning and Sequencing Robotic Skills," *ICML*, 2025.
7. AgileX Robotics, `agx_arm_sim`, Official Simulation Repository.
8. AgileX Robotics, `pyAgxArm`, Official Python SDK.
9. R. Agarwal et al., "Deep Reinforcement Learning at the Edge of the Statistical Precipice," *NeurIPS*, 2021.
