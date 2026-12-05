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

### 2.2 PPO Baseline & Capacity-Matched Policy Networks *(Completed in Stage 2 — Zhiqi Zhang)*
We train the nominal Group A reference with clipped Proximal Policy Optimization (PPO). The rollout collector (`train/vector_env.py`) is a batched NumPy replica of the frozen Stage 1 pushing environment; paired-trajectory checks showed a maximum observation difference of `0` and a maximum reward difference below `3e-8` over 30 steps, so dynamics, observation ordering, action bounds and reward are numerically consistent with `NeroPushBaseEnv`. Cloud runs use `num_envs = 2048`; each update consumes `unroll_length = 20` transitions per environment (`40,960` transitions) and optimizes over `num_minibatches = 32` minibatches of `1,280` samples for `update_epochs = 4`. We use Adam (`lr = 3e-4`), `γ = 0.99`, GAE `λ = 0.95`, clipping `ε = 0.2`, value coefficient `0.5`, entropy coefficient `0.002`, global gradient-norm clipping at `0.5`, and a squashed-Gaussian actor whose tanh-constrained mean is initialized with `log σ = -0.7`. All four groups share the same `20M` interaction-step budget and the reward coefficients finalized in this stage: `w_reach = 4.0`, `w_push = 3.0`, `w_progress = 20.0`, `w_action = 0.01`, `b_success = 10.0`. The approach/progress weights were raised relative to the initial draft because the contact-rich staging behavior (moving behind the cube before pushing) was rarely discovered within the fixed budget under the weaker shaping; the finalized weights are written to `configs/default.yaml` and must be inherited unchanged by Groups B/C/D.

To isolate the effect of temporal context from model size, the two actors are capacity matched: `CurrentMLP` (`8 -> 256 -> 256 -> 2`, `68,610` trainable parameters) for Groups A/B and `HistoryMLP` (`40 -> 242 -> 242 -> 2`, `69,214` parameters) for Groups C/D, a relative gap of only `0.88%`. Both use tanh hidden activations and a tanh output mean, so the deterministic policy exports losslessly to the framework-agnostic `.npz` format (`env.interface_spec.save_policy_npz`) and is executed by the zero-dependency `FrozenMLPPolicy` in Stages 4–5.

Group A was trained for three independent seeds (`0, 1, 2`), each receiving the full `20M` interaction steps (`20,029,440` executed steps per seed because updates are rounded up to whole rollouts). Training was reproduced locally on CPU with the exact configuration used for cloud H100 runs (`python -m train.train_ppo --device cuda` on the cloud). Each frozen actor contains `68,610` parameters and was exported to `checkpoints/group_A/seed_{0,1,2}.npz`, with per-update curves in `checkpoints/group_A/seed_*_history.json` and `group_A_training_curves.png`. Closed-loop deterministic evaluation over 100 episodes per seed gave success rates of `75% / 56% / 40%` (mean `57%`) and mean final position errors of `4.56 / 7.17 / 8.87 cm` (mean `6.87 cm`); an independent verification seed gave `64% / 54% / 42%` (mean `53.3%`). The seed-to-seed spread is retained as the statistical unit for the later A/B/C/D comparison rather than hiding it behind a single aggregate number.


---

### 2.3 Observation History, Delay Queues & Training-Time Randomization *(Completed in Stage 3 — Zhanhong Lin)*
`wrappers/core.py` composes sensor and actuator ring buffers, consistent cube-position sensing error, episode-level dynamics randomization and an optional observation history around the frozen Stage 2 `VectorNeroPushEnv`. At 20 Hz, Groups B/D independently sample observation and action delays uniformly from integers 0–3 (0–150 ms), table-friction scale uniformly from [0.65, 1.35], and cube-mass scale uniformly from [0.70, 1.30] at each environment's reset. These episode parameters affect the actual contact impulse and Coulomb-friction dynamics. Every sensor frame receives an independent Gaussian cube-position error with standard deviation 0.003 m **per coordinate**; the same Cartesian error is added to cube-minus-EE and subtracted from target-minus-cube. Training has no fixed sensing bias. Success and task rewards use true simulator coordinates.

The actuator queue executes the command issued `d_act` steps earlier and starts with zeros; zero delay executes the current command. The sensor queue returns positions from `d_obs` steps earlier and starts with copies of the first frame. The previous issued command remains locally available in observation entries 6–7, and the shared smoothness penalty uses consecutive issued commands. Groups C/D concatenate the latest K=5 delivered frames, oldest to newest, into 40 float32 values; the initial delivered frame is repeated five times. Each terminated lane resets its physical state, sampled parameters, queues and history independently, while terminal success/error/time metrics are retained. Earlier returned observations remain unchanged across future steps and resets.

`wrappers/train_ablation.py` reuses Stage 2 networks and GAE, preserves the PPO update equations, optimizer, rollout/minibatch/epoch sizes, frozen reward coefficients and exploration settings, and introduces no BC warm start. All nine B/C/D policies completed 489 updates and 20,029,440 actual environment steps each (180,264,960 total), using whole-rollout rounding of the 20M budget exactly as in Group A. Actor capacities are 68,610 parameters for B and 69,214 for C/D. Capacity matching refers to actors; each critic retains two 256-unit hidden layers and receives its group's 8- or 40-dimensional observation. Deterministic evaluation and NPZ export follow the inherited Stage 2 `actor.forward(obs)` convention; stochastic training follows the shared squashed sampling path.

The runs executed locally on **NVIDIA GeForce RTX 5060**, with the **batched NumPy simulator and PyTorch CUDA PPO**, using three parallel group processes and sequential seeds within each group. This was not an H100 or MJX run. Recorded versions are Python 3.9.25, PyTorch 2.7.1+cu128, NumPy 1.26.4, and PyYAML 6.0.3; mixed precision was disabled and the original PyTorch precision defaults were retained. Source, configuration and final-policy digests are recorded in every per-seed summary. Pure training time is the last history entry's `elapsed_sec`; summary `wall_clock_sec` also includes export and the two evaluations, so it is not a direct speed comparison with Group A's single-evaluation timing.

The following handoff diagnostics use 100 deterministic episodes per seed on the nominal task and separately on the group's training distribution. Training-distribution metrics for B/D include their sampled perturbations; C's training distribution is nominal. They are not the Stage 4 held-out test results.

| Group | Seed | Nominal success | Training-distribution success | Nominal final error (cm) | Pure training (s) | Total run (s) |
| --- | --- | --- | --- | --- | --- | --- |
| B | 0 | 21% | 24% | 9.87 | 292.8 | 293.6 |
| B | 1 | 13% | 26% | 10.68 | 293.3 | 294.1 |
| B | 2 | 18% | 21% | 10.37 | 289.4 | 289.9 |
| C | 0 | 28% | 28% | 7.63 | 282.8 | 283.7 |
| C | 1 | 64% | 64% | 6.37 | 284.9 | 285.6 |
| C | 2 | 76% | 76% | 3.61 | 284.0 | 284.7 |
| D | 0 | 32% | 58% | 9.43 | 285.2 | 286.2 |
| D | 1 | 27% | 26% | 8.39 | 282.7 | 283.5 |
| D | 2 | 63% | 53% | 6.23 | 283.9 | 284.7 |

Per-update learning curves and individual seed variability are retained in the group artifacts:

Averaged equally across the three seeds, the first versus last 50 updates show the following training-distribution trends: B: -0.81 to 1.00 mean step reward, 27.3% final-window rollout success; C: -0.76 to 3.42 mean step reward, 55.7% final-window rollout success; D: -0.80 to 2.22 mean step reward, 47.7% final-window rollout success. Final-window success weights the completed episodes within each seed before averaging seeds. These learning curves retain every run and do not imply an improvement on unseen perturbations.

![Group B training curves](../checkpoints/group_B/group_B_training_curves.png)

![Group C training curves](../checkpoints/group_C/group_C_training_curves.png)

![Group D training curves](../checkpoints/group_D/group_D_training_curves.png)

The full four-condition robustness comparison and statistical interpretation are reserved for Stage 4. `VectorNeroWrapper(condition=...)` accepts all four frozen held-out condition names, including the unseen four-step sensor delay, without changing the saved training policies.

---

## 3. Simulation Evaluation, Statistical Spread & Failure Analysis

### 3.1 Held-out evaluation and policy selection

![Training, held-out evaluation and camera validation in the Nero simulation system](figures/stage4_simulation_system.png)

*Figure 2. Simulation system and observation paths.* Policies train in vectorized NumPy and are exported as frozen weights. The quantitative evaluation builds observations from MuJoCo state and applies the condition's observation delay, sensing error and action delay. In the camera validation, OpenCV maps the cube marker from the MuJoCo overhead view to table coordinates. Both paths use the same end-effector and target coordinate convention, previous command and bounded planar action interface. [System figure source](../eval/qualitative/README.md)

We evaluated 12 frozen policies (Groups A–D, three training seeds each) on 100 identical held-out layouts per condition (50000–50099). The metric is first entry of the cube centre within 4 cm of the target over 100 control steps (5 s). We simulated sensor and command delays with the shared Stage 3 queues and used the same seeded sensing errors across policies. The independent selection split used 50 additional layouts per model and condition (70000–70049). Each group's representative maximized mean validation success over the four conditions, breaking ties by lower final error and then lower seed. The selected seeds were A0, B2, C2 and D0.

| Group | Nominal | Unseen delays | Sensing bias | Combined | All conditions |
| --- | ---: | ---: | ---: | ---: | ---: |
| A | 63/300 | 12/300 | 29/300 | 13/300 | 117/1200 (9.75%) |
| B | 35/300 | 27/300 | 22/300 | 28/300 | 112/1200 (9.33%) |
| C | 38/300 | 23/300 | 52/300 | 45/300 | 158/1200 (13.17%) |
| D | 18/300 | 36/300 | 23/300 | 46/300 | 123/1200 (10.25%) |

Each entry below is mean final cube–target distance (cm) / mean time to first success in successful episodes (s). A successful episode can leave the target after first entry, so these metrics capture different behaviour.

| Group | Nominal | Unseen delays | Sensing bias | Combined |
| --- | ---: | ---: | ---: | ---: |
| A | 9.51 / 2.65 | 13.27 / 3.12 | 11.79 / 2.56 | 13.20 / 2.74 |
| B | 13.66 / 2.07 | 12.92 / 1.98 | 14.93 / 1.76 | 14.74 / 1.85 |
| C | 11.26 / 2.28 | 16.45 / 2.76 | 11.85 / 2.15 | 18.03 / 2.90 |
| D | 12.54 / 2.32 | 11.73 / 2.88 | 13.36 / 3.15 | 13.19 / 2.75 |

![Success, final error and first-hit time across training seeds](figures/comparison.png)

Figure 3 shows each training seed as a point and the observed min–max range as a line. B versus A increased success by 5.0 percentage points under unseen delays, with lower nominal success. C versus A increased success by 7.7 percentage points under sensing bias and 10.7 points under the combined condition, with lower nominal success. D reached 12.0% under unseen delays, compared with 9.0% for B and 7.7% for C. D and C achieved 15.3% and 15.0% in the combined condition. Three training seeds support descriptive comparisons here.

![Cumulative training success versus environment interactions](figures/learning_efficiency.png)

Figure 4 shows cumulative training success against actual environment steps. Thin lines correspond to training seeds. The mean and min–max shading summarize the same three seeds per group. Training curves reflect each group's own training distribution. Final test performance uses independent MuJoCo start states and fixed perturbations.

### 3.2 Failure trajectories and protocol verification

![Four representative policies in the same nominal camera replay](figures/stage4_abcd_replay_keyframes.png)

*Figure 5. A/B/C/D camera replay for nominal layout 50008.* The selected policies A0, B2, C2 and D0 are shown at 0.00, 2.50 and 4.95 s. The turquoise disc marks the target, the white square marks the cube, and the grey circle is the pusher. A, B and C first reached the target within 1.95, 2.15 and 1.65 s, respectively. C subsequently left the target region, while D never reached it in this rollout. The case illustrates the difference between first-hit success and endpoint error. [Uncropped frames and per-frame traces](../eval/qualitative/README.md)

For the shared layout 50000, A seed 2 moved the cube by less than 0.5 cm under unseen delays, leaving it approximately 15 cm from the target. Under sensing bias, B seed 0 approached to 10.34 cm and subsequently ended at 22.27 cm, whereas A seed 0 approached to 5.04 cm and narrowly missed the 4 cm success threshold. These cases illustrate insufficient displacement, progress followed by retreat, and a near miss. Cube trajectories support those observations. Establishing the detailed contact mechanism would require additional robot and contact traces. Full examples are in [the failure archive](../results/stage4/final/test/example_failures.json).

We checked the friction of MuJoCo's generated cube–table contacts. Scaling the cube geometry alone left the sliding contact at 0.35. The corrected evaluator scales the table in the combined condition as well, giving a measured contact friction of 0.21. The final tables use a MuJoCo rerun with this check. Nominal, unseen-delay and sensing-bias success counts and all four selection identities matched the original run. The camera and selected-policy replays were validated in cloud job `pt-20o8l5wa`. [Results and verification](../results/stage4/README.md) · [Camera interface](../deploy/README.md)

### 3.3 Follow-up experiments

We calibrated the training simulator's end-effector response against independent MuJoCo motions while retaining the PPO configuration and using the same three training seeds and 20,029,440 steps per seed. With that change, the mean held-out success rate across the four conditions rose from 13.67% to 22.33% on layouts 92000–92099. Unseen-delay success fell from 12.3% to 7.3%. Independent straight-push trajectories reduced the cube-position RMSE from 64.91 mm to 5.88 mm. [Calibration data](../results/stage4/extensions/calibration/)

Group E (geometry-guided residual PPO) uses the existing geometric controller to supply a base action and a five-frame PPO policy to supply a bounded correction. We matched the direct-action PPO to E on training environment, perturbations, reward, architecture, seeds and 3,031,040 interactions per seed. On fresh layouts 94000–94099, direct-action PPO, geometry alone and E scored 3.00%, 41.75% and 44.17% overall. E improved unseen-delay success from 7.0% to 19.0% and the combined condition from 10.0% to 23.7%, with improvement in each of the three residual seeds for both conditions. Sensing-bias success fell from 61% to 47%. [Follow-up code and protocols](../eval/extensions/README.md) · [Group E evaluation data](../results/stage4/extensions/residual/)

![The geometric controller and Group E under the same held-out delays](figures/stage4_residual_replay_keyframes.png)

*Figure 6. Paired qualitative example for Group E.* On layout 94007, both controllers face four-step observation and execution delays. The E policy from training seed 2 first moves the cube inside the 4 cm target radius at 3.65 s and later leaves it. The geometric controller does not reach the target radius in this episode. Frames were recreated from recorded executed commands and checked against the archived cube positions. This selected example illustrates controller behaviour; the full held-out evaluation supports the success-rate comparison. [Original frames and executed actions](../eval/qualitative/README.md)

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
