# Robust Reinforcement Learning for Nero Manipulation: Observation History and Delay Randomization for Sim-to-Real Transfer

**Course**: Reinforcement Learning Final Project  
**Authors**: Yuxuan Yang (`260010062`), Shuguo Hu (`260010019`), Zhiqi Zhang (`260010129`), Xinzhe Du (`260010166`), Zhanhong Lin (`260010153`)  
**Repository**: [https://github.com/Cxxxsky/RL_Final_Project](https://github.com/Cxxxsky/RL_Final_Project)

---

## Abstract

Sensor latency, actuator lag, and sensing errors routinely degrade policies trained in idealized simulators when transferred to physical manipulators. In this project, we conduct a controlled reinforcement learning study on fixed-height planar cube pushing for the AgileX Nero manipulator, asking whether combining short observation-action histories ($K = 5$ frames) with training-time delay and dynamics randomization improves robustness to unseen perturbations under an equal interaction budget. Using Proximal Policy Optimization (PPO) with capacity-matched actors ($\approx 69\text{K}$ parameters), shared rewards, and three independent training seeds ($20\text{M}$ steps per seed), we evaluate a four-way ablation (Groups A–D) across 4,800 paired held-out MuJoCo episodes covering nominal execution, unseen 4-step ($200\text{ ms}$) delays, constant sensing bias, and combined perturbations. Under unseen delays, the combined group (Group D) achieves the highest mean success rate ($12.0\%$, vs. $9.0\%$ for randomization alone, $7.7\%$ for history alone, and $4.0\%$ for nominal PPO), while temporal context alone (Group C) improves sensing-bias robustness by $+7.7$ percentage points over nominal PPO. Through systematic failure diagnosis, we identify two key levers behind absolute transfer performance: (1) calibrating the fast training simulator's end-effector servo dynamics against MuJoCo reduces straight-push trajectory RMSE from $64.91\text{ mm}$ to $5.88\text{ mm}$ and lifts four-condition mean success from $13.67\%$ to $22.33\%$; and (2) introducing a **Group E geometry-guided residual PPO** controller lifts unseen-delay success from $7.0\%$ (pure geometry) to $19.0\%$ and combined-perturbation success from $10.0\%$ to $23.7\%$. We further deliver and verify a camera-based perception-inference pipeline and a safety-guarded `pyAgxArm` CAN hardware runner, while explicitly labeling all reported quantitative metrics as simulation fallback results pending physical robot trials.

---

## 1. Introduction & Research Question

Deploying reinforcement learning (RL) policies on real robotic manipulators exposes a well-known gap between nominal simulation and physical execution. Beyond contact-friction mismatch [2], real control loops suffer from random observation and actuation delays [1] as well as camera calibration bias, turning an apparently Markovian pushing task into a partially observable control problem [3]. While domain randomization [2] and memory-based policies [3] are individually established techniques, their controlled interaction under a fixed simulation interaction budget remains nontrivial—especially when temporal context must compete with randomization-induced variance during training.

**Research Question.** *Can short observation-action histories improve robustness to unseen sensor and actuator delays when combined with training-time randomization under an equal interaction budget?*

To answer this cleanly without confounding optimizer changes, we adopt a controlled four-way ablation study on planar cube pushing for the AgileX Nero arm:
- **Group A (Nominal Reference)**: Current-frame MLP (`8-dim`), no training-time randomization.
- **Group B (Randomization Only)**: Current-frame MLP (`8-dim`), trained with delay, sensing-noise, and dynamics randomization.
- **Group C (History Only)**: Short history-stacked MLP ($K=5$, `40-dim`), trained in the nominal environment.
- **Group D (History + Randomization)**: Short history-stacked MLP ($K=5$, `40-dim`), trained with delay, sensing-noise, and dynamics randomization.

**Key Modifications & Contributions.** In addition to executing the full proposed four-way ablation with strict statistical spread reporting [9] and reproducible `.npz` deployment contracts, our diagnostic investigation produced two substantive engineering and methodological extensions:
1. **Contact-Protocol & Servo-Response Calibration**: Auditing MuJoCo contact friction revealed that scaling only the cube geom left the generated cube–table sliding friction at $0.35$; correcting both surfaces yielded the intended $0.21$ combined-condition friction. Furthermore, calibrating the vectorized training simulator's end-effector servo response against MuJoCo cut trajectory mismatch by $>10\times$ and improved cross-condition transfer from $13.67\%$ to $22.33\%$.
2. **Group E — Geometry-Guided Residual PPO**: To overcome low exploration efficiency of direct end-to-end PPO under severe latency, we formulated a residual RL extension where a 5-frame history PPO policy learns bounded planar corrections on top of a geometric pushing controller, improving unseen-delay and combined-perturbation success across all three seeds.

---

## 2. Task Formulation & Methodology

### 2.1 Planar Pushing Environment & Interface Specification *(Stage 1 — Yuxuan Yang)*
We study non-prehensile planar cube pushing on an AgileX Nero manipulator operating over a $0.40\text{ m} \times 0.50\text{ m}$ tabletop workspace ($x \in [0.25, 0.65]\text{ m}, y \in [-0.25, 0.25]\text{ m}$ in the robot base frame). Following our controlled transfer study design, the end-effector tool height ($z_0 = 0.025\text{ m}$) and downward orientation ($q_0 = [0, 1, 0, 0]$) are locked throughout execution, isolating contact dynamics, sensing noise, and control latency from 6-DoF posture redundancy.

At each $20\text{ Hz}$ control step ($\Delta t = 0.05\text{ s}$, integrated over $10$ physics substeps of $5\text{ ms}$), the policy receives an $8$-dimensional base observation vector defined in [`env/interface_spec.py`](../env/interface_spec.py) and [`configs/default.yaml`](../configs/default.yaml):
$$o_t = \big[\, p^{\text{ee}}_t - p^{\text{ws}}, \; p^{\text{cube}}_t - p^{\text{ee}}_t, \; p^{\text{target}} - p^{\text{cube}}_t, \; a_{t-1} \,\big] \in \mathbb{R}^8,$$
where planar coordinates are expressed in meters and $a_{t-1} \in [-1, 1]^2$ denotes the previously issued normalized command. The policy outputs bounded planar displacements $\Delta p_t = \Delta_{\max} \cdot \mathrm{clip}(a_t, -1, 1)$ with $\Delta_{\max} = 2.0\text{ cm}$ per step. To eliminate mesh-to-mesh compilation bottlenecks in vectorized simulation while preserving contact fidelity, the MuJoCo scene ([`env/assets/nero_push_scene.xml`](../env/assets/nero_push_scene.xml), illustrated in Figure 1) pairs a $1.5\text{ cm}$ spherical pusher tip with a $5.0\text{ cm}$, $80\text{ g}$ cube under Coulomb sliding friction ($\mu_0 = 0.35$). An episode runs for $T = 100$ steps ($5.0\text{ s}$) and achieves autonomous success when $\|p^{\text{cube}}_t - p^{\text{target}}\|_2 \le 4.0\text{ cm}$.

![Figure 1. Stage 1 MuJoCo Planar Pushing Environment (Left: Isometric View; Right: Overhead Camera View)](figures/stage1_env_preview.png)

*Figure 1. Nominal MuJoCo planar pushing scene (`nero_push_scene.xml`).* Verified by [`scripts/verify_stage1.py`](../scripts/verify_stage1.py) across both native MuJoCo and analytical NumPy backends (1,000-step stability and $92.0\%$ geometric baseline solvability).

All four ablation groups share the exact same dense-plus-sparse reward structure:
$$r_t = -w_{\text{reach}}\|p^{\text{cube}}_t - p^{\text{ee}}_t\|_2 - w_{\text{push}}\|p^{\text{target}} - p^{\text{cube}}_t\|_2 + w_{\text{prog}}\big(d_{t-1} - d_t\big) - w_{\text{act}}\|a_t - a_{t-1}\|_2^2 + b_{\text{succ}}\mathbb{I}[\text{success}],$$
and export frozen actor parameters into a framework-agnostic `.npz` format (`FrozenMLPPolicy`) for zero-overhead evaluation and local real-robot execution.

---

### 2.2 PPO Baseline & Capacity-Matched Policy Networks *(Stage 2 — Zhiqi Zhang)*
We train the nominal Group A reference with clipped Proximal Policy Optimization (PPO) [5] in [`train/train_ppo.py`](../train/train_ppo.py). The rollout collector ([`train/vector_env.py`](../train/vector_env.py)) is a batched NumPy replica of the frozen Stage 1 pushing environment; paired-trajectory checks showed a maximum observation difference of `0` and a maximum reward difference below `3e-8` over 30 steps, so dynamics, observation ordering, action bounds and reward are numerically consistent with `NeroPushBaseEnv`. Runs use `num_envs = 2048`; each update consumes `unroll_length = 20` transitions per environment (`40,960` transitions) and optimizes over `num_minibatches = 32` minibatches of `1,280` samples for `update_epochs = 4`. We use Adam (`lr = 3e-4`), `γ = 0.99`, GAE `λ = 0.95`, clipping `ε = 0.2`, value coefficient `0.5`, entropy coefficient `0.002`, global gradient-norm clipping at `0.5`, and a squashed-Gaussian actor whose tanh-constrained mean is initialized with `log σ = -0.7`. All four groups share the same `20M` interaction-step budget and the reward coefficients finalized in this stage: `w_reach = 4.0`, `w_push = 3.0`, `w_progress = 20.0`, `w_action = 0.01`, `b_success = 10.0`. The approach/progress weights were raised relative to the initial draft because the contact-rich staging behavior (moving behind the cube before pushing) was rarely discovered within the fixed budget under the weaker shaping; the finalized weights are written to `configs/default.yaml` and inherited unchanged by Groups B/C/D.

To isolate the effect of temporal context from model size, the two actors ([`train/networks.py`](../train/networks.py)) are capacity matched: `CurrentMLP` (`8 -> 256 -> 256 -> 2`, `68,610` trainable parameters) for Groups A/B and `HistoryMLP` (`40 -> 242 -> 242 -> 2`, `69,214` parameters) for Groups C/D, a relative gap of only `0.88%`. Both use tanh hidden activations and a tanh output mean, so the deterministic policy exports losslessly to the framework-agnostic `.npz` format (`env.interface_spec.save_policy_npz`) and is executed by the zero-dependency `FrozenMLPPolicy` in Stages 4–5.

Group A was trained for three independent seeds (`0, 1, 2`), each receiving the full `20M` interaction steps (`20,029,440` executed steps per seed because updates are rounded up to whole rollouts). Each frozen actor was exported to [`checkpoints/group_A/`](../checkpoints/group_A/) (`seed_{0,1,2}.npz`), with per-update curves in `seed_*_history.json` and `group_A_training_curves.png`. Closed-loop deterministic evaluation over 100 episodes per seed in the training simulator gave success rates of `75% / 56% / 40%` (mean `57%`) and mean final position errors of `4.56 / 7.17 / 8.87 cm` (mean `6.87 cm`); an independent verification seed in [`scripts/verify_stage2.py`](../scripts/verify_stage2.py) gave `64% / 54% / 42%` (mean `53.3%`). The seed-to-seed spread is retained as the statistical unit for the later A/B/C/D comparison rather than hiding it behind a single aggregate number [9].

---

### 2.3 Observation History, Delay Queues & Training-Time Randomization *(Stage 3 — Zhanhong Lin)*
[`wrappers/core.py`](../wrappers/core.py) composes sensor and actuator ring buffers, consistent cube-position sensing error, episode-level dynamics randomization and an optional observation history around the frozen Stage 2 `VectorNeroPushEnv`. At 20 Hz, Groups B/D independently sample observation and action delays uniformly from integers 0–3 (0–150 ms), table-friction scale uniformly from `[0.65, 1.35]`, and cube-mass scale uniformly from `[0.70, 1.30]` at each environment's reset. These episode parameters affect the actual contact impulse and Coulomb-friction dynamics. Every sensor frame receives an independent Gaussian cube-position error with standard deviation `0.003 m` **per coordinate**; the same Cartesian error is added to cube-minus-EE and subtracted from target-minus-cube. Training has no fixed sensing bias. Success and task rewards use true simulator coordinates.

The actuator queue executes the command issued `d_act` steps earlier and starts with zeros; zero delay executes the current command. The sensor queue returns positions from `d_obs` steps earlier and starts with copies of the first frame. The previous issued command remains locally available in observation entries 6–7, and the shared smoothness penalty uses consecutive issued commands. Groups C/D concatenate the latest `K=5` delivered frames, oldest to newest, into 40 `float32` values; the initial delivered frame is repeated five times. Each terminated lane resets its physical state, sampled parameters, queues and history independently, while terminal success/error/time metrics are retained. Earlier returned observations remain unchanged across future steps and resets.

[`wrappers/train_ablation.py`](../wrappers/train_ablation.py) reuses Stage 2 networks and GAE, preserves the PPO update equations, optimizer, rollout/minibatch/epoch sizes, frozen reward coefficients and exploration settings, and introduces no BC warm start. All nine B/C/D policies completed 489 updates and `20,029,440` actual environment steps each (`180,264,960` total), using whole-rollout rounding of the 20M budget exactly as in Group A. Actor capacities are `68,610` parameters for B and `69,214` for C/D; each critic retains two 256-unit hidden layers and receives its group's 8- or 40-dimensional observation. The runs executed locally on NVIDIA GeForce RTX 5060 with the batched NumPy simulator and PyTorch CUDA PPO (`Python 3.9.25`, `PyTorch 2.7.1+cu128`, `NumPy 1.26.4`, `PyYAML 6.0.3`, FP32 precision). Source, configuration, and final-policy digests are recorded in every per-seed summary under [`checkpoints/group_B/`](../checkpoints/group_B/), [`checkpoints/group_C/`](../checkpoints/group_C/), and [`checkpoints/group_D/`](../checkpoints/group_D/), and validated by [`scripts/verify_stage3.py`](../scripts/verify_stage3.py).

The following handoff diagnostics use 100 deterministic episodes per seed on the nominal task and separately on the group's training distribution (training-simulator diagnostics; not the Stage 4 held-out MuJoCo test results):

| Group | Seed | Nominal success | Training-distribution success | Nominal final error (cm) | Pure training (s) | Total run (s) |
| --- | :---: | :---: | :---: | :---: | :---: | :---: |
| B | 0 | 21% | 24% | 9.87 | 292.8 | 293.6 |
| B | 1 | 13% | 26% | 10.68 | 293.3 | 294.1 |
| B | 2 | 18% | 21% | 10.37 | 289.4 | 289.9 |
| C | 0 | 28% | 28% | 7.63 | 282.8 | 283.7 |
| C | 1 | 64% | 64% | 6.37 | 284.9 | 285.6 |
| C | 2 | 76% | 76% | 3.61 | 284.0 | 284.7 |
| D | 0 | 32% | 58% | 9.43 | 285.2 | 286.2 |
| D | 1 | 27% | 26% | 8.39 | 282.7 | 283.5 |
| D | 2 | 63% | 53% | 6.23 | 283.9 | 284.7 |

Averaged equally across the three seeds, the first versus last 50 updates show the following training-distribution trends: B: `-0.81` to `1.00` mean step reward (`27.3%` final-window rollout success); C: `-0.76` to `3.42` (`55.7%`); D: `-0.80` to `2.22` (`47.7%`).

![Group B training curves](../checkpoints/group_B/group_B_training_curves.png)

![Group C training curves](../checkpoints/group_C/group_C_training_curves.png)

![Group D training curves](../checkpoints/group_D/group_D_training_curves.png)

---

## 3. Simulation Evaluation, Statistical Spread, Failure Analysis & Extensions *(Stage 4 — Xinzhe Du)*

### 3.1 Held-out evaluation and policy selection

![Training, held-out evaluation and camera validation in the Nero simulation system](figures/stage4_simulation_system.png)

*Figure 2. Simulation system and observation paths.* Policies train in vectorized NumPy and are exported as frozen weights. The quantitative evaluation ([`eval/held_out.py`](../eval/held_out.py)) builds observations from MuJoCo state and applies the condition's observation delay, sensing error and action delay. In the camera validation, OpenCV maps the cube marker from the MuJoCo overhead view to table coordinates. Both paths use the same end-effector and target coordinate convention, previous command and bounded planar action interface. ([System figure source](../eval/qualitative/README.md))

We evaluated 12 frozen policies (Groups A–D, three training seeds each) on 100 identical held-out MuJoCo layouts per condition (`50000–50099`, 4,800 episodes total). The metric is first entry of the cube centre within `4 cm` of the target over 100 control steps (`5 s`). We simulated sensor and command delays with the shared Stage 3 queues and used the same seeded sensing errors across policies. The independent selection split ([`eval/select_for_real.py`](../eval/select_for_real.py)) used 50 additional layouts per model and condition (`70000–70049`, 2,400 episodes). Each group's representative maximized mean validation success over the four conditions, breaking ties by lower final error and then lower seed. The selected seeds were **A0, B2, C2, and D0** (archived with SHA-256 hashes in [`checkpoints/best_for_real.json`](../checkpoints/best_for_real.json)).

| Group | Nominal | Unseen delays | Sensing bias | Combined | All conditions |
| --- | ---: | ---: | ---: | ---: | ---: |
| A | 63/300 (21.0%) | 12/300 (4.0%) | 29/300 (9.7%) | 13/300 (4.3%) | 117/1200 (9.75%) |
| B | 35/300 (11.7%) | 27/300 (9.0%) | 22/300 (7.3%) | 28/300 (9.3%) | 112/1200 (9.33%) |
| C | 38/300 (12.7%) | 23/300 (7.7%) | 52/300 (17.3%) | 45/300 (15.0%) | 158/1200 (13.17%) |
| D | 18/300 (6.0%) | 36/300 (12.0%) | 23/300 (7.7%) | 46/300 (15.3%) | 123/1200 (10.25%) |

Each entry below is mean final cube–target distance (cm) / mean time to first success in successful episodes (s). A successful episode can leave the target after first entry, so these metrics capture different behaviour.

| Group | Nominal | Unseen delays | Sensing bias | Combined |
| --- | ---: | ---: | ---: | ---: |
| A | 9.51 / 2.65 | 13.27 / 3.12 | 11.79 / 2.56 | 13.20 / 2.74 |
| B | 13.66 / 2.07 | 12.92 / 1.98 | 14.93 / 1.76 | 14.74 / 1.85 |
| C | 11.26 / 2.28 | 16.45 / 2.76 | 11.85 / 2.15 | 18.03 / 2.90 |
| D | 12.54 / 2.32 | 11.73 / 2.88 | 13.36 / 3.15 | 13.19 / 2.75 |

![Success, final error and first-hit time across training seeds](figures/comparison.png)

*Figure 3. Held-out MuJoCo comparison across individual training seeds.* Each training seed is shown as a point and the observed min–max range as a vertical line. B versus A increased success by `+5.0` percentage points under unseen delays, with lower nominal success. C versus A increased success by `+7.7` percentage points under sensing bias and `+10.7` points under the combined condition, with lower nominal success. D reached `12.0%` under unseen delays, compared with `9.0%` for B and `7.7%` for C. D and C achieved `15.3%` and `15.0%` in the combined condition. Three training seeds support descriptive comparisons here [9].

![Cumulative training success versus environment interactions](figures/learning_efficiency.png)

*Figure 4. Learning efficiency.* Cumulative training success against actual environment steps ([`eval/learning_efficiency.py`](../eval/learning_efficiency.py)). Thin lines correspond to individual training seeds; the mean and min–max shading summarize the three seeds per group on each group's training distribution.

### 3.2 Failure trajectories and protocol verification

![Four representative policies in the same nominal camera replay](figures/stage4_abcd_replay_keyframes.png)

*Figure 5. A/B/C/D camera replay for nominal layout 50008.* The selected policies A0, B2, C2 and D0 are shown at `0.00`, `2.50`, and `4.95 s`. The turquoise disc marks the target, the white square marks the cube, and the grey circle is the pusher. A, B and C first reached the target within `1.95`, `2.15`, and `1.65 s`, respectively. C subsequently left the target region, while D never reached it in this rollout. The case illustrates the difference between first-hit success and endpoint error. ([Uncropped frames and per-frame traces](../eval/qualitative/README.md))

For the shared layout `50000`, A seed 2 moved the cube by less than `0.5 cm` under unseen delays, leaving it approximately `15 cm` from the target. Under sensing bias, B seed 0 approached to `10.34 cm` and subsequently ended at `22.27 cm`, whereas A seed 0 approached to `5.04 cm` and narrowly missed the `4 cm` success threshold. These cases illustrate three recurring failure modes: (1) insufficient displacement / failure to establish contact, (2) initial progress followed by lateral slip or retreat, and (3) near-miss stalling outside the `4 cm` threshold. Full traces are archived in [`results/stage4/final/test/example_failures.json`](../results/stage4/final/test/example_failures.json).

We audited the friction of MuJoCo's generated cube–table contacts ([`scripts/check_stage4_friction.py`](../scripts/check_stage4_friction.py)). Scaling the cube geometry alone left the sliding contact at `0.35`. The corrected evaluator scales the table in the combined condition as well, giving a measured contact friction of `0.21`. All final tables above use the corrected MuJoCo rerun, validated by [`scripts/verify_stage4.py`](../scripts/verify_stage4.py). ([Results and verification](../results/stage4/README.md))

### 3.3 Follow-up extensions: Servo calibration & Group E Residual PPO

**Training-Simulator Servo Calibration (Archived as Group F).** Because the official A–D policies trained in the fast NumPy simulator experienced a substantial drop when transferred to MuJoCo (e.g., Group A nominal success dropped from `57.0%` in NumPy to `21.0%` in MuJoCo), we calibrated the training simulator's end-effector servo response against independent MuJoCo motions while retaining the exact PPO configuration, three seeds, and `20,029,440` steps per seed. Independent straight-push trajectories reduced cube-position RMSE from **`64.91 mm` to `5.88 mm`**. On fresh MuJoCo layouts `92000–92099`, mean held-out success across all four conditions rose from **`13.67%` to `22.33%`**, while unseen-delay success fell from `12.3%` to `7.3%`—highlighting that higher nominal fidelity without explicit latency adaptation still leaves policies vulnerable to large unseen delays. ([Calibration data](../results/stage4/extensions/calibration/))

**Group E: Geometry-Guided Residual PPO.** Group E combines the deterministic geometric pushing controller (`train/heuristic.py`) as a base action with a five-frame history PPO policy supplying a bounded residual correction. We matched a direct-action PPO baseline to Group E on the calibrated training environment, perturbations, reward, architecture, seeds, and `3,031,040` interactions per seed. On fresh MuJoCo layouts `94000–94099`, direct-action PPO, geometry alone, and Group E achieved **`3.00%`, `41.75%`, and `44.17%`** overall success across the four conditions. Crucially, Group E improved unseen-delay success from **`7.0%` to `19.0%`** and combined-perturbation success from **`10.0%` to `23.7%`**, with consistent gains in every one of the three residual seeds for both delayed conditions, while sensing-bias success decreased from `61%` to `47%` (Figure 6 & Figure 7). ([Follow-up code and protocols](../eval/extensions/README.md) · [Group E evaluation data](../results/stage4/extensions/residual/))

![Group E residual PPO comparison across four held-out conditions](figures/stage4_residual_comparison.png)

*Figure 6. Group E (geometry-guided residual PPO) vs. matched direct PPO and pure geometry across four held-out MuJoCo conditions.*

![The geometric controller and Group E under the same held-out delays](figures/stage4_residual_replay_keyframes.png)

*Figure 7. Paired qualitative example for Group E.* On layout `94007`, both controllers face four-step observation and execution delays. Group E (seed 2) first moves the cube inside the `4 cm` target radius at `3.65 s` (and later overshoots), whereas the pure geometric controller never reaches the target radius. ([Original frames and executed actions](../eval/qualitative/README.md))

---

## 4. Local Perception, Nero Hardware Control Architecture & Fallback Disclosure *(Stages 4–5 — Xinzhe Du & Shuguo Hu)*

### 4.1 Camera Perception & Frozen-Policy Inference Pipeline
To bridge visual cube tracking and the frozen `8-dim` / `40-dim` policy interface without requiring JAX or PyTorch on the robot host, [`deploy/calibrate_top_cam.py`](../deploy/calibrate_top_cam.py) and [`deploy/perception_inference.py`](../deploy/perception_inference.py) implement a four-point homography calibration (`cv2.getPerspectiveTransform`) paired with HSV marker centroid detection and the zero-dependency `FrozenMLPPolicy` runner. In cloud validation (`pt-20o8l5wa`), [`deploy/replay_top_cam.py`](../deploy/replay_top_cam.py) executed closed-loop overhead-camera replays for all four selected checkpoints (`A0, B2, C2, D0`), confirming end-to-end observation alignment, missing-marker hold behavior, and bounded displacement output ([`deploy/README.md`](../deploy/README.md), [`results/stage4/camera_run.log`](../results/stage4/camera_run.log)).

### 4.2 Safety-Guarded Nero CAN Controller (`pyAgxArm`)
[`deploy/nero_hardware.py`](../deploy/nero_hardware.py) implements the physical AgileX Nero planar-pushing trial runner over the official `pyAgxArm` CAN interface (reusing the verified `DirectNero` safety layer and launch wrapper [`run.ps1`](../run.ps1)). The controller enforces hard real-time and geometric safety invariants before every `move_l` Cartesian command:
- **CAN & Feedback Freshness**: Verifies zero CAN communication errors and checks individual parser frame timestamps (`joint_12..7` within `0.7 s`; `end_pose_xy`, `end_pose_zrx`, `end_pose_ryrz` within `0.15 s`; camera sample age within `0.15 s`).
- **Fixed-Plane & Workspace Enforcement**: Rejects motion if flange height deviates by $> 2\text{ mm}$ (`HEIGHT_TOLERANCE = 0.002 m`) or orientation deviates by $> 2^\circ$ (`ANGLE_TOLERANCE`), and clips every target strictly within both the single-step limit ($\pm 2.0\text{ cm}$) and the tabletop workspace box.
- **20 Hz Timing & Safe Stop**: Logs per-step `camera_age_ms`, `flange_feedback_age_ms`, and `sdk_send_ms`, aborts if a tick expires, and transitions to a checked joint-hold stop (`stop_motion`) on completion or exception.

Offline verification via [`scripts/verify_stage5.py`](../scripts/verify_stage5.py) (`python -m unittest scripts/verify_stage5.py`) passes all **9/9 unit tests**, exercising 5-frame history buffering, all four real exported `.npz` checkpoints (`A/B/C/D`), NaN action rejection, stale camera rejection, expired control-tick timeout, stale CAN frame rejection, CAN-error motion blocking, and safe-stop/JSON logging paths.

### 4.3 Real Nero CAN Latency Measurements & Fallback Simulator Labeling
Brief hardware communication measurements were collected directly on the physical AgileX Nero manipulator over the `agx_cando` CAN interface (`1 Mbps`, firmware `v1.20`, no robot motion commanded) and archived in [`results/hardware/can_latency.json`](../results/hardware/can_latency.json):
- **Sample size**: Two measurement runs totaling **40 round-trip query samples** (`software_version_query_round_trip`).
- **Steady-state CAN round-trip latency**: Median **`2.25 ms`** (`2.2472 ms`; steady-state samples range from `0.88 ms` to `3.85 ms`, with SDK call overhead typically `1.82–4.64 ms`), confirming that steady-state CAN transport comfortably fits inside our `50 ms` (`20 Hz`) control tick.
- **Transient cold-start spikes**: The initial query in each run exhibited sharp latency spikes of **`306.78 ms`** (Run 1) and **`122.40 ms`** (Run 2)—equivalent to `2–6` control ticks at `20 Hz`—providing direct physical motivation for evaluating multi-step unseen delays (`4` steps / `200 ms`) in simulation.

In strict accordance with our proposal's risk-disclosure protocol (*"fallback simulator results will be labeled separately"*), while the physical Nero CAN interface, latency telemetry, and safety-guarded runner are verified, **closed-loop repeated A/B/C/D pushing trials on the physical arm and physical demonstration videos are not yet archived in `results/hardware/`**. Consequently, all quantitative pushing success rates, endpoint errors, completion times, and trajectory figures reported in Section 3 are explicitly **labeled as fallback simulation results** (with MuJoCo serving as the held-out physics evaluator and overhead camera replay validating the vision-to-action interface).

---

## 5. Conclusion & Limitations

### 5.1 Conclusions
Our controlled four-way ablation and follow-up experiments yield three clear conclusions for delayed planar manipulation:
1. **Complementary Effects of History and Randomization**: Under severe unseen sensor and actuator delays (`200 ms` each), combining short `K=5` observation-action histories with training-time delay/dynamics randomization (Group D, `12.0%`) outperforms randomization alone (Group B, `9.0%`), history alone (Group C, `7.7%`), and nominal PPO (Group A, `4.0%`). Under static sensing bias, temporal context (Group C, `17.3%`) provides the largest gain over the nominal baseline (`9.7%`), though randomization introduces a clear trade-off in nominal success.
2. **Sim-to-Sim Dynamics Fidelity Matters as Much as Randomization**: Calibrating the fast training simulator's servo response against MuJoCo reduced straight-push RMSE by $11\times$ (`64.91 mm` $\rightarrow$ `5.88 mm`) and lifted four-condition mean transfer success from `13.67%` to `22.33%`, showing that unmodeled actuator lag between training and test engines can dominate the sim-to-real gap.
3. **Structured Priors Unlock Delay Robustness under Fixed Budgets**: Pure end-to-end PPO struggled to consistently discover contact-rich pushing under heavy randomization within 20M steps. Adding a geometric prior via **Group E residual PPO** more than doubled unseen-delay success (`7.0%` $\rightarrow$ `19.0%`) and combined-perturbation success (`10.0%` $\rightarrow$ `23.7%`) using only `3M` steps per seed.

### 5.2 Limitations & Future Work
- **Training vs. Evaluation Physics Gap**: Groups A–D were trained on the batched NumPy analytical pushing model rather than directly on GPU-vectorized MuJoCo MJX, creating an initial servo-response discrepancy that depressed absolute MuJoCo transfer rates prior to the Section 3.3 calibration study. Future runs should train directly in MJX or with calibrated servo dynamics from the start.
- **First-Hit Success vs. Endpoint Stabilization**: Because episodes do not terminate on first entry and lack an explicit post-entry stopping bonus, policies occasionally push the cube through the `4 cm` target disc and overshoot (e.g., Figure 5 and Figure 7). Adding a target-hold reward or velocity damping near the goal would align first-hit success with endpoint error.
- **Statistical Power with Three Seeds**: While reporting all three individual seeds and min–max intervals avoids hiding variance [9], high seed-to-seed spread (especially in contact-rich pushing) limits formal significance testing; scaling to 5–10 seeds per group is warranted for publication-grade confidence intervals.
- **Pending Physical Nero Validation**: Although the `pyAgxArm` hardware runner and camera perception interface are implemented and offline-verified, completing physical hardware latency measurements and repeated A/B/C/D/E trials on the Nero manipulator remains the immediate next step to close the real-world transfer loop.

---

## 6. Team Member Contributions & Supporting Materials

Our team executed the project via a sequential GitHub relay workflow (`main` branch tags `stage-1` through `v1.0-final-submission`) with non-overlapping module ownership and automated handoff verification ([`scripts/handoff.py`](../scripts/handoff.py)):

| Member (Student ID) | Role & Relay Stage | Concrete Contributions | Code & Supporting Material Links |
| :--- | :--- | :--- | :--- |
| **Yuxuan Yang** (`260010062`) | Team Lead · Stage 1 & Final Integration | Designed repository architecture, frozen `8-dim`/`2-dim` observation-action contract, capacity-matching spec, and portable `.npz` policy format; built MuJoCo XML scene, `NeroPushBaseEnv`, `MjxNeroPushEnv`, Stage 1 verification, automated GitHub relay dashboard, Report Sections Abstract, 1, 2.1, 4–6 & final synthesis. | [`configs/default.yaml`](../configs/default.yaml), [`env/`](../env/), [`scripts/verify_stage1.py`](../scripts/verify_stage1.py), [`scripts/handoff.py`](../scripts/handoff.py), [`docs/index.html`](../docs/index.html) |
| **Zhiqi Zhang** (`260010129`) | Stage 2 · PPO Baseline & Capacity Matching | Built numerically verified batched environment (`train/vector_env.py`), clipped PPO trainer (`train/train_ppo.py`), capacity-matched `CurrentMLP` / `HistoryMLP` actors, and finalized shared reward weights; trained and exported Group A (3 seeds × 20M steps) with provenance curves; authored Report Section 2.2. | [`train/`](../train/), [`checkpoints/group_A/`](../checkpoints/group_A/), [`scripts/verify_stage2.py`](../scripts/verify_stage2.py) |
| **Zhanhong Lin** (`260010153`) | Stage 3 · History/Delay Wrappers & Ablation | Implemented non-intrusive sensor delay buffer, actuator FIFO queue, Gaussian sensing error, dynamics randomization, and `K=5` history stacking (`wrappers/core.py`); trained all 9 models for Groups B, C, and D under identical 20M-step budgets with full SHA-256 provenance; authored Report Section 2.3. | [`wrappers/`](../wrappers/), [`checkpoints/group_B/`](../checkpoints/group_B/), [`checkpoints/group_C/`](../checkpoints/group_C/), [`checkpoints/group_D/`](../checkpoints/group_D/), [`scripts/verify_stage3.py`](../scripts/verify_stage3.py) |
| **Xinzhe Du** (`260010166`) | Stage 4 · Held-out Eval, Extensions & Perception | Built 4-condition held-out MuJoCo evaluator (4,800 test + 2,400 validation episodes), audited/fixed combined contact friction, selected real-robot candidates (`best_for_real.json`), produced all statistical & qualitative figures, implemented camera calibration/inference replay, and developed both follow-up extensions (servo calibration & Group E residual PPO); authored Report Section 3. | [`eval/`](../eval/), [`deploy/perception_inference.py`](../deploy/perception_inference.py), [`deploy/calibrate_top_cam.py`](../deploy/calibrate_top_cam.py), [`results/stage4/`](../results/stage4/), [`report/figures/`](figures/), [`scripts/verify_stage4.py`](../scripts/verify_stage4.py) |
| **Shuguo Hu** (`260010019`) | Stage 5 · Nero Hardware Controller & CAN Latency | Implemented safety-guarded 20 Hz `pyAgxArm` CAN trial runner (`deploy/nero_hardware.py`) with frame-freshness checks, fixed-plane/workspace enforcement, latency telemetry, and safe joint-hold stop; executed 40-sample physical Nero CAN round-trip latency measurements (`2.25 ms` median, `122–307 ms` initial spikes); built PowerShell launcher and 9-case offline verification suite. | [`deploy/nero_hardware.py`](../deploy/nero_hardware.py), [`results/hardware/can_latency.json`](../results/hardware/can_latency.json), [`run.ps1`](../run.ps1), [`scripts/verify_stage5.py`](../scripts/verify_stage5.py) |

---

## References
1. S. Ramstedt, J. Bouteiller, and C. Pal, "Reinforcement Learning with Random Delays," *ICLR*, 2021.
2. X. B. Peng, M. Andrychowicz, W. Zaremba, and P. Abbeel, "Sim-to-Real Transfer of Robotic Control with Dynamics Randomization," *ICRA*, 2018.
3. L. Meng, R. Gorbet, and D. Kulic, "Memory-based Deep Reinforcement Learning for POMDPs," *IROS*, 2021.
4. K. Zakka et al., "MuJoCo Playground," *arXiv:2502.08844*, 2025.
5. J. Schulman, F. Wolski, P. Dhariwal, A. Radford, and O. Klimov, "Proximal Policy Optimization Algorithms," *arXiv:1707.06347*, 2017.
6. A. Curtis et al., "Flow-based Domain Randomization for Learning and Sequencing Robotic Skills," *ICML*, 2025.
7. AgileX Robotics, `agx_arm_sim`, Official Simulation Repository.
8. AgileX Robotics, `pyAgxArm`, Official Python SDK.
9. R. Agarwal, M. Schwarzer, P. S. Castro, A. C. Courville, and M. G. Bellemare, "Deep Reinforcement Learning at the Edge of the Statistical Precipice," *NeurIPS*, 2021.
