<div align="center">

<p>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/midrobo_wordmark_dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="assets/midrobo_wordmark_light.svg">
    <img alt="MidRobo" src="assets/midrobo_wordmark_light.svg" height="52">
  </picture>
</p>

<h3>Be the Bridge, Be the Base!</h3>

<p><em>Verifiable Data Synthesis and Mid-Training for Embodied Coding Agents</em></p>

<p>
  <a href="https://humyushi.github.io/MidRobo/"><img alt="Project Page" src="https://img.shields.io/badge/Project%20Page-MidRobo-9f1239?style=flat-square&logo=googlechrome&logoColor=white"></a>
  <a href="https://huggingface.co/perkzzzz/MidRobo"><img alt="Hugging Face" src="https://img.shields.io/badge/Hugging%20Face-MidRobo--27B-ffd21e?style=flat-square&logo=huggingface&logoColor=black"></a>
  <a href="https://arxiv.org/abs/2612.43021"><img alt="arXiv" src="https://img.shields.io/badge/arXiv-2612.43021-b31b1b?style=flat-square&logo=arxiv&logoColor=white"></a>
</p>

</div>

![MidRobo Overview](assets/fig1_framework.png)

<div align="center">

<p>
  Hengyu Shi<sup>1,*</sup>, Cuijie Xu<sup>2,*</sup>, Yaqing Sheng<sup>1,3,*</sup>, Junhao Su<sup>1,*</sup>, Tianyang Han<sup>1,*</sup>, Zheyan Wu<sup>4</sup>,<br>
  Lixin Liu<sup>5</sup>, Wenhao Chen<sup>6</sup>, Kai Ma<sup>7</sup>, Xu Yang<sup>8</sup>, Hanyang Ding<sup>8</sup>,
  Yabing Shi<sup>1,&dagger;</sup>, Jincheng Yu<sup>2,&dagger;</sup>
</p>

<p>
  <sub>
    <sup>1</sup>SenseTime Research &middot; <sup>2</sup>Tsinghua University &middot; <sup>3</sup>NUDT &middot; <sup>4</sup>Sichuan Normal University &middot;
    <sup>5</sup>CUHK &middot; <sup>6</sup>Beihang University &middot; <sup>7</sup>SJTU &middot; <sup>8</sup>Independent Researcher<br>
    <sup>*</sup>Equal contribution &nbsp;&middot;&nbsp; <sup>&dagger;</sup>Corresponding authors
  </sub>
</p>

</div>

## Overview

Pre-trained multimodal foundation models excel at visual reasoning and coding, making executable code a natural hardware-agnostic interface for robot control without hardware-bound VLA decoders. Yet general pre-training involves no physical robot interaction—leaving a wide distribution gap that existing VLA pipelines and open-weight robot agents largely attempt to bridge through teacher distillation or target-coupled post-training alone.

**MidRobo** bridges general pre-training and downstream post-training through dedicated **embodied mid-training** built **exclusively from public open-source data**. It compiles heterogeneous robot trajectories into boilerplate-free, **loop-compacted executable Python** (folding smooth free-space motions into standard `CaP Block` loops while keeping turn-by-turn `Step` visual feedback near contact and recovery) paired with a switchable **dual-mode reasoning protocol (`[Thinking: on/off]`)** trained via state-aware thinking dropout. Normalizing **50 robot embodiments** from an **~80B** raw pool into a verified **4.45B** four-pillar corpus (`E/R/U/C`) followed by **0.37B** zero-repeat cosine annealing, a single unified MidRobo checkpoint performs cross-embodiment manipulation out of the box and improves downstream SFT, selective on-demand reasoning (`Dynamic-Hybrid`), pure-RGB online RL across 11 unseen OOD axes, and 19 spatial/general multimodal benchmarks.

This repository provides both the **minimal MidRobo robot adapter SDK** (for physical robots, custom simulators, and post-training) and the **bundled closed-loop manipulation evaluation harness (`harness/`)** used for the paper's RGB-D benchmark suites:

- **`midrobo/adapter.py`**: Minimal `RobotAdapter` interface clearly separating **9 Native Mid-Trained v4 APIs** (`move`, `move_both`, `open`, `close`, `done`, plus geometry helpers) from **Optional Downstream Extensions** (`delta`, `stroke`, `state`, `anchor`, `descend_until_contact`, `triangulate`), plus Post-Train/RL lifecycle hooks (`reset`, `get_observations`, `compute_reward`) and `MockRobotAdapter`.
- **`midrobo/primitives.py`**: Pure-Python/NumPy canonical implementations of `offset` (accepting `None`, 3D coordinates, or anchor dicts), `lerp`, `lerp_rpy`, `bezier` (canonical 4-arg quadratic `bezier(start, via, end, t)` plus general `bezier(pts, t)`), `(-180, 180]` Euler canonicalization, `triangulate`, and RGB plane projection (`pixel_to_plane_anchor`).
- **`midrobo/protocol.py`**: Exact **Unified MidRobo Python API v4** prompt builders (13-key `[EmbodimentSpec]` at user-message top with no closing tag, `[Thinking: on/off]`, `[cam:*]<image>`, `{"arm_initial": ...}`, and `role: "tool"` receipt builder `build_tool_message`), `extract_code` (raw Python + fenced fallback), `trim_image_history`, and `exec_code_captured` (stdout, last expression, traceback, and wall-clock timeout guard).
- **`midrobo/runner.py`**: Compact multi-turn `EpisodeRunner` and `TurnResult` supporting closed-loop inference, SFT trajectory replay, and lightweight online RL rollouts (per-turn timeout & action-budget guards, image sliding-window trimming, reward/terminated/truncated and parse-drift telemetry).
- **`harness/`**: Ready-to-run closed-loop 3D perception & manipulation evaluation harness adapted from [`roboterax/Fast-RUA`](https://github.com/roboterax/Fast-RUA) (`Apache-2.0`), pre-configured with MidRobo's symmetric `fallback_code_parser`, per-turn `thinking_mode` (`off | hybrid | on`), and simulator compatibility fixes for reproducing `LIBERO-2000`, `RoboTwin-250`, and `RoboDojo-328`.
- **`rl/`**: Lightweight Pure-RGB online GRPO RL plugin (`Apache-2.0`) designed as a drop-in overlay on top of [`mit-han-lab/pear`](https://github.com/mit-han-lab/pear) (`ee0deca8`), bundling `Qwen3_8PyruaToolParser`, `PyruaEnvironmentTool`, `LiberoPyruaRawRgbEnv`, `RemoteHttpPyruaEnv`, calibrated pure-RGB runtime (`runtime/src/pyrualean`), and sanitized reference launch templates for Section 5.4 (`LIBERO-2000` & 11-axis OOD; full Multi-Env co-training additionally connects external remote HTTP simulator pools).
- **`examples/`**: Runnable scripts reusing recorded physical dual-arm MidRobo rollouts (`real_midrobo_01`, `real_midrobo_02`), a minimal `vLLM` → `EpisodeRunner` bridge, verified deterministic `serve_vllm.sh`, and canonical v4 4-pillar (`E/R/U/C`) JSONL format samples.

## Zero-Shot Closed-Loop Demonstrations

Without task-specific fine-tuning, frozen MidRobo-27B weights drive physical dual-arm robots and unseen Isaac Sim whiteboard tasks directly from pure RGB observations (8&times; speed; see the [Project Page](https://humyushi.github.io/MidRobo/) for full interactive playback with frame-synced Python code and simulation videos):

<table>
  <tr>
    <td width="50%" align="center">
      <img src="assets/real_midrobo_02_8x.webp" alt="Dual-Arm Bi-Color Writing MidROBO, Tiger Sketch and Peace Sign (8x)" width="100%">
      <br>
      <b>Dual-Arm Bi-Color Writing &amp; Freehand Sketching</b><br>
      <sub>Real dual-arm &middot; pure-RGB &middot; 5 turns &middot; 165 actions (8&times;)</sub>
    </td>
    <td width="50%" align="center">
      <img src="assets/real_midrobo_01_8x.webp" alt="Continuous 48-Turn Bimanual Plush Handover and Return (8x)" width="100%">
      <br>
      <b>Continuous 48-Turn Bimanual Plush Handover &amp; Return</b><br>
      <sub>Real dual-arm &middot; pure-RGB &middot; 48 turns &middot; 81 actions (8&times;)</sub>
    </td>
  </tr>
</table>

## Benchmark Highlights

> **Evaluation Scope**: Zero-shot manipulation and 19 spatial/general VLM benchmarks evaluate the released **MidRobo-27B** checkpoint directly without task-specific fine-tuning. Downstream 3D Code SFT and Single-Env Pure-RGB Online RL compare identical post-training recipes initialized from **MidRobo** vs. **Qwen3.8-27B**; Multi-Env Pure-RGB RL further co-trains **MidRobo** with remote simulator pools.

![MidRobo Benchmark Overview](assets/benchmark_overview.png)

| Setting | Benchmark / Scope | Qwen3.8-27B | **MidRobo (27B)** | Gain |
| :--- | :--- | :---: | :---: | :---: |
| **Zero-Shot Manipulation** (`Always-OFF`) | LIBERO-2000 / RoboTwin-250 / RoboDojo-328 Macro Avg (`N=2,578`) | 13.11% | **46.26%** | **+33.15 pp** |
| **Zero-Shot Manipulation** (`Always-OFF`) | LIBERO-2000 Unseen 1-Arm (`N=2,000`) | 4.00% | **67.35%** | **+63.35 pp** |
| **Downstream 3D Code SFT** (`Always-OFF`) | 3-Benchmark Macro Avg (matched 2-epoch SFT) | 61.33% | **66.42%** | **+5.09 pp** |
| **Downstream 3D Code SFT** (`Dynamic-Hybrid`) | 3-Benchmark Macro Avg / LIBERO-2000 (26.6% thinking turns) | — | **67.07% / 83.10%** | **+0.65 / +2.90 pp** |
| **Downstream Pure-RGB RL** (Aligned 1-Env vs. Multi-Env) | LIBERO-2000 (`N=2,000`; matched 1-Env MidRobo: `60.70%`) | 44.80% | **85.55%** | **+40.75 pp** |
| **Downstream Pure-RGB RL** (Aligned 1-Env vs. Multi-Env) | 11-Axis OOD Combined (`LIBERO-PRO` + `LIBERO-Plus`, `N=2,904`; matched 1-Env MidRobo: `47.97%`) | 33.88% | **67.91%** | **+34.03 pp** |
| **Spatial & General VLM** (`Thinking: OFF`) | 19 Public Benchmarks (`N=35,596`: 10 Spatial + 9 General) | 70.94% | **72.95%** | **+2.01 pp** |

## Installation

```bash
git clone https://github.com/HumyuShi/MidRobo.git
cd MidRobo

# Minimal robot adapter SDK (no heavy dependencies)
pip install -e .

# Optional: OpenAI client (for calling a vLLM server) and pytest for tests
pip install -e ".[vllm,dev]"

# Optional: vLLM inference server (for examples/serve_vllm.sh)
pip install "vllm>=0.21.0"

# Optional: dependencies for the bundled closed-loop evaluation harness (harness/)
# Note: SAM3 GPU deps (torch/torchvision/timm/sam3) are installed separately; see harness/README.md
pip install -r harness/requirements.txt
```

## Quickstart

### 1. Run Offline Demos (No GPU / Hardware Required)

```bash
# Replay both recorded physical dual-arm rollouts (53 turns / 246 recorded actions)
python examples/01_replay_real_demos.py -v

# Run the minimal MidRobo -> RobotAdapter bridge (offline dry-run)
python examples/02_minimal_vllm_adapter.py
```

### 2. Serve MidRobo-27B with `vLLM`

```bash
MODEL_ID=perkzzzz/MidRobo TP_SIZE=2 bash examples/serve_vllm.sh
```

`examples/serve_vllm.sh` enforces deterministic greedy decoding (`--override-generation-config '{"temperature":0.0,"top_p":1.0,"max_new_tokens":8192}'`), defaults to `[Thinking: OFF]` (`--default-chat-template-kwargs '{"enable_thinking":false}'`), and enables 20-image multi-view sliding windows (`--limit-mm-per-prompt '{"image":100,"video":0}'`).

Connect the live vLLM server directly to your `RobotAdapter`:

```bash
python examples/02_minimal_vllm_adapter.py \
  --base-url http://127.0.0.1:8000/v1 \
  --model midrobo \
  --image assets/showcase_gallery.png \
  --task "Pick up the red marker and place it near the center of the workspace."
```

### 3. Run Closed-Loop Manipulation Benchmarks (`harness/`)

With `examples/serve_vllm.sh` running on `http://127.0.0.1:8000/v1`, you can run the bundled evaluation harness directly—no separate upstream clone or patching needed:

```bash
# Terminal 1: Start local SAM3 perception service (place sam3.pt under harness/checkpoints/)
cd harness
python services/sam3_server.py --port 18300 --checkpoint checkpoints/sam3.pt

# Terminal 2: Run a LIBERO single-episode smoke test (after simulator setup & editing harness/config/env.sh)
export OPENAI_API_KEY="EMPTY"
cd harness
source config/env.sh
PYTHONPATH=src python -m rua_harness.benches.run \
  --bench libero --task libero_10_t0 --seed 0 --egl 0 \
  --set api=openai --set api_base=http://127.0.0.1:8000/v1 --set model=midrobo \
  --set sam3_url=http://127.0.0.1:18300 --set skills=false --set depth=true \
  --set max_turns=60 --set fallback_code_parser=true --set thinking_mode=off
```

See **[`harness/README.md`](harness/README.md)** for full simulator environment setup (`LIBERO-2000`, `RoboTwin-250`, `RoboDojo-328`), batch pool evaluation commands (`scripts/bench_pool.py` and `xpolicylab/RuaHarness`), and `thinking_mode` (`off | hybrid | on`) sweeps.

> **Protocol & Post-Training Notes**:
> - **Raw-Python Output & vLLM Defaults**: MidRobo emits boilerplate-free raw Python directly on its 9 native v4 APIs (`robot.move`, `robot.move_both`, `robot.open`, `robot.close`, `offset`, `lerp`, `lerp_rpy`, `bezier(start, via, end, t)`, `done()`). `examples/serve_vllm.sh` locks deterministic greedy defaults (`T=0.0`, `enable_thinking=false`, `image=100`), and `harness/` enables symmetric `fallback_code_parser=true` for both `Qwen3.8-27B` and `MidRobo`.
> - **Dual-Mode Thinking**: Keep `thinking_mode=off` (`[Thinking: off]`) as the default for the zero-shot checkpoint (`46.26%` 3-benchmark macro avg); after downstream SFT calibrates stopping boundaries, `thinking_mode=hybrid` (`Dynamic-Hybrid`) reaches `67.07%` macro (`83.10%` on `LIBERO-2000`).
> - **Adapting to Custom APIs**: When adapting MidRobo to a downstream environment introducing custom primitives (such as depth-free pure-RGB pixel-grounding `anchor()`), run a lightweight format-alignment SFT/RFT warm-up before online RL (see [`rl/README.md`](rl/README.md)).

### 4. Minimal Python SDK & Multi-Turn Runner Usage

```python
from midrobo import (
    EmbodimentSpec,
    EpisodeRunner,
    MockRobotAdapter,
)

robot = MockRobotAdapter(arms=("L", "R"))
spec = EmbodimentSpec(
    robot_id="dual_arm_tabletop",
    arms=("L", "R"),
    dof_per_arm=7,
    cameras_available=("head", "left_wrist", "right_wrist"),
)

runner = EpisodeRunner(
    robot,
    embodiment=spec,
    thinking=False,
    max_turns=20,
    max_actions_per_turn=64,
    max_images=20,
    turn_timeout_s=10.0,
)
messages = runner.reset("Pick up the blue plush toy.", cameras=("head",))

model_reply = "robot.open('L')\nrobot.move('L', offset(None, -0.15, 0.05, 0.90))\ndone()"
turn = runner.step(model_reply)
print(turn.ok, turn.action_count, turn.tool_message, runner.telemetry())
```

To connect a real robot, simulator (Isaac Sim, MuJoCo, ROS 2), or custom post-training loop, subclass `midrobo.RobotAdapter` and implement `move`, `open`, `close`, and `state` (plus optional `reset`, `get_observations`, `compute_reward`, and downstream extensions like `delta` / `anchor` if needed).

## Repository Layout

| Path | Description |
| :--- | :--- |
| `midrobo/adapter.py` | Minimal `RobotAdapter` interface (native v4 APIs + optional extensions + RL hooks), `ActionReceipt`, `MockRobotAdapter` |
| `midrobo/primitives.py` | `offset` (coords/dict), `lerp`, `lerp_rpy`, `bezier` (4-arg & general), `triangulate`, `canonicalize_rpy`, plane anchor |
| `midrobo/protocol.py` | Exact Unified MidRobo v4 prompt/tool builders (`13-key [EmbodimentSpec]`, `[Thinking: on/off]`), `extract_code`, `trim_image_history`, `exec_code_captured` |
| `midrobo/runner.py` | Multi-turn `EpisodeRunner` & `TurnResult` (stdout/traceback capture, timeout/action-budget guards, RL/parse-drift telemetry) |
| `harness/` | Ready-to-run closed-loop 3D evaluation harness (`LIBERO-2000`, `RoboTwin-250`, `RoboDojo-328`) with symmetric `fallback_code_parser` & `thinking_mode` (`off \| hybrid \| on`); see [`harness/README.md`](harness/README.md) |
| `rl/` | Pure-RGB online GRPO RL plugin & runtime overlay for [`mit-han-lab/pear`](https://github.com/mit-han-lab/pear) (`LIBERO-4` + `LIBERO-90` & remote HTTP multi-env); see [`rl/README.md`](rl/README.md) |
| `examples/serve_vllm.sh` | Verified deterministic `vLLM` serving script (`T=0.0` override, `enable_thinking=false` default, `image:100` limit, `--mamba-cache-mode align`) |
| `examples/01_replay_real_demos.py` | Replays recorded physical dual-arm rollouts (`real_midrobo_01` & `real_midrobo_02`) |
| `examples/02_minimal_vllm_adapter.py` | Minimal `vLLM` → `EpisodeRunner` bridge (offline dry-run & live vLLM) |
| `examples/data/sample_4pillars.jsonl` | Canonical v4 `E / R / U / C` four-pillar data format samples |
| `tests/test_sdk.py` | Unit tests covering primitives, v4 protocol, `EpisodeRunner`, and recorded rollouts |

## Safety Advisory

`midrobo.exec_code_captured` executes model-generated Python in-process with AST checks, restricted builtins, and wall-clock timeouts; it is not an OS-level security sandbox. Isolate untrusted generated code in a restricted worker process before connecting privileged resources, and before executing on physical hardware, always wrap your `RobotAdapter` with workspace bounding boxes, joint/velocity/torque limits, collision checking, and a hardware emergency stop (E-stop).

## Citation

```bibtex
@article{shi2026midrobo,
  title   = {MidRobo: Verifiable Data Synthesis and Mid-Training for Embodied Coding Agents},
  author  = {Shi, Hengyu and Xu, Cuijie and Sheng, Yaqing and Su, Junhao and Han, Tianyang and Wu, Zheyan and Liu, Lixin and Chen, Wenhao and Ma, Kai and Yang, Xu and Ding, Hanyang and Shi, Yabing and Yu, Jincheng},
  journal = {arXiv preprint arXiv:2612.43021},
  year    = {2026}
}
```

## License

MidRobo weights, SDK, and examples are released under the [MIT + NO CLAUDE License (MITNC-1.0)](LICENSE) (`SPDX-License-Identifier: LicenseRef-MITNC-1.0`). The bundled evaluation harness under [`harness/`](harness/) (adapted from [`roboterax/Fast-RUA`](https://github.com/roboterax/Fast-RUA)) and the Pure-RGB RL plugin under [`rl/`](rl/) (derived from [`mit-han-lab/pear`](https://github.com/mit-han-lab/pear) and `PyRUA-Lean`) remain licensed under the Apache License 2.0 (see [`harness/LICENSE`](harness/LICENSE), [`harness/NOTICE`](harness/NOTICE), [`rl/LICENSE`](rl/LICENSE), and [`rl/NOTICE`](rl/NOTICE)).
