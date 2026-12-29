# Pure-RGB Online RL Plugin (`rl/`)

This directory provides MidRobo's lightweight, self-contained **Pure-RGB Online RL plugin** ([arXiv:2612.43021](https://arxiv.org/abs/2612.43021), Section 5.4), built as a clean drop-in overlay on top of upstream **[`mit-han-lab/pear`](https://github.com/mit-han-lab/pear)** (`Apache-2.0`, tested at commit `ee0deca897028af5979226733fbb47ee6135cf7b`).

Unlike depth-assisted RGB-D evaluation (`harness/`), this RL environment exposes **100% raw unannotated RGB cameras** (zero depth maps, zero 3D detectors, zero visual grid/ruler/crosshair overlays) paired with calibrated camera back-projection primitives (`anchor`, `refine`, `project`, `ray_to_plane`) and the MidRobo Python execution API.

---

## 1. Directory Layout

| Path | Description |
| :--- | :--- |
| `pear_overlay/pear/agent_loop/python_tool_parser.py` | `Qwen3_8PyruaToolParser` (`rollout.multi_turn.format=qwen3_8_pyrua`) accepting raw Python and fenced ```` ```python ```` blocks after `</think>` |
| `pear_overlay/pear/envs/libero_pyrua/tool.py` | `PyruaEnvironmentTool` subclassing PEAR's `EnvironmentTool` with zero core modifications |
| `pear_overlay/pear/envs/libero_pyrua_raw_rgb/` | `LiberoPyruaRawRgbEnv` (5 LIBERO suites on CPU Mesa EGL), `smoke_test.py`, `configs/libero_mix_60_40_train.json` (approx. 60/40: 3,200 LIBERO-4 + 2,160 LIBERO-90 = 5,360 episodes), `configs/libero_all_val_40_49.json` (held-out Val-400), and `configs/tool_config.yaml` |
| `pear_overlay/pear/envs/remote_pyrua_raw_rgb/` | `RemoteHttpPyruaEnv` generic proxy for co-training with remote HTTP simulator pools + `multi_env_tool_config.example.yaml` |
| `pear_overlay/examples/models/qwen3_8_27b_pear/train/` | `run_pyrua_raw_rgb_libero.sh` (Single-Env GRPO) and `run_pyrua_raw_rgb_multienv.example.sh` (Multi-Env template) |
| `pear_overlay/tests/agent_loop/test_python_tool_parser_on_cpu.py` | CPU unit tests for `Qwen3_8PyruaToolParser` and `PyruaEnvironmentTool` |
| `runtime/src/pyrualean/` | Bundled Pure-RGB Python execution runtime (`rgb_geo.py`, `midrobo_adapter.py`, `hosts/libero_scene.py`, `hosts/libero_dojo_tools.py`, `libero_xpl.py`; Apache-2.0) |
| `patches/pear_user_env_fallback.patch` | 3-line container-safe `USER` env fallback for upstream `libero`, `libero_pro`, and `libero_plus` |

---

## 2. Quick Setup (Overlay onto `mit-han-lab/pear`)

```bash
# 1. Clone upstream PEAR at the tested commit
git clone https://github.com/mit-han-lab/pear.git
cd pear
git checkout ee0deca897028af5979226733fbb47ee6135cf7b

# 2. Apply the container-safe USER env fallback patch BEFORE running scripts/install.sh
#    (upstream scripts/install/sim/libero/install.sh runs an import check on the libero env)
git apply /path/to/MidRobo/rl/patches/pear_user_env_fallback.patch

# 3. Follow upstream PEAR README to install environments into $WORK_DIR (scripts/install.sh)

# 4. Overlay MidRobo's Pure-RGB RL plugin and bundled runtime into the PEAR checkout
cp -r /path/to/MidRobo/rl/pear_overlay/. .
mkdir -p third_party
cp -r /path/to/MidRobo/rl/runtime third_party/midrobo_rgb_runtime
```

---

## 3. Smoke Tests (Before Launching Multi-Node RL)

```bash
# 1. CPU unit test for parser & EnvironmentTool (inside PEAR's verl environment)
PYTHONPATH=pear/utils/sitecustomize:.:3rdparty/verl/src \
  "$WORK_DIR/envs/verl/bin/pytest" tests/agent_loop/test_python_tool_parser_on_cpu.py -v

# 2. Live CPU Mesa EGL LIBERO + LIBERO-90 zero-overlay smoke test (inside PEAR's libero environment)
LIBERO_MESA_DIR="$WORK_DIR/envs/mesa" \
LIBERO_CONFIG_PATH="$WORK_DIR/envs/libero/etc/libero" \
PYRUA_RGB_ROOT="$PWD/third_party/midrobo_rgb_runtime" \
  "$WORK_DIR/envs/libero/bin/python" pear/envs/libero_pyrua_raw_rgb/smoke_test.py
```

---

## 4. Launch Pure-RGB Online GRPO Training (Reference Templates)

> **Important Format-Alignment Note**: Because Pure-RGB mode disables `offset(None, ...)` and introduces calibrated pixel-grounding primitives (`anchor(name, u, v, ...)` / `refine()`), Section 5.4 runs a lightweight format-alignment SFT/RFT warm-up before online GRPO so both `Qwen3.8-27B` and `MidRobo-27B` start with valid `anchor()` syntax and reduce parse drift.

First start a Ray cluster following upstream PEAR's quickstart (registering trainer and rollout node resources, e.g., `ray start --head --resources='{"trainer": 1}'` / `--resources='{"rollout": 1}'`) and export `RAY_ADDRESS` to your cluster head before invoking the reference launcher templates below.

Note that `run_pyrua_raw_rgb_libero.sh` is a clean reference template (defaulting to `STEPS=150`, `BATCH=64`, `LENGTH_PENALTY_COEFF=0`); the paper's matched Section 5.4 experiment used 120 updates, 32 filtered prompt groups, and a phased curriculum, while full Multi-Env reproduction additionally requires co-training with external remote HTTP simulator pools via `RemoteHttpPyruaEnv`.

```bash
# Single-Env approx. 60/40 LIBERO-4 + LIBERO-90 Pure-RGB Online GRPO (reference template)
RAY_ADDRESS=auto \
WORK_DIR=/path/to/pear_work \
GPU=h100 \
RUN=/path/to/runs/midrobo_raw_rgb_libero \
TRAINER_NNODES=2 \
ROLLOUT_NNODES=4 \
MODEL=/path/to/your_aligned_midrobo_ckpt \
PYRUA_RGB_ROOT="$PWD/third_party/midrobo_rgb_runtime" \
  bash examples/models/qwen3_8_27b_pear/train/run_pyrua_raw_rgb_libero.sh
```

To co-train LIBERO alongside external remote HTTP simulator pools, subclass `pear.envs.remote_pyrua_raw_rgb.base.RemoteHttpPyruaEnv`, add it to `pear/envs/remote_pyrua_raw_rgb/multi_env_tool_config.example.yaml`, and adapt `examples/models/qwen3_8_27b_pear/train/run_pyrua_raw_rgb_multienv.example.sh`.

---

## 5. Reference Results ([arXiv:2612.43021](https://arxiv.org/abs/2612.43021), Section 5.4)

| Policy | Held-out Val-400 (`N=400`) | LIBERO-2000 (`N=2,000`) | LIBERO-10 (`N=500`) | LIBERO-PRO (`N=1,504`) | LIBERO-Plus (`N=1,400`) | 11-Axis OOD (`N=2,904`) | Parse-Drift &darr; |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Qwen3.8-27B` RL (Aligned, 1-Env) | 46.25% | 44.80% | 6.8% | 35.17% | 32.50% | 33.88% | 2.16% |
| **`MidRobo-27B` RL (Single-Env)** | **49.00%** | **60.70%** | **31.6%** | **46.61%** | **49.43%** | **47.97%** | **0.00%** |
| **`MidRobo-27B` RL (Multi-Env)** | **71.50%** | **85.55%** | **78.0%** | **64.96%** | **71.07%** | **67.91%** | **0.02%** |

---

## License

All files under `rl/` are derived from Apache-2.0 upstream projects ([`mit-han-lab/pear`](https://github.com/mit-han-lab/pear) and `PyRUA-Lean`) and are licensed under the [Apache License 2.0](LICENSE) (see [`NOTICE`](NOTICE)).
