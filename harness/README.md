# Closed-Loop Manipulation Evaluation Harness (`harness/`)

This directory bundles the ready-to-run closed-loop manipulation evaluation harness used for **MidRobo** ([arXiv:2612.43021](https://arxiv.org/abs/2612.43021), Sections 5.1–5.3: `LIBERO-2000`, `RoboTwin-250`, and `RoboDojo-328`).

It is adapted directly from upstream **[`roboterax/Fast-RUA`](https://github.com/roboterax/Fast-RUA)** (`RuaHarness`, Apache-2.0; see [`LICENSE`](LICENSE), [`NOTICE`](NOTICE), and [`THIRD_PARTY_VERSIONS.md`](THIRD_PARTY_VERSIONS.md)), with MidRobo's symmetric evaluation extensions already integrated—no separate patch step is required.

---

## 1. What Is Included Beyond Upstream `RuaHarness`

All upstream benchmark system prompts (`prompts/`), RGB-D perception (`SAM3 + DepthScene` in `src/rua_harness/vision/rgbd.py`), robot motion controllers/planners (`OSC_POSE`, `mplib`/`cuRobo`, `RoboDojo`), task initial states, step budgets, and success predicates remain untouched. Key bundled extensions:

1. **Symmetric Raw-Python Fallback Parser (`fallback_code_parser=true`)** in `src/rua_harness/runtime/episode.py`:
   - Because MidRobo mid-training emits raw executable Python directly without `<tool_call>` XML wrappers (and unadapted base VLMs occasionally emit Markdown code blocks or partial XML tags), `fallback_code_parser=true` symmetrically parses valid raw/fenced Python via `ast.parse` into a `python` (or `finish`) tool call whenever `tool_calls` is empty. In all paper comparisons, it is enabled **identically for both `Qwen3.8-27B` and `MidRobo`**.
2. **Per-Turn Thinking Mode Controller (`thinking_mode: "off" | "hybrid" | "on"`)** in `src/rua_harness/runtime/episode.py` & `llm.py`:
   - Passes per-turn `extra_body={"chat_template_kwargs": {"enable_thinking": ...}}` to OpenAI-compatible `vLLM` servers and records per-episode token/latency/trigger telemetry in `result.json`.
   - In `hybrid` (`Dynamic-Hybrid`) mode, thinking is enabled on Turn 1 (`first_turn`) and on turns immediately following an execution traceback, missing tool call, grasp slip/empty-close warning, or blocked/unreachable motion warning, while staying `False` on routine execution turns.
3. **Context-Overflow Guard & Simulator Compatibility**:
   - `scripts/bench_pool.py` marks HTTP 400 context-length overflows as terminal episode failures rather than stalling worker pools in retry loops.
   - `benches/arm.py`, `benches/egl.py`, `benches/libero/{control,sim}.py`, and `services/sam3_server.py` include compatibility fallbacks for `robosuite` minor versions, single-GPU container EGL, and `SAM3_EXTRA_PYTHONPATH`, plus optional `depth=false` pure-RGB mode (`src/rua_harness/vision/rgb_arm.py`).
4. **Pre-Configured MidRobo Defaults**:
   - `config/benches.yml` and `xpolicylab/RuaHarness/deploy.yml` are pre-configured for local `vLLM` (`http://127.0.0.1:8000/v1`, `model: midrobo`, `fallback_code_parser: true`, `thinking_mode: "off"`, `sam3_url: http://127.0.0.1:18300`).

---

## 2. Environment Setup (After Cloning `MidRobo`)

```bash
git clone https://github.com/HumyuShi/MidRobo.git
cd MidRobo

# 1. Install harness Python dependencies (and vLLM >= 0.21.0 for model serving)
pip install -r harness/requirements.txt
pip install "vllm>=0.21.0"

# 2. Install SAM3 GPU dependencies in your perception environment (see comments in
#    harness/requirements.txt: torch==2.7.0, torchvision==0.22.0, timm, sam3) and
#    place the SAM3 checkpoint at harness/checkpoints/sam3.pt.

# 3. Set up the simulator environments you need (LIBERO, RoboTwin 2.0, RoboDojo)
#    See harness/THIRD_PARTY_VERSIONS.md and harness/scripts/setup/
bash harness/scripts/setup/setup_libero.sh
bash harness/scripts/setup/setup_robotwin.sh

# 4. Configure local paths (Python envs, RoboDojo root, SAM3 checkpoint)
cp harness/config/env.example.sh harness/config/env.sh
# Edit harness/config/env.sh (RUA_HARNESS_LIBERO_PYTHON, RUA_HARNESS_ROBOTWIN_PYTHON, ROBODOJO_ROOT)
```

---

## 3. Serve MidRobo-27B & Local `SAM3`

> **Important Serving Note**: `RuaHarness` omits `"temperature"` in its `/v1/chat/completions` payload and relies on server-side defaults. Meanwhile, Hugging Face `generation_config.json` uses sampling (`temperature=1.0, top_p=0.95`) for general reasoning and the Qwen Jinja template defaults `enable_thinking` to `true`. Always launch `vLLM` via the repository's `examples/serve_vllm.sh` so closed-loop evaluation runs deterministically at **`T=0.0`**, **`[Thinking: OFF]` by default**, and **`image:100`** multi-view window support:

```bash
# Terminal 1: Start MidRobo-27B via vLLM (from repo root)
MODEL_ID=perkzzzz/MidRobo \
SERVED_NAME=midrobo \
HOST=127.0.0.1 \
PORT=8000 \
TP_SIZE=2 \
MAX_MODEL_LEN=65536 \
bash examples/serve_vllm.sh

# Terminal 2: Start local SAM3 perception service
cd harness
python services/sam3_server.py --port 18300 --checkpoint checkpoints/sam3.pt
```

---

## 4. Run Closed-Loop Benchmarks (`N = 2,578`)

```bash
export OPENAI_API_KEY="EMPTY"
cd harness
source config/env.sh
```

All paper runs use `skills=false`, `depth=true`, `images_max=20`, `images_low=14`, `fallback_code_parser=true`, and:
- `thinking_mode=off` (`Always-OFF`, default for Zero-FT & downstream SFT baseline)
- `thinking_mode=hybrid` (`Dynamic-Hybrid`)
- `thinking_mode=on` (`Always-ON` ablation)

### A. `LIBERO-2000` (4 Suites &times; 10 Tasks &times; 50 Seeds = 2,000 Episodes, `max_turns=60`)

```bash
# Single-episode smoke test
PYTHONPATH=src python -m rua_harness.benches.run \
  --bench libero --task libero_10_t0 --seed 0 --egl 0 \
  --set api=openai --set api_base=http://127.0.0.1:8000/v1 --set model=midrobo \
  --set sam3_url=http://127.0.0.1:18300 --set skills=false --set depth=true \
  --set max_turns=60 --set budget_s=1800 --set images_max=20 --set images_low=14 \
  --set fallback_code_parser=true --set thinking_mode=off

# Generate full 2,000-episode todo list (seeds 40-49 form held-out Val-400)
mkdir -p logs
python3 -c '
suites = ("libero_10", "libero_goal", "libero_object", "libero_spatial")
with open("logs/lib2000_midrobo.todo", "w") as f:
    for s in suites:
        for t in range(10):
            for seed in range(50):
                f.write(f"libero {s}_t{t} {seed}\n")
'

SETS="api=openai api_base=http://127.0.0.1:8000/v1 model=midrobo sam3_url=http://127.0.0.1:18300 responses=false stream=false reasoning_effort= skills=false depth=true max_turns=60 budget_s=1800 images_max=20 images_low=14 fallback_code_parser=true thinking_mode=off" \
  python3 scripts/bench_pool.py lib2000_midrobo 0,0,1,1 4
```

### B. `RoboTwin-250` (50 Bimanual Tasks &times; 5 `demo_randomized` Seeds = 250 Episodes, `max_turns=40`)

```bash
mkdir -p logs
PYTHONPATH=src python3 -c '
from rua_harness.benches.robotwin.protocol import published_episodes
with open("logs/rt250_midrobo.todo", "w") as f:
    for task, seed in published_episodes():
        f.write(f"robotwin {task} {seed}\n")
'

SETS="api=openai api_base=http://127.0.0.1:8000/v1 model=midrobo sam3_url=http://127.0.0.1:18300 responses=false stream=false reasoning_effort= skills=false depth=true max_turns=40 budget_s=1800 images_max=20 images_low=14 fallback_code_parser=true thinking_mode=off" \
  python3 scripts/bench_pool.py rt250_midrobo 0,1 2
```

### C. `RoboDojo-328` (Unseen Bimanual `general_pickup` [163] + `align_blocks` [165] = 328 Episodes, `max_turns=100`)

Evaluated through the bundled `xpolicylab/RuaHarness/` runner (`scripts/batch.sh` / `scripts/run_one.sh`). Before launching:
1. Set `ROBODOJO_ROOT` in `config/env.sh` and symlink `harness/xpolicylab/RuaHarness` to `$ROBODOJO_ROOT/XPolicyLab/policy/RuaHarness` (applying RoboDojo's layout-selection patch if needed; see `scripts/batch.sh` header).
2. Populate `logs/rd328_midrobo.todo` with one episode per line (`TASK SEED LAYOUT`, covering the 163 `general_pickup` and 165 `align_blocks` evaluation episodes).

```bash
RUA_HARNESS_API=openai \
RUA_HARNESS_API_BASE=http://127.0.0.1:8000/v1 \
RUA_HARNESS_MODEL=midrobo \
RUA_HARNESS_SAM3_URL=http://127.0.0.1:18300 \
RUA_HARNESS_SKILLS=false \
RUA_HARNESS_MAX_TURNS=100 \
RUA_HARNESS_BUDGET_S=1800 \
RUA_HARNESS_IMAGES_MAX=20 \
RUA_HARNESS_IMAGES_LOW=14 \
RUA_HARNESS_FALLBACK_CODE_PARSER=true \
RUA_HARNESS_THINKING_MODE=off \
  bash scripts/batch.sh rd328_midrobo 4
```

Score any completed run directory (e.g., `results/lib2000_midrobo`) with:

```bash
python3 scripts/bench_score.py results/lib2000_midrobo
```

---

## 5. Reference Results ([arXiv:2612.43021](https://arxiv.org/abs/2612.43021), Tables 5–7)

| Model / Stage | `thinking_mode` | LIBERO-2000 (`N=2,000`) | RoboTwin-250 (`N=250`) | RoboDojo-328 (`N=328`) | Macro Avg | Micro Avg (`N=2,578`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `Qwen3.8-27B` (Zero-FT) | `off` | 4.00% | 21.60% | 13.72% | 13.11% | 6.94% |
| **`MidRobo-27B` (Zero-FT)** | **`off`** | **67.35%** | **44.00%** | **27.44%** | **46.26%** | **60.01%** |
| `MidRobo-27B` (Zero-FT) | `hybrid` | 64.75% | 40.00% | 24.70% | 43.15% | 57.25% |
| `MidRobo-27B` (Zero-FT) | `on` | 63.75% | 44.40% | 16.46% | 41.54% | 55.86% |
| `Qwen3.8-27B` + 2-Ep SFT\* | `off` | 78.70% | 44.00% | 61.28% | 61.33% | 73.12% |
| **`MidRobo-27B` + 2-Ep SFT\*** | **`off`** | **80.20%** | **53.20%** | **65.85%** | **66.42%** | **75.76%** |
| **`MidRobo-27B` + 2-Ep SFT\*** | **`hybrid`** | **83.10%** | **54.40%** | **63.72%** | **67.07%** | **77.85%** |

<sub>\* Zero-FT rows evaluate the released `perkzzzz/MidRobo` checkpoint directly. Downstream `+ 2-Ep SFT` rows apply matched 2-epoch 3D code SFT on top of each backbone (separate SFT weights are not bundled in the base release).</sub>
