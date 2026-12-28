/**
 * MidRobo Project Page Manifest — English Academic Edition
 * =============================================================================
 * All site copy, metrics, video paths, data mixture figures, and BibTeX fields
 * live in this single file for quick editing.
 */

window.SITE_CONTENT = {
  meta: {
    brand: "MidRobo",
    wordmark: "MidRobo",
    title: "Be the Bridge, Be the Base!",
    authors: [
      { name: "Hengyu Shi", sup: "1,*" },
      { name: "Cuijie Xu", sup: "2,*" },
      { name: "Yaqing Sheng", sup: "1,3,*" },
      { name: "Junhao Su", sup: "1,*" },
      { name: "Tianyang Han", sup: "1,*" },
      { name: "Zheyan Wu", sup: "4" },
      { name: "Lixin Liu", sup: "5" },
      { name: "Wenhao Chen", sup: "6" },
      { name: "Kai Ma", sup: "7" },
      { name: "Xu Yang", sup: "8" },
      { name: "Hanyang Ding", sup: "8" },
      { name: "Yabing Shi", sup: "1,†" },
      { name: "Jincheng Yu", sup: "2,†" }
    ],
    affiliations: [
      { sup: "1", name: "SenseTime Research" },
      { sup: "2", name: "Tsinghua University" },
      { sup: "3", name: "National University of Defense Technology" },
      { sup: "4", name: "Sichuan Normal University" },
      { sup: "5", name: "The Chinese University of Hong Kong" },
      { sup: "6", name: "Beihang University" },
      { sup: "7", name: "Shanghai Jiao Tong University" },
      { sup: "8", name: "Independent Researcher" }
    ],
    affiliation: "SenseTime Research · Tsinghua University · NUDT · SICNU · CUHK · Beihang · SJTU",
    authorNote: "* Equal contribution  ·  † Corresponding authors",
    academicLinks: [
      { label: "Paper", icon: "paper", href: "https://arxiv.org/abs/2612.43021", external: true },
      { label: "Code", icon: "github", href: "https://github.com/HumyuShi/MidRobo", external: true },
      { label: "Model", icon: "hf", href: "https://huggingface.co/perkzzzz/MidRobo", external: true },
      { label: "BibTeX", icon: "quote", href: "#citation", external: false }
    ]
  },

  playback: {
    defaultRate: 2,
    rates: [0.5, 1, 1.5, 2, 3, 4]
  },

  /* ---------------- Hero Teaser Video (Bi-Color MidROBO Writing) ---------------- */
  heroDemo: {
    title: "Zero-Shot Bi-Color Pen Swap: Blue 'Mid' + Red 'ROBO' (Frozen Mid-Training Weights)",
    src: "./assets/videos/midrobo_wb_bicolor_hd_1120x368.mp4",
    poster: "./assets/images/midrobo_wb_bicolor_hd_final_dualview.webp",
    metrics: [
      { label: "Setting", value: "Zero-Shot · Pure-RGB" },
      { label: "Turns", value: "7 Turns" },
      { label: "Tokens (In / Out)", value: "9.8k / 1.4k" },
      { label: "Complexity", value: "2 Pens · ~64s" }
    ],
    caption:
      "Using frozen mid-training weights and pure-RGB feedback, MidRobo executes a 7-turn closed loop—picking up the blue marker to write 'Mid', docking it back into its holder, switching to the red marker, and aligning 'ROBO' (shown at 2× speed; click video to pause or adjust speed)."
  },

  /* ---------------- 03 · Introduction & Main Results ---------------- */
  intro: {
    number: "03",
    title: "Introduction & Main Results",
    paragraphs: [
      "Pre-trained multimodal foundation models excel at visual reasoning and coding, making executable code a natural hardware-agnostic interface for robot control without hardware-bound VLA decoders. Yet general pre-training involves no physical robot interaction—leaving a wide distribution gap that existing VLA pipelines and open-weight robot agents largely attempt to bridge via teacher distillation or target-coupled post-training alone.",
      "We present <b>MidRobo</b>, an <b>embodied mid-training</b> framework that bridges general pre-training and downstream post-training. MidRobo compiles heterogeneous robot trajectories into boilerplate-free, <b>loop-compacted executable Python</b>—folding smooth free-space motions into standard Python loops (<code>CaP Block</code>) while retaining turn-by-turn visual feedback (<code>Step</code>) near contact and recovery—paired with a switchable <b>dual-mode reasoning protocol (<code>[Thinking: on/off]</code>)</b> trained via state-aware thinking dropout. Using exclusively public open-source data, our data engine normalizes <b>50 robot embodiments</b> from an <b>~80B</b> raw pool into a verified <b>4.45B</b> four-pillar corpus (<code>E</code> execution, <code>R</code> online reflection, <code>U</code> spatial &amp; visual QA, <code>C</code> general code), followed by <b>0.37B</b> zero-repeat cosine annealing.",
      "From a single unified annealed checkpoint, MidRobo performs cross-embodiment manipulation out of the box (<b>46.26%</b> vs. <b>13.11%</b> base macro avg across 2,578 single- and dual-arm episodes, alongside frozen-weight physical dual-arm and whiteboard rollouts), accelerates downstream SFT and halves zero-score tasks on RoboTwin-250 (<b>66.42%</b> direct / <b>67.07%</b> with selective on-demand <code>Dynamic-Hybrid</code> reasoning), prevents single-turn open-loop shortcut collapse in depth-free pure-RGB online RL across <b>11 unseen perturbation axes</b> (below), and strengthens multi-view spatial grounding across <b>19 public multimodal benchmarks</b> (<b>72.95%</b> vs. <b>70.94%</b>) without eroding general multimodal understanding."
    ],
    mainFigure: {
      label: "Figure 1",
      title: "Overview of the MidRobo Framework",
      src: "./assets/figures/midrobo_fig1_main.webp?v=20261226_r14",
      pdf: "./assets/figures/midrobo_fig1_main.pdf?v=20261226_r14",
      caption:
        "Overview of the MidRobo framework: (1) Four-pillar open-source corpus combining embodied trajectories (E), online failure reflections (R), spatial-visual QA (U), and general code (C); (2) Trajectory-to-loop compilation (CaP Block vs. per-step actions), dual-gate physics/VLM verification, and state-aware thinking dropout; and (3) Closed-loop coding agent alternating looped transit with visual feedback, alongside frozen-weight dual-arm whiteboard execution. Click to inspect at full resolution or open the vector PDF."
    },
    resultsTitle: "Main Experimental Results (Pure-RGB Online RL & 11-Axis OOD)",
    resultsNote: "Matched single-environment depth-free pure-RGB online RL ablation (N = 4,904 episodes per policy) and 120-step GRPO training dynamics: MidRobo sustains multi-turn visual verification, prevents single-turn open-loop shortcut collapse, and generalizes across all 11 unseen OOD axes.",
    kpis: [
      { label: "Macro Avg (N=4,904)", value: "52.25%", delta: "+14.76 pp vs. Aligned" },
      { label: "11-Axis OOD (N=2,904)", value: "47.97%", delta: "+14.09 pp Unseen OOD" },
      { label: "GRPO Final (avg@8)", value: "52.55%", delta: "+22.97 pp vs. Aligned · Peak 62.85%" },
      { label: "Parse-Drift Rate", value: "0.00%", delta: "vs. 2.16% Aligned" }
    ],
    benchmarkLegend: {
      ours: "MidRobo (Aligned)",
      alignedBase: "Base 27B (Aligned)",
      unalignedBase: "Base 27B (Unaligned)"
    },
    benchmarks: [
      { name: "Three-Benchmark Macro Average", note: "N = 4,904", ours: 52.25, aligned: 37.49, unaligned: 28.57, delta: "+14.76 pp", highlight: true },
      { name: "11-Axis OOD Combined", note: "Strictly Unseen · N = 2,904", ours: 47.97, aligned: 33.88, unaligned: 24.86, delta: "+14.09 pp", highlight: true },
      { name: "LIBERO-2000 (All 50 Seeds)", note: "N = 2,000", ours: 60.70, aligned: 44.80, unaligned: 36.10, delta: "+15.90 pp" },
      { name: "LIBERO-Plus (7-Axis OOD)", note: "Strictly Unseen · N = 1,400", ours: 49.43, aligned: 32.50, unaligned: 23.29, delta: "+16.93 pp" },
      { name: "LIBERO-PRO (4-Axis OOD)", note: "Strictly Unseen · N = 1,504", ours: 46.61, aligned: 35.17, unaligned: 26.33, delta: "+11.44 pp" },
      { name: "Held-out Val-400 (Seeds 40–49)", note: "Strictly Unseen · N = 400", ours: 49.00, aligned: 46.25, unaligned: 23.75, delta: "+2.75 pp" }
    ],
    evalTable: {
      caption: "Single-environment pure-RGB online reinforcement learning ablation (N = 4,904 episodes per model).",
      footnote: "† Seeds 0–39 participate in online RL rollouts; held-out Val-400 (400) and all 2,904 OOD episodes remain strictly unseen.",
      rows: [
        { metric: "Held-out Val-400 (seeds 40–49, N=400)", unaligned: "23.75%", aligned: "46.25%", ours: "49.00%", delta: "+2.75 pp", boldOurs: true },
        { metric: "↳ Spatial / Object / Goal / L10 (N=100 each)", unaligned: "26 / 41 / 20 / 8%", aligned: "57 / 80 / 42 / 6%", ours: "72 / 58 / 43 / 23%", delta: "+15.0 / -22.0 / +1.0 / +17.0 pp", sub: true },
        { metric: "LIBERO-2000 (all 50 seeds, N=2,000)†", unaligned: "36.10%", aligned: "44.80%", ours: "60.70%", delta: "+15.90 pp", boldOurs: true },
        { metric: "↳ Spatial / Object / Goal / L10 (N=500 each)", unaligned: "42.4 / 65.8 / 31.2 / 5.0%", aligned: "52.0 / 74.8 / 45.6 / 6.8%", ours: "74.8 / 85.6 / 50.8 / 31.6%", delta: "+22.8 / +10.8 / +5.2 / +24.8 pp", sub: true },
        { metric: "LIBERO-PRO (4-axis OOD, N=1,504)", unaligned: "26.33%", aligned: "35.17%", ours: "46.61%", delta: "+11.44 pp", boldOurs: true },
        { metric: "LIBERO-Plus (7-axis OOD, N=1,400)", unaligned: "23.29%", aligned: "32.50%", ours: "49.43%", delta: "+16.93 pp", boldOurs: true },
        { metric: "▸ 11-Axis OOD Combined (N=2,904)", unaligned: "24.86%", aligned: "33.88%", ours: "47.97%", delta: "+14.09 pp", highlight: true, ruleTop: true, boldOurs: true },
        { metric: "▸ Three-Benchmark Macro Average (N=4,904)", unaligned: "28.57%", aligned: "37.49%", ours: "52.25%", delta: "+14.76 pp", highlight: true, boldOurs: true },
        { metric: "Mean successful turns (L-2000 / OOD)", unaligned: "4.06 / 4.11", aligned: "1.15 / 1.19", ours: "2.36 / 2.31", delta: "+1.21 / +1.12", ruleTop: true, boldOurs: true },
        { metric: "Parse-drift episode rate (N=4,904)", unaligned: "100.00%", aligned: "2.16%", ours: "0.00%", delta: "-2.16 pp", boldOurs: true, warnUnaligned: true }
      ]
    },
    grpoDynamics: {
      caption: "Single-environment pure-RGB online GRPO training dynamics (selected 15-step windows, 8 rollouts per group).",
      peakSummary: {
        oursPeak: "62.85% (S111)",
        alignedPeak: "44.95% (S89)",
        basePeak: "51.54% (S115)",
        deltaPeak: "+11.31 pp",
        turnsDrop: "13.06 → 7.03",
        finalGap: "+22.97 pp vs. Aligned"
      },
      windows: [
        { short: "1–15", window: "Steps 1–15 (Phase 1)", phase: 1, ours: 15.46, oursPassFail: "0.11% / 52.56%", turns: 13.06, aligned: 14.11, base: 10.97, basePassFail: "0.40% / 63.64%", delta: "+4.49 pp", deltaAligned: "+1.35 pp" },
        { short: "16–30", window: "Steps 16–30 (Phase 1)", phase: 1, ours: 20.89, oursPassFail: "0.81% / 47.02%", turns: 11.71, aligned: 19.41, base: 17.97, basePassFail: "1.48% / 58.13%", delta: "+2.92 pp", deltaAligned: "+1.48 pp" },
        { short: "46–60", window: "Steps 46–60 (Phase 1 end)", phase: 1, ours: 27.33, oursPassFail: "3.32% / 42.10%", turns: 10.44, aligned: 28.52, base: 29.69, basePassFail: "12.01% / 53.47%", delta: "-2.36 pp", deltaAligned: "-1.19 pp", negative: true },
        { short: "61–75", window: "Steps 61–75 (Phase 2 +Spatial)", phase: 2, ours: 36.02, oursPassFail: "8.40% / 32.22%", turns: 9.38, aligned: 34.63, base: 32.57, basePassFail: "21.14% / 52.59%", delta: "+3.45 pp", deltaAligned: "+1.39 pp" },
        { short: "76–90", window: "Steps 76–90 (Phase 2)", phase: 2, ours: 46.15, oursPassFail: "20.99% / 30.25%", turns: 8.11, aligned: 35.21, base: 28.48, basePassFail: "15.56% / 50.00%", delta: "+17.67 pp", deltaAligned: "+10.94 pp", highlight: true },
        { short: "91–105", window: "Steps 91–105 (Phase 2)", phase: 2, ours: 49.98, oursPassFail: "31.06% / 33.18%", turns: 7.03, aligned: 31.74, base: 39.35, basePassFail: "27.35% / 45.64%", delta: "+10.63 pp", deltaAligned: "+18.24 pp", highlight: true },
        { short: "106–120", window: "Steps 106–120 (Final)", phase: 2, ours: 52.55, oursPassFail: "35.24% / 28.09%", turns: 7.67, aligned: 29.58, base: 34.09, basePassFail: "20.22% / 50.08%", delta: "+18.46 pp", deltaAligned: "+22.97 pp", highlight: true }
      ],
      peakRow: {
        window: "Single-Step Peak",
        ours: "62.85% (S111)",
        oursPassFail: "44.44% / 22.22%",
        turns: "7.12",
        aligned: "44.95% (S89)",
        base: "51.54% (S115)",
        basePassFail: "36.15% / 36.15%",
        delta: "+11.31 pp",
        deltaAligned: "+17.90 pp"
      }
    }
  },

  /* ---------------- 02 · Simulation Video Showcase ---------------- */
  simulation: {
    number: "02",
    title: "Simulation Video Showcase",
    lead: "All simulation rollouts play at <strong>2× speed</strong> by default (adjustable from 0.5× to 4× per video). Each case reports interaction turns, input/output tokens, evaluation setting, and duration.",
    groups: [
      {
        heading: "Zero-Shot Whiteboard Drawing & Multi-Pen Writing",
        summary:
          "With frozen mid-training weights and pure-RGB feedback, MidRobo synthesizes loop-compacted Python control programs for continuous sketch drawing, multi-color pen swaps, and spatially aligned writing.",
        cases: [
          {
            id: "sim-wb-tiger",
            code: "02-1",
            title: "Zero-Shot 17-Stroke Tiger Sketch",
            status: "Success · 3/3",
            poster: "./assets/images/wb_tiger_hd_final_dualview.webp",
            variants: [
              { label: "HD Dual-View", src: "./assets/videos/wb_tiger_hd_1120x368.mp4" }
            ],
            metrics: {
              turns: "3 Turns",
              tokensIn: "4.2k",
              tokensOut: "680",
              setting: "Zero-Shot · Frozen",
              duration: "17 Strokes · ~38s"
            },
            caption: "With frozen mid-training weights and no task-specific fine-tuning, MidRobo synthesizes loop-compacted Python control programs to draw a 17-stroke tiger face in 3 closed-loop turns."
          },
          {
            id: "sim-abc-3color",
            code: "02-2",
            title: "Tri-Color 'ABC' Multi-Pen Writing",
            status: "Success · 3 Pens",
            poster: "./assets/images/abc_3color_final_dualview.webp",
            variants: [
              { label: "HD Dual-View", src: "./assets/videos/abc_3color_hd_1120x368.mp4" },
              { label: "3-View Sync", src: "./assets/videos/abc_3color_3view.mp4" }
            ],
            metrics: {
              turns: "9 Turns",
              tokensIn: "12.4k",
              tokensOut: "1.7k",
              setting: "Zero-Shot · Multi-View",
              duration: "3 Pens · ~82s"
            },
            caption: "Sequentially picks up blue, red, and green markers to write aligned 'A B C' glyphs and returns every pen cleanly (toggle between Dual-View and 3-View Sync)."
          }
        ]
      }
    ]
  },

  /* ---------------- 01 · Real-World Robot Showcase ---------------- */
  realworld: {
    number: "01",
    title: "Real-World Robot Showcase",
    lead: "End-to-end physical bimanual robot evaluations (<strong>3× default playback</strong>) with <strong>video-synced Python code &amp; executed arm moves</strong>. Side-by-side, the two rollouts illustrate MidRobo's complementary code paradigms: <strong>outer-loop visual servoing</strong> (01-1: 48 reactive perception-action turns of atomic <code>anchor()</code> + <code>robot.move()</code> for deformable plush toys) versus <strong>parametric loop programming</strong> (01-2: 5 turns of <code>for</code>-loop <code>robot.stroke()</code> + <code>robot.move()</code>, expanding into 165 low-level arm moves live-synced below).",
    groups: [
      {
        heading: "Physical Hardware Evaluations (Dual-Arm Bimanual)",
        summary: "Zero-shot pure-RGB rollouts on physical dual-arm robots, synchronizing unmodified per-turn Python code and low-level arm move trajectories frame-by-frame.",
        cases: [
          {
            id: "real-case-1",
            code: "01-1",
            title: "Continuous Bimanual Plush Handover & Return (Round-Trip)",
            status: "Success · 48 Turns",
            src: "./assets/videos/real_midrobo_01.mp4?v=20261226_r6",
            poster: "./assets/images/real_midrobo_01_poster.jpg?v=20261225",
            timelineSrc: "./data/real_midrobo_01_timeline.json?v=20261225_r3",
            defaultRate: 3,
            metrics: {
              turns: "48 Turns (25+23)",
              tokensIn: "1.24M",
              tokensOut: "7.0k",
              setting: "Real · Pure-RGB",
              duration: "81 Actions · ~3m38s"
            },
            caption: "Seamlessly stitched continuous round-trip on a physical dual-arm robot (idle pause trimmed): first clears all 3 plush toys from the basket via bimanual handover (T1–T25), then autonomously hands and returns every plush toy back into the basket (T26–T48)."
          },
          {
            id: "real-case-2",
            code: "01-2",
            title: "Dual-Arm Bi-Color 'MidROBO' + Tiger Sketch + Peace Sign",
            status: "Success · 5 Turns",
            src: "./assets/videos/real_midrobo_02.mp4?v=20261226_r6",
            poster: "./assets/images/real_midrobo_02_poster.jpg?v=20261225",
            timelineSrc: "./data/real_midrobo_02_timeline.json?v=20261225_r3",
            defaultRate: 3,
            metrics: {
              turns: "5 Turns",
              tokensIn: "76.5k",
              tokensOut: "3.2k",
              setting: "Real · Dual-Arm",
              duration: "165 Actions · ~3m45s"
            },
            caption: "Using left blue and right red markers on a physical whiteboard, MidRobo writes blue 'Mid' (T1), red 'ROBO' (T2), draws a blue tiger portrait below (T3), adds a red peace-sign hand (T4), and visually verifies completion (T5)."
          }
        ]
      }
    ]
  },

  /* ---------------- 04 · Mid-Training Data Pipeline & Mixture ---------------- */
  dataMixture: {
    number: "04",
    title: "Data Pipeline & Mixture",
    lead: "Built exclusively from public open-source datasets, our 5-stage data engine—<strong>Decontamination Gate, Canonical Loop &amp; Causal Compilation, Dual-Gate Physics/VLM Blind Audit, Cross-Embodiment Rebalancing, and Length-Stratified Packing &amp; Cosine Annealing</strong>—distills an ~80B raw pool across 50 embodiments into a verified <strong>4.45B Main + 0.37B Zero-Repeat Cosine Annealing</strong> corpus.",
    pipelineFigure: {
      label: "Figure 2",
      title: "Five-Stage Four-Pillar Data Curation Pipeline & Trained Corpus Composition",
      src: "./assets/figures/midrobo_fig2_pipeline.webp?v=20261226",
      pdf: "./assets/figures/midrobo_fig2_pipeline.pdf?v=20261225",
      caption:
        "End-to-end 5-stage data curation pipeline across Pillars E/R/U/C: Decontamination Gate, Canonical Loop & Causal <think> Compilation, Dual-Gate Kinematic & VLM Blind Audit, Cross-Embodiment Rebalancing, and Length-Stratified Packing + 0.37B Zero-Repeat Cosine Annealing (Three-Track Loop Compaction achieving -52.2% frames/turns and -57.1% tokens). Click to zoom or open the vector PDF."
    },
    summaryStats: [
      { label: "Raw Pool Tokens", value: "79.0–83.8B+" },
      { label: "Mid-Train Corpus", value: "4,450.0M (4.45B)" },
      { label: "Embodiments (E+R)", value: "50 · 31.85%" }
    ],
    pillars: [
      {
        id: "pillar-e",
        code: "E",
        name: "E · Embodied",
        shortName: "E · Embodied",
        ratio: 24.61,
        rawPool: "28.4–33.2B+",
        midTrainTokens: "1,095.1M (24.61%)",
        color: "#881337",
        scope: "142.6k multi-view loop-compacted Python episodes across 39 embodiments (2-arm: 39.9% episodes, 63.2% tokens)",
        role: "Cross-embodiment contact & kinematic supervision"
      },
      {
        id: "pillar-r",
        code: "R",
        name: "R · Reflection",
        shortName: "R · Reflection",
        ratio: 7.24,
        rawPool: "~2.42B+",
        midTrainTokens: "322.2M (7.24%)",
        color: "#be123c",
        scope: "50-embodiment online failure diagnosis, progress checks, and recovery traces (129.4k)",
        role: "Online error recognition & recovery priors"
      },
      {
        id: "pillar-u",
        code: "U",
        name: "U · Spatial & Visual",
        shortName: "U · Spatial & Visual",
        ratio: 32.91,
        rawPool: "~11.0B+",
        midTrainTokens: "1,464.5M (32.91%)",
        color: "#52525b",
        scope: "3D boxes, contact affordances, multi-view geometry, referring, and visual QA (1.60M)",
        role: "Spatial & general visual perception"
      },
      {
        id: "pillar-c",
        code: "C",
        name: "C · General Code",
        shortName: "C · General Code",
        ratio: 35.24,
        rawPool: "37.20B",
        midTrainTokens: "1,568.2M (35.24%)",
        color: "#a1a1aa",
        scope: "Python/agentic reasoning, multi-turn repo engineering, and 3D CAD code (39.6k)",
        role: "Control-flow regularization & syntax stability"
      }
    ],
    totalRow: {
      name: "▸ Four-Pillar Total",
      scope: "50 embodiments (> 41.7B clean reserve; copy cap ≤ 4)",
      rawPool: "79.0–83.8B+",
      midTrainTokens: "4,450.0M (4.45B)",
      role: "E+R 31.85% / U+C 68.15%"
    },
    takeaway:
      "Cosine Annealing Takeaway: Zero-repeat cosine annealing (0.37B, copy cap = 1 across 50 embodiments) applies Three-Track Fidelity-Preserving Loop Compaction—cutting frames/turns by 52.2% and tokens by 57.1% while curbing template overfitting, promoting conditional branching in direct output, and bounding inter-slice regime drift to at most 0.064 pp."
  },

  /* ---------------- Citation / BibTeX ---------------- */
  citation: {
    title: "Citation",
    note: "If you find MidRobo helpful for your research or projects, please consider citing:",
    bibtex: `@article{shi2026midrobo,
  title   = {MidRobo: Verifiable Data Synthesis and Mid-Training for Embodied Coding Agents},
  author  = {Shi, Hengyu and Xu, Cuijie and Sheng, Yaqing and Su, Junhao and Han, Tianyang and Wu, Zheyan and Liu, Lixin and Chen, Wenhao and Ma, Kai and Yang, Xu and Ding, Hanyang and Shi, Yabing and Yu, Jincheng},
  journal = {arXiv preprint arXiv:2612.43021},
  year    = {2026}
}`
  }
};
