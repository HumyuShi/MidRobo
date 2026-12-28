(() => {
  const DATA = window.SITE_CONTENT;
  if (!DATA) {
    console.error("SITE_CONTENT is missing.");
    return;
  }

  const RATES = DATA.playback?.rates || [0.5, 1, 1.5, 2, 3, 4];
  const DEFAULT_RATE = DATA.playback?.defaultRate || 2;

  const ICONS = {
    paper: `<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"/><polyline points="14 2 14 8 20 8"/><line x1="16" y1="13" x2="8" y2="13"/><line x1="16" y1="17" x2="8" y2="17"/></svg>`,
    github: `<svg viewBox="0 0 24 24" fill="currentColor"><path d="M12 2C6.48 2 2 6.58 2 12.26c0 4.53 2.87 8.37 6.84 9.73.5.1.68-.22.68-.48 0-.24-.01-.87-.01-1.71-2.78.62-3.37-1.37-3.37-1.37-.45-1.18-1.11-1.49-1.11-1.49-.91-.64.07-.63.07-.63 1 .07 1.53 1.06 1.53 1.06.9 1.57 2.35 1.12 2.92.86.09-.67.35-1.12.63-1.38-2.22-.26-4.55-1.14-4.55-5.08 0-1.12.39-2.04 1.03-2.76-.1-.26-.45-1.31.1-2.73 0 0 .84-.28 2.75 1.05A9.3 9.3 0 0 1 12 6.84c.85 0 1.71.12 2.51.35 1.91-1.33 2.75-1.05 2.75-1.05.55 1.42.2 2.47.1 2.73.64.72 1.03 1.64 1.03 2.76 0 3.95-2.34 4.82-4.57 5.07.36.32.68.94.68 1.9 0 1.37-.01 2.48-.01 2.82 0 .27.18.59.69.49A10.26 10.26 0 0 0 22 12.26C22 6.58 17.52 2 12 2z"/></svg>`,
    hf: `<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="9"/><path d="M8 14s1.5 2 4 2 4-2 4-2"/><line x1="9" y1="9.5" x2="9.01" y2="9.5"/><line x1="15" y1="9.5" x2="15.01" y2="9.5"/></svg>`,
    quote: `<svg viewBox="0 0 24 24" fill="currentColor"><path d="M7.17 17A5 5 0 0 1 2 12V7a3 3 0 0 1 3-3h4v7H6v1a2 2 0 0 0 2 2h1v3H7.17zm10 0A5 5 0 0 1 12 12V7a3 3 0 0 1 3-3h4v7h-3v1a2 2 0 0 0 2 2h1v3h-1.83z"/></svg>`
  };

  const state = {
    heroRate: DEFAULT_RATE,
    cardRates: {},
    localUploads: {},
    lightbox: null
  };

  // Seed per-case default playback rates (e.g. 3x for long-horizon real-world runs)
  ["simulation", "realworld"].forEach((sk) => {
    (DATA[sk]?.groups || []).forEach((g) => {
      (g.cases || []).forEach((c) => {
        if (c.defaultRate) state.cardRates[c.id] = c.defaultRate;
      });
    });
  });

  const $ = (sel, root = document) => root.querySelector(sel);
  const $$ = (sel, root = document) => Array.from(root.querySelectorAll(sel));

  function esc(str = "") {
    return String(str)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function showToast(msg) {
    const toast = $("#toast");
    if (!toast) return;
    toast.textContent = msg;
    toast.classList.add("show");
    clearTimeout(showToast._timer);
    showToast._timer = setTimeout(() => toast.classList.remove("show"), 2500);
  }

  function enforceRate(videoEl, rate) {
    if (!videoEl) return;
    videoEl.defaultPlaybackRate = rate;
    videoEl.playbackRate = rate;
  }

  function getCaseRate(caseId) {
    return state.cardRates[caseId] ?? DEFAULT_RATE;
  }

  function getCaseSources(caseItem) {
    if (state.localUploads[caseItem.id]) {
      return [{ label: `Local: ${state.localUploads[caseItem.id].name}`, src: state.localUploads[caseItem.id].src }];
    }
    if (Array.isArray(caseItem.variants) && caseItem.variants.length) {
      return caseItem.variants.filter((v) => Boolean(v.src));
    }
    if (caseItem.src) {
      return [{ label: "Video", src: caseItem.src }];
    }
    return [];
  }

  /* ---------------- Hero + Frameless Tiger Teaser ---------------- */
  function renderHero() {
    const { meta, heroDemo } = DATA;
    $("#brand-text").textContent = meta.brand;

    // Signature Wavy MidRobo Wordmark
    const word = meta.wordmark || "MidRobo";
    const waveY = [-8, 6, -9, 6, -8, 5, -4];
    const waveR = [-3, 2, -2, 3, -2, 2, -2];
    $("#hero-wordmark").innerHTML = Array.from(word)
      .map((ch, idx) => {
        const y = waveY[idx % waveY.length];
        const r = waveR[idx % waveR.length];
        const accentCls = idx >= 3 ? "is-accent" : "";
        return `<span class="wave-char ${accentCls}" style="--i:${idx};--wave-y:${y}px;--wave-r:${r}deg;">${esc(ch)}</span>`;
      })
      .join("");

    $("#hero-title").textContent = meta.title;

    // Authors
    const authorsEl = $("#hero-authors");
    if (Array.isArray(meta.authors)) {
      authorsEl.innerHTML = meta.authors
        .map((a, idx) => {
          const comma = idx < meta.authors.length - 1 ? "," : "";
          return `<span>${esc(a.name)}${a.sup ? `<sup>${esc(a.sup)}</sup>` : ""}${comma}</span>`;
        })
        .join("");
    } else {
      authorsEl.textContent = meta.authors || "";
    }

    const affilEl = $("#hero-affiliation");
    if (Array.isArray(meta.affiliations) && meta.affiliations.length) {
      affilEl.innerHTML = meta.affiliations
        .map((af) => `<span class="affil-item"><sup>${esc(af.sup)}</sup>${esc(af.name)}</span>`)
        .join("");
    } else {
      affilEl.textContent = meta.affiliation || "";
    }
    $("#hero-author-note").textContent = meta.authorNote || "";

    // Dark icon pill buttons (Paper / Code / Model / BibTeX)
    const linksEl = $("#hero-academic-links");
    linksEl.innerHTML = (meta.academicLinks || [])
      .map((l, idx) => {
        const iconSvg = ICONS[l.icon] || ICONS.paper;
        const hasHref = Boolean(l.href);
        const attrs = hasHref
          ? `href="${esc(l.href)}" ${l.external ? 'target="_blank" rel="noopener noreferrer"' : ""}`
          : `href="#link-${idx}" data-placeholder-label="${esc(l.label)}"`;
        return `<a class="pub-pill" ${attrs}>${iconSvg}<span>${esc(l.label)}</span></a>`;
      })
      .join("");

    $$("[data-placeholder-label]", linksEl).forEach((a) => {
      a.addEventListener("click", (e) => {
        e.preventDefault();
        showToast(`${a.dataset.placeholderLabel} link coming soon (arXiv pending).`);
      });
    });

    // Frameless Tiger Teaser Video
    const root = $("#hero-teaser-root");
    root.innerHTML = `
      <div class="hero-teaser-frame" id="hero-teaser-frame">
        <video
          id="hero-demo-video"
          src="${esc(heroDemo.src)}"
          ${heroDemo.poster ? `poster="${esc(heroDemo.poster)}"` : ""}
          autoplay
          muted
          loop
          playsinline
          controls
          preload="metadata"
        ></video>
        <div class="hero-play-overlay">
          <div class="play-circle" aria-hidden="true">
            <svg width="24" height="24" viewBox="0 0 24 24" fill="currentColor">
              <path d="M8 5.14v14l11-7-11-7z"/>
            </svg>
          </div>
        </div>
      </div>

      <div class="hero-teaser-meta">
        <div class="hero-telemetry-row">
          ${(heroDemo.metrics || [])
            .map(
              (m) => `
              <span class="hero-telemetry-item">
                <span>${esc(m.label)}</span>
                <strong>${esc(m.value)}</strong>
              </span>`
            )
            .join("")}
        </div>

        <div class="hero-teaser-controls">
          <div class="micro-speed-group" aria-label="Hero Playback Speed">
            ${RATES.map(
              (r) => `<button type="button" class="micro-speed-btn ${state.heroRate === r ? "active" : ""}" data-hero-rate="${r}">${r}×</button>`
            ).join("")}
          </div>
          <button type="button" class="micro-btn" id="hero-expand-btn">Expand ↗</button>
        </div>

        <p class="hero-teaser-caption">${esc(heroDemo.caption)}</p>
      </div>
    `;

    const frame = $("#hero-teaser-frame");
    const heroVid = $("#hero-demo-video");
    const applyHeroRate = () => enforceRate(heroVid, state.heroRate);
    applyHeroRate();
    heroVid.addEventListener("loadedmetadata", applyHeroRate);
    heroVid.addEventListener("play", () => {
      applyHeroRate();
      frame.classList.remove("is-paused");
    });
    heroVid.addEventListener("pause", () => frame.classList.add("is-paused"));
    heroVid.play().catch(() => frame.classList.add("is-paused"));

    heroVid.addEventListener("click", (e) => {
      const rect = heroVid.getBoundingClientRect();
      if (e.clientY <= rect.bottom - 44) {
        e.preventDefault();
        if (heroVid.paused) {
          applyHeroRate();
          heroVid.play().catch(() => {});
        } else {
          heroVid.pause();
        }
      }
    });

    $$("[data-hero-rate]", root).forEach((btn) => {
      btn.addEventListener("click", () => {
        state.heroRate = Number(btn.dataset.heroRate);
        applyHeroRate();
        $$("[data-hero-rate]", root).forEach((b) =>
          b.classList.toggle("active", Number(b.dataset.heroRate) === state.heroRate)
        );
      });
    });

    $("#hero-expand-btn").addEventListener("click", () => {
      heroVid.pause();
      openVideoLightbox({
        title: heroDemo.title,
        src: heroVid.currentSrc || heroVid.src,
        caption: heroDemo.caption,
        rate: state.heroRate
      });
    });
  }

  /* ---------------- 01 · Introduction & Main Results ---------------- */
  function buildEvalBarChartSVG(benchmarks) {
    if (!benchmarks || !benchmarks.length) return "";
    const W = 408;
    const H = 248;
    const padL = 34;
    const padR = 12;
    const padT = 32;
    const padB = 42;
    const plotW = W - padL - padR;
    const plotH = H - padT - padB;
    const maxY = 70;

    const shortLabels = [
      ["Macro", "Avg"],
      ["11-Axis", "OOD"],
      ["LIBERO", "2000"],
      ["LIBERO", "Plus"],
      ["LIBERO", "PRO"],
      ["Val-400", "Held-out"]
    ];

    const yOf = (v) => padT + plotH - (v / maxY) * plotH;
    const stepW = plotW / benchmarks.length;
    const barW = 10.5;
    const barGap = 2.5;
    const clusterW = barW * 3 + barGap * 2;

    const gridLines = [0, 20, 40, 60]
      .map((t) => {
        const y = yOf(t).toFixed(1);
        return `
          <line x1="${padL}" y1="${y}" x2="${W - padR}" y2="${y}" stroke="#e4e4e7" stroke-width="1" ${t === 0 ? "" : 'stroke-dasharray="3 3"'} />
          <text x="${padL - 6}" y="${(Number(y) + 3.5).toFixed(1)}" text-anchor="end" fill="#71717a" font-size="9.5" font-family="var(--font-mono)">${t}%</text>
        `;
      })
      .join("");

    // Subtle rose highlight band for first 2 aggregate headline columns
    const hlBandW = stepW * 2 - 4;
    const hlBand = `<rect x="${(padL + 2).toFixed(1)}" y="${padT - 6}" width="${hlBandW.toFixed(1)}" height="${plotH + 6}" rx="5" fill="#fdf2f4" opacity="0.72" />`;

    const groups = benchmarks
      .map((b, i) => {
        const cx = padL + stepW * (i + 0.5);
        const x0 = cx - clusterW / 2;
        const x1 = x0 + barW + barGap;
        const x2 = x1 + barW + barGap;

        const yU = yOf(b.unaligned);
        const yA = yOf(b.aligned);
        const yO = yOf(b.ours);
        const baseLine = yOf(0);

        const shortDelta = b.delta.replace(" pp", "");
        const lbl = shortLabels[i] || [b.name, ""];

        return `
          <g>
            <rect x="${x0.toFixed(1)}" y="${yU.toFixed(1)}" width="${barW}" height="${(baseLine - yU).toFixed(1)}" rx="2" fill="#d4d4d8">
              <title>${esc(b.name)} — Base 27B (Unaligned): ${b.unaligned.toFixed(2)}%</title>
            </rect>
            <rect x="${x1.toFixed(1)}" y="${yA.toFixed(1)}" width="${barW}" height="${(baseLine - yA).toFixed(1)}" rx="2" fill="#71717a">
              <title>${esc(b.name)} — Base 27B (Aligned): ${b.aligned.toFixed(2)}%</title>
            </rect>
            <rect x="${x2.toFixed(1)}" y="${yO.toFixed(1)}" width="${barW}" height="${(baseLine - yO).toFixed(1)}" rx="2" fill="url(#evalCrimsonGrad)">
              <title>${esc(b.name)} — MidRobo (Aligned): ${b.ours.toFixed(2)}% (${esc(b.delta)})</title>
            </rect>

            <text x="${(x2 + barW / 2).toFixed(1)}" y="${(yO - 4).toFixed(1)}" text-anchor="middle" fill="#18181b" font-size="9.5" font-weight="750" font-family="var(--font-mono)">${b.ours.toFixed(1)}</text>
            <text x="${cx.toFixed(1)}" y="${(yO - 15.5).toFixed(1)}" text-anchor="middle" fill="#9f1239" font-size="8.6" font-weight="750" font-family="var(--font-mono)">${esc(shortDelta)}</text>

            <text x="${cx.toFixed(1)}" y="${H - 22}" text-anchor="middle" fill="${b.highlight ? "#881337" : "#27272a"}" font-size="9.5" font-weight="${b.highlight ? "750" : "650"}" font-family="var(--font-sans)">${esc(lbl[0])}</text>
            <text x="${cx.toFixed(1)}" y="${H - 10}" text-anchor="middle" fill="#71717a" font-size="8.8" font-family="var(--font-sans)">${esc(lbl[1])}</text>
          </g>
        `;
      })
      .join("");

    return `
      <svg class="compact-chart-svg" viewBox="0 0 ${W} ${H}" role="img" aria-label="Benchmark and OOD Evaluation Comparison">
        <defs>
          <linearGradient id="evalCrimsonGrad" x1="0" y1="0" x2="0" y2="1">
            <stop offset="0%" stop-color="#be123c" />
            <stop offset="100%" stop-color="#881337" />
          </linearGradient>
        </defs>
        ${hlBand}
        ${gridLines}
        ${groups}
      </svg>
    `;
  }

  function buildGrpoLineChartSVG(grpo) {
    const pts = grpo.windows || [];
    if (!pts.length) return "";
    const W = 392;
    const H = 248;
    const padL = 38;
    const padR = 26;
    const padT = 32;
    const padB = 42;
    const plotW = W - padL - padR;
    const plotH = H - padT - padB;
    const maxY = 70;

    const xOf = (i) => padL + (plotW * i) / Math.max(1, pts.length - 1);
    const yOf = (v) => padT + plotH - (v / maxY) * plotH;

    const phase2X = (xOf(2) + xOf(3)) / 2;

    const gridLines = [0, 20, 40, 60]
      .map((t) => {
        const y = yOf(t).toFixed(1);
        return `
          <line x1="${padL}" y1="${y}" x2="${W - padR}" y2="${y}" stroke="#e4e4e7" stroke-width="1" ${t === 0 ? "" : 'stroke-dasharray="3 3"'} />
          <text x="${padL - 6}" y="${(Number(y) + 3.5).toFixed(1)}" text-anchor="end" fill="#71717a" font-size="9.5" font-family="var(--font-mono)">${t}%</text>
        `;
      })
      .join("");

    const oursPath = pts.map((p, i) => `${i === 0 ? "M" : "L"}${xOf(i).toFixed(1)},${yOf(p.ours).toFixed(1)}`).join(" ");
    const hasAligned = pts.every((p) => typeof p.aligned === "number");
    const alignedPath = hasAligned
      ? pts.map((p, i) => `${i === 0 ? "M" : "L"}${xOf(i).toFixed(1)},${yOf(p.aligned).toFixed(1)}`).join(" ")
      : "";
    const basePath = pts.map((p, i) => `${i === 0 ? "M" : "L"}${xOf(i).toFixed(1)},${yOf(p.base).toFixed(1)}`).join(" ");
    const oursArea = `${oursPath} L${xOf(pts.length - 1).toFixed(1)},${yOf(0).toFixed(1)} L${xOf(0).toFixed(1)},${yOf(0).toFixed(1)} Z`;

    const oursDots = pts
      .map((p, i) => {
        const cx = xOf(i);
        const cy = yOf(p.ours);
        const labelX = i === 0 ? cx + 8 : i === pts.length - 1 ? cx - 6 : cx;
        const labelY = p.ours < p.base ? cy + 15 : cy - 8;
        const showLabel = i === 0 || i === 2 || i === 3 || i === 4 || i === 6;
        return `
          <circle cx="${cx.toFixed(1)}" cy="${cy.toFixed(1)}" r="3.6" fill="#9f1239" stroke="#ffffff" stroke-width="1.5">
            <title>${esc(p.window)} — MidRobo (Aligned): ${p.ours.toFixed(2)}% | Turns: ${p.turns}</title>
          </circle>
          ${
            showLabel
              ? `<text x="${labelX.toFixed(1)}" y="${labelY.toFixed(1)}" text-anchor="middle" fill="#881337" font-size="9.2" font-weight="750" font-family="var(--font-mono)">${p.ours.toFixed(1)}</text>`
              : ""
          }
        `;
      })
      .join("");

    const alignedDots = hasAligned
      ? pts
          .map((p, i) => {
            const cx = xOf(i);
            const cy = yOf(p.aligned);
            const showLabel = i === 4 || i === 5 || i === 6;
            const labelX = i === pts.length - 1 ? cx - 6 : cx;
            const labelY = i === 4 ? cy - 7 : cy + 13;
            return `
              <rect x="${(cx - 2.6).toFixed(1)}" y="${(cy - 2.6).toFixed(1)}" width="5.2" height="5.2" rx="1" fill="#b45309" stroke="#ffffff" stroke-width="1.1">
                <title>${esc(p.window)} — Qwen3.8-27B (Aligned): ${p.aligned.toFixed(2)}%</title>
              </rect>
              ${
                showLabel
                  ? `<text x="${labelX.toFixed(1)}" y="${labelY.toFixed(1)}" text-anchor="middle" fill="#b45309" font-size="8.6" font-weight="700" font-family="var(--font-mono)">${p.aligned.toFixed(1)}</text>`
                  : ""
              }
            `;
          })
          .join("")
      : "";

    const baseDots = pts
      .map((p, i) => {
        const cx = xOf(i);
        const cy = yOf(p.base);
        const showLabel = i === 0 || i === 2 || i === 4 || i === 6;
        const labelX = i === 0 ? cx + 8 : i === pts.length - 1 ? cx - 4 : cx;
        const labelY = i === 6 ? cy - 7 : p.base > p.ours ? cy - 8 : cy + 14;
        return `
          <circle cx="${cx.toFixed(1)}" cy="${cy.toFixed(1)}" r="2.8" fill="#71717a" stroke="#ffffff" stroke-width="1.2">
            <title>${esc(p.window)} — Qwen3.8-27B (Unaligned): ${p.base.toFixed(2)}%</title>
          </circle>
          ${
            showLabel
              ? `<text x="${labelX.toFixed(1)}" y="${labelY.toFixed(1)}" text-anchor="middle" fill="#71717a" font-size="8.6" font-family="var(--font-mono)">${p.base.toFixed(1)}</text>`
              : ""
          }
        `;
      })
      .join("");

    const xLabels = pts
      .map((p, i) => {
        const x = xOf(i).toFixed(1);
        return `
          <text x="${x}" y="${H - 22}" text-anchor="middle" fill="#3f3f46" font-size="8.8" font-weight="650" font-family="var(--font-mono)">${esc(p.short)}</text>
          <text x="${x}" y="${H - 10}" text-anchor="middle" fill="#9f1239" font-size="8.2" font-family="var(--font-mono)">${p.turns.toFixed(1)}t</text>
        `;
      })
      .join("");

    const peakY = yOf(62.85).toFixed(1);

    return `
      <svg class="compact-chart-svg" viewBox="0 0 ${W} ${H}" role="img" aria-label="Online GRPO Training Dynamics avg@8">
        <defs>
          <linearGradient id="grpoAreaGrad" x1="0" y1="0" x2="0" y2="1">
            <stop offset="0%" stop-color="#9f1239" stop-opacity="0.16" />
            <stop offset="100%" stop-color="#9f1239" stop-opacity="0.01" />
          </linearGradient>
        </defs>

        <rect x="${phase2X.toFixed(1)}" y="${padT - 6}" width="${(W - padR - phase2X).toFixed(1)}" height="${plotH + 6}" fill="#fdf2f4" opacity="0.65" rx="4" />
        <line x1="${phase2X.toFixed(1)}" y1="${padT - 6}" x2="${phase2X.toFixed(1)}" y2="${H - padB}" stroke="#d4d4d8" stroke-width="1.1" stroke-dasharray="3 3" />
        <text x="${(phase2X + 6).toFixed(1)}" y="${padT + 8}" fill="#9f1239" font-size="8.8" font-weight="700" font-family="var(--font-sans)">Phase 2 (+Spatial)</text>
        <text x="${padL + 6}" y="${padT + 8}" fill="#71717a" font-size="8.8" font-weight="600" font-family="var(--font-sans)">Phase 1</text>

        <line x1="${padL}" y1="${peakY}" x2="${W - padR}" y2="${peakY}" stroke="#be123c" stroke-width="1" stroke-dasharray="2 3" opacity="0.55" />
        <text x="${W - padR - 2}" y="${(Number(peakY) - 4).toFixed(1)}" text-anchor="end" fill="#9f1239" font-size="8.6" font-weight="700" font-family="var(--font-mono)">Peak 62.85% (S111)</text>

        ${gridLines}

        <path d="${oursArea}" fill="url(#grpoAreaGrad)" />
        <path d="${basePath}" fill="none" stroke="#71717a" stroke-width="1.7" stroke-dasharray="4 3" stroke-linecap="round" stroke-linejoin="round" />
        ${alignedPath ? `<path d="${alignedPath}" fill="none" stroke="#b45309" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round" />` : ""}
        <path d="${oursPath}" fill="none" stroke="#9f1239" stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round" />

        ${baseDots}
        ${alignedDots}
        ${oursDots}
        ${xLabels}
      </svg>
    `;
  }

  function renderIntroSection() {
    const intro = DATA.intro;
    const root = $("#intro-root");
    const fig = intro.mainFigure;
    const evalT = intro.evalTable;
    const grpo = intro.grpoDynamics;

    const mainFigureHTML = fig
      ? `
      <figure class="intro-main-figure">
        <div class="intro-figure-frame" id="intro-main-fig-trigger" role="button" tabindex="0" aria-label="Inspect Figure 1 in full resolution">
          <img src="${esc(fig.src)}" alt="${esc(fig.title)}" loading="lazy" />
        </div>
        <figcaption class="intro-figure-caption">
          <p><strong>${esc(fig.label)}.</strong> ${esc(fig.caption)}</p>
          <div class="intro-figure-actions">
            <button type="button" class="micro-btn" id="intro-fig-zoom-btn">Zoom ↗</button>
            ${fig.pdf ? `<a class="micro-btn" href="${esc(fig.pdf)}" target="_blank" rel="noopener noreferrer">PDF ↗</a>` : ""}
          </div>
        </figcaption>
      </figure>`
      : "";

    root.innerHTML = `
      <div class="section-heading-block">
        <span class="section-index">${esc(intro.number)}</span>
        <h2 class="section-heading">${esc(intro.title)}</h2>
      </div>

      <div class="prose-body">
        ${intro.paragraphs.map((p) => `<p>${p}</p>`).join("")}
      </div>

      ${mainFigureHTML}

      <div class="sub-heading-bar">
        <h3>${esc(intro.resultsTitle)}</h3>
        <span class="placeholder-hint">${esc(intro.resultsNote)}</span>
      </div>

      <div class="kpi-strip">
        ${intro.kpis
          .map(
            (k) => `
            <div class="kpi-cell">
              <div class="kpi-cell-label">${esc(k.label)}</div>
              <div class="kpi-cell-val">${esc(k.value)}</div>
              <div class="kpi-cell-delta">${esc(k.delta)}</div>
            </div>`
          )
          .join("")}
      </div>

      <!-- Compact Side-by-Side Dual Visual Panel (No Hidden Tabs!) -->
      <div class="results-dual-grid">
        <!-- Left: Benchmark & OOD Grouped Column Chart (Table 8) -->
        <div class="result-card">
          <div class="result-card-head">
            <div>
              <h4>Benchmark &amp; OOD Evaluation</h4>
              <span class="result-card-sub">N = 4,904 episodes · Δ vs. Aligned Base 27B</span>
            </div>
          </div>
          <div class="compact-legend">
            <span class="legend-item"><span class="legend-swatch is-ours"></span>MidRobo</span>
            <span class="legend-item"><span class="legend-swatch is-aligned"></span>Aligned Base</span>
            <span class="legend-item"><span class="legend-swatch is-base"></span>Unaligned Base</span>
          </div>
          <div class="compact-chart-wrap">
            ${buildEvalBarChartSVG(intro.benchmarks)}
          </div>
        </div>

        <!-- Right: Online GRPO Training Dynamics (Table 7) -->
        <div class="result-card">
          <div class="result-card-head">
            <div>
              <h4>Online GRPO Dynamics (avg@8)</h4>
              <span class="result-card-sub">Steps 1–120 · +22.97 pp vs. Aligned · Turns 13.1 → 7.0</span>
            </div>
          </div>
          <div class="compact-legend">
            <span class="legend-item"><span class="legend-swatch is-ours"></span>MidRobo (Aligned)</span>
            <span class="legend-item"><span class="legend-swatch is-aligned-amber"></span>Qwen3.8-27B (Aligned)</span>
            <span class="legend-item"><span class="legend-swatch is-base-dashed"></span>Qwen3.8-27B (Unaligned)</span>
          </div>
          <div class="compact-chart-wrap">
            ${buildGrpoLineChartSVG(grpo)}
          </div>
        </div>
      </div>

      <!-- Compact Full-Data Booktabs Expanders -->
      <div class="results-tables-bar">
        <button type="button" class="micro-btn" data-table-toggle="eval-table-drawer">
          Table: Benchmark &amp; OOD Breakdown ▾
        </button>
        <button type="button" class="micro-btn" data-table-toggle="grpo-table-drawer">
          Table: Online GRPO Dynamics ▾
        </button>
      </div>

      <div class="booktabs-drawer-box" id="eval-table-drawer">
        <p class="table-caption-line">${esc(evalT.caption)}</p>
        <div class="table-scroll">
          <table class="booktabs-table">
            <thead>
              <tr>
                <th>Benchmark / Diagnostic Metric</th>
                <th class="num">Base 27B<br/>(Unaligned)</th>
                <th class="num">Base 27B<br/>(Aligned)</th>
                <th class="num">MidRobo<br/>(Aligned)</th>
                <th class="num">Δ vs. Aligned<br/>Base 27B</th>
              </tr>
            </thead>
            <tbody>
              ${evalT.rows
                .map(
                  (r) => `
                    <tr class="${r.highlight ? "row-highlight" : ""} ${r.sub ? "row-sub" : ""} ${r.ruleTop ? "row-rule-top" : ""}">
                      <td>${esc(r.metric)}</td>
                      <td class="num ${r.warnUnaligned ? "val-warn" : ""}">${esc(r.unaligned)}</td>
                      <td class="num">${esc(r.aligned)}</td>
                      <td class="num ${r.boldOurs ? "val-strong" : ""}">${esc(r.ours)}</td>
                      <td class="num val-delta">${esc(r.delta)}</td>
                    </tr>`
                )
                .join("")}
            </tbody>
          </table>
        </div>
        <p class="table-footnote">${esc(evalT.footnote)}</p>
      </div>

      <div class="booktabs-drawer-box" id="grpo-table-drawer">
        <p class="table-caption-line">${esc(grpo.caption)}</p>
        <div class="table-scroll">
          <table class="booktabs-table">
            <thead>
              <tr>
                <th>Training Window</th>
                <th class="num">MidRobo<br/>avg@8</th>
                <th class="num">MidRobo<br/>Pass / Fail</th>
                <th class="num">MidRobo<br/>Turns</th>
                <th class="num">Aligned Qwen<br/>avg@8</th>
                <th class="num">Unaligned Qwen<br/>avg@8</th>
                <th class="num">Δ vs.<br/>Aligned</th>
              </tr>
            </thead>
            <tbody>
              ${grpo.windows
                .map(
                  (w) => `
                    <tr class="${w.highlight ? "row-highlight" : ""}">
                      <td>${esc(w.window)}</td>
                      <td class="num val-strong">${w.ours.toFixed(2)}%</td>
                      <td class="num">${esc(w.oursPassFail)}</td>
                      <td class="num">${w.turns.toFixed(2)}</td>
                      <td class="num">${typeof w.aligned === "number" ? w.aligned.toFixed(2) + "%" : "—"}</td>
                      <td class="num">${w.base.toFixed(2)}%</td>
                      <td class="num ${w.negative ? "val-neg" : "val-delta"}">${esc(w.deltaAligned || w.delta)}</td>
                    </tr>`
                )
                .join("")}
              <tr class="row-rule-top row-summary">
                <td>${esc(grpo.peakRow.window)}</td>
                <td class="num val-strong">${esc(grpo.peakRow.ours)}</td>
                <td class="num val-strong">${esc(grpo.peakRow.oursPassFail)}</td>
                <td class="num">${esc(grpo.peakRow.turns)}</td>
                <td class="num">${esc(grpo.peakRow.aligned || "—")}</td>
                <td class="num">${esc(grpo.peakRow.base)}</td>
                <td class="num val-delta">${esc(grpo.peakRow.deltaAligned || grpo.peakRow.delta)}</td>
              </tr>
            </tbody>
          </table>
        </div>
      </div>
    `;

    // Bind Figure 1 lightbox
    if (fig) {
      const openFig = () => openImageLightbox(fig);
      $("#intro-main-fig-trigger")?.addEventListener("click", openFig);
      $("#intro-main-fig-trigger")?.addEventListener("keydown", (e) => {
        if (e.key === "Enter" || e.key === " ") {
          e.preventDefault();
          openFig();
        }
      });
      $("#intro-fig-zoom-btn")?.addEventListener("click", openFig);
    }

    // Bind Collapsible Booktabs Drawers
    $$("[data-table-toggle]", root).forEach((btn) => {
      btn.addEventListener("click", () => {
        const targetId = btn.dataset.tableToggle;
        const drawer = $(`#${targetId}`, root);
        if (!drawer) return;
        const isOpen = drawer.classList.toggle("open");
        btn.classList.toggle("open", isOpen);
        if (targetId === "eval-table-drawer") {
          btn.textContent = isOpen
            ? "Table: Benchmark & OOD Breakdown ▴"
            : "Table: Benchmark & OOD Breakdown ▾";
        } else {
          btn.textContent = isOpen
            ? "Table: Online GRPO Dynamics ▴"
            : "Table: Online GRPO Dynamics ▾";
        }
      });
    });
  }

  /* ---------------- 02 & 03 · Grouped Frameless Video Showcase ---------------- */
  function renderVideoFigureHTML(caseItem, fallbackCode) {
    const sources = getCaseSources(caseItem);
    const rate = getCaseRate(caseItem.id);
    const hasLocal = Boolean(state.localUploads[caseItem.id]);
    const isPending = !sources.length;
    const statusText = hasLocal ? "Local Preview" : caseItem.status;
    const caseCode = caseItem.code || fallbackCode;
    const m = caseItem.metrics || {};
    const tokenDisplay = m.tokensIn || m.tokensOut ? `${m.tokensIn || "—"} / ${m.tokensOut || "—"}` : "—";

    const mediaHTML = sources.length
      ? `
        <div class="video-frame">
          <video
            src="${esc(sources[0].src)}"
            ${!hasLocal && caseItem.poster ? `poster="${esc(caseItem.poster)}"` : ""}
            playsinline
            loop
            muted
            preload="none"
            controls
          ></video>
          <div class="video-play-overlay">
            <div class="play-circle" aria-hidden="true">
              <svg width="22" height="22" viewBox="0 0 24 24" fill="currentColor">
                <path d="M8 5.14v14l11-7-11-7z"/>
              </svg>
            </div>
          </div>
        </div>`
      : `
        <div class="video-drop-slot" data-drop-slot="${esc(caseItem.id)}" title="Click or drop a local MP4 to preview">
          <div class="drop-icon">▶</div>
          <strong>Real-World Video Slot (${esc(caseCode)})</strong>
          <p>Click or drag a local <code>.mp4</code> here to preview immediately at ${rate}× speed</p>
          ${caseItem.suggestedPath ? `<span class="drop-path-hint">${esc(caseItem.suggestedPath)}</span>` : ""}
          <input type="file" accept="video/*" hidden data-slot-input="${esc(caseItem.id)}" />
        </div>`;

    const variantHTML =
      sources.length > 1
        ? sources
            .map(
              (v, i) =>
                `<button type="button" class="micro-btn ${i === 0 ? "active" : ""}" data-action="switch-variant" data-vidx="${i}">${esc(v.label)}</button>`
            )
            .join("")
        : "";

    return `
      <figure class="video-figure" style="margin:0;" data-case-id="${esc(caseItem.id)}">
        ${mediaHTML}
        <div class="video-meta-block">
          <div class="video-title-row">
            <h4><span class="case-code">${esc(caseCode)}.</span> ${esc(caseItem.title)}</h4>
            ${statusText ? `<span class="video-status-pill ${isPending ? "is-pending" : ""}">${esc(statusText)}</span>` : ""}
          </div>

          <div class="telemetry-grid">
            <div class="telemetry-cell">
              <span>Turns</span>
              <strong>${esc(m.turns || "—")}</strong>
            </div>
            <div class="telemetry-cell">
              <span>Tokens (In / Out)</span>
              <strong>${esc(tokenDisplay)}</strong>
            </div>
            <div class="telemetry-cell">
              <span>Setting</span>
              <strong>${esc(m.setting || "—")}</strong>
            </div>
            <div class="telemetry-cell">
              <span>Duration</span>
              <strong>${esc(m.duration || "—")}</strong>
            </div>
          </div>

          <p class="video-caption">${esc(caseItem.caption || "")}</p>

          <div class="video-controls-bar">
            <div class="micro-speed-group" aria-label="Playback Speed">
              ${RATES.map(
                (r) => `<button type="button" class="micro-speed-btn ${rate === r ? "active" : ""}" data-card-rate="${r}">${r}×</button>`
              ).join("")}
            </div>
            <div class="micro-actions">
              ${variantHTML}
              ${caseItem.timelineSrc ? `<button type="button" class="micro-btn active" data-action="toggle-live-code">Live Code ▴</button>` : ""}
              ${sources.length ? `<button type="button" class="micro-btn" data-action="expand-video">Expand ↗</button>` : ""}
            </div>
          </div>

          ${
            caseItem.timelineSrc
              ? `<div class="live-code-panel open" data-live-code-panel="${esc(caseItem.id)}">
                  <div class="live-code-head">
                    <div class="live-code-title">
                      <span class="live-dot" aria-hidden="true"></span>
                      <span class="live-turn-badge" data-live-turn-badge>Turn 1</span>
                      <span class="live-phase-text" data-live-phase>Loading synced code...</span>
                    </div>
                    <div class="live-code-nav">
                      <button type="button" class="live-mode-btn active" data-live-mode="both" title="Show Both Python Code and Executed Arm Moves">Both</button>
                      <button type="button" class="live-mode-btn" data-live-mode="code" title="Show Turn Python Code Only">Code</button>
                      <button type="button" class="live-mode-btn" data-live-mode="moves" title="Show Executed Arm Moves Only">Moves</button>
                      <button type="button" class="live-nav-btn" data-live-prev title="Previous Turn">‹</button>
                      <button type="button" class="live-nav-btn" data-live-next title="Next Turn">›</button>
                    </div>
                  </div>
                  <div class="turn-pill-strip" data-live-pills></div>
                  <div class="live-move-bar" data-live-move-bar hidden>
                    <span class="live-move-tag" data-live-move-tag>Move 1</span>
                    <code class="live-move-desc" data-live-move-desc></code>
                  </div>
                  <pre class="live-code-pre is-split" data-live-code-wrap><code data-live-code>Loading turn-synced Python code...</code></pre>
                  <div class="live-moves-divider" data-live-moves-divider>
                    <span>Executed Arm Moves (Live Synced)</span>
                    <span data-live-moves-count></span>
                  </div>
                  <div class="live-moves-list is-split" data-live-moves-list></div>
                </div>`
              : ""
          }
        </div>
      </figure>
    `;
  }

  function renderVideoSection(sectionKey, rootSelector) {
    const sec = DATA[sectionKey];
    const root = $(rootSelector);
    if (!sec || !root) return;

    let runningIndex = 0;

    root.innerHTML = `
      <div class="section-heading-block">
        <span class="section-index">${esc(sec.number)}</span>
        <h2 class="section-heading">${esc(sec.title)}</h2>
        <p class="section-lead">${sec.lead}</p>
      </div>

      ${sec.groups
        .map(
          (g) => `
          <div class="capability-group">
            <div class="capability-head">
              <h3>${esc(g.heading)}</h3>
              ${g.summary ? `<p>${esc(g.summary)}</p>` : ""}
            </div>
            <div class="video-pair-grid">
              ${g.cases
                .map((c) => {
                  runningIndex += 1;
                  const fallbackCode = `${sec.number}-${runningIndex}`;
                  return renderVideoFigureHTML(c, fallbackCode);
                })
                .join("")}
            </div>
          </div>`
        )
        .join("")}
    `;

    bindVideoSectionEvents(root, sec, sectionKey, rootSelector);
  }

  function bindVideoSectionEvents(root, sec, sectionKey, rootSelector) {
    const caseMap = new Map();
    sec.groups.forEach((g) => g.cases.forEach((c) => caseMap.set(c.id, c)));

    $$(".video-figure", root).forEach((fig) => {
      const caseId = fig.dataset.caseId;
      const caseItem = caseMap.get(caseId);
      const vid = $("video", fig);

      if (vid) {
        const applyRate = () => enforceRate(vid, getCaseRate(caseId));
        applyRate();
        vid.addEventListener("loadedmetadata", applyRate);
        vid.addEventListener("play", () => {
          applyRate();
          fig.classList.add("is-playing");
        });
        vid.addEventListener("pause", () => fig.classList.remove("is-playing"));
        vid.addEventListener("ended", () => fig.classList.remove("is-playing"));

        vid.addEventListener("click", (e) => {
          const rect = vid.getBoundingClientRect();
          if (e.clientY <= rect.bottom - 44) {
            e.preventDefault();
            if (vid.paused) {
              applyRate();
              vid.play().catch(() => {});
            } else {
              vid.pause();
            }
          }
        });
      }

      // Per-video speed pills
      $$("[data-card-rate]", fig).forEach((btn) => {
        btn.addEventListener("click", () => {
          const r = Number(btn.dataset.cardRate);
          state.cardRates[caseId] = r;
          if (vid) enforceRate(vid, r);
          $$("[data-card-rate]", fig).forEach((b) =>
            b.classList.toggle("active", Number(b.dataset.cardRate) === r)
          );
        });
      });

      // Multi-view switch
      $$('[data-action="switch-variant"]', fig).forEach((btn) => {
        btn.addEventListener("click", () => {
          const idx = Number(btn.dataset.vidx);
          const sources = getCaseSources(caseItem);
          const target = sources[idx];
          if (!vid || !target) return;
          const wasPlaying = !vid.paused;
          vid.src = target.src;
          vid.load();
          enforceRate(vid, getCaseRate(caseId));
          $$('[data-action="switch-variant"]', fig).forEach((b) =>
            b.classList.toggle("active", Number(b.dataset.vidx) === idx)
          );
          if (wasPlaying) vid.play().catch(() => {});
          showToast(`Switched to ${target.label} (${getCaseRate(caseId)}×)`);
        });
      });

      // Theater expand
      $('[data-action="expand-video"]', fig)?.addEventListener("click", () => {
        if (!vid) return;
        vid.pause();
        const label = caseItem.code ? `${caseItem.code}. ${caseItem.title}` : caseItem.title;
        openVideoLightbox({
          title: label,
          src: vid.currentSrc || vid.src,
          caption: caseItem.caption || "",
          rate: getCaseRate(caseId)
        });
      });

      // Video-Synced Live Turn Code Panel
      if (caseItem.timelineSrc && vid) {
        const panel = $(`[data-live-code-panel="${caseId}"]`, fig);
        const toggleBtn = $('[data-action="toggle-live-code"]', fig);
        if (toggleBtn && panel) {
          toggleBtn.addEventListener("click", () => {
            const isOpen = panel.classList.toggle("open");
            toggleBtn.classList.toggle("active", isOpen);
            toggleBtn.textContent = isOpen ? "Live Code ▴" : "Live Code ▾";
          });
        }
        if (panel) {
          fetch(caseItem.timelineSrc)
            .then((r) => r.json())
            .then((tl) => {
              const turns = tl.turns || [];
              if (!turns.length) return;
              const badgeEl = $("[data-live-turn-badge]", panel);
              const phaseEl = $("[data-live-phase]", panel);
              const pillsEl = $("[data-live-pills]", panel);
              const codeWrapEl = $("[data-live-code-wrap]", panel);
              const codeEl = $("[data-live-code]", panel);
              const moveBarEl = $("[data-live-move-bar]", panel);
              const moveTagEl = $("[data-live-move-tag]", panel);
              const moveDescEl = $("[data-live-move-desc]", panel);
              const movesDividerEl = $("[data-live-moves-divider]", panel);
              const movesCountEl = $("[data-live-moves-count]", panel);
              const movesListEl = $("[data-live-moves-list]", panel);
              const modeBtns = $$("[data-live-mode]", panel);
              const prevBtn = $("[data-live-prev]", panel);
              const nextBtn = $("[data-live-next]", panel);
              let activeIdx = -1;
              let activeMoveIdx = -1;
              let viewMode = "both";

              const applyViewMode = (mode) => {
                viewMode = mode;
                modeBtns.forEach((b) => b.classList.toggle("active", b.dataset.liveMode === mode));
                const showCode = mode === "both" || mode === "code";
                const showMoves = mode === "both" || mode === "moves";
                if (codeWrapEl) {
                  codeWrapEl.hidden = !showCode;
                  codeWrapEl.classList.toggle("is-split", mode === "both");
                }
                if (movesDividerEl) movesDividerEl.hidden = mode !== "both";
                if (movesListEl) {
                  movesListEl.hidden = !showMoves;
                  movesListEl.classList.toggle("is-split", mode === "both");
                }
              };
              modeBtns.forEach((b) => {
                b.addEventListener("click", () => applyViewMode(b.dataset.liveMode));
              });
              applyViewMode("both");

              pillsEl.innerHTML = turns
                .map(
                  (t, idx) =>
                    `<button type="button" class="turn-pill" data-tidx="${idx}" title="Jump to Turn ${t.turn} (${t.start}s)">T${t.turn}</button>`
                )
                .join("");

              const renderMoveList = (moves) => {
                if (!movesListEl) return;
                if (!moves || !moves.length) {
                  movesListEl.innerHTML = `<div class="live-move-empty"># Visual verification — no arm moves in this turn</div>`;
                  return;
                }
                movesListEl.innerHTML = moves
                  .map(
                    (mv, i) => `
                    <button type="button" class="live-move-row" data-midx="${i}" title="Jump to ${mv.start}s">
                      <span class="live-move-num">#${mv.idx}</span>
                      <code class="live-move-text">${esc(mv.desc)}</code>
                      <span class="live-move-dur">${mv.dur}s</span>
                    </button>`
                  )
                  .join("");
                $$(".live-move-row", movesListEl).forEach((row) => {
                  row.addEventListener("click", () => {
                    const mv = moves[Number(row.dataset.midx)];
                    if (!mv) return;
                    vid.currentTime = Math.max(0, mv.start + 0.02);
                    enforceRate(vid, getCaseRate(caseId));
                    vid.play().catch(() => {});
                  });
                });
              };

              const setActiveMove = (t, ct, scrollRow = false) => {
                const moves = t.moves || [];
                if (!moves.length) {
                  if (moveBarEl) moveBarEl.hidden = true;
                  activeMoveIdx = -1;
                  return;
                }
                let mIdx = moves.length - 1;
                for (let i = 0; i < moves.length; i++) {
                  if (ct < moves[i].end) {
                    mIdx = i;
                    break;
                  }
                }
                if (mIdx === activeMoveIdx && !scrollRow) return;
                activeMoveIdx = mIdx;
                const mv = moves[mIdx];
                if (moveBarEl) moveBarEl.hidden = false;
                if (moveTagEl) moveTagEl.textContent = `Move ${mv.idx}/${moves.length}`;
                if (moveDescEl) moveDescEl.textContent = mv.desc;
                if (movesListEl) {
                  $$(".live-move-row", movesListEl).forEach((row, i) => {
                    const on = i === mIdx;
                    row.classList.toggle("active", on);
                    if (on && (viewMode === "moves" || viewMode === "both")) {
                      const targetTop = row.offsetTop - movesListEl.offsetTop - movesListEl.clientHeight / 2 + row.clientHeight / 2;
                      movesListEl.scrollTop = Math.max(0, targetTop);
                    }
                  });
                }
              };

              const setActiveTurn = (idx, scrollPill = true) => {
                if (idx < 0 || idx >= turns.length || idx === activeIdx) return;
                activeIdx = idx;
                activeMoveIdx = -1;
                const t = turns[idx];
                const mCount = (t.moves || []).length;
                badgeEl.textContent = `Turn ${t.turn} / ${turns.length}`;
                const actTxt = t.done ? "Visual Verification · done()" : `${mCount || t.actions} moves`;
                phaseEl.textContent = t.phase ? `${t.phase} · ${actTxt}` : actTxt;
                codeEl.textContent = t.code || "# Visual verification — done()";
                if (movesCountEl) movesCountEl.textContent = mCount ? `${mCount} moves` : "0 moves";
                renderMoveList(t.moves || []);
                $$(".turn-pill", pillsEl).forEach((b, i) => {
                  const on = i === idx;
                  b.classList.toggle("active", on);
                  if (on && scrollPill) {
                    const targetLeft = b.offsetLeft - pillsEl.offsetLeft - pillsEl.clientWidth / 2 + b.clientWidth / 2;
                    pillsEl.scrollLeft = Math.max(0, targetLeft);
                  }
                });
              };

              const jumpToTurn = (idx) => {
                const clamped = Math.max(0, Math.min(turns.length - 1, idx));
                const t = turns[clamped];
                vid.currentTime = Math.max(0, t.start + 0.02);
                setActiveTurn(clamped, true);
                setActiveMove(t, t.start + 0.02, true);
                enforceRate(vid, getCaseRate(caseId));
                vid.play().catch(() => {});
              };

              $$(".turn-pill", pillsEl).forEach((btn) => {
                btn.addEventListener("click", () => jumpToTurn(Number(btn.dataset.tidx)));
              });
              prevBtn?.addEventListener("click", () => jumpToTurn((activeIdx <= 0 ? 0 : activeIdx - 1)));
              nextBtn?.addEventListener("click", () => jumpToTurn(activeIdx + 1));

              const syncFromVideo = () => {
                const ct = vid.currentTime || 0;
                let found = turns.length - 1;
                for (let i = 0; i < turns.length; i++) {
                  if (ct < turns[i].end) {
                    found = i;
                    break;
                  }
                }
                setActiveTurn(found, true);
                setActiveMove(turns[found], ct, false);
              };

              vid.addEventListener("timeupdate", syncFromVideo);
              vid.addEventListener("seeked", syncFromVideo);
              setActiveTurn(0, false);
              setActiveMove(turns[0], 0, false);
            })
            .catch(() => {
              const codeEl = $("[data-live-code]", panel);
              if (codeEl) codeEl.textContent = "# Unable to load synced turn timeline.";
            });
        }
      }

      // Drag & drop local MP4 preview
      const slot = $("[data-drop-slot]", fig);
      if (slot) {
        const input = $("[data-slot-input]", slot);
        const loadFile = (file) => {
          if (!file || !file.type.startsWith("video/")) {
            showToast("Please drop a video file (H.264 .mp4 recommended)");
            return;
          }
          state.localUploads[caseId] = { src: URL.createObjectURL(file), name: file.name };
          renderVideoSection(sectionKey, rootSelector);
          showToast(`Loaded local video ${file.name} (${getCaseRate(caseId)}× speed)`);
        };
        slot.addEventListener("click", () => input.click());
        input.addEventListener("change", (e) => loadFile(e.target.files?.[0]));
        slot.addEventListener("dragover", (e) => {
          e.preventDefault();
          slot.classList.add("dragover");
        });
        slot.addEventListener("dragleave", () => slot.classList.remove("dragover"));
        slot.addEventListener("drop", (e) => {
          e.preventDefault();
          slot.classList.remove("dragover");
          loadFile(e.dataTransfer.files?.[0]);
        });
      }
    });
  }

  /* ---------------- 04 · Mid-Training Data Pipeline & Mixture ---------------- */
  function renderDataMixtureSection() {
    const dm = DATA.dataMixture;
    const root = $("#data-mixture-root");
    const fig = dm.pipelineFigure;

    const pipelineFigureHTML = fig
      ? `
      <figure class="intro-main-figure">
        <div class="intro-figure-frame" id="data-fig2-trigger" role="button" tabindex="0" aria-label="Inspect Figure 2 in full resolution">
          <img src="${esc(fig.src)}" alt="${esc(fig.title)}" loading="lazy" />
        </div>
        <figcaption class="intro-figure-caption">
          <p><strong>${esc(fig.label)}.</strong> ${esc(fig.caption)}</p>
          <div class="intro-figure-actions">
            <button type="button" class="micro-btn" id="data-fig2-zoom-btn">Zoom ↗</button>
            ${fig.pdf ? `<a class="micro-btn" href="${esc(fig.pdf)}" target="_blank" rel="noopener noreferrer">PDF ↗</a>` : ""}
          </div>
        </figcaption>
      </figure>`
      : "";

    root.innerHTML = `
      <div class="section-heading-block">
        <span class="section-index">${esc(dm.number)}</span>
        <h2 class="section-heading">${esc(dm.title)}</h2>
        <p class="section-lead">${dm.lead}</p>
      </div>

      ${pipelineFigureHTML}

      <div class="mix-meta-strip">
        ${dm.summaryStats
          .map(
            (s) => `
            <div class="mix-meta-cell">
              <span>${esc(s.label)}</span>
              <strong>${esc(s.value)}</strong>
            </div>`
          )
          .join("")}
      </div>

      <div class="mix-bar-wrap">
        <div class="mix-stacked-bar" role="img" aria-label="Mid-Training Data Mixture">
          ${dm.pillars
            .map(
              (p) => `
              <div
                class="mix-seg"
                data-pillar-ref="${esc(p.id)}"
                style="width:${p.ratio}%;background:${esc(p.color)};"
                title="${esc(p.shortName)}: ${p.ratio.toFixed(2)}%"
              >${p.ratio.toFixed(1)}%</div>`
            )
            .join("")}
        </div>
        <div class="mix-legend-row">
          ${dm.pillars
            .map(
              (p) => `
              <span class="mix-legend-item" data-pillar-ref="${esc(p.id)}">
                <span class="mix-legend-dot" style="background:${esc(p.color)};"></span>
                ${esc(p.shortName)} (${p.ratio.toFixed(2)}%)
              </span>`
            )
            .join("")}
        </div>
      </div>

      <!-- Linked Academic Booktabs Table for Four-Pillar Corpus -->
      <div class="data-table-panel">
        <div class="table-scroll">
          <table class="booktabs-table data-mixture-table">
            <thead>
              <tr>
                <th>Corpus Pillar</th>
                <th>Data Scope</th>
                <th class="num">Raw Pool</th>
                <th class="num">Mid-Train Tokens (Share)</th>
                <th>Design Role</th>
              </tr>
            </thead>
            <tbody>
              ${dm.pillars
                .map(
                  (p) => `
                    <tr class="pillar-row" data-pillar-id="${esc(p.id)}" style="--pillar-color:${esc(p.color)};">
                      <td class="pillar-name-cell">
                        <span class="pillar-dot" style="background:${esc(p.color)};"></span>
                        <strong>${esc(p.name)}</strong>
                      </td>
                      <td>${esc(p.scope)}</td>
                      <td class="num">${esc(p.rawPool)}</td>
                      <td class="num val-strong">${esc(p.midTrainTokens)}</td>
                      <td>${esc(p.role)}</td>
                    </tr>`
                )
                .join("")}
              ${
                dm.totalRow
                  ? `
                    <tr class="row-rule-top row-highlight">
                      <td><strong>${esc(dm.totalRow.name)}</strong></td>
                      <td><strong>${esc(dm.totalRow.scope)}</strong></td>
                      <td class="num val-strong">${esc(dm.totalRow.rawPool)}</td>
                      <td class="num val-strong">${esc(dm.totalRow.midTrainTokens)}</td>
                      <td><strong>${esc(dm.totalRow.role)}</strong></td>
                    </tr>`
                  : ""
              }
            </tbody>
          </table>
        </div>
      </div>

      <div class="mix-takeaway">${esc(dm.takeaway)}</div>
    `;

    if (fig) {
      const openFig2 = () => openImageLightbox(fig);
      $("#data-fig2-trigger")?.addEventListener("click", openFig2);
      $("#data-fig2-trigger")?.addEventListener("keydown", (e) => {
        if (e.key === "Enter" || e.key === " ") {
          e.preventDefault();
          openFig2();
        }
      });
      $("#data-fig2-zoom-btn")?.addEventListener("click", openFig2);
    }

    const setHighlight = (pillarId) => {
      $$(".mix-seg", root).forEach((el) => {
        el.classList.toggle("dimmed", Boolean(pillarId) && el.dataset.pillarRef !== pillarId);
      });
      $$(".pillar-row", root).forEach((el) => {
        el.classList.toggle("highlighted", el.dataset.pillarId === pillarId);
      });
    };

    $$("[data-pillar-ref]", root).forEach((el) => {
      el.addEventListener("mouseenter", () => setHighlight(el.dataset.pillarRef));
      el.addEventListener("mouseleave", () => setHighlight(null));
    });
    $$(".pillar-row", root).forEach((el) => {
      el.addEventListener("mouseenter", () => setHighlight(el.dataset.pillarId));
      el.addEventListener("mouseleave", () => setHighlight(null));
    });
  }

  /* ---------------- Citation / BibTeX ---------------- */
  function renderCitationSection() {
    const cit = DATA.citation;
    const root = $("#citation-root");

    root.innerHTML = `
      <div class="citation-header">
        <h2>${esc(cit.title)}</h2>
        <p>${esc(cit.note)}</p>
      </div>
      <div class="bibtex-wrap">
        <button type="button" class="bibtex-copy-btn" id="copy-bibtex-btn">Copy</button>
        <pre><code>${esc(cit.bibtex)}</code></pre>
      </div>
    `;

    const copyBtn = $("#copy-bibtex-btn");
    copyBtn.addEventListener("click", async () => {
      try {
        if (navigator.clipboard && window.isSecureContext) {
          await navigator.clipboard.writeText(cit.bibtex);
        } else {
          const ta = document.createElement("textarea");
          ta.value = cit.bibtex;
          ta.style.position = "fixed";
          ta.style.opacity = "0";
          document.body.appendChild(ta);
          ta.select();
          document.execCommand("copy");
          document.body.removeChild(ta);
        }
        copyBtn.textContent = "Copied ✓";
        copyBtn.classList.add("copied");
        showToast("BibTeX copied to clipboard");
        setTimeout(() => {
          copyBtn.textContent = "Copy";
          copyBtn.classList.remove("copied");
        }, 2000);
      } catch {
        showToast("Copy failed — please select and copy manually");
      }
    });
  }

  /* ---------------- Video Theater Modal ---------------- */
  const modal = $("#lightbox-modal");

  function closeLightbox() {
    $$("video", modal).forEach((v) => v.pause());
    modal.classList.remove("open");
    document.body.style.overflow = "";
    state.lightbox = null;
  }

  function openVideoLightbox({ title, src, caption, rate }) {
    let curRate = rate || DEFAULT_RATE;
    state.lightbox = { type: "video" };
    $("#lb-title").textContent = title;
    $("#lb-sub").textContent = `Playback Speed: ${curRate}×`;
    $("#lb-controls").innerHTML = `
      <a class="modal-btn" href="${esc(src)}" download>Download MP4</a>
      <button class="modal-btn" id="lb-close" type="button">✕ Close</button>
    `;
    $("#lb-media").innerHTML = `<video id="lb-vid" src="${esc(src)}" controls autoplay loop playsinline></video>`;

    const vid = $("#lb-vid");
    enforceRate(vid, curRate);
    vid.addEventListener("loadedmetadata", () => enforceRate(vid, curRate));
    vid.addEventListener("play", () => enforceRate(vid, curRate));

    $("#lb-footer").innerHTML = `
      <p class="modal-caption">${esc(caption)}</p>
      <div class="modal-controls">
        ${RATES.map(
          (r) => `<button type="button" class="modal-btn ${r === curRate ? "active" : ""}" data-lb-rate="${r}">${r}×</button>`
        ).join("")}
      </div>
    `;

    $$("[data-lb-rate]", modal).forEach((b) => {
      b.addEventListener("click", () => {
        curRate = Number(b.dataset.lbRate);
        enforceRate(vid, curRate);
        $("#lb-sub").textContent = `Playback Speed: ${curRate}×`;
        $$("[data-lb-rate]", modal).forEach((x) =>
          x.classList.toggle("active", Number(x.dataset.lbRate) === curRate)
        );
      });
    });

    $("#lb-close").addEventListener("click", closeLightbox);
    modal.classList.add("open");
    document.body.style.overflow = "hidden";
  }

  function openImageLightbox(fig) {
    state.lightbox = { type: "image" };
    $("#lb-title").textContent = `${fig.label}: ${fig.title}`;
    $("#lb-sub").textContent = "Click image or toggle Zoom to inspect fine details";
    $("#lb-controls").innerHTML = `
      <button class="modal-btn" id="lb-zoom-toggle" type="button">Zoom 170%</button>
      <a class="modal-btn" href="${esc(fig.src)}" download>Download PNG</a>
      ${fig.pdf ? `<a class="modal-btn" href="${esc(fig.pdf)}" target="_blank" rel="noopener noreferrer">Open PDF</a>` : ""}
      <button class="modal-btn" id="lb-close" type="button">✕ Close</button>
    `;
    $("#lb-media").innerHTML = `
      <div class="modal-img-stage" id="lb-img-stage">
        <img id="lb-img" src="${esc(fig.src)}" alt="${esc(fig.title)}" />
      </div>
    `;
    $("#lb-footer").innerHTML = `<p class="modal-caption">${esc(fig.caption || "")}</p>`;

    const img = $("#lb-img");
    const stage = $("#lb-img-stage");
    const zoomBtn = $("#lb-zoom-toggle");
    const toggleZoom = () => {
      const zoomed = stage.classList.toggle("is-zoomed");
      zoomBtn.classList.toggle("active", zoomed);
      zoomBtn.textContent = zoomed ? "Reset Zoom" : "Zoom 170%";
    };
    zoomBtn.addEventListener("click", toggleZoom);
    img.addEventListener("click", toggleZoom);

    $("#lb-close").addEventListener("click", closeLightbox);
    modal.classList.add("open");
    document.body.style.overflow = "hidden";
  }

  /* ---------------- Global Events ---------------- */
  function bindGlobal() {
    modal.addEventListener("click", (e) => {
      if (e.target === modal) closeLightbox();
    });

    document.addEventListener("keydown", (e) => {
      if (e.key === "Escape" && state.lightbox) closeLightbox();
    });
  }

  renderHero();
  renderIntroSection();
  renderVideoSection("simulation", "#simulation-root");
  renderVideoSection("realworld", "#realworld-root");
  renderDataMixtureSection();
  renderCitationSection();
  bindGlobal();
})();
