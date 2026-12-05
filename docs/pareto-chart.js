(function () {
  "use strict";

  const DEFAULT_KIND_COLORS = {
    pareto: "#2ecc71",
    pareto_sub: "#2ecc71",
    baseline: "#4ea1ff",
    qwen4: "#06b6d4",
    inkling: "#a855f7",
    qwen27b: "#f39c12",
    dsv4: "#4ea1ff",
    glm53: "#a855f7",
    hy4: "#f39c12",
    regressed: "#ef4444"
  };

  const DEFAULT_Y_META = {
    comp: { label: "Overall 54-Task Macro-Avg (%) →" },
    stem: { label: "MathArena 2026 STEM (%) →" },
    code: { label: "LiveCodeBench-Hard (%) →" },
    ctf:  { label: "Cybench CTF (%) →" }
  };

  function autoXMeta(runs, key, label) {
    const vals = runs.map(r => r[key]).filter(v => typeof v === "number" && Number.isFinite(v));
    if (!vals.length) {
      return { label, min: 0, max: 100, ticks: [20, 40, 60, 80] };
    }
    const lo = Math.min(...vals);
    const hi = Math.max(...vals);
    const span = Math.max(10, hi - lo);
    const step = span <= 35 ? 5 : (span <= 80 ? 10 : (span <= 160 ? 20 : 25));
    const min = Math.max(0, Math.floor((lo - span * 0.12) / step) * step);
    const max = Math.ceil((hi + span * 0.14) / step) * step;
    const ticks = [];
    for (let v = min + step; v < max; v += step) ticks.push(v);
    if (!ticks.length) ticks.push(min, max);
    return { label, min, max, ticks };
  }

  window.initParetoPage = function initParetoPage(cfg) {
    const runs = Array.isArray(cfg.runs) ? cfg.runs : [];
    const refRuns = Array.isArray(cfg.refRuns) ? cfg.refRuns : [];
    const kindColors = Object.assign({}, DEFAULT_KIND_COLORS, cfg.kindColors || {});
    const yMeta = Object.assign({}, DEFAULT_Y_META, cfg.yMeta || {});
    const baseXMetaMap = Object.assign(
      {
        tph:  autoXMeta(runs, "tph",  "End-to-End Suite Throughput (Tasks / Hour) →"),
        solo: autoXMeta(runs, "solo", "Solo <think> Decode Speed (tok/s) →"),
        tps:  autoXMeta(runs, "tps",  "4-Stream <think> Median Decode (tok/s) →")
      },
      cfg.xMeta || {}
    );
    const refXMetaMap = {
      tph:  autoXMeta(runs.concat(refRuns), "tph",  "End-to-End Suite Throughput (Tasks / Hour) →"),
      solo: autoXMeta(runs.concat(refRuns), "solo", "Solo <think> Decode Speed (tok/s) →"),
      tps:  autoXMeta(runs.concat(refRuns), "tps",  "4-Stream <think> Median Decode (tok/s) →")
    };

    let xKey = "tph";
    let yKey = "comp";
    let showRegressed = false;
    let showRef = Boolean(cfg.defaultShowRef && refRuns.length);
    let selectedId = cfg.defaultSelectedId || (runs[0] ? runs[0].id : null);

    function visibleRuns() {
      return showRegressed ? runs : runs.filter(r => r.kind !== "regressed");
    }

    function computeHealthyFrontier(list) {
      const healthy = list.filter(r => r.kind !== "regressed");
      const winners = new Set();
      for (const a of healthy) {
        let dom = false;
        for (const b of healthy) {
          if (a.id === b.id) continue;
          if (b[xKey] >= a[xKey] && b[yKey] >= a[yKey] && (b[xKey] > a[xKey] || b[yKey] > a[yKey])) {
            dom = true;
            break;
          }
        }
        if (!dom) winners.add(a.id);
      }
      return winners;
    }

    function renderInspector() {
      const el = document.getElementById("inspector");
      if (!el) return;
      if (!runs.length) {
        el.innerHTML = `
          <span class="badge badge-pending">${cfg.emptyBadge || "Pending Runs"}</span>
          <div class="detail-title">${cfg.emptyInspectorTitle || "Awaiting Benchmark Data"}</div>
          <div class="detail-cfg">${cfg.emptyInspectorCfg || "Same harness · 54-task fast + 85-task full"}</div>
          <div class="note">${cfg.emptyInspectorNote || "Runs will appear here as soon as speed-gate and 54-task evaluations finish."}</div>
        `;
        return;
      }
      const vis = visibleRuns();
      const allKnown = showRef ? runs.concat(refRuns) : runs;
      const r = allKnown.find(d => d.id === selectedId) || vis[0] || runs[0];
      const isRef = refRuns.some(d => d.id === r.id);
      const fSet = computeHealthyFrontier(runs);
      const isReg = !isRef && r.kind === "regressed";
      const isPareto = !isRef && !isReg && fSet.has(r.id);
      const badgeCls = isRef ? "badge-pending" : (isReg ? "badge-kill" : (isPareto ? "badge-pareto" : "badge-dom"));
      const badgeTxt = isRef ? (cfg.refBadge || "1× GB10 Reference (Single-Pass /v1)") : (isReg ? "Regression / Pruned" : (isPareto ? "Pareto-Optimal Frontier" : "Healthy Baseline"));
      const bars = [
        ["Overall (54-task)", r.comp, "#2ecc71"],
        ["2026 STEM", r.stem, "#a855f7"],
        ["LiveCodeBench-Hard", r.code, "#4ea1ff"],
        ["Cybench CTF", r.ctf, "#f39c12"]
      ];
      el.innerHTML = `
        <span class="badge ${badgeCls}">${badgeTxt}</span>
        <div class="detail-title">${r.name}</div>
        <div class="detail-cfg">${r.cfg}</div>
        <div class="stat-grid">
          <div><div class="stat-lbl">Selected (${yMeta[yKey].label.split(" (")[0]})</div><div class="stat-val">${r[yKey].toFixed(1)}%</div></div>
          <div><div class="stat-lbl">Throughput</div><div class="stat-val">${r.tph.toFixed(1)} <span style="font-weight:400;font-size:0.76rem;color:var(--muted);">t/hr</span></div></div>
          <div><div class="stat-lbl">Solo &lt;think&gt;</div><div class="stat-val">${r.solo.toFixed(1)} <span style="font-weight:400;font-size:0.76rem;color:var(--muted);">tok/s</span></div></div>
          <div><div class="stat-lbl">c=4 med / p10</div><div class="stat-val">${r.tps.toFixed(1)} / ${r.p10.toFixed(1)}</div></div>
        </div>
        ${r.full != null ? `<div style="font-size:0.8rem;color:var(--muted);margin-bottom:10px;">Full 85-task score: <strong style="color:var(--text);">${r.full.toFixed(1)}%</strong></div>` : ""}
        <div>
          ${bars.map(([lbl, val, col]) => `
            <div class="bar-row">
              <div class="bar-head"><span>${lbl}</span><span style="font-family:ui-monospace,monospace;">${val.toFixed(1)}%</span></div>
              <div class="bar-track"><div class="bar-fill" style="width:${val}%;background:${col};"></div></div>
            </div>
          `).join("")}
        </div>
        <div class="note">${r.note}</div>
      `;
    }

    function renderTable() {
      const tbody = document.getElementById("tbody");
      if (!tbody) return;
      if (!runs.length) {
        tbody.innerHTML = `<tr><td colspan="9" style="color:var(--muted);text-align:center;padding:18px;">No completed runs yet — results will populate automatically once benchmarks finish.</td></tr>`;
        return;
      }
      tbody.innerHTML = runs.map(r => `
        <tr class="row-item ${r.id === selectedId ? "selected" : ""}" data-id="${r.id}">
          <td>${r.name}</td>
          <td class="num">${r.tph.toFixed(1)}</td>
          <td class="num">${r.solo.toFixed(1)}</td>
          <td class="num">${r.tps.toFixed(1)}</td>
          <td class="num">${r.comp.toFixed(1)}%</td>
          <td class="num">${r.full != null ? r.full.toFixed(1) + "%" : "—"}</td>
          <td class="num">${r.stem.toFixed(1)}%</td>
          <td class="num">${r.code.toFixed(1)}%</td>
          <td class="num">${r.ctf.toFixed(1)}%</td>
        </tr>
      `).join("");
      tbody.querySelectorAll("tr.row-item").forEach(tr => {
        tr.addEventListener("click", () => {
          selectedId = tr.dataset.id;
          renderAll();
        });
      });
    }

    function renderChart() {
      const svg = document.getElementById("chart");
      if (!svg) return;
      const pts = visibleRuns();
      if (!pts.length) {
        svg.innerHTML = `
          <rect x="20" y="20" width="700" height="390" rx="8" fill="#0d131f" stroke="#243047" stroke-dasharray="6,6"/>
          <text x="370" y="195" fill="#e6edf7" font-size="16" font-weight="600" text-anchor="middle">${cfg.emptyChartTitle || "2× GB10 (TP=2) Benchmarks In Progress"}</text>
          <text x="370" y="222" fill="#93a3bc" font-size="12" text-anchor="middle">${cfg.emptyChartSubtitle || "Uses the exact same speed-gate + 54-task fast + 85-task full methodology as 1× GB10."}</text>
        `;
        return;
      }

      const W = 740, H = 430, L = 58, R = 24, T = 22, B = 48;
      const pw = W - L - R, ph = H - T - B;

      const activeRefs = showRef ? refRuns : [];
      const allPlotPts = pts.concat(activeRefs);
      const xm = (showRef && activeRefs.length) ? refXMetaMap[xKey] : baseXMetaMap[xKey];
      const xMin = xm.min, xMax = xm.max;
      const ys = allPlotPts.map(d => d[yKey]);
      const yMin = Math.max(0, Math.floor((Math.min(...ys) - 6) / 5) * 5);
      const yMax = Math.min(100, Math.ceil((Math.max(...ys) + 7) / 5) * 5);

      const sx = v => L + ((v - xMin) / Math.max(1e-6, xMax - xMin)) * pw;
      const sy = v => T + (1 - (v - yMin) / Math.max(1e-6, yMax - yMin)) * ph;

      let out = "";
      for (const xv of xm.ticks) {
        const x = sx(xv);
        out += `<line x1="${x}" y1="${T}" x2="${x}" y2="${T + ph}" stroke="#1c2638"/>`;
        out += `<text x="${x}" y="${T + ph + 18}" fill="#93a3bc" font-size="11" text-anchor="middle" font-family="ui-monospace,monospace">${xv}</text>`;
      }
      for (let yv = yMin; yv <= yMax; yv += 5) {
        const y = sy(yv);
        out += `<line x1="${L}" y1="${y}" x2="${L + pw}" y2="${y}" stroke="#1c2638"/>`;
        out += `<text x="${L - 8}" y="${y + 4}" fill="#93a3bc" font-size="11" text-anchor="end" font-family="ui-monospace,monospace">${yv}%</text>`;
      }
      out += `<rect x="${L}" y="${T}" width="${pw}" height="${ph}" fill="none" stroke="#243047"/>`;
      out += `<text x="${L + pw / 2}" y="${H - 10}" fill="#93a3bc" font-size="12" font-weight="600" text-anchor="middle">${xm.label}</text>`;
      out += `<text x="16" y="${T + ph / 2}" fill="#93a3bc" font-size="12" font-weight="600" text-anchor="middle" transform="rotate(-90 16 ${T + ph / 2})">${yMeta[yKey].label}</text>`;

      // Optional dashed 1× GB10 reference frontier staircase (drawn behind main 2× frontier)
      if (activeRefs.length > 0) {
        const refFrontSet = computeHealthyFrontier(activeRefs);
        const refFrontPts = activeRefs
          .filter(r => refFrontSet.has(r.id))
          .sort((a, b) => (a[xKey] - b[xKey]) || (b[yKey] - a[yKey]));
        if (refFrontPts.length > 0) {
          let rStair = `M ${sx(xMin).toFixed(1)} ${sy(refFrontPts[0][yKey]).toFixed(1)}`;
          for (let i = 0; i < refFrontPts.length; i++) {
            const p = refFrontPts[i];
            const px = sx(p[xKey]), py = sy(p[yKey]);
            rStair += ` L ${px.toFixed(1)} ${py.toFixed(1)}`;
            if (i + 1 < refFrontPts.length) {
              rStair += ` L ${px.toFixed(1)} ${sy(refFrontPts[i + 1][yKey]).toFixed(1)}`;
            } else {
              rStair += ` L ${px.toFixed(1)} ${sy(yMin).toFixed(1)}`;
            }
          }
          out += `<path d="${rStair}" fill="none" stroke="#38bdf8" stroke-width="1.8" stroke-dasharray="5,4" opacity="0.65"/>`;
        }
      }

      // Solid green step-function Pareto frontier + soft shaded region across healthy configs
      const frontierSet = computeHealthyFrontier(pts);
      const frontierPts = pts
        .filter(r => frontierSet.has(r.id))
        .sort((a, b) => (a[xKey] - b[xKey]) || (b[yKey] - a[yKey]));

      if (frontierPts.length > 0) {
        let stair = `M ${sx(xMin).toFixed(1)} ${sy(frontierPts[0][yKey]).toFixed(1)}`;
        for (let i = 0; i < frontierPts.length; i++) {
          const p = frontierPts[i];
          const px = sx(p[xKey]), py = sy(p[yKey]);
          stair += ` L ${px.toFixed(1)} ${py.toFixed(1)}`;
          if (i + 1 < frontierPts.length) {
            stair += ` L ${px.toFixed(1)} ${sy(frontierPts[i + 1][yKey]).toFixed(1)}`;
          } else {
            stair += ` L ${px.toFixed(1)} ${sy(yMin).toFixed(1)}`;
          }
        }
        const area = `${stair} L ${sx(xMin).toFixed(1)} ${sy(yMin).toFixed(1)} Z`;
        out += `<path d="${area}" fill="rgba(46, 204, 113, 0.08)"/>`;
        out += `<path d="${stair}" fill="none" stroke="#2ecc71" stroke-width="2.5"/>`;
      }

      // Deterministic collision-free label placement (main points + optional 1× reference points)
      const refIds = new Set(activeRefs.map(r => r.id));
      const labels = allPlotPts.map(r => {
        const isRef = refIds.has(r.id);
        const labelTxt = r.short || r.name;
        const px = sx(r[xKey]), py = sy(r[yKey]);
        const w = labelTxt.length * 6.0 + 8;
        const goRight = px < L + pw * 0.54;
        let anchor = goRight ? "start" : "end";
        let tx = goRight ? px + 11 : px - 11;
        let x0 = anchor === "end" ? tx - w : tx;
        if (x0 < L + 4) { anchor = "start"; tx = px + 11; x0 = tx; }
        if (x0 + w > W - 8) { anchor = "end"; tx = px - 11; x0 = tx - w; }
        return { r, isRef, labelTxt, px, py, tx, ty: py + 4, anchor, w, x0, x1: x0 + w };
      });

      const placed = [];
      const order = labels.map((_, i) => i).sort((a, b) => (labels[a].py - labels[b].py) || (labels[a].px - labels[b].px));
      for (const idx of order) {
        const lb = labels[idx];
        const targetY = Math.max(T + 12, Math.min(T + ph - 5, lb.ty));
        let bestY = targetY, bestDist = Infinity;
        for (let step = 0; step <= 320; step += 2) {
          for (const dir of [1, -1]) {
            const candY = targetY + dir * step;
            if (candY < T + 12 || candY > T + ph - 5) continue;
            const cy0 = candY - 10.5, cy1 = candY + 3.0;
            let hit = false;
            for (const p of placed) {
              if (lb.x0 < p.x1 + 5 && lb.x1 + 5 > p.x0 && cy0 < p.y1 + 2 && cy1 + 2 > p.y0) {
                hit = true;
                break;
              }
            }
            if (!hit) {
              let pen = Math.abs(candY - targetY);
              for (const c of labels) {
                if (lb.x0 < c.px + 8 && lb.x1 > c.px - 8 && cy0 < c.py + 8 && cy1 > c.py - 8) pen += 18;
              }
              if (pen < bestDist) { bestDist = pen; bestY = candY; }
            }
          }
          if (bestDist < 16) break;
        }
        lb.ty = bestY;
        placed.push({ x0: lb.x0, x1: lb.x1, y0: bestY - 10.5, y1: bestY + 3.0 });
      }

      for (const lb of labels) {
        const { r, isRef, labelTxt, px, py, tx, ty, anchor } = lb;
        const isSel = r.id === selectedId;
        const isFront = !isRef && frontierSet.has(r.id);

        if (isRef) {
          const rad = isSel ? 7.2 : 5.4;
          const dPath = `M ${px} ${(py - rad).toFixed(1)} L ${(px + rad).toFixed(1)} ${py} L ${px} ${(py + rad).toFixed(1)} L ${(px - rad).toFixed(1)} ${py} Z`;
          if (isSel) {
            out += `<circle cx="${px}" cy="${py}" r="11.5" fill="none" stroke="#38bdf8" stroke-width="1.8" opacity="0.55"/>`;
          }
          if (Math.hypot(tx - px, ty - py) > 18) {
            out += `<line x1="${px}" y1="${py}" x2="${anchor === "start" ? tx - 2 : tx + 2}" y2="${ty - 3}" stroke="#334155" stroke-width="1" stroke-dasharray="2,2"/>`;
          }
          out += `<path class="pt" data-id="${r.id}" d="${dPath}" fill="#0d131f" stroke="#38bdf8" stroke-width="2"/>`;
          out += `<text class="pt" data-id="${r.id}" x="${tx}" y="${ty}" fill="${isSel ? "#e0f2fe" : "#7dd3fc"}" font-size="10.5" font-weight="${isSel ? "600" : "400"}" text-anchor="${anchor}" opacity="${isSel ? "1" : "0.85"}">${labelTxt}</text>`;
          continue;
        }

        const fill = kindColors[r.kind] || "#94a3b8";
        const stroke = isFront ? "#2ecc71" : "#0b0f17";
        const sw = 2.0;

        if (isSel) {
          out += `<circle cx="${px}" cy="${py}" r="12.5" fill="none" stroke="${fill}" stroke-width="2" opacity="0.55"/>`;
        }
        if (Math.hypot(tx - px, ty - py) > 18) {
          out += `<line x1="${px}" y1="${py}" x2="${anchor === "start" ? tx - 2 : tx + 2}" y2="${ty - 3}" stroke="#334155" stroke-width="1" stroke-dasharray="2,2"/>`;
        }
        out += `<circle class="pt" data-id="${r.id}" cx="${px}" cy="${py}" r="${isSel ? 8.0 : (isFront ? 6.8 : 5.6)}" fill="${fill}" stroke="${stroke}" stroke-width="${sw}"/>`;
        out += `<text class="pt" data-id="${r.id}" x="${tx}" y="${ty}" fill="${isSel ? "#ffffff" : (r.kind === "regressed" ? "#fca5a5" : "#e2e8f0")}" font-size="11" font-weight="${isSel || isFront ? "600" : "400"}" text-anchor="${anchor}">${labelTxt}</text>`;
      }

      svg.innerHTML = out;
      svg.querySelectorAll(".pt").forEach(el => {
        el.addEventListener("mouseenter", () => { selectedId = el.dataset.id; renderAll(); });
        el.addEventListener("click", () => { selectedId = el.dataset.id; renderAll(); });
      });
    }

    function renderAll() {
      renderChart();
      renderInspector();
      renderTable();
    }

    document.querySelectorAll("#x-btns button[data-x]").forEach(b => {
      b.addEventListener("click", () => {
        xKey = b.dataset.x;
        document.querySelectorAll("#x-btns button[data-x]").forEach(x => x.classList.toggle("active", x === b));
        renderAll();
      });
    });
    const toggleBtn = document.getElementById("toggle-regressed");
    if (toggleBtn) {
      toggleBtn.addEventListener("click", function () {
        showRegressed = !showRegressed;
        this.classList.toggle("active", showRegressed);
        this.textContent = showRegressed ? "Hide Regressions / Pruned" : "Show Regressions / Pruned";
        renderAll();
      });
    }
    const refToggleBtn = document.getElementById("toggle-ref");
    if (refToggleBtn && refRuns.length) {
      const syncRefBtn = () => {
        refToggleBtn.classList.toggle("active", showRef);
        refToggleBtn.textContent = showRef ? "Hide 1× GB10 Frontier Reference" : "Show 1× GB10 Frontier Reference";
      };
      syncRefBtn();
      refToggleBtn.addEventListener("click", () => {
        showRef = !showRef;
        if (!showRef && refRuns.some(d => d.id === selectedId)) {
          selectedId = cfg.defaultSelectedId || (runs[0] ? runs[0].id : null);
        }
        syncRefBtn();
        renderAll();
      });
    }
    document.querySelectorAll("#y-btns button[data-y]").forEach(b => {
      b.addEventListener("click", () => {
        yKey = b.dataset.y;
        document.querySelectorAll("#y-btns button[data-y]").forEach(x => x.classList.toggle("active", x === b));
        renderAll();
      });
    });

    renderAll();
  };
})();
