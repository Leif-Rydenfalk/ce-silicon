// Zero-dependency 3D Silicon Architecture & Foundry Sign-Off Workbench driving `silicon_wasm.wasm`.

const ROLE_COLORS = {
  0: "#38bdf8", // Compute
  1: "#34d399", // Memory
  2: "#f59e0b", // Control
  3: "#94a3b8", // Router
  4: "#a78bfa", // Neuron
  5: "#2dd4bf", // Synapse
  6: "#60a5fa", // SystolicPE
};

let wasm = null;
let meta = null;
let layerMode = "hybrid"; // "hybrid" | "topology" | "heat"
let yaw = 0.62;
let pitch = 0.56;
let explodeFactor = 1.0;
let dragging = false;
let dragLast = null;
let animTime = 0;
let frameCounter = 0;

const $ = (id) => document.getElementById(id);

async function boot() {
  const resp = await fetch("silicon_wasm.wasm?v=" + Date.now());
  const bytes = await resp.arrayBuffer();
  const { instance } = await WebAssembly.instantiate(bytes, {});
  wasm = instance.exports;
  wasm.wasm_init();
  setupUI();
  refreshMeta();
  requestAnimationFrame(tick);
}

function refreshMeta() {
  const ptr = wasm.wasm_meta_json_ptr();
  const len = wasm.wasm_meta_json_len();
  meta = JSON.parse(new TextDecoder().decode(new Uint8Array(wasm.memory.buffer, ptr, len)));

  $("bTransistors").textContent = `${meta.transistors.toLocaleString()} T (${meta.num_tiers}-Tier 3D)`;
  $("bErc").textContent = meta.erc_pass ? `ERC: PASS (${meta.cccs} CCCs)` : "ERC: FAIL";
  $("bErc").className = "badge " + (meta.erc_pass ? "ok" : "fail");
  $("bSat").textContent = meta.sat.proven ? `SAT: PROVEN UNSAT (${meta.sat.clauses} cl)` : "SAT: FAIL";
  $("bDrc").textContent = meta.drc.passed ? `Foundry DRC: PASS (${meta.drc.yield_pct.toFixed(1)}% Y)` : `Foundry DRC: FAIL`;
  $("bDrc").className = "badge " + (meta.drc.passed ? "ok" : "fail");
  $("bSignOffFmax").textContent = `SS Fmax: ${(meta.pvt.signoff_fmax / 1000).toFixed(2)} GHz`;
  $("vArchTag").textContent = `${meta.name} | ${meta.die_w_um.toFixed(1)}×${meta.die_h_um.toFixed(1)} µm × ${meta.num_tiers} tiers`;
  $("vFoundryShort").textContent = meta.foundry.split("+")[0].trim();
  $("vCoolShort").textContent = meta.cooling_name;

  // DRC violations + Fab Process Flow
  const vEl = $("drcViolations");
  if (meta.drc.violations.length > 0) {
    vEl.innerHTML = meta.drc.violations.map((v) => `<div class="viol">✖ ${v}</div>`).join("");
  } else {
    vEl.innerHTML = `<div style="color:#34d399;font-family:monospace;font-size:11px">✔ All Foundry DRC Rules Satisfied (${meta.vert_wires} vertical 3D bonds)</div>`;
  }
  $("fabFlow").innerHTML = meta.drc.flow.map((s) => `<div>${s}</div>`).join("");

  // PVT Sign-Off Table
  $("pvtBody").innerHTML = meta.pvt.corners.map((c) => `
    <tr>
      <td>${c.name}</td>
      <td>${c.t}°C</td>
      <td>${c.vdd.toFixed(2)}V</td>
      <td>${c.gate_ps.toFixed(1)}</td>
      <td>${c.wire_ps.toFixed(2)}</td>
      <td>${c.fmax >= 1000 ? (c.fmax / 1000).toFixed(2) + " GHz" : c.fmax.toFixed(0) + " MHz"}</td>
      <td style="color:${c.hold_ok ? '#34d399' : '#fb7185'}">${c.hold_ps.toFixed(1)} ps ${c.hold_ok ? 'PASS' : 'FAIL'}</td>
    </tr>`).join("");

  $("mPdn").textContent = meta.pvt.pdn;
  $("mIr").textContent = `${meta.pvt.ir_mv.toFixed(1)} mV (${meta.pvt.ir_pct.toFixed(2)}%)`;
  $("mIr").className = "v " + (meta.pvt.ir_pass ? "ok" : "hot");
  $("mSat").textContent = `${meta.sat.proven ? "PROVEN" : "FAIL"} (${meta.sat.decisions} dec)`;

  // Lithography Panel
  const L = meta.litho;
  $("vLithoStatus").textContent = L.ok ? `${L.passes}x Mask PASS` : "UNRESOLVABLE";
  $("vLithoStatus").style.color = L.ok ? "#34d399" : "#fb7185";
  $("mCdMin").textContent = `${L.cd_min.toFixed(1)} nm (λ=${L.lambda}nm)`;
  $("mDof").textContent = `${L.dof.toFixed(1)} nm`;
  $("mGatePitch").textContent = `${L.gate_nm.toFixed(0)} / ${L.pitch_nm.toFixed(0)} nm`;
  $("mMasks").textContent = L.ok ? `${L.passes}x | ${L.epe_pct.toFixed(0)}% EPE` : "FAIL";
  $("mMasks").className = "v " + (L.ok ? "ok" : "hot");
  $("lithoNotes").textContent = L.notes;

  // Wafer & 120-Defect Table
  $("mYield").textContent = `${meta.drc.yield_pct.toFixed(1)}% (${meta.drc.good_dies} dies)`;
  $("mCost").textContent = `$${meta.drc.cost_usd.toFixed(2)}`;
  $("mVertDens").textContent = `${meta.drc.vert_dens.toFixed(0)} / ${meta.drc.max_vert_dens.toFixed(0)} /mm²`;
  $("mTsvKoz").textContent = `${meta.drc.tsv_koz_pct.toFixed(1)}%`;

  $("defectBody").innerHTML = meta.defects.regimes.map((r) => `
    <tr>
      <td>${r.label}</td>
      <td>${r.p_pct < 0.01 ? r.p_pct.toFixed(4) : r.p_pct.toFixed(2)}%</td>
      <td>${r.broken.toFixed(1)}</td>
      <td style="color:${r.raw > 50 ? '#34d399' : '#fb7185'}">${r.raw.toFixed(0)}%</td>
      <td style="color:${r.harv > 50 ? '#38e8ff' : '#fbbf24'}">${r.harv.toFixed(0)}%</td>
      <td>${r.live.toFixed(1)}%</td>
    </tr>`).join("");

  $("vCSi").textContent = `${meta.c_si_um_ps.toFixed(1)} µm/ps`;
  $("vWireLens").textContent = `${meta.avg_wire_um.toFixed(1)} / ${meta.longest_wire_um.toFixed(1)} µm`;

  renderWaferCanvas();
  renderDefectCanvas();
}

function setupUI() {
  const bindGroup = (selector, attr, fn) => {
    document.querySelectorAll(selector).forEach((btn) => {
      btn.onclick = () => {
        document.querySelectorAll(selector).forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
        fn(btn.getAttribute(attr));
      };
    });
  };

  bindGroup("#archBtns button", "data-arch", (v) => { wasm.wasm_select_arch(Number(v)); refreshMeta(); });
  bindGroup("[data-layer]", "data-layer", (v) => { layerMode = v; });
  bindGroup("#foundryBtns button", "data-foundry", (v) => { wasm.wasm_set_foundry(Number(v)); refreshMeta(); });
  bindGroup("#coolBtns button", "data-cool", (v) => { wasm.wasm_set_cooling_loc(Number(v)); refreshMeta(); });
  bindGroup("#scannerBtns button", "data-scan", (v) => { wasm.wasm_set_scanner(Number(v)); refreshMeta(); });
  bindGroup("#deckTabs button", "data-tab", (v) => {
    document.querySelectorAll(".tab-panel").forEach((p) => p.classList.remove("active"));
    $("tab-" + v).classList.add("active");
    if (v === "wafer") { renderWaferCanvas(); renderDefectCanvas(); }
    if (v === "bench") { renderParetoAndBench(); }
  });

  $("sFreq").oninput = (e) => {
    const v = Number(e.target.value);
    $("vFreq").textContent = v >= 1000 ? `${(v / 1000).toFixed(2)} GHz` : `${v} MHz`;
    wasm.wasm_set_target_freq_mhz(v);
  };
  $("sScale").oninput = (e) => {
    const v = Number(e.target.value);
    $("vScale").textContent = `${v.toFixed(1)}×`;
    wasm.wasm_set_routing_scale(v);
    refreshMeta();
  };
  $("sExplode").oninput = (e) => {
    explodeFactor = Number(e.target.value);
    $("vExplode").textContent = `${explodeFactor.toFixed(1)}×`;
  };

  // 3D Orbit Drag on Isometric Canvas
  const c = $("isoCanvas");
  c.addEventListener("pointerdown", (e) => { dragging = true; dragLast = { x: e.clientX, y: e.clientY }; });
  window.addEventListener("pointerup", () => { dragging = false; });
  window.addEventListener("pointermove", (e) => {
    if (!dragging || !dragLast) return;
    const dx = e.clientX - dragLast.x;
    const dy = e.clientY - dragLast.y;
    dragLast = { x: e.clientX, y: e.clientY };
    yaw += dx * 0.008;
    pitch = Math.max(0.22, Math.min(1.25, pitch + dy * 0.006));
  });
}

let lastTs = 0;
function tick(ts) {
  const dt = lastTs ? Math.min(0.05, (ts - lastTs) / 1000) : 0.016;
  lastTs = ts;
  animTime += dt;
  frameCounter++;

  wasm.wasm_step_frame(16, dt);
  if (frameCounter % 40 === 0) {
    wasm.wasm_refresh_meta();
    refreshMeta();
  }

  const mem = wasm.memory.buffer;
  const m = new Float32Array(mem, wasm.wasm_metrics_ptr(), 16);
  const tw = wasm.wasm_thermal_w();
  const th = wasm.wasm_thermal_h();
  const nz = wasm.wasm_num_tiers();
  const therm = new Float32Array(mem, wasm.wasm_thermal3d_ptr(), tw * th * nz);
  const tierPeaks = new Float32Array(mem, wasm.wasm_tier_peaks_ptr(), nz);
  const act = new Float32Array(mem, wasm.wasm_block_activity_ptr(), wasm.wasm_block_count());

  renderIso3D(therm, tw, th, nz, act);
  renderLiveTelemetry(m, tierPeaks);
  if ($("tab-bench").classList.contains("active") && frameCounter % 20 === 0) {
    renderParetoAndBench(m);
  }

  requestAnimationFrame(tick);
}

function tempColor(t, alpha) {
  const u = Math.max(0, Math.min(1, (t - 20) / 95));
  const r = Math.round(25 + u * 230);
  const g = Math.round(u < 0.5 ? 120 + u * 160 : 200 - (u - 0.5) * 320);
  const b = Math.round(230 * (1 - u));
  return `rgba(${r},${Math.max(20, g)},${b},${alpha})`;
}

function renderIso3D(therm, tw, th, nz, act) {
  const canvas = $("isoCanvas");
  const dpr = window.devicePixelRatio || 1;
  const cw = canvas.clientWidth;
  const ch = canvas.clientHeight;
  if (canvas.width !== Math.round(cw * dpr) || canvas.height !== Math.round(ch * dpr)) {
    canvas.width = Math.round(cw * dpr);
    canvas.height = Math.round(ch * dpr);
  }
  const ctx = canvas.getContext("2d");
  ctx.save();
  ctx.scale(dpr, dpr);
  ctx.fillStyle = "#040810";
  ctx.fillRect(0, 0, cw, ch);

  const cosY = Math.cos(yaw), sinY = Math.sin(yaw);
  const sinP = Math.sin(pitch), cosP = Math.cos(pitch);
  const span = Math.max(meta.die_w_um, meta.die_h_um, 1);
  const baseScale = Math.min(cw * 0.42, ch * 0.44) / (span * 0.65);
  const tierGapPx = (nz > 1 ? Math.min(82, (ch * 0.52) / Math.max(1, nz - 1)) : 0) * explodeFactor;
  const cx0 = cw * 0.5;
  const cy0 = ch * 0.52 + (nz - 1) * tierGapPx * 0.42;

  const proj = (xUm, yUm, zTier) => {
    const nx = xUm - meta.die_w_um * 0.5;
    const ny = yUm - meta.die_h_um * 0.5;
    const rx = nx * cosY - ny * sinY;
    const ry = nx * sinY + ny * cosY;
    return [
      cx0 + rx * baseScale,
      cy0 + ry * baseScale * sinP - zTier * tierGapPx * cosP,
    ];
  };

  const drawQuad = (x, y, w, h, z, fill, stroke, lw = 1) => {
    const p0 = proj(x, y, z);
    const p1 = proj(x + w, y, z);
    const p2 = proj(x + w, y + h, z);
    const p3 = proj(x, y + h, z);
    ctx.beginPath();
    ctx.moveTo(p0[0], p0[1]);
    ctx.lineTo(p1[0], p1[1]);
    ctx.lineTo(p2[0], p2[1]);
    ctx.lineTo(p3[0], p3[1]);
    ctx.closePath();
    if (fill) { ctx.fillStyle = fill; ctx.fill(); }
    if (stroke) { ctx.strokeStyle = stroke; ctx.lineWidth = lw; ctx.stroke(); }
  };

  // Bottom Coldplate if Dual-Side Cooling
  if (meta.cooling_id === 1) {
    drawQuad(-meta.die_w_um * 0.08, -meta.die_h_um * 0.08, meta.die_w_um * 1.16, meta.die_h_um * 1.16, -0.35, "rgba(180, 110, 60, 0.28)", "#d97706", 1.5);
  }

  // Draw tiers from bottom (0) to top (nz - 1)
  for (let z = 0; z < nz; z++) {
    // Silicon substrate slab
    drawQuad(0, 0, meta.die_w_um, meta.die_h_um, z, "rgba(12, 20, 36, 0.86)", "#2c4670", 1.5);

    // Tier label
    const lp = proj(-meta.die_w_um * 0.08, meta.die_h_um * 0.5, z);
    ctx.fillStyle = "#94a3b8";
    ctx.font = "bold 10px monospace";
    ctx.fillText(`T${z}`, lp[0] - 18, lp[1] + 3);

    // Thermal overlay on tier z
    if (layerMode !== "topology") {
      const cwUm = meta.die_w_um / tw;
      const chUm = meta.die_h_um / th;
      const alpha = layerMode === "heat" ? 0.78 : 0.42;
      const sliceOff = z * tw * th;
      for (let gy = 0; gy < th; gy += 2) {
        for (let gx = 0; gx < tw; gx += 2) {
          const t = therm[sliceOff + gy * tw + gx];
          drawQuad(gx * cwUm, gy * chUm, cwUm * 2, chUm * 2, z, tempColor(t, alpha), null);
        }
      }
    }

    // Blocks on tier z
    for (let i = 0; i < meta.blocks.length; i++) {
      const b = meta.blocks[i];
      if (b.z !== z) continue;
      const col = ROLE_COLORS[b.role] || "#38bdf8";
      const a = act[i] || 0;
      const fill = layerMode === "heat" ? `rgba(10,16,30,0.18)` : `${col}${Math.round(35 + a * 95).toString(16).padStart(2, "0")}`;
      drawQuad(b.x, b.y, b.w, b.h, z, fill, col, 1.0 + a * 1.4);
      if (meta.blocks.length <= 24) {
        const cp = proj(b.x + b.w * 0.5, b.y + b.h * 0.5, z);
        ctx.fillStyle = "#f8fafc";
        ctx.font = "9px monospace";
        ctx.fillText(b.name.slice(0, 11), cp[0] - 24, cp[1] + 3);
      }
    }

    // Inter-Tier Silicon Microfluidic Water Channels between tier z and z+1!
    if (meta.cooling_id === 2 && z + 1 < nz) {
      const zm = z + 0.5;
      for (let k = 1; k <= 4; k++) {
        const y = (k / 5) * meta.die_h_um;
        const pA = proj(0, y, zm);
        const pB = proj(meta.die_w_um, y, zm);
        ctx.strokeStyle = "rgba(56, 232, 255, 0.35)";
        ctx.lineWidth = 3;
        ctx.beginPath();
        ctx.moveTo(pA[0], pA[1]);
        ctx.lineTo(pB[0], pB[1]);
        ctx.stroke();
      }
    }
  }

  // Draw 3D Interconnects (Vertical SoIC-X Copper Pillars + Long-Range 3D Axons + Signal Pulses!)
  if (layerMode !== "heat") {
    for (let li = 0; li < meta.links.length; li++) {
      const l = meta.links[li];
      const a = meta.blocks[l.src];
      const c = meta.blocks[l.dst];
      if (!a || !c) continue;
      const pA = proj(a.x + a.w * 0.5, a.y + a.h * 0.5, a.z);
      const pC = proj(c.x + c.w * 0.5, c.y + c.h * 0.5, c.z);

      ctx.strokeStyle = l.long
        ? "rgba(244, 114, 182, 0.45)"
        : l.vert
        ? "rgba(251, 191, 36, 0.55)"
        : "rgba(56, 232, 255, 0.28)";
      ctx.lineWidth = l.vert ? 1.5 : 1.0;
      if (l.vert && !l.long) ctx.setLineDash([3, 2]);
      ctx.beginPath();
      ctx.moveTo(pA[0], pA[1]);
      ctx.lineTo(pC[0], pC[1]);
      ctx.stroke();
      ctx.setLineDash([]);

      // Speed-of-light EM wave packet traveling along 3D wire!
      const u = (animTime * 1.25 + li * 0.13) % 1.0;
      const px = pA[0] + (pC[0] - pA[0]) * u;
      const py = pA[1] + (pC[1] - pA[1]) * u;
      ctx.fillStyle = l.long ? "#f472b6" : l.vert ? "#fde047" : "#38e8ff";
      ctx.beginPath();
      ctx.arc(px, py, l.vert ? 2.4 : 1.8, 0, Math.PI * 2);
      ctx.fill();
    }
  }

  // Top Coldplate / Two-Phase Immersion Hardware Visual
  if (meta.cooling_id === 0 || meta.cooling_id === 1) {
    drawQuad(-meta.die_w_um * 0.08, -meta.die_h_um * 0.08, meta.die_w_um * 1.16, meta.die_h_um * 1.16, nz - 0.58, "rgba(217, 119, 6, 0.22)", "#f59e0b", 1.6);
    const tp = proj(meta.die_w_um * 0.5, 0, nz - 0.58);
    ctx.fillStyle = "#fbbf24";
    ctx.font = "bold 10px monospace";
    ctx.fillText("COPPER COLDPLATE (TOP)", tp[0] - 68, tp[1] - 6);
  } else if (meta.cooling_id === 3) {
    ctx.strokeStyle = "rgba(56, 232, 255, 0.35)";
    ctx.lineWidth = 2;
    ctx.strokeRect(10, 10, cw - 20, ch - 20);
    ctx.fillStyle = "#38e8ff";
    ctx.font = "bold 10px monospace";
    ctx.fillText("TWO-PHASE DIELECTRIC IMMERSION BATH", 18, 26);
  }

  ctx.restore();
}

function renderLiveTelemetry(m, tierPeaks) {
  const peakT = m[2];
  const totP = m[6];
  const effFreq = m[7];
  const effGops = m[9];
  const gatePs = m[10];
  const lightPs = m[11] * 1.6;
  const rcPs = m[12] * 1.6;

  $("mPeakT").textContent = `${peakT.toFixed(1)} °C`;
  $("mPeakT").className = "v " + (peakT >= 100 ? "hot" : peakT >= 70 ? "warm" : "ok");
  $("mEffFreq").textContent = effFreq >= 1000 ? `${(effFreq / 1000).toFixed(2)} GHz` : `${effFreq.toFixed(0)} MHz`;
  $("mGops").textContent = `${effGops.toFixed(1)} GOPS`;
  $("mPower").textContent = `${totP.toFixed(2)} mW`;

  const totPs = Math.max(0.1, gatePs + lightPs + rcPs);
  $("barGate").style.width = `${(gatePs / totPs) * 100}%`;
  $("barLight").style.width = `${Math.max(1.5, (lightPs / totPs) * 100)}%`;
  $("barRc").style.width = `${Math.max(1.5, (rcPs / totPs) * 100)}%`;
  $("vGatePs").textContent = `${gatePs.toFixed(1)} ps`;
  $("vLightPs").textContent = `${lightPs.toFixed(3)} ps`;
  $("vRcPs").textContent = `${rcPs.toFixed(2)} ps`;

  const strip = $("tierStrip");
  strip.innerHTML = "";
  for (let z = 0; z < tierPeaks.length; z++) {
    const t = tierPeaks[z];
    const col = t >= 100 ? "#fb7185" : t >= 70 ? "#fbbf24" : "#34d399";
    const div = document.createElement("div");
    div.className = "tier-pill";
    div.innerHTML = `<span style="color:#7c93b2">Tier Z${z}</span><b style="color:${col}">${t.toFixed(1)}°C</b>`;
    strip.appendChild(div);
  }
}

function renderWaferCanvas() {
  const c = $("waferCanvas");
  const ctx = c.getContext("2d");
  const W = c.width, H = c.height, R = W * 0.45, cx = W * 0.5, cy = H * 0.5;
  ctx.fillStyle = "#050912";
  ctx.fillRect(0, 0, W, H);

  // 300mm Silicon Wafer outline + notch
  ctx.fillStyle = "#0e1a30";
  ctx.strokeStyle = "#38bdf8";
  ctx.lineWidth = 1.5;
  ctx.beginPath();
  ctx.arc(cx, cy, R, 0, Math.PI * 2);
  ctx.fill();
  ctx.stroke();

  // Draw reticle dies with deterministic Stapper clustered defects!
  const step = 14;
  const yieldFrac = meta.drc.yield_pct / 100;
  let idx = 0;
  for (let y = -R + 8; y < R - 8; y += step) {
    for (let x = -R + 8; x < R - 8; x += step) {
      if ((x + step * 0.5) ** 2 + (y + step * 0.5) ** 2 > (R - 5) ** 2) continue;
      idx++;
      // Pseudo-random clustered defect pattern
      const h = Math.abs(Math.sin(idx * 12.9898 + meta.arch_id * 78.233) * 43758.5453) % 1;
      const radialPen = Math.sqrt(x * x + y * y) / R;
      const p = h * (1.12 - radialPen * 0.25);
      let col = "#34d399"; // Gold 100% die
      if (p > yieldFrac + 0.08) col = "#fb7185"; // Scrap
      else if (p > yieldFrac * 0.88) col = "#fbbf24"; // NVIDIA-style Harvested bin!
      ctx.fillStyle = col;
      ctx.fillRect(cx + x, cy + y, step - 2, step - 2);
    }
  }
  ctx.fillStyle = "#e2ecf8";
  ctx.font = "bold 10px monospace";
  ctx.fillText("300mm WAFER MAP", 8, 14);
}

function renderDefectCanvas() {
  const c = $("defectCanvas");
  const ctx = c.getContext("2d");
  const W = c.width, H = c.height;
  ctx.fillStyle = "#050912";
  ctx.fillRect(0, 0, W, H);

  const regs = meta.defects.regimes;
  const n = regs.length;
  const bw = (W - 36) / n;
  for (let i = 0; i < n; i++) {
    const r = regs[i];
    const x = 20 + i * bw;
    const hRaw = (r.raw / 100) * (H - 34);
    const hHarv = (r.harv / 100) * (H - 34);
    ctx.fillStyle = "#34d399";
    ctx.fillRect(x, H - 18 - hRaw, bw * 0.36, hRaw);
    ctx.fillStyle = "#38e8ff";
    ctx.fillRect(x + bw * 0.4, H - 18 - hHarv, bw * 0.36, hHarv);
    ctx.fillStyle = "#7c93b2";
    ctx.font = "9px monospace";
    const lbl = r.p_pct < 0.01 ? "Fab" : `${r.p_pct < 1 ? r.p_pct : Math.round(r.p_pct)}%`;
    ctx.fillText(lbl, x + 4, H - 5);
  }
  ctx.fillStyle = "#34d399";
  ctx.font = "9px monospace";
  ctx.fillText("■ Raw Monolithic Yield", 8, 12);
  ctx.fillStyle = "#38e8ff";
  ctx.fillText(`■ Harvested Yield (${meta.defects.spare_pct}% spare)`, 155, 12);
}

function renderParetoAndBench(liveMetrics) {
  const m = liveMetrics || new Float32Array(wasm.memory.buffer, wasm.wasm_metrics_ptr(), 16);
  const fmaxGhz = m[13] / 1000;
  const opsTable = [64, 32, 6, 4, 1, 2, 20, 2, 3, 32, 24, 56, 48, 40, 48, 40];
  const opsPerCyc = opsTable[meta.arch_id] ?? 1;
  const peakGops = fmaxGhz * opsPerCyc;
  const powerW = Math.max(0.002, m[6] / 1000);
  const myArea = Math.max(1e-5, meta.footprint_mm2);
  const myRow = {
    name: `★ ${meta.name} (ACTIVE)`,
    node: meta.foundry.split("+")[0].trim(),
    t_str: `${(meta.transistors / 1e3).toFixed(1)}K`,
    area: myArea,
    ghz: fmaxGhz,
    mt_mm2: (meta.transistors / 1e6) / myArea,
    gops_mm2: peakGops / myArea,
    gops_w: peakGops / powerW,
    isSelf: true,
  };

  const rows = [myRow, ...meta.industry.map((r) => ({
    name: r.name,
    node: r.node,
    t_str: r.t_b >= 1000 ? `${(r.t_b / 1000).toFixed(1)}T` : `${r.t_b.toFixed(1)}B`,
    area: r.area,
    ghz: r.ghz,
    mt_mm2: r.mt_mm2,
    gops_mm2: r.gops_mm2,
    gops_w: r.gops_w,
    isSelf: false,
  }))];

  $("benchBody").innerHTML = rows.map((r) => `
    <tr class="${r.isSelf ? 'highlight' : ''}">
      <td>${r.name}</td>
      <td>${r.node}</td>
      <td>${r.t_str}</td>
      <td>${r.area < 0.1 ? r.area.toFixed(5) : r.area.toFixed(1)}</td>
      <td>${r.ghz.toFixed(2)} GHz</td>
      <td>${r.mt_mm2.toFixed(1)}</td>
      <td>${r.gops_mm2.toFixed(1)}</td>
      <td>${r.gops_w.toFixed(0)}</td>
    </tr>`).join("");

  // Log-Log Pareto Scatter Plot: GOPS/mm^2 (X) vs GOPS/W (Y)
  const c = $("paretoCanvas");
  const ctx = c.getContext("2d");
  const W = c.width, H = c.height;
  ctx.fillStyle = "#050912";
  ctx.fillRect(0, 0, W, H);

  const padL = 54, padB = 26, padT = 16, padR = 24;
  ctx.strokeStyle = "#1d2c46";
  ctx.strokeRect(padL, padT, W - padL - padR, H - padT - padB);
  ctx.fillStyle = "#7c93b2";
  ctx.font = "10px monospace";
  ctx.fillText("LOG10(GOPS / mm² Area Density) →", W * 0.4, H - 7);
  ctx.fillText("GOPS/W", 6, padT + 10);

  const lx = (v) => padL + ((Math.log10(Math.max(1, v)) - 0) / 6.5) * (W - padL - padR);
  const ly = (v) => H - padB - ((Math.log10(Math.max(1, v)) - 0) / 5.5) * (H - padT - padB);

  for (const r of rows) {
    const x = Math.max(padL + 6, Math.min(W - padR - 6, lx(r.gops_mm2)));
    const y = Math.max(padT + 8, Math.min(H - padB - 6, ly(r.gops_w)));
    ctx.fillStyle = r.isSelf ? "#38e8ff" : "#fbbf24";
    ctx.beginPath();
    ctx.arc(x, y, r.isSelf ? 6 : 4.5, 0, Math.PI * 2);
    ctx.fill();
    ctx.fillStyle = r.isSelf ? "#38e8ff" : "#cbd5e1";
    ctx.font = r.isSelf ? "bold 10px monospace" : "9.5px monospace";
    ctx.fillText(r.name.replace("★ ", "").split(" (")[0], x + 8, y + 3);
  }
}

boot().catch((err) => {
  console.error(err);
  $("bTransistors").textContent = "WASM error: " + err.message;
});
