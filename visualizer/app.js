// Zero-dependency browser driver for `silicon_wasm.wasm` (compiled on ops-1 from pure Rust!).

const BTN_LEFT = 1 << 0;
const BTN_RIGHT = 1 << 1;
const BTN_RESET = 1 << 2;
const BTN_AI_AUTO = 1 << 3;

const BLOCK_COLORS = [
  "#38bdf8", "#34d399", "#a78bfa", "#fb923c",
  "#f472b6", "#facc15", "#2dd4bf", "#818cf8",
  "#fb7185", "#4ade80", "#60a5fa", "#e879f9"
];

let wasm = null;
let meta = null;
let viewMode = "hybrid"; // "hybrid" | "thermal" | "floorplan"
let paused = false;
let autoPilot = true;
let keyMask = 0;
let cyclesPerFrame = 140;
let hoverPos = null;
let animTime = 0;

// Sparkline history (last 120 frames)
const tempHist = [];
const powerHist = [];
const MAX_HIST = 140;

const $ = (id) => document.getElementById(id);

async function boot() {
  const resp = await fetch("silicon_wasm.wasm?v=" + Date.now());
  const bytes = await resp.arrayBuffer();
  const { instance } = await WebAssembly.instantiate(bytes, {});
  wasm = instance.exports;
  wasm.wasm_init();
  refreshMeta();
  setupUI();
  buildRamGrid();
  requestAnimationFrame(tick);
}

function refreshMeta() {
  const ptr = wasm.wasm_meta_json_ptr();
  const len = wasm.wasm_meta_json_len();
  const slice = new Uint8Array(wasm.memory.buffer, ptr, len);
  meta = JSON.parse(new TextDecoder().decode(slice));

  $("bTransistors").textContent = `${meta.transistors.toLocaleString()} T (${meta.pmos}P / ${meta.nmos}N)`;
  $("bErc").textContent = meta.erc_pass ? `ERC: PASS (${meta.cccs} CCCs)` : "ERC: FAIL";
  $("bNode").textContent = meta.node;
  $("vDieDims").textContent = `${meta.die_w_um.toFixed(1)} × ${meta.die_h_um.toFixed(1)} µm (${meta.area_um2.toFixed(0)} µm²)`;
  $("vLightSpeed").textContent = `c_Si = ${meta.lightspeed_um_ps.toFixed(1)} µm/ps`;
  $("vLongWire").textContent = `${meta.longest_wire_um.toFixed(1)} µm`;
  $("vHorizon").textContent = `${meta.lightspeed_horizon_1ghz_mm.toFixed(1)} mm`;

  // Populate ROM disassembly view
  const romEl = $("romView");
  romEl.innerHTML = "";
  meta.rom.forEach((line, idx) => {
    const div = document.createElement("div");
    div.className = "rom-line";
    div.id = "rom_" + idx;
    div.textContent = line;
    romEl.appendChild(div);
  });
}

function buildRamGrid() {
  const g = $("ramGrid");
  g.innerHTML = "";
  for (let i = 0; i < 16; i++) {
    const c = document.createElement("div");
    c.className = "ram-cell" + (i < 8 ? " fb" : "");
    c.innerHTML = `<div class="ra">M${i.toString(16).toUpperCase()}</div><div class="rv" id="ram_${i}">00</div>`;
    g.appendChild(c);
  }
}

function syncButtons() {
  let mask = keyMask;
  if (autoPilot && (keyMask & (BTN_LEFT | BTN_RIGHT)) === 0) {
    mask |= BTN_AI_AUTO;
  }
  wasm.wasm_set_buttons(mask);
}

function setupUI() {
  // Program tabs
  const progNames = ["SILICON PONG", "FIBONACCI", "FACTORIAL (MUL)", "COLLATZ(19)"];
  document.querySelectorAll("#progBtns button").forEach((btn) => {
    btn.onclick = () => {
      document.querySelectorAll("#progBtns button").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      const pid = Number(btn.dataset.prog);
      $("progTag").textContent = progNames[pid];
      wasm.wasm_load_program(pid);
      if (pid === 0) {
        cyclesPerFrame = 140;
        $("sSpeed").value = 140;
        $("vSpeed").textContent = "140 cyc/f";
      } else {
        cyclesPerFrame = 4;
        $("sSpeed").value = 4;
        $("vSpeed").textContent = "4 cyc/f";
      }
      refreshMeta();
      syncButtons();
    };
  });

  // View mode buttons
  document.querySelectorAll("[data-view]").forEach((btn) => {
    btn.onclick = () => {
      document.querySelectorAll("[data-view]").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      viewMode = btn.dataset.view;
    };
  });

  // Process node buttons
  document.querySelectorAll("#nodeBtns button").forEach((btn) => {
    btn.onclick = () => {
      document.querySelectorAll("#nodeBtns button").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      wasm.wasm_set_process_node(Number(btn.dataset.node));
      refreshMeta();
    };
  });

  // Cooling buttons
  const coolNames = ["Passive Heatsink", "Active Air Fan", "Liquid Microchannel", "Cryogenic LN2 (-196°C)"];
  document.querySelectorAll("#coolBtns button").forEach((btn) => {
    btn.onclick = () => {
      document.querySelectorAll("#coolBtns button").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      const cid = Number(btn.dataset.cool);
      $("vCoolName").textContent = coolNames[cid];
      wasm.wasm_set_cooling(cid);
    };
  });

  // Sliders
  $("sSpeed").oninput = (e) => {
    cyclesPerFrame = Number(e.target.value);
    $("vSpeed").textContent = `${cyclesPerFrame} cyc/f`;
  };
  $("sScale").oninput = (e) => {
    const v = Number(e.target.value);
    $("vScale").textContent = `${v.toFixed(1)}×`;
    wasm.wasm_set_routing_scale(v);
    refreshMeta();
  };
  $("sFreq").oninput = (e) => {
    const v = Number(e.target.value);
    $("vFreq").textContent = v >= 1000 ? `${(v / 1000).toFixed(2)} GHz` : `${v} MHz`;
    wasm.wasm_set_target_freq_mhz(v);
  };
  $("sAmb").oninput = (e) => {
    const v = Number(e.target.value);
    $("vAmb").textContent = `${v} °C`;
    wasm.wasm_set_ambient_c(v);
  };

  // Pause / Step / Reset / Auto-pilot
  $("btnPause").onclick = () => {
    paused = !paused;
    $("btnPause").textContent = paused ? "Paused" : "Running";
    $("btnPause").classList.toggle("active", !paused);
  };
  $("btnStep").onclick = () => {
    paused = true;
    $("btnPause").textContent = "Paused";
    $("btnPause").classList.remove("active");
    syncButtons();
    wasm.wasm_step_frame(1, 0.016);
  };
  $("btnReset").onclick = () => {
    wasm.wasm_reset();
    tempHist.length = 0;
    powerHist.length = 0;
  };
  $("btnAuto").onclick = () => {
    autoPilot = !autoPilot;
    $("btnAuto").textContent = autoPilot ? "AI Auto-Pilot: ON" : "AI Auto-Pilot: OFF";
    $("btnAuto").classList.toggle("active", autoPilot);
    syncButtons();
  };

  // On-screen directional buttons
  const bindHold = (el, bit) => {
    const down = () => {
      autoPilot = false;
      $("btnAuto").textContent = "AI Auto-Pilot: OFF";
      $("btnAuto").classList.remove("active");
      keyMask |= bit;
      el.classList.add("active");
      syncButtons();
    };
    const up = () => {
      keyMask &= ~bit;
      el.classList.remove("active");
      syncButtons();
    };
    el.addEventListener("pointerdown", down);
    window.addEventListener("pointerup", up);
  };
  bindHold($("btnLeft"), BTN_LEFT);
  bindHold($("btnRight"), BTN_RIGHT);

  // Keyboard controls (ArrowLeft / ArrowRight / A / D / R)
  window.addEventListener("keydown", (e) => {
    if (e.key === "ArrowLeft" || e.key === "a" || e.key === "A") {
      autoPilot = false;
      $("btnAuto").textContent = "AI Auto-Pilot: OFF";
      $("btnAuto").classList.remove("active");
      keyMask |= BTN_LEFT;
      $("btnLeft").classList.add("active");
      syncButtons();
    } else if (e.key === "ArrowRight" || e.key === "d" || e.key === "D") {
      autoPilot = false;
      $("btnAuto").textContent = "AI Auto-Pilot: OFF";
      $("btnAuto").classList.remove("active");
      keyMask |= BTN_RIGHT;
      $("btnRight").classList.add("active");
      syncButtons();
    } else if (e.key === "r" || e.key === "R") {
      wasm.wasm_reset();
    }
  });
  window.addEventListener("keyup", (e) => {
    if (e.key === "ArrowLeft" || e.key === "a" || e.key === "A") {
      keyMask &= ~BTN_LEFT;
      $("btnLeft").classList.remove("active");
      syncButtons();
    } else if (e.key === "ArrowRight" || e.key === "d" || e.key === "D") {
      keyMask &= ~BTN_RIGHT;
      $("btnRight").classList.remove("active");
      syncButtons();
    }
  });

  // Die hover tooltip
  const dieCanvas = $("dieCanvas");
  dieCanvas.addEventListener("mousemove", (e) => {
    const rect = dieCanvas.getBoundingClientRect();
    hoverPos = { x: e.clientX - rect.left, y: e.clientY - rect.top };
  });
  dieCanvas.addEventListener("mouseleave", () => {
    hoverPos = null;
    $("dieTooltip").style.display = "none";
  });
}

let lastTs = 0;
function tick(ts) {
  const dt = lastTs ? Math.min(0.05, (ts - lastTs) / 1000) : 0.016;
  lastTs = ts;
  animTime += dt;

  if (!paused) {
    syncButtons();
    wasm.wasm_step_frame(cyclesPerFrame, dt);
  }

  // Read live zero-copy views from WASM linear memory
  const mem = wasm.memory.buffer;
  const ram = new Uint8Array(mem, wasm.wasm_ram_ptr(), 16);
  const regs = new Uint8Array(mem, wasm.wasm_regs_ptr(), 8);
  const metrics = new Float32Array(mem, wasm.wasm_metrics_ptr(), 16);
  const tw = wasm.wasm_thermal_w();
  const th = wasm.wasm_thermal_h();
  const thermal = new Float32Array(mem, wasm.wasm_thermal_ptr(), tw * th);
  const act = new Float32Array(mem, wasm.wasm_block_activity_ptr(), wasm.wasm_block_count());

  renderGame(ram);
  renderDie(thermal, tw, th, act);
  renderTelemetry(regs, ram, metrics);
  renderChart(metrics);

  requestAnimationFrame(tick);
}

function renderGame(ram) {
  const canvas = $("gameCanvas");
  const ctx = canvas.getContext("2d");
  const W = canvas.width;
  const H = canvas.height;
  ctx.fillStyle = "#040810";
  ctx.fillRect(0, 0, W, H);

  const cell = W / 8;
  const isPong = meta.program_id === 0;

  for (let y = 0; y < 8; y++) {
    const rowByte = ram[y];
    for (let x = 0; x < 8; x++) {
      const on = ((rowByte >> x) & 1) !== 0;
      const px = x * cell;
      const py = y * cell;

      // Subtle dark LED bezel
      ctx.fillStyle = "#0c1424";
      ctx.fillRect(px + 3, py + 3, cell - 6, cell - 6);

      if (on) {
        let color = "#38f29e";
        let glow = "rgba(56, 242, 158, 0.7)";
        if (isPong) {
          if (y === 7) {
            color = "#38e8ff";
            glow = "rgba(56, 232, 255, 0.85)";
          } else {
            color = "#ffb84d";
            glow = "rgba(255, 184, 77, 0.95)";
          }
        }
        ctx.save();
        ctx.shadowColor = glow;
        ctx.shadowBlur = 14;
        ctx.fillStyle = color;
        ctx.fillRect(px + 5, py + 5, cell - 10, cell - 10);
        ctx.restore();
      }
    }
  }

  // Update score & ball readout
  if (isPong) {
    $("gScore").textContent = ram[13];
    $("gHigh").textContent = ram[15];
    $("gBall").textContent = `${ram[8]},${ram[9]}`;
  } else {
    $("gScore").textContent = ram[13];
    $("gHigh").textContent = ram[15];
    $("gBall").textContent = "MEM";
  }
}

function tempToRgba(t, tMin, tMax, alpha) {
  const u = Math.max(0, Math.min(1, (t - tMin) / Math.max(1, tMax - tMin)));
  // Cryo cyan -> deep blue -> purple -> red -> orange -> white-hot yellow
  const stops = [
    [0.0, [0, 212, 255]],
    [0.22, [29, 78, 216]],
    [0.45, [109, 40, 217]],
    [0.70, [220, 38, 38]],
    [0.86, [245, 158, 11]],
    [1.0, [254, 240, 138]],
  ];
  let lo = stops[0], hi = stops[stops.length - 1];
  for (let i = 0; i < stops.length - 1; i++) {
    if (u >= stops[i][0] && u <= stops[i + 1][0]) {
      lo = stops[i];
      hi = stops[i + 1];
      break;
    }
  }
  const f = (u - lo[0]) / Math.max(1e-6, hi[0] - lo[0]);
  const r = Math.round(lo[1][0] + (hi[1][0] - lo[1][0]) * f);
  const g = Math.round(lo[1][1] + (hi[1][1] - lo[1][1]) * f);
  const b = Math.round(lo[1][2] + (hi[1][2] - lo[1][2]) * f);
  return `rgba(${r},${g},${b},${alpha})`;
}

function renderDie(thermal, tw, th, act) {
  const canvas = $("dieCanvas");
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

  ctx.fillStyle = "#050912";
  ctx.fillRect(0, 0, cw, ch);

  const pad = 28;
  const availW = cw - pad * 2;
  const availH = ch - pad * 2;
  const scale = Math.min(availW / meta.die_w_um, availH / meta.die_h_um);
  const ox = (cw - meta.die_w_um * scale) * 0.5;
  const oy = (ch - meta.die_h_um * scale) * 0.5;
  const diePxW = meta.die_w_um * scale;
  const diePxH = meta.die_h_um * scale;

  // Silicon substrate frame + micrometer rulers
  ctx.strokeStyle = "#263b5c";
  ctx.lineWidth = 1.5;
  ctx.strokeRect(ox - 2, oy - 2, diePxW + 4, diePxH + 4);
  ctx.fillStyle = "#6c84a6";
  ctx.font = "10px monospace";
  ctx.fillText(`0 µm`, ox, oy - 8);
  ctx.fillText(`${meta.die_w_um.toFixed(1)} µm`, ox + diePxW - 48, oy - 8);
  ctx.fillText(`${meta.die_h_um.toFixed(1)} µm`, ox, oy + diePxH + 14);

  // Determine dynamic color range (supports Cryo LN2 down to -196C AND hot thermal runs!)
  let minT = Infinity, maxT = -Infinity;
  for (let i = 0; i < thermal.length; i++) {
    if (thermal[i] < minT) minT = thermal[i];
    if (thermal[i] > maxT) maxT = thermal[i];
  }
  const scaleMin = Math.min(0, Math.floor(minT / 20) * 20);
  const scaleMax = Math.max(115, Math.ceil(maxT / 10) * 10);
  $("heatMin").textContent = `${scaleMin}°C`;
  $("heatMax").textContent = `${scaleMax}°C`;

  // 1. Draw 2D Thermal Field (underlay in hybrid/thermal modes)
  if (viewMode === "thermal" || viewMode === "hybrid") {
    const cellW = diePxW / tw;
    const cellH = diePxH / th;
    const alpha = viewMode === "thermal" ? 0.92 : 0.48;
    for (let gy = 0; gy < th; gy++) {
      for (let gx = 0; gx < tw; gx++) {
        const t = thermal[gy * tw + gx];
        ctx.fillStyle = tempToRgba(t, scaleMin, scaleMax, alpha);
        ctx.fillRect(ox + gx * cellW, oy + gy * cellH, cellW + 0.7, cellH + 0.7);
      }
    }
  }

  // 2. Draw Physical Floorplan Blocks
  let hoveredBlock = null;
  for (let i = 0; i < meta.blocks.length; i++) {
    const b = meta.blocks[i];
    const bx = ox + b.x * scale;
    const by = oy + b.y * scale;
    const bw = b.w * scale;
    const bh = b.h * scale;
    const col = BLOCK_COLORS[i % BLOCK_COLORS.length];
    const activity = act[i] || 0;

    if (hoverPos && hoverPos.x >= bx && hoverPos.x <= bx + bw && hoverPos.y >= by && hoverPos.y <= by + bh) {
      hoveredBlock = { b, bx, by, bw, bh, activity, i };
    }

    if (viewMode === "floorplan") {
      ctx.fillStyle = `rgba(14, 24, 42, 0.88)`;
      ctx.fillRect(bx, by, bw, bh);
    } else if (viewMode === "hybrid") {
      ctx.fillStyle = `rgba(8, 14, 26, ${0.42 - activity * 0.18})`;
      ctx.fillRect(bx, by, bw, bh);
    }

    // Glowing active silicon border
    ctx.strokeStyle = col;
    ctx.lineWidth = hoveredBlock && hoveredBlock.i === i ? 2.5 : (1.1 + activity * 1.4);
    ctx.strokeRect(bx, by, bw, bh);

    // Block label if large enough
    if (bw > 44 && bh > 22) {
      ctx.fillStyle = "#f1f5f9";
      ctx.font = "bold 10px monospace";
      const label = b.name.length > 16 ? b.name.slice(0, 15) + "…" : b.name;
      ctx.fillText(label, bx + 5, by + 13);
      if (bh > 34) {
        ctx.fillStyle = "#a5b8d4";
        ctx.font = "9px monospace";
        ctx.fillText(`${b.pmos + b.nmos}T`, bx + 5, by + 25);
      }
    }
  }

  // 3. Draw Manhattan Interconnect Links + Animated Speed-of-Light EM Wave Packets!
  if (viewMode !== "thermal") {
    const topLinks = meta.links.slice(0, 18);
    for (let li = 0; li < topLinks.length; li++) {
      const l = topLinks[li];
      const a = meta.blocks[l.src];
      const c = meta.blocks[l.dst];
      if (!a || !c) continue;
      const ax = ox + (a.x + a.w * 0.5) * scale;
      const ay = oy + (a.y + a.h * 0.5) * scale;
      const cx = ox + (c.x + c.w * 0.5) * scale;
      const cy = oy + (c.y + c.h * 0.5) * scale;
      const mx = cx;
      const my = ay;

      const wireActivity = Math.max(act[l.src] || 0, act[l.dst] || 0);
      ctx.strokeStyle = `rgba(56, 232, 255, ${0.14 + Math.min(0.45, l.wires * 0.025) + wireActivity * 0.25})`;
      ctx.lineWidth = Math.min(3.0, 0.8 + Math.log2(l.wires + 1) * 0.55);
      ctx.beginPath();
      ctx.moveTo(ax, ay);
      ctx.lineTo(mx, my);
      ctx.lineTo(cx, cy);
      ctx.stroke();

      // Animated EM photon/signal pulse traveling along the Manhattan wire!
      const speed = 1.4 / Math.max(0.3, Math.sqrt(l.len_um / 25));
      const u = (animTime * speed + li * 0.17) % 1.0;
      const seg1 = Math.abs(mx - ax);
      const seg2 = Math.abs(cy - my);
      const tot = Math.max(1e-3, seg1 + seg2);
      const dist = u * tot;
      let px, py;
      if (dist <= seg1) {
        const f = dist / Math.max(1e-3, seg1);
        px = ax + (mx - ax) * f;
        py = ay;
      } else {
        const f = (dist - seg1) / Math.max(1e-3, seg2);
        px = mx;
        py = my + (cy - my) * f;
      }
      ctx.fillStyle = wireActivity > 0.12 ? "#fde047" : "#38e8ff";
      ctx.beginPath();
      ctx.arc(px, py, 2.2 + wireActivity * 1.4, 0, Math.PI * 2);
      ctx.fill();
    }
  }

  // 4. Hotspot crosshair indicator
  let hotIdx = 0;
  for (let i = 1; i < thermal.length; i++) {
    if (thermal[i] > thermal[hotIdx]) hotIdx = i;
  }
  const hx = ox + ((hotIdx % tw) + 0.5) / tw * diePxW;
  const hy = oy + (Math.floor(hotIdx / tw) + 0.5) / th * diePxH;
  ctx.strokeStyle = "rgba(255, 255, 255, 0.85)";
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.arc(hx, hy, 5, 0, Math.PI * 2);
  ctx.stroke();

  // Hover tooltip
  const tip = $("dieTooltip");
  if (hoveredBlock) {
    const { b, activity } = hoveredBlock;
    const gx = Math.min(tw - 1, Math.max(0, Math.floor(((b.x + b.w * 0.5) / meta.die_w_um) * tw)));
    const gy = Math.min(th - 1, Math.max(0, Math.floor(((b.y + b.h * 0.5) / meta.die_h_um) * th)));
    const locT = thermal[gy * tw + gx];
    tip.textContent =
      `Module : ${b.name}\n` +
      `MOSFETs: ${b.pmos + b.nmos} (${b.pmos}P / ${b.nmos}N)\n` +
      `Area   : ${b.area.toFixed(1)} µm²\n` +
      `Switch : ${(activity * 100).toFixed(1)}% active\n` +
      `Temp   : ${locT.toFixed(1)} °C`;
    tip.style.display = "block";
    tip.style.left = Math.min(cw - 190, hoverPos.x + 14) + "px";
    tip.style.top = Math.max(8, hoverPos.y - 10) + "px";
  } else {
    tip.style.display = "none";
  }

  ctx.restore();
}

let lastPcEl = null;
function renderTelemetry(regs, ram, m) {
  const [r0, r1, r2, r3, pc, halted, flags] = regs;
  $("rPC").textContent = pc.toString().padStart(2, "0") + (halted ? " HLT" : "");
  $("r0").textContent = r0.toString(16).toUpperCase().padStart(2, "0") + ` (${r0})`;
  $("r1").textContent = r1.toString(16).toUpperCase().padStart(2, "0") + ` (${r1})`;
  $("r23").textContent = `${r2.toString(16).toUpperCase().padStart(2, "0")} / ${r3.toString(16).toUpperCase().padStart(2, "0")}`;
  $("vFlags").textContent = `Z:${flags & 1} C:${(flags >> 1) & 1} N:${(flags >> 2) & 1} V:${(flags >> 3) & 1}`;

  // Highlight active ROM line
  if (lastPcEl) lastPcEl.classList.remove("cur");
  const curEl = $("rom_" + pc);
  if (curEl) {
    curEl.classList.add("cur");
    lastPcEl = curEl;
  }

  // Update 16-byte RAM hex grid
  for (let i = 0; i < 16; i++) {
    const el = $("ram_" + i);
    if (el) el.textContent = ram[i].toString(16).toUpperCase().padStart(2, "0");
  }

  const peakT = m[2];
  const dynP = m[4];
  const leakP = m[5];
  const totP = m[6];
  const effFreq = m[7];
  const throttled = m[8] > 0.5;
  const peakPd = m[9];
  const gatePs = m[10];
  const lightPs = m[11] * 2.5;
  const rcPs = m[12] * 2.5;
  const fmax = m[13];
  const totTogglesM = m[1];

  $("bFmax").textContent = fmax >= 1000 ? `Fmax: ${(fmax / 1000).toFixed(2)} GHz` : `Fmax: ${fmax.toFixed(0)} MHz`;
  $("bThrottle").classList.toggle("hidden", !throttled);

  const elT = $("mPeakT");
  elT.textContent = `${peakT.toFixed(1)} °C`;
  elT.className = "v " + (peakT >= 95 ? "hot" : peakT >= 65 ? "warm" : peakT < 10 ? "cool" : "ok");

  $("mEffFreq").textContent = effFreq >= 1000 ? `${(effFreq / 1000).toFixed(2)} GHz` : `${effFreq.toFixed(0)} MHz`;
  // Realizable sustained performance: bounded by BOTH silicon Fmax (gate+lightspeed+RC) AND thermal throttle!
  const sustainedMhz = Math.min(effFreq, fmax);
  $("mMips").textContent = sustainedMhz >= 1000 ? `${(sustainedMhz / 1000).toFixed(2)} GIPS` : `${sustainedMhz.toFixed(0)} MIPS`;
  const gopsPerW = totP > 0.001 ? sustainedMhz / totP : 0; // MIPS / mW == GOPS / W!
  $("mEff").textContent = `${gopsPerW.toFixed(0)} GOPS/W`;
  $("mDynP").textContent = `${dynP.toFixed(2)} mW`;
  $("mLeakP").textContent = `${leakP.toFixed(3)} mW`;
  $("mPd").textContent = `${peakPd.toFixed(1)} W/cm²`;
  $("mToggles").textContent = `${totTogglesM.toFixed(2)} M`;

  // Timing stacked bar (Gate vs Lightspeed EM vs Elmore RC)
  const totPs = Math.max(0.1, gatePs + lightPs + rcPs);
  $("barGate").style.width = `${(gatePs / totPs) * 100}%`;
  $("barLight").style.width = `${Math.max(1.5, (lightPs / totPs) * 100)}%`;
  $("barRc").style.width = `${Math.max(1.5, (rcPs / totPs) * 100)}%`;
  $("vGatePs").textContent = `${gatePs.toFixed(1)} ps`;
  $("vLightPs").textContent = `${lightPs.toFixed(3)} ps`;
  $("vRcPs").textContent = `${rcPs.toFixed(2)} ps`;

  if (!paused) {
    tempHist.push(peakT);
    powerHist.push(totP);
    if (tempHist.length > MAX_HIST) {
      tempHist.shift();
      powerHist.shift();
    }
  }
}

function renderChart(m) {
  const c = $("chartCanvas");
  const ctx = c.getContext("2d");
  const W = c.width;
  const H = c.height;
  ctx.fillStyle = "#060a12";
  ctx.fillRect(0, 0, W, H);

  if (tempHist.length < 2) return;

  const minT = Math.min(-10, ...tempHist) - 5;
  const maxT = Math.max(120, ...tempHist) + 5;
  const yOfT = (t) => H - 10 - ((t - minT) / Math.max(1, maxT - minT)) * (H - 22);

  // Red Tj_max = 105C throttle threshold line
  const yThr = yOfT(105);
  ctx.strokeStyle = "rgba(255, 77, 109, 0.55)";
  ctx.setLineDash([4, 3]);
  ctx.beginPath();
  ctx.moveTo(0, yThr);
  ctx.lineTo(W, yThr);
  ctx.stroke();
  ctx.setLineDash([]);
  ctx.fillStyle = "rgba(255, 77, 109, 0.85)";
  ctx.font = "9px monospace";
  ctx.fillText("Tj_max 105°C", 4, Math.max(10, yThr - 3));

  // Peak Temp curve
  ctx.strokeStyle = "#ffb84d";
  ctx.lineWidth = 2;
  ctx.beginPath();
  for (let i = 0; i < tempHist.length; i++) {
    const x = (i / (MAX_HIST - 1)) * W;
    const y = yOfT(tempHist[i]);
    if (i === 0) ctx.moveTo(x, y);
    else ctx.lineTo(x, y);
  }
  ctx.stroke();

  // Power curve (scaled to bottom half)
  const maxP = Math.max(1, ...powerHist) * 1.15;
  ctx.strokeStyle = "#38e8ff";
  ctx.lineWidth = 1.4;
  ctx.beginPath();
  for (let i = 0; i < powerHist.length; i++) {
    const x = (i / (MAX_HIST - 1)) * W;
    const y = H - 8 - (powerHist[i] / maxP) * (H * 0.45);
    if (i === 0) ctx.moveTo(x, y);
    else ctx.lineTo(x, y);
  }
  ctx.stroke();

  ctx.fillStyle = "#ffb84d";
  ctx.fillText(`Tj ${m[2].toFixed(1)}°C`, W - 78, 12);
  ctx.fillStyle = "#38e8ff";
  ctx.fillText(`P ${m[6].toFixed(1)}mW`, W - 78, 24);
}

boot().catch((err) => {
  console.error(err);
  $("bTransistors").textContent = "WASM load error: " + err.message;
});
