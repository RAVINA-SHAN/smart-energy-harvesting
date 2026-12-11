/* Smart Flooring — Mall Intelligence System (Web Edition Logic) */
(function () {
  "use strict";

  const STORAGE_SEC_KEY = "sf_web_section_rows_v1";
  const STORAGE_MALL_KEY = "sf_web_mall_rows_v1";

  const PAGE_META = {
    mall_floor: {
      title: "Mall Floor Intelligence",
      sub: "Architectural digital twin, real-time zone occupancy status, and tile-level energy telemetry.",
    },
    section_crowd: {
      title: "Section-wise Crowd Monitoring",
      sub: "Dual-section IR footfall tracking, peak activity windows, and comparative traffic analysis.",
    },
    piezo_energy: {
      title: "Piezoelectric Energy Monitoring",
      sub: "Voltage conditioning, capacitor storage (E = ½CV²), power transfer, and zone energy yields.",
    },
    mall_emergency: {
      title: "Mall Emergency Monitoring",
      sub: "Facility-wide high-density crowd threshold monitoring and real-time zone surge indicators.",
    },
  };

  const CROWD_COLORS = {
    LOW: { hex: "#26745A", fill: "rgba(38, 116, 90, 0.14)", bg: "#E9F3EE", text: "#1E5C47" },
    MODERATE: { hex: "#D99A35", fill: "rgba(217, 154, 53, 0.18)", bg: "#FBF4E6", text: "#8C6118" },
    HIGH: { hex: "#C64B45", fill: "rgba(198, 75, 69, 0.18)", bg: "#FAEDED", text: "#93312C" },
    "NO DATA": { hex: "#77847D", fill: "rgba(119, 132, 125, 0.10)", bg: "#EEF1EE", text: "#526059" },
  };

  const MALL_ZONES = [
    { zone_id: "main_entrance", name: "Main Entrance", short_code: "ENT", x0: 2, y0: 4, x1: 22, y1: 32, tile_rows: 4, tile_cols: 2, node_id: "NODE-ENT-01", weight: 1.15, desc: "North-west lobby vestibule and security threshold." },
    { zone_id: "shopping_zone_a", name: "Shopping Zone A", short_code: "SHP-A", x0: 25, y0: 20, x1: 55, y1: 34, tile_rows: 2, tile_cols: 5, node_id: "ESP32-SEC-A", weight: 0.95, desc: "Upper retail promenade (maps to Hardware Section A)." },
    { zone_id: "shopping_zone_b", name: "Shopping Zone B", short_code: "SHP-B", x0: 25, y0: 2, x1: 55, y1: 16, tile_rows: 2, tile_cols: 5, node_id: "ESP32-SEC-B", weight: 0.85, desc: "Lower retail promenade (maps to Hardware Section B)." },
    { zone_id: "food_court", name: "Food Court", short_code: "FOOD", x0: 58, y0: 17, x1: 82, y1: 34, tile_rows: 3, tile_cols: 4, node_id: "NODE-FOOD-04", weight: 1.35, desc: "Central dining atrium with high-density tile array." },
    { zone_id: "escalator_area", name: "Escalator Area", short_code: "ESC", x0: 58, y0: 2, x1: 82, y1: 14, tile_rows: 2, tile_cols: 3, node_id: "NODE-ESC-05", weight: 1.10, desc: "Vertical transit landing connecting Ground & Level 1." },
    { zone_id: "exit_area", name: "Exit Area", short_code: "EXIT", x0: 85, y0: 4, x1: 98, y1: 32, tile_rows: 4, tile_cols: 2, node_id: "NODE-EXIT-06", weight: 0.75, desc: "East concourse egress doors and parking corridor." },
  ];

  const ZONE_BY_ID = Object.fromEntries(MALL_ZONES.map((z) => [z.zone_id, z]));
  const SCENARIOS = {
    "Mixed Realistic": { probA: 0.35, probB: 0.32, maxBurst: 2, bias: 0.55 },
    "Low Traffic": { probA: 0.14, probB: 0.12, maxBurst: 1, bias: 0.25 },
    "Moderate Rush": { probA: 0.55, probB: 0.52, maxBurst: 2, bias: 0.80 },
    "High Density / Surge": { probA: 0.85, probB: 0.80, maxBurst: 3, bias: 1.15 },
  };

  const state = {
    activePage: "mall_floor",
    selectedZoneId: "main_entrance",
    dataMode: "SIMULATION",
    simScenario: "Mixed Realistic",
    simRunning: true,
    autoRefresh: true,
    refreshSec: 2,
    capValue: 4700,
    capUnit: "uF",
    maxCapV: 5.5,
    threshold: 22,
    packetMode: "increment",
    baudRate: 115200,
    sectionRows: [],
    mallRows: [],
    lastHwCounters: { a: null, b: null },
    serial: {
      port: null,
      reader: null,
      connected: false,
      packets: 0,
      errors: 0,
      statusText: "Disconnected — connect via Chrome/Edge over HTTPS or localhost.",
    },
    timerId: null,
  };

  const pad2 = (n) => String(n).padStart(2, "0");
  function formatTs(d) {
    const dt = d instanceof Date ? d : new Date(d);
    return `${dt.getFullYear()}-${pad2(dt.getMonth() + 1)}-${pad2(dt.getDate())} ${pad2(dt.getHours())}:${pad2(dt.getMinutes())}:${pad2(dt.getSeconds())}`;
  }
  function formatTimeOnly(tsStr) {
    return String(tsStr).slice(11, 19) || tsStr;
  }
  function getCapacitanceFarads() {
    const mult = state.capUnit === "F" ? 1 : state.capUnit === "mF" ? 1e-3 : 1e-6;
    return Math.max(0, Number(state.capValue) || 0) * mult;
  }
  function calcEnergyJ(capF, v) {
    const vc = Math.max(0, Number(v) || 0);
    return 0.5 * capF * vc * vc;
  }
  function formatEnergyAuto(j) {
    const e = Math.max(0, j);
    if (e >= 1) return { val: e, unit: "J" };
    if (e >= 1e-3) return { val: e * 1e3, unit: "mJ" };
    return { val: e * 1e6, unit: "µJ" };
  }
  function totalTiles(z) {
    return z.tile_rows * z.tile_cols;
  }
  function tileCoords(z) {
    const padX = 1.2, padY = 1.4;
    const uw = Math.max(1, (z.x1 - z.x0) - 2 * padX);
    const uh = Math.max(1, (z.y1 - z.y0) - 2 * padY);
    const cw = uw / z.tile_cols, ch = uh / z.tile_rows;
    const gx = cw * 0.14, gy = ch * 0.14;
    const out = [];
    let idx = 1;
    for (let r = 0; r < z.tile_rows; r++) {
      for (let c = 0; c < z.tile_cols; c++) {
        out.push({
          tile_num: idx,
          tile_id: `${z.short_code}-T${pad2(idx)}`,
          x0: z.x0 + padX + c * cw + gx / 2,
          y0: z.y0 + padY + r * ch + gy / 2,
          x1: z.x0 + padX + (c + 1) * cw - gx / 2,
          y1: z.y0 + padY + (r + 1) * ch - gy / 2,
        });
        idx++;
      }
    }
    return out;
  }

  function classifyRate(ratePerMin) {
    if (ratePerMin >= state.threshold) return "HIGH";
    if (ratePerMin >= state.threshold * 0.55) return "MODERATE";
    return "LOW";
  }

  function seedInitialData() {
    const now = Date.now();
    const capF = getCapacitanceFarads();
    const secRows = [];
    let cumA = 0, cumB = 0, capV = 0.8;
    for (let i = 0; i < 60; i++) {
      const ts = formatTs(new Date(now - (60 - i) * 15000));
      const wave = i >= 30 && i <= 46 ? 0.72 : 0.3;
      const sA = Math.random() < wave ? Math.floor(Math.random() * 2) + 1 : 0;
      const sB = Math.random() < wave * 0.9 ? Math.floor(Math.random() * 2) + 1 : 0;
      cumA += sA;
      cumB += sB;
      const steps = sA + sB;
      const genV = steps > 0 ? +(Math.min(6.8, 1.9 + steps * 0.95 + Math.random() * 0.4)).toFixed(3) : +(0.04 + Math.random() * 0.14).toFixed(3);
      const rectV = +(Math.max(0, genV - (steps > 0 ? 0.38 : 0.05))).toFixed(3);
      capV = steps > 0 ? +(Math.min(5.2, capV + Math.max(0, rectV - capV) * 0.22)).toFixed(3) : +(Math.max(0.1, capV * 0.992)).toFixed(3);
      secRows.push({
        timestamp: ts, section_a: sA, section_b: sB,
        cumulative_a: cumA, cumulative_b: cumB, total_footfall: cumA + cumB,
        voltage: genV, rectified_voltage: rectV, capacitor_voltage: capV,
        stored_energy_j: +calcEnergyJ(capF, capV).toFixed(8), source: "SIMULATED",
      });
    }

    const mallRows = [];
    const cumZ = {}, capZ = {}, prevEZ = {};
    MALL_ZONES.forEach((z) => {
      cumZ[z.zone_id] = 0;
      capZ[z.zone_id] = 0.7 + Math.random() * 0.6;
      prevEZ[z.zone_id] = calcEnergyJ(capF, capZ[z.zone_id]);
    });
    for (let i = 0; i < 48; i++) {
      const ts = formatTs(new Date(now - (48 - i) * 15000));
      const wave = i >= 24 && i <= 38 ? 1.45 : 0.75;
      MALL_ZONES.forEach((z) => {
        const bias = Math.min(1, 0.35 * z.weight * wave);
        const ir = Math.random() < Math.min(0.92, bias + 0.15) ? Math.floor(Math.random() * 2) + 1 : 0;
        cumZ[z.zone_id] += ir;
        const piezo = samplePiezo(z, capZ[z.zone_id], bias);
        capZ[z.zone_id] = piezo.capV;
        const eJ = calcEnergyJ(capF, piezo.capV);
        const pMw = (Math.max(0, eJ - prevEZ[z.zone_id]) / 15) * 1000;
        prevEZ[z.zone_id] = eJ;
        mallRows.push({
          timestamp: ts, zone_id: z.zone_id, zone_name: z.name,
          ir_steps: ir, cumulative_footfall: cumZ[z.zone_id],
          active_tiles_count: piezo.activeTiles.length, active_tile_ids: piezo.activeTiles.join("|"),
          voltage: piezo.genV, rectified_voltage: piezo.rectV, capacitor_voltage: piezo.capV,
          stored_energy_j: +eJ.toFixed(8), power_mw: +pMw.toFixed(4), source: "SIMULATED",
        });
      });
    }
    state.sectionRows = secRows;
    state.mallRows = mallRows;
    persistState();
  }

  function samplePiezo(z, prevCap, bias) {
    const nTiles = totalTiles(z);
    if (Math.random() < Math.min(0.88, 0.2 + 0.42 * bias)) {
      const k = Math.min(nTiles, 1 + Math.floor(Math.random() * 4));
      const pool = Array.from({ length: nTiles }, (_, idx) => idx + 1).sort(() => Math.random() - 0.5);
      const activeTiles = pool.slice(0, k).sort((a, b) => a - b);
      const genV = +(Math.min(7.5, 1.3 + k * (0.75 + Math.random() * 0.45))).toFixed(3);
      const rectV = +(Math.max(0, genV - (0.3 + Math.random() * 0.18))).toFixed(3);
      const capV = +(Math.min(state.maxCapV, prevCap + Math.max(0, rectV - prevCap) * 0.22)).toFixed(3);
      return { activeTiles, genV, rectV, capV };
    }
    const genV = +(0.02 + Math.random() * 0.18).toFixed(3);
    const rectV = +(Math.max(0, genV - 0.06)).toFixed(3);
    const capV = +(Math.max(0.05, prevCap * 0.992)).toFixed(3);
    return { activeTiles: [], genV, rectV, capV };
  }

  function loadPersistedState() {
    try {
      const s = JSON.parse(localStorage.getItem(STORAGE_SEC_KEY) || "null");
      const m = JSON.parse(localStorage.getItem(STORAGE_MALL_KEY) || "null");
      if (Array.isArray(s) && s.length && Array.isArray(m) && m.length) {
        state.sectionRows = s;
        state.mallRows = m;
        return;
      }
    } catch (_) {}
    seedInitialData();
  }

  function persistState() {
    try {
      localStorage.setItem(STORAGE_SEC_KEY, JSON.stringify(state.sectionRows.slice(-400)));
      localStorage.setItem(STORAGE_MALL_KEY, JSON.stringify(state.mallRows.slice(-1200)));
    } catch (_) {}
  }

  function appendSectionReading(r) {
    const last = state.sectionRows[state.sectionRows.length - 1];
    let cumA = last ? last.cumulative_a : 0;
    let cumB = last ? last.cumulative_b : 0;
    let dA = Math.max(0, parseInt(r.section_a, 10) || 0);
    let dB = Math.max(0, parseInt(r.section_b, 10) || 0);
    if (state.packetMode === "cumulative" && r.source === "HARDWARE") {
      dA = state.lastHwCounters.a === null ? dA : (dA >= state.lastHwCounters.a ? dA - state.lastHwCounters.a : dA);
      dB = state.lastHwCounters.b === null ? dB : (dB >= state.lastHwCounters.b ? dB - state.lastHwCounters.b : dB);
      state.lastHwCounters = { a: parseInt(r.section_a, 10) || 0, b: parseInt(r.section_b, 10) || 0 };
    }
    cumA += dA;
    cumB += dB;
    const capF = getCapacitanceFarads();
    const capV = Math.max(0, Number(r.capacitor_voltage) || 0);
    state.sectionRows.push({
      timestamp: r.timestamp || formatTs(new Date()),
      section_a: dA, section_b: dB,
      cumulative_a: cumA, cumulative_b: cumB, total_footfall: cumA + cumB,
      voltage: Math.max(0, Number(r.voltage) || 0),
      rectified_voltage: Math.max(0, Number(r.rectified_voltage) || 0),
      capacitor_voltage: capV,
      stored_energy_j: +calcEnergyJ(capF, capV).toFixed(8),
      source: r.source || "SIMULATED",
    });
    if (state.sectionRows.length > 500) state.sectionRows = state.sectionRows.slice(-500);
  }

  function appendMallEvent(ev) {
    const zRows = state.mallRows.filter((row) => row.zone_id === ev.zone_id);
    const prev = zRows[zRows.length - 1];
    const capF = getCapacitanceFarads();
    const cum = (prev ? prev.cumulative_footfall : 0) + Math.max(0, parseInt(ev.ir_steps, 10) || 0);
    const capV = Math.max(0, Number(ev.capacitor_voltage) || 0);
    const eJ = calcEnergyJ(capF, capV);
    const prevEJ = prev ? calcEnergyJ(capF, prev.capacitor_voltage) : 0;
    const dt = Math.max(0.5, Number(ev.dt_seconds) || state.refreshSec || 2);
    const pMw = (Math.max(0, eJ - prevEJ) / dt) * 1000;
    state.mallRows.push({
      timestamp: ev.timestamp || formatTs(new Date()),
      zone_id: ev.zone_id,
      zone_name: ZONE_BY_ID[ev.zone_id].name,
      ir_steps: Math.max(0, parseInt(ev.ir_steps, 10) || 0),
      cumulative_footfall: cum,
      active_tiles_count: Math.max(0, parseInt(ev.active_tiles_count, 10) || 0),
      active_tile_ids: String(ev.active_tile_ids || ""),
      voltage: Math.max(0, Number(ev.voltage) || 0),
      rectified_voltage: Math.max(0, Number(ev.rectified_voltage) || 0),
      capacitor_voltage: capV,
      stored_energy_j: +eJ.toFixed(8),
      power_mw: +pMw.toFixed(4),
      source: ev.source || "SIMULATED",
    });
    if (state.mallRows.length > 1500) state.mallRows = state.mallRows.slice(-1500);
  }

  function runSimulationTick() {
    if (state.dataMode !== "SIMULATION" || !state.simRunning) return;
    const cfg = SCENARIOS[state.simScenario] || SCENARIOS["Mixed Realistic"];
    const lastSec = state.sectionRows[state.sectionRows.length - 1];
    const prevCap = lastSec ? lastSec.capacitor_voltage : 1.2;
    const sA = Math.random() < cfg.probA ? 1 + Math.floor(Math.random() * cfg.maxBurst) : 0;
    const sB = Math.random() < cfg.probB ? 1 + Math.floor(Math.random() * cfg.maxBurst) : 0;
    const steps = sA + sB;
    const genV = steps > 0 ? +(Math.min(7.2, 2.0 + steps * 0.95 + (Math.random() - 0.3) * 0.7)).toFixed(3) : +(0.02 + Math.random() * 0.18).toFixed(3);
    const rectV = +(Math.max(0, genV - (steps > 0 ? 0.36 : 0.06))).toFixed(3);
    const capV = steps > 0 ? +(Math.min(state.maxCapV, prevCap + Math.max(0, rectV - prevCap) * 0.25)).toFixed(3) : +(Math.max(0.05, prevCap * 0.992)).toFixed(3);
    const ts = formatTs(new Date());
    appendSectionReading({ timestamp: ts, section_a: sA, section_b: sB, voltage: genV, rectified_voltage: rectV, capacitor_voltage: capV, source: "SIMULATED" });

    MALL_ZONES.forEach((z) => {
      const zRows = state.mallRows.filter((r) => r.zone_id === z.zone_id);
      const pCap = zRows.length ? zRows[zRows.length - 1].capacitor_voltage : 1.0;
      const bias = Math.min(1, 0.42 * z.weight * cfg.bias);
      const ir = Math.random() < Math.min(0.92, bias + 0.12) ? 1 + Math.floor(Math.random() * (cfg.bias >= 1 ? 3 : 2)) : 0;
      const p = samplePiezo(z, pCap, bias);
      appendMallEvent({
        timestamp: ts, zone_id: z.zone_id, ir_steps: ir,
        active_tiles_count: p.activeTiles.length, active_tile_ids: p.activeTiles.join("|"),
        voltage: p.genV, rectified_voltage: p.rectV, capacitor_voltage: p.capV,
        dt_seconds: state.refreshSec, source: "SIMULATED",
      });
    });
    persistState();
  }

  // Web Serial API integration (Chrome / Edge over HTTPS or localhost)
  function parseSerialLine(raw) {
    const line = String(raw || "").replace(/\0/g, "").trim();
    if (!line) return null;
    if (line.startsWith("{") && line.endsWith("}")) {
      const obj = JSON.parse(line);
      const secA = obj.section_a ?? obj.sec_a ?? obj.a ?? obj.ir_count ?? obj.footfall;
      const secB = obj.section_b ?? obj.sec_b ?? obj.b ?? 0;
      const volt = obj.voltage ?? obj.gen_voltage ?? obj.v_gen;
      if (secA === undefined || volt === undefined) throw new Error("Missing keys");
      return {
        timestamp: formatTs(new Date()),
        section_a: Math.max(0, parseInt(secA, 10) || 0),
        section_b: Math.max(0, parseInt(secB, 10) || 0),
        voltage: Math.max(0, Number(volt) || 0),
        rectified_voltage: Math.max(0, Number(obj.rectified_voltage ?? obj.rect_voltage ?? volt) || 0),
        capacitor_voltage: Math.max(0, Number(obj.capacitor_voltage ?? obj.cap_voltage ?? 0) || 0),
        zone_id: obj.zone_id || obj.zone || null,
        active_tiles: Array.isArray(obj.active_tiles) ? obj.active_tiles : null,
        source: "HARDWARE",
      };
    }
    if (line.includes(",")) {
      const parts = line.split(",").map((s) => s.trim());
      if (parts.length >= 5) {
        return {
          timestamp: formatTs(new Date()),
          section_a: Math.max(0, parseInt(parts[0], 10) || 0),
          section_b: Math.max(0, parseInt(parts[1], 10) || 0),
          voltage: Math.max(0, Number(parts[2]) || 0),
          rectified_voltage: Math.max(0, Number(parts[3]) || 0),
          capacitor_voltage: Math.max(0, Number(parts[4]) || 0),
          source: "HARDWARE",
        };
      }
    }
    throw new Error("Unrecognized line");
  }

  async function connectWebSerial() {
    if (!("serial" in navigator)) {
      state.serial.statusText = "Web Serial API not supported in this browser. Use Chrome/Edge or Simulation Mode.";
      renderAll();
      return;
    }
    try {
      const port = await navigator.serial.requestPort();
      await port.open({ baudRate: Number(state.baudRate) || 115200 });
      state.serial.port = port;
      state.serial.connected = true;
      state.serial.statusText = `Connected via Web Serial @ ${state.baudRate} baud.`;
      renderAll();
      readSerialLoop(port);
    } catch (err) {
      state.serial.connected = false;
      state.serial.statusText = `Serial notice: ${err.message || err}`;
      renderAll();
    }
  }

  async function readSerialLoop(port) {
    const decoder = new TextDecoderStream();
    const closed = port.readable.pipeTo(decoder.writable);
    const reader = decoder.readable.getReader();
    state.serial.reader = reader;
    let buffer = "";
    try {
      while (state.serial.connected) {
        const { value, done } = await reader.read();
        if (done) break;
        if (value) {
          buffer += value;
          const lines = buffer.split(/\r?\n/);
          buffer = lines.pop() || "";
          for (const ln of lines) {
            if (!ln.trim()) continue;
            try {
              const pkt = parseSerialLine(ln);
              if (pkt) {
                state.serial.packets++;
                appendSectionReading(pkt);
                const activeFlag = pkt.voltage >= 1.0 ? [1] : [];
                if (pkt.zone_id && ZONE_BY_ID[pkt.zone_id]) {
                  const tiles = pkt.active_tiles || activeFlag;
                  appendMallEvent({ timestamp: pkt.timestamp, zone_id: pkt.zone_id, ir_steps: pkt.section_a, active_tiles_count: tiles.length, active_tile_ids: tiles.join("|"), voltage: pkt.voltage, rectified_voltage: pkt.rectified_voltage, capacitor_voltage: pkt.capacitor_voltage, dt_seconds: 1, source: "HARDWARE" });
                } else {
                  appendMallEvent({ timestamp: pkt.timestamp, zone_id: "shopping_zone_a", ir_steps: pkt.section_a, active_tiles_count: activeFlag.length, active_tile_ids: activeFlag.join("|"), voltage: pkt.voltage, rectified_voltage: pkt.rectified_voltage, capacitor_voltage: pkt.capacitor_voltage, dt_seconds: 1, source: "HARDWARE" });
                  appendMallEvent({ timestamp: pkt.timestamp, zone_id: "shopping_zone_b", ir_steps: pkt.section_b, active_tiles_count: activeFlag.length, active_tile_ids: activeFlag.join("|"), voltage: pkt.voltage, rectified_voltage: pkt.rectified_voltage, capacitor_voltage: pkt.capacitor_voltage, dt_seconds: 1, source: "HARDWARE" });
                }
                persistState();
              }
            } catch (_) {
              state.serial.errors++;
            }
          }
          renderAll();
        }
      }
    } catch (err) {
      state.serial.statusText = `Disconnected: ${err.message || err}`;
    } finally {
      state.serial.connected = false;
      try { reader.releaseLock(); } catch (_) {}
      try { await closed; } catch (_) {}
      renderAll();
    }
  }

  async function disconnectWebSerial() {
    state.serial.connected = false;
    try { if (state.serial.reader) await state.serial.reader.cancel(); } catch (_) {}
    try { if (state.serial.port) await state.serial.port.close(); } catch (_) {}
    state.serial.port = null;
    state.serial.reader = null;
    state.serial.statusText = "Serial acquisition stopped.";
    renderAll();
  }

  function computeMetrics() {
    const capF = getCapacitanceFarads();
    const sRows = state.sectionRows;
    const latest = sRows[sRows.length - 1] || { section_a: 0, section_b: 0, cumulative_a: 0, cumulative_b: 0, total_footfall: 0, voltage: 0, rectified_voltage: 0, capacitor_voltage: 0, timestamp: formatTs(new Date()), source: "NONE" };
    const latestMs = new Date(latest.timestamp.replace(" ", "T")).getTime();
    const recentSec = sRows.filter((r) => latestMs - new Date(r.timestamp.replace(" ", "T")).getTime() <= 60000);
    const recA = recentSec.reduce((a, r) => a + r.section_a, 0);
    const recB = recentSec.reduce((a, r) => a + r.section_b, 0);
    const spanSec = sRows.length > 1 ? Math.min(60, Math.max(10, (latestMs - new Date(sRows[0].timestamp.replace(" ", "T")).getTime()) / 1000)) : 60;
    const scale = 60 / spanSec;

    let peakGen = 0, sumGen = 0, harvJ = 0;
    sRows.forEach((r, idx) => {
      if (r.voltage > peakGen) peakGen = r.voltage;
      sumGen += r.voltage;
      const e = calcEnergyJ(capF, r.capacitor_voltage);
      if (idx === 0) harvJ += e;
      else harvJ += Math.max(0, e - calcEnergyJ(capF, sRows[idx - 1].capacitor_voltage));
    });

    const snapshots = [];
    let mallFootfall = 0, mallHarvestJ = 0, mallStoredJ = 0, mallPowerMw = 0, mallActiveTiles = 0, mallInstalledTiles = 0;
    MALL_ZONES.forEach((z) => {
      mallInstalledTiles += totalTiles(z);
      const zRows = state.mallRows.filter((r) => r.zone_id === z.zone_id);
      if (!zRows.length) {
        snapshots.push({ zone_id: z.zone_id, zone_name: z.name, node_id: z.node_id, total_tiles: totalTiles(z), active_tiles_count: 0, active_tile_nums: [], total_footfall: 0, recent_footfall: 0, rate_per_min: 0, density_label: "NO DATA", peak_period: "—", generated_voltage: 0, rectified_voltage: 0, capacitor_voltage: 0, stored_energy_mj: 0, harvested_energy_j: 0, harvested_energy_mj: 0, power_mw: 0, source: "DISCONNECTED" });
        return;
      }
      const zLast = zRows[zRows.length - 1];
      const zLatestMs = new Date(zLast.timestamp.replace(" ", "T")).getTime();
      const zRec = zRows.filter((r) => zLatestMs - new Date(r.timestamp.replace(" ", "T")).getTime() <= 60000);
      const zRecSteps = zRec.reduce((a, r) => a + r.ir_steps, 0);
      const zSpan = Math.min(60, Math.max(10, (zLatestMs - new Date(zRows[0].timestamp.replace(" ", "T")).getTime()) / 1000));
      const rate = +(zRecSteps * (60 / zSpan)).toFixed(1);

      const minBuckets = {};
      zRows.forEach((r) => {
        const mk = r.timestamp.slice(11, 16);
        minBuckets[mk] = (minBuckets[mk] || 0) + r.ir_steps;
      });
      let peakPeriod = "—", peakSteps = 0;
      Object.entries(minBuckets).forEach(([k, v]) => {
        if (v > peakSteps) { peakSteps = v; peakPeriod = k; }
      });

      let zHarvJ = 0;
      zRows.forEach((r, idx) => {
        const e = calcEnergyJ(capF, r.capacitor_voltage);
        if (idx === 0) zHarvJ += e;
        else zHarvJ += Math.max(0, e - calcEnergyJ(capF, zRows[idx - 1].capacitor_voltage));
      });
      const zStoredJ = calcEnergyJ(capF, zLast.capacitor_voltage);
      const activeNums = String(zLast.active_tile_ids || "").split("|").map((x) => parseInt(x, 10)).filter((n) => !isNaN(n));

      mallFootfall += zLast.cumulative_footfall;
      mallHarvestJ += zHarvJ;
      mallStoredJ += zStoredJ;
      mallPowerMw += zLast.power_mw;
      mallActiveTiles += activeNums.length;

      snapshots.push({
        zone_id: z.zone_id, zone_name: z.name, node_id: z.node_id, total_tiles: totalTiles(z),
        active_tiles_count: activeNums.length, active_tile_nums: activeNums,
        total_footfall: zLast.cumulative_footfall, recent_footfall: zRecSteps, rate_per_min: rate,
        density_label: classifyRate(rate), peak_period: peakPeriod,
        generated_voltage: zLast.voltage, rectified_voltage: zLast.rectified_voltage, capacitor_voltage: zLast.capacitor_voltage,
        stored_energy_mj: zStoredJ * 1000, harvested_energy_j: zHarvJ, harvested_energy_mj: zHarvJ * 1000,
        power_mw: zLast.power_mw, source: zLast.source,
      });
    });

    const denom = mallHarvestJ > 0 ? mallHarvestJ : 1;
    snapshots.forEach((s) => { s.energy_share_pct = +((s.harvested_energy_j / denom) * 100).toFixed(1); });

    const totalRate = +((recA + recB) * scale).toFixed(1);
    return {
      section: {
        total: latest.total_footfall, aTotal: latest.cumulative_a, bTotal: latest.cumulative_b,
        recA, recB, rateA: +(recA * scale).toFixed(1), rateB: +(recB * scale).toFixed(1),
        overallCrowd: classifyRate(totalRate), lastTs: latest.timestamp,
      },
      energy: {
        genV: latest.voltage, rectV: latest.rectified_voltage, capV: latest.capacitor_voltage,
        peakGen, meanGen: sRows.length ? sumGen / sRows.length : 0,
        rectEff: latest.voltage > 0.05 ? Math.min(100, (latest.rectified_voltage / latest.voltage) * 100) : 0,
        chargePct: Math.min(100, (latest.capacitor_voltage / Math.max(0.1, state.maxCapV)) * 100),
        storedJ: calcEnergyJ(capF, latest.capacitor_voltage), harvestedJ: harvJ,
      },
      snapshots,
      mallTotals: {
        totalFootfall: mallFootfall, totalHarvestJ: mallHarvestJ, totalStoredJ: mallStoredJ,
        totalPowerMw: mallPowerMw, activeTiles: mallActiveTiles, installedTiles: mallInstalledTiles,
      },
    };
  }

  function kpiHtml(label, value, sub, accent = "#26745A") {
    return `<div class="kpi-card" style="--accent:${accent};"><div class="kpi-label">${label}</div><div class="kpi-value">${value}</div><div class="kpi-sub">${sub}</div></div>`;
  }

  function baseLayout(title, height = 315) {
    return {
      title: title ? { text: title, font: { family: "Inter, sans-serif", size: 13, color: "#26332E" }, x: 0.01 } : undefined,
      paper_bgcolor: "#FFFFFF",
      plot_bgcolor: "#FFFFFF",
      height,
      margin: { l: 46, r: 16, t: title ? 40 : 18, b: 34 },
      font: { family: "Inter, sans-serif", size: 11.5, color: "#26332E" },
      legend: { orientation: "h", yanchor: "bottom", y: 1.02, xanchor: "right", x: 1 },
      xaxis: { gridcolor: "#EEF2EE", linecolor: "#E3E9E4", zerolinecolor: "#E3E9E4" },
      yaxis: { gridcolor: "#EEF2EE", linecolor: "#E3E9E4", zerolinecolor: "#E3E9E4" },
    };
  }

  function buildTable(headers, rows) {
    if (!rows.length) return `<p class="ctrl-note" style="padding:0.75rem;">No records logged yet.</p>`;
    const ths = headers.map((h) => `<th>${h}</th>`).join("");
    const trs = rows.map((r) => `<tr>${r.map((c) => `<td>${c}</td>`).join("")}</tr>`).join("");
    return `<table class="bms-table"><thead><tr>${ths}</tr></thead><tbody>${trs}</tbody></table>`;
  }

  function renderHeader(data) {
    const meta = PAGE_META[state.activePage];
    document.getElementById("header-title").textContent = meta.title;
    document.getElementById("header-sub").textContent = meta.sub;
    document.getElementById("header-updated").textContent = `Updated: ${data.section.lastTs}`;

    const pillConn = document.getElementById("pill-conn");
    const simBanner = document.getElementById("sim-banner");
    if (state.dataMode === "HARDWARE") {
      if (state.serial.connected) {
        pillConn.className = "pill pill-hw";
        pillConn.textContent = "● HARDWARE CONNECTED · WEB SERIAL";
      } else {
        pillConn.className = "pill pill-off";
        pillConn.textContent = "○ HARDWARE DISCONNECTED";
      }
      simBanner.classList.add("hidden");
    } else {
      pillConn.className = state.simRunning ? "pill pill-sim" : "pill pill-off";
      pillConn.textContent = state.simRunning ? `◈ SIMULATION MODE · ${state.simScenario.toUpperCase()}` : "❚❚ SIMULATION PAUSED";
      simBanner.classList.remove("hidden");
    }

    const pillCrowd = document.getElementById("pill-crowd");
    const cCls = data.section.overallCrowd === "HIGH" ? "pill-high" : data.section.overallCrowd === "MODERATE" ? "pill-mod" : "pill-low";
    pillCrowd.className = `pill ${cCls}`;
    pillCrowd.textContent = `CROWD: ${data.section.overallCrowd}`;
  }

  function renderMallFloorPage(data) {
    const tE = formatEnergyAuto(data.mallTotals.totalHarvestJ);
    const sE = formatEnergyAuto(data.mallTotals.totalStoredJ);
    const busiest = data.snapshots.reduce((a, b) => (b.rate_per_min > a.rate_per_min ? b : a), data.snapshots[0]);
    const bHex = (CROWD_COLORS[busiest.density_label] || CROWD_COLORS["NO DATA"]).hex;

    document.getElementById("mall-kpis").innerHTML =
      kpiHtml("Total Mall Footfall", data.mallTotals.totalFootfall.toLocaleString(), "Cumulative count across 6 zones", "#26745A") +
      kpiHtml("Active Piezo Tiles", `${data.mallTotals.activeTiles} / ${data.mallTotals.installedTiles}`, "Tiles registering floor impact", "#527568") +
      kpiHtml("Harvested Energy", `${tE.val.toFixed(2)} ${tE.unit}`, `Stored: ${sE.val.toFixed(2)} ${sE.unit} (E = ½CV²)`, "#26745A") +
      kpiHtml("Charging Power", `${data.mallTotals.totalPowerMw.toFixed(3)} mW`, "Instantaneous rate (ΔE / Δt)", "#527568") +
      kpiHtml("Peak Activity Zone", busiest.zone_name, `${busiest.rate_per_min.toFixed(1)} steps/min · ${busiest.density_label}`, bHex);

    // Architectural Mall Floor Plan Plotly
    const snapMap = Object.fromEntries(data.snapshots.map((s) => [s.zone_id, s]));
    const shapes = [
      { type: "rect", x0: 0.4, y0: 0.4, x1: 99.6, y1: 35.6, line: { color: "#26332E", width: 2.5 }, fillcolor: "#FFFFFF", layer: "below" },
      { type: "rect", x0: 1.2, y0: 1.2, x1: 98.8, y1: 34.8, line: { color: "#CBD5CE", width: 1 }, fillcolor: "#FAFBF9", layer: "below" },
      { type: "rect", x0: 22, y0: 16, x1: 85, y1: 20, line: { color: "#E3E9E4", width: 1, dash: "dot" }, fillcolor: "#F3F5F2", layer: "below" },
      { type: "circle", x0: 49.5, y0: 16.6, x1: 54.5, y1: 19.4, line: { color: "#527568", width: 1.4 }, fillcolor: "#E9F3EE", layer: "below" },
      { type: "rect", x0: 58.5, y0: 30.5, x1: 81.5, y1: 33.8, line: { color: "#CFD8D1", width: 1 }, fillcolor: "#F1F4F1", layer: "below" },
    ];
    [25, 32.5, 40, 47.5].forEach((bx) => {
      shapes.push({ type: "rect", x0: bx, y0: 29.2, x1: bx + 7.5, y1: 34, line: { color: "#CFD8D1", width: 1 }, fillcolor: "#F7F9F7", layer: "below" });
      shapes.push({ type: "rect", x0: bx, y0: 2, x1: bx + 7.5, y1: 6.8, line: { color: "#CFD8D1", width: 1 }, fillcolor: "#F7F9F7", layer: "below" });
    });
    for (let ex = 61; ex < 80; ex += 2) {
      shapes.push({ type: "line", x0: ex, y0: 3.2, x1: ex, y1: 5.5, line: { color: "#77847D", width: 1.1 }, layer: "below" });
    }
    [10, 18, 26].forEach((gy) => {
      shapes.push({ type: "line", x0: 1.2, y0: gy, x1: 4.2, y1: gy, line: { color: "#527568", width: 1.5 }, layer: "below" });
      shapes.push({ type: "line", x0: 95.8, y0: gy, x1: 98.8, y1: gy, line: { color: "#527568", width: 1.5 }, layer: "below" });
    });

    const annotations = [
      { x: 52, y: 18, text: "ATRIUM CONCOURSE", showarrow: false, font: { family: "Inter, sans-serif", size: 9, color: "#527568" } },
      { x: 2.7, y: 2.5, text: "WEST ENTRY →", showarrow: false, font: { family: "Inter, sans-serif", size: 9, color: "#26745A" } },
      { x: 94.5, y: 2.5, text: "EAST EXIT →", showarrow: false, font: { family: "Inter, sans-serif", size: 9, color: "#527568" } },
    ];
    const hx = [], hy = [], htxt = [], hcol = [];

    MALL_ZONES.forEach((z, i) => {
      const s = snapMap[z.zone_id];
      const pal = CROWD_COLORS[s.density_label] || CROWD_COLORS["NO DATA"];
      const sel = z.zone_id === state.selectedZoneId;
      shapes.push({ type: "rect", x0: z.x0, y0: z.y0, x1: z.x1, y1: z.y1, fillcolor: pal.fill, line: { color: sel ? "#142D27" : pal.hex, width: sel ? 2.6 : 1.4 }, layer: "below" });
      const activeSet = new Set(s.active_tile_nums);
      tileCoords(z).forEach((t) => {
        const act = activeSet.has(t.tile_num);
        shapes.push({ type: "rect", x0: t.x0, y0: t.y0, x1: t.x1, y1: t.y1, fillcolor: act ? "rgba(38,116,90,0.72)" : "rgba(255,255,255,0.78)", line: { color: act ? "#142D27" : "#D0DBD3", width: act ? 1.4 : 0.7 } });
      });
      annotations.push({ x: (z.x0 + z.x1) / 2, y: z.y1 - 1.15, text: `<b>Z${i + 1} · ${z.name.toUpperCase()}</b>`, showarrow: false, font: { family: "Inter, sans-serif", size: 10, color: pal.text }, bgcolor: "rgba(255,255,255,0.92)", bordercolor: pal.hex, borderwidth: 1, borderpad: 3 });
      hx.push((z.x0 + z.x1) / 2);
      hy.push((z.y0 + z.y1) / 2);
      hcol.push(pal.hex);
      htxt.push(`<b>${z.name}</b> (${s.source})<br>Footfall: ${s.total_footfall.toLocaleString()} | Recent: ${s.recent_footfall} (${s.rate_per_min}/min)<br>Crowd Status: ${s.density_label}<br>Active Piezo Tiles: ${s.active_tiles_count}/${s.total_tiles}<br>Gen V: ${s.generated_voltage.toFixed(2)}V | Cap V: ${s.capacitor_voltage.toFixed(2)}V<br>Power: ${s.power_mw.toFixed(3)} mW | Stored: ${s.stored_energy_mj.toFixed(2)} mJ`);
    });

    Plotly.react("chart-mall-plan", [{ x: hx, y: hy, mode: "markers", marker: { size: 15, color: hcol, opacity: 0.9, line: { color: "#FFFFFF", width: 2 } }, text: htxt, hoverinfo: "text", showlegend: false }], {
      title: { text: "Ground Level Floor Plan — Architectural Zone & Piezoelectric Tile Telemetry", font: { family: "Inter, sans-serif", size: 13, color: "#26332E" }, x: 0.01 },
      paper_bgcolor: "#FFFFFF", plot_bgcolor: "#FFFFFF", height: 470, margin: { l: 8, r: 8, t: 40, b: 8 },
      xaxis: { range: [0, 100], showgrid: false, zeroline: false, showticklabels: false },
      yaxis: { range: [0, 36], showgrid: false, zeroline: false, showticklabels: false, scaleanchor: "x", scaleratio: 1.15 },
      shapes, annotations,
    }, { responsive: true, displayModeBar: false });

    // Zone Telemetry Inspector
    const zSpec = ZONE_BY_ID[state.selectedZoneId];
    const zSnap = snapMap[state.selectedZoneId];
    const zPal = CROWD_COLORS[zSnap.density_label] || CROWD_COLORS["NO DATA"];
    document.getElementById("zone-badges").innerHTML =
      `<span class="zone-badge" style="background:${zPal.bg};color:${zPal.text};border:1px solid ${zPal.hex};">Crowd Status: ${zSnap.density_label}</span> &nbsp; ` +
      `<span class="zone-badge" style="background:#F3F5F2;color:#526059;border:1px solid #E3E9E4;">Node: ${zSnap.node_id} · ${zSnap.source}</span>`;
    document.getElementById("zone-desc").textContent = zSpec.desc;
    document.getElementById("zone-top-kpis").innerHTML =
      kpiHtml("Zone Footfall", zSnap.total_footfall.toLocaleString(), `Current activity: ${zSnap.recent_footfall} (${zSnap.rate_per_min}/min)`, "#26745A") +
      kpiHtml("Generated Energy", `${zSnap.harvested_energy_mj.toFixed(2)} mJ`, `Stored: ${zSnap.stored_energy_mj.toFixed(2)} mJ · ${zSnap.power_mw.toFixed(3)} mW`, "#527568");
    document.getElementById("zone-voltages").innerHTML =
      kpiHtml("Generated (V)", `${zSnap.generated_voltage.toFixed(2)} V`, "Raw piezo", "#26745A") +
      kpiHtml("Rectified (V)", `${zSnap.rectified_voltage.toFixed(2)} V`, "Bridge DC", "#527568") +
      kpiHtml("Capacitor (V)", `${zSnap.capacitor_voltage.toFixed(2)} V`, "Storage", "#D99A35");
    document.getElementById("zone-tile-header").textContent = `Smart Floor Tile Array (${zSnap.active_tiles_count} / ${zSnap.total_tiles} Active · Peak: ${zSnap.peak_period})`;

    const actSet = new Set(zSnap.active_tile_nums);
    document.getElementById("zone-tile-grid").innerHTML = tileCoords(zSpec).map((t) => {
      const act = actSet.has(t.tile_num);
      return `<div class="tile-cell ${act ? "tile-active" : "tile-idle"}"><div>${t.tile_id}</div><div style="font-size:0.64rem;">${act ? "ACTIVE" : "IDLE"}</div></div>`;
    }).join("");

    const tileSelect = document.getElementById("tile-test-select");
    if (tileSelect.options.length !== zSnap.total_tiles) {
      tileSelect.innerHTML = Array.from({ length: zSnap.total_tiles }, (_, idx) => `<option value="${idx + 1}">${zSpec.short_code}-T${pad2(idx + 1)}</option>`).join("");
    }
    document.getElementById("zone-sim-actions").classList.toggle("hidden", state.dataMode !== "SIMULATION");

    document.getElementById("mall-summary-table").innerHTML = buildTable(
      ["Zone", "Crowd Status", "Footfall", "Recent (60s)", "Rate (/min)", "Peak", "Active Tiles", "Gen (V)", "Rect (V)", "Cap (V)", "Power (mW)", "Harvested (mJ)", "Share (%)", "Source"],
      data.snapshots.map((s) => [s.zone_name, s.density_label, s.total_footfall, s.recent_footfall, s.rate_per_min, s.peak_period, `${s.active_tiles_count}/${s.total_tiles}`, s.generated_voltage.toFixed(2), s.rectified_voltage.toFixed(2), s.capacitor_voltage.toFixed(2), s.power_mw.toFixed(3), s.harvested_energy_mj.toFixed(2), s.energy_share_pct, s.source])
    );
  }

  function renderSectionPage(data) {
    const s = data.section;
    const totAB = Math.max(1, s.aTotal + s.bTotal);
    const shA = ((s.aTotal / totAB) * 100).toFixed(1), shB = ((s.bTotal / totAB) * 100).toFixed(1);
    const stA = classifyRate(s.rateA), stB = classifyRate(s.rateB);
    const colA = CROWD_COLORS[stA].hex, colB = CROWD_COLORS[stB].hex;

    const peakFor = (col) => {
      const m = {};
      state.sectionRows.forEach((r) => { const k = r.timestamp.slice(11, 16); m[k] = (m[k] || 0) + r[col]; });
      let pk = "—", mx = 0;
      Object.entries(m).forEach(([k, v]) => { if (v > mx) { mx = v; pk = `${k} (${v})`; } });
      return pk;
    };

    document.getElementById("sec-main-cards").innerHTML =
      `<div>${kpiHtml("Section A — Primary Retail Corridor", `${s.aTotal.toLocaleString()} steps`, `Recent 60s: ${s.recA} (${s.rateA}/min) · Share: ${shA}%`, colA)}<div class="grid-2" style="margin-top:0.7rem;">${kpiHtml("Section A Crowd Density", stA, `Threshold: ${state.threshold}/min`, colA)}${kpiHtml("Section A Peak Period", peakFor("section_a"), "1-minute peak window", "#26745A")}</div></div>` +
      `<div>${kpiHtml("Section B — Secondary Retail Corridor", `${s.bTotal.toLocaleString()} steps`, `Recent 60s: ${s.recB} (${s.rateB}/min) · Share: ${shB}%`, colB)}<div class="grid-2" style="margin-top:0.7rem;">${kpiHtml("Section B Crowd Density", stB, `Threshold: ${state.threshold}/min`, colB)}${kpiHtml("Section B Peak Period", peakFor("section_b"), "1-minute peak window", "#527568")}</div></div>`;

    Plotly.react("chart-sec-bar", [
      { name: "Cumulative Footfall", x: ["Section A", "Section B"], y: [s.aTotal, s.bTotal], type: "bar", marker: { color: ["#26745A", "#527568"] }, text: [s.aTotal, s.bTotal], textposition: "auto" },
      { name: "Recent Activity (60s)", x: ["Section A", "Section B"], y: [s.recA, s.recB], type: "bar", marker: { color: ["#6AA891", "#9EB3AA"] }, text: [s.recA, s.recB], textposition: "auto" },
    ], Object.assign(baseLayout("Section A vs Section B Footfall Comparison", 320), { barmode: "group" }), { responsive: true, displayModeBar: false });

    const tail = state.sectionRows.slice(-100);
    Plotly.react("chart-sec-cum", [
      { name: "Section A Cumulative", x: tail.map((r) => r.timestamp), y: tail.map((r) => r.cumulative_a), type: "scatter", mode: "lines", line: { color: "#26745A", width: 2.4 } },
      { name: "Section B Cumulative", x: tail.map((r) => r.timestamp), y: tail.map((r) => r.cumulative_b), type: "scatter", mode: "lines", line: { color: "#527568", width: 2.4 } },
    ], baseLayout("Cumulative Footfall Progression", 320), { responsive: true, displayModeBar: false });

    const recA = state.sectionRows.filter((r) => r.section_a > 0).slice(-10).reverse();
    const recB = state.sectionRows.filter((r) => r.section_b > 0).slice(-10).reverse();
    document.getElementById("sec-a-table").innerHTML = buildTable(["Time", "Steps (+)", "Cumulative A", "Voltage (V)", "Source"], recA.map((r) => [formatTimeOnly(r.timestamp), r.section_a, r.cumulative_a, r.voltage.toFixed(2), r.source]));
    document.getElementById("sec-b-table").innerHTML = buildTable(["Time", "Steps (+)", "Cumulative B", "Voltage (V)", "Source"], recB.map((r) => [formatTimeOnly(r.timestamp), r.section_b, r.cumulative_b, r.voltage.toFixed(2), r.source]));
  }

  function renderEnergyPage(data) {
    const e = data.energy;
    const storedF = formatEnergyAuto(e.storedJ);
    const mallHarvF = formatEnergyAuto(data.mallTotals.totalHarvestJ);
    const nodeHarvF = formatEnergyAuto(e.harvestedJ);
    const capF = getCapacitanceFarads();

    document.getElementById("energy-kpis").innerHTML =
      kpiHtml("Generated Voltage", `${e.genV.toFixed(2)} V`, `Peak: ${e.peakGen.toFixed(2)} V · Mean: ${e.meanGen.toFixed(2)} V`, "#26745A") +
      kpiHtml("Rectified Voltage", `${e.rectV.toFixed(2)} V`, `Rectification ratio: ${e.rectEff.toFixed(1)}%`, "#527568") +
      kpiHtml("Capacitor Voltage", `${e.capV.toFixed(2)} V`, `Charge: ${e.chargePct.toFixed(1)}% of ${state.maxCapV.toFixed(1)} V`, "#26745A") +
      kpiHtml("Stored Energy (E = ½CV²)", `${storedF.val.toFixed(2)} ${storedF.unit}`, `C = ${state.capValue} ${state.capUnit === "uF" ? "µF" : state.capUnit}`, "#26745A") +
      kpiHtml("Total Accumulated Energy", `${mallHarvF.val.toFixed(2)} ${mallHarvF.unit}`, `Primary: ${nodeHarvF.val.toFixed(2)} ${nodeHarvF.unit} · ${data.mallTotals.totalPowerMw.toFixed(3)} mW`, "#26745A");

    document.getElementById("energy-distinction-card").innerHTML =
      `<b>Electrical Quantity Distinction:</b> &nbsp;<b>Voltage (V)</b> measures instantaneous potential; &nbsp;<b>Power (mW)</b> measures transfer rate (ΔE/Δt = <code>${data.mallTotals.totalPowerMw.toFixed(3)} mW</code>); &nbsp;<b>Energy (mJ / J)</b> measures stored capacitor charge (<code>E = ½ × C × V²</code>, <code>C = ${capF.toFixed(6)} F</code>).`;

    const tail = state.sectionRows.slice(-100);
    Plotly.react("chart-energy-voltage", [
      { name: "Generated (V)", x: tail.map((r) => r.timestamp), y: tail.map((r) => r.voltage), type: "scatter", mode: "lines", line: { color: "#142D27", width: 2.1 } },
      { name: "Rectified (V)", x: tail.map((r) => r.timestamp), y: tail.map((r) => r.rectified_voltage), type: "scatter", mode: "lines", line: { color: "#26745A", width: 2.1 } },
      { name: "Capacitor (V)", x: tail.map((r) => r.timestamp), y: tail.map((r) => r.capacitor_voltage), type: "scatter", mode: "lines", line: { color: "#D99A35", width: 2.2 }, fill: "tozeroy", fillcolor: "rgba(217,154,53,0.08)" },
    ], baseLayout("Piezoelectric Voltage History", 330), { responsive: true, displayModeBar: false });

    Plotly.react("chart-energy-gauge", [{
      type: "indicator", mode: "gauge+number", value: e.capV,
      number: { suffix: " V", font: { family: "Inter, sans-serif", color: "#26332E", size: 28 } },
      title: { text: "Energy Storage Indicator (Vcap)", font: { family: "Inter, sans-serif", color: "#26332E", size: 14 } },
      gauge: {
        axis: { range: [0, state.maxCapV], tickcolor: "#77847D" }, bar: { color: "#26745A" }, bgcolor: "#F3F5F2", bordercolor: "#E3E9E4",
        steps: [
          { range: [0, state.maxCapV * 0.35], color: "#EEF2EE" },
          { range: [state.maxCapV * 0.35, state.maxCapV * 0.7], color: "#DCE9E2" },
          { range: [state.maxCapV * 0.7, state.maxCapV], color: "#C6DFD3" },
        ],
      },
    }], baseLayout("", 330), { responsive: true, displayModeBar: false });

    const eTail = state.sectionRows.slice(-50);
    Plotly.react("chart-energy-history", [{
      name: "Stored Energy (mJ)", x: eTail.map((r) => r.timestamp), y: eTail.map((r) => calcEnergyJ(capF, r.capacitor_voltage) * 1000), type: "bar", marker: { color: "#26745A" },
    }], baseLayout("Stored Capacitor Energy Generation (mJ)", 310), { responsive: true, displayModeBar: false });

    Plotly.react("chart-energy-zone-bar", [{
      x: data.snapshots.map((s) => s.zone_name), y: data.snapshots.map((s) => s.harvested_energy_mj), type: "bar",
      marker: { color: ["#142D27", "#26745A", "#358268", "#527568", "#6B9283", "#88A89B"] },
      text: data.snapshots.map((s) => `${s.harvested_energy_mj.toFixed(1)} mJ`), textposition: "auto",
    }], baseLayout("Section / Zone Energy Comparison (mJ)", 310), { responsive: true, displayModeBar: false });

    const shades = ["#142D27", "#26745A", "#3B8A6E", "#527568", "#779D8E", "#99B5A9"];
    const zTraces = MALL_ZONES.map((z, idx) => {
      const zR = state.mallRows.filter((r) => r.zone_id === z.zone_id).slice(-50);
      return { name: z.name, x: zR.map((r) => r.timestamp), y: zR.map((r) => calcEnergyJ(capF, r.capacitor_voltage) * 1000), type: "scatter", mode: "lines", line: { color: shades[idx % shades.length], width: 1.8 } };
    });
    Plotly.react("chart-energy-mall-line", zTraces, baseLayout("Multi-Zone Stored Energy Over Time (mJ)", 315), { responsive: true, displayModeBar: false });
  }

  function renderEmergencyPage(data) {
    const s = data.section;
    const highZones = data.snapshots.filter((z) => z.density_label === "HIGH" || z.rate_per_min >= state.threshold);
    const modZones = data.snapshots.filter((z) => z.density_label === "MODERATE" && !highZones.includes(z));
    const warn = highZones.length > 0 || s.rateA >= state.threshold || s.rateB >= state.threshold || s.overallCrowd === "HIGH";

    document.getElementById("em-banner").innerHTML = warn
      ? `<div class="emergency-alert"><div style="font-weight:600;font-size:0.98rem;">HIGH-DENSITY CROWD WARNING ACTIVE</div><div style="font-size:0.86rem;margin-top:0.25rem;">Elevated footfall detected in: <b>${highZones.map((z) => `${z.zone_name} (${z.rate_per_min}/min)`).join(", ") || "Primary Corridor"}</b>. Threshold: <b>${state.threshold} steps/min</b>.</div></div>`
      : `<div class="safe-alert"><div style="font-weight:600;font-size:0.98rem;">ALL MALL ZONES OPERATING WITHIN NORMAL THRESHOLDS</div><div style="font-size:0.86rem;margin-top:0.25rem;">Overall Crowd Status: <b>${s.overallCrowd}</b> · Moderate zones: <b>${modZones.length}</b> · Alert threshold: <b>${state.threshold} steps/min</b></div></div>`;

    const secLbl = (rate) => rate >= state.threshold ? ["HIGH WARNING", "#C64B45"] : rate >= state.threshold * 0.6 ? ["MODERATE", "#D99A35"] : ["NORMAL", "#26745A"];
    const [stA, cA] = secLbl(s.rateA), [stB, cB] = secLbl(s.rateB);
    const oLbl = warn ? "HIGH WARNING" : modZones.length ? "MODERATE" : "NORMAL";
    const oHex = warn ? "#C64B45" : modZones.length ? "#D99A35" : "#26745A";

    document.getElementById("em-top-cards").innerHTML =
      kpiHtml("Overall Mall Crowd Status", oLbl, `${highZones.length} high-density zone(s) · ${modZones.length} moderate`, oHex) +
      kpiHtml("Section A Status", stA, `Rate: ${s.rateA} steps/min (Threshold: ${state.threshold})`, cA) +
      kpiHtml("Section B Status", stB, `Rate: ${s.rateB} steps/min (Threshold: ${state.threshold})`, cB);

    document.getElementById("em-zone-cards").innerHTML = data.snapshots.map((z) => {
      const hex = (CROWD_COLORS[z.density_label] || CROWD_COLORS["NO DATA"]).hex;
      return kpiHtml(z.zone_name, z.density_label, `Rate: ${z.rate_per_min}/min · Total: ${z.total_footfall.toLocaleString()} · ${z.source}`, hex);
    }).join("");

    Plotly.react("chart-em-dist", [{
      x: data.snapshots.map((z) => z.zone_name), y: data.snapshots.map((z) => z.rate_per_min), type: "bar",
      marker: { color: data.snapshots.map((z) => (CROWD_COLORS[z.density_label] || CROWD_COLORS["NO DATA"]).hex) },
      text: data.snapshots.map((z) => `${z.rate_per_min}/min`), textposition: "auto",
    }], Object.assign(baseLayout("Zone Activity Rate vs Warning Threshold", 315), {
      shapes: [{ type: "line", xref: "paper", x0: 0, x1: 1, y0: state.threshold, y1: state.threshold, line: { color: "#C64B45", width: 2, dash: "dash" } }],
    }), { responsive: true, displayModeBar: false });

    const emShades = ["#142D27", "#26745A", "#527568", "#77847D", "#D99A35", "#C64B45"];
    const surgeTraces = MALL_ZONES.map((z, idx) => {
      const zR = state.mallRows.filter((r) => r.zone_id === z.zone_id).slice(-25);
      return { name: z.name, x: zR.map((r) => r.timestamp), y: zR.map((r) => r.ir_steps), type: "bar", marker: { color: emShades[idx % emShades.length] } };
    });
    Plotly.react("chart-em-surge", surgeTraces, Object.assign(baseLayout("Recent Footfall Activity Across Zones", 315), { barmode: "stack" }), { responsive: true, displayModeBar: false });

    const evs = state.sectionRows.filter((r) => r.section_a + r.section_b >= 1).slice(-10).reverse();
    document.getElementById("em-events-table").innerHTML = buildTable(["Timestamp", "Section A", "Section B", "Voltage (V)", "Cumulative", "Source"], evs.map((r) => [r.timestamp, r.section_a, r.section_b, r.voltage.toFixed(2), r.total_footfall, r.source]));
  }

  function renderAll() {
    const data = computeMetrics();
    renderHeader(data);
    document.querySelectorAll(".page-view").forEach((el) => el.classList.add("hidden"));
    document.getElementById(`page-${state.activePage}`).classList.remove("hidden");
    document.getElementById("serial-status-text").textContent = state.serial.statusText;

    if (state.activePage === "mall_floor") renderMallFloorPage(data);
    else if (state.activePage === "section_crowd") renderSectionPage(data);
    else if (state.activePage === "piezo_energy") renderEnergyPage(data);
    else if (state.activePage === "mall_emergency") renderEmergencyPage(data);
  }

  function downloadCsv(filename, headers, rows) {
    const lines = [headers.join(",")].concat(rows.map((r) => headers.map((h) => JSON.stringify(r[h] ?? "")).join(",")));
    const blob = new Blob([lines.join("\n")], { type: "text/csv;charset=utf-8;" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = filename;
    a.click();
    URL.revokeObjectURL(url);
  }

  function resetRefreshTimer() {
    if (state.timerId) { clearInterval(state.timerId); state.timerId = null; }
    if (state.autoRefresh) {
      state.timerId = setInterval(() => {
        if (state.dataMode === "SIMULATION" && state.simRunning) {
          runSimulationTick();
          renderAll();
        }
      }, state.refreshSec * 1000);
    }
  }

  function init() {
    loadPersistedState();

    const zoneSel = document.getElementById("zone-selector");
    zoneSel.innerHTML = MALL_ZONES.map((z) => `<option value="${z.zone_id}">${z.name}</option>`).join("");
    zoneSel.value = state.selectedZoneId;
    zoneSel.addEventListener("change", (e) => { state.selectedZoneId = e.target.value; renderAll(); });

    document.querySelectorAll(".nav-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.activePage = btn.dataset.page;
        document.querySelectorAll(".nav-btn").forEach((b) => b.classList.toggle("active", b === btn));
        renderAll();
      });
    });

    document.querySelectorAll('input[name="data-mode"]').forEach((r) => {
      r.addEventListener("change", (e) => {
        state.dataMode = e.target.value;
        document.getElementById("sim-controls-box").classList.toggle("hidden", state.dataMode !== "SIMULATION");
        document.getElementById("hw-controls-box").classList.toggle("hidden", state.dataMode !== "HARDWARE");
        if (state.dataMode === "SIMULATION" && state.serial.connected) disconnectWebSerial();
        renderAll();
      });
    });

    document.getElementById("sim-scenario").addEventListener("change", (e) => { state.simScenario = e.target.value; renderAll(); });
    document.getElementById("sim-running").addEventListener("change", (e) => { state.simRunning = e.target.checked; renderAll(); });
    document.getElementById("serial-baud").addEventListener("change", (e) => { state.baudRate = Number(e.target.value); });
    document.getElementById("packet-mode").addEventListener("change", (e) => { state.packetMode = e.target.value; });
    document.getElementById("btn-serial-connect").addEventListener("click", connectWebSerial);
    document.getElementById("btn-serial-disconnect").addEventListener("click", disconnectWebSerial);

    document.getElementById("cap-value").addEventListener("input", (e) => { state.capValue = Math.max(1, Number(e.target.value) || 4700); renderAll(); });
    document.getElementById("cap-unit").addEventListener("change", (e) => { state.capUnit = e.target.value; renderAll(); });
    document.getElementById("max-cap-v").addEventListener("input", (e) => { state.maxCapV = Math.max(1, Number(e.target.value) || 5.5); renderAll(); });

    document.getElementById("auto-refresh").addEventListener("change", (e) => { state.autoRefresh = e.target.checked; resetRefreshTimer(); });
    document.getElementById("refresh-sec").addEventListener("change", (e) => { state.refreshSec = Number(e.target.value) || 2; resetRefreshTimer(); });
    document.getElementById("alert-threshold").addEventListener("input", (e) => {
      state.threshold = Number(e.target.value) || 22;
      document.getElementById("threshold-val").textContent = state.threshold;
      renderAll();
    });

    document.getElementById("btn-sim-ir").addEventListener("click", () => {
      const zRows = state.mallRows.filter((r) => r.zone_id === state.selectedZoneId);
      const last = zRows[zRows.length - 1] || { active_tiles_count: 0, active_tile_ids: "", voltage: 0, rectified_voltage: 0, capacitor_voltage: 0 };
      appendMallEvent({ timestamp: formatTs(new Date()), zone_id: state.selectedZoneId, ir_steps: 1, active_tiles_count: last.active_tiles_count, active_tile_ids: last.active_tile_ids, voltage: last.voltage, rectified_voltage: last.rectified_voltage, capacitor_voltage: last.capacitor_voltage, dt_seconds: 1, source: "SIMULATED" });
      persistState();
      renderAll();
    });

    document.getElementById("btn-sim-piezo").addEventListener("click", () => {
      const tileNum = document.getElementById("tile-test-select").value || "1";
      const zRows = state.mallRows.filter((r) => r.zone_id === state.selectedZoneId);
      const prevCap = zRows.length ? zRows[zRows.length - 1].capacitor_voltage : 1.0;
      const newCap = +(Math.min(state.maxCapV, prevCap + Math.max(0, 3.85 - prevCap) * 0.25)).toFixed(3);
      appendMallEvent({ timestamp: formatTs(new Date()), zone_id: state.selectedZoneId, ir_steps: 0, active_tiles_count: 1, active_tile_ids: String(tileNum), voltage: 4.25, rectified_voltage: 3.85, capacitor_voltage: newCap, dt_seconds: 1, source: "SIMULATED" });
      persistState();
      renderAll();
    });

    document.getElementById("btn-dl-section").addEventListener("click", () => {
      downloadCsv("footfall_data.csv", ["timestamp", "section_a", "section_b", "cumulative_a", "cumulative_b", "total_footfall", "voltage", "rectified_voltage", "capacitor_voltage", "stored_energy_j", "source"], state.sectionRows);
    });
    document.getElementById("btn-dl-mall").addEventListener("click", () => {
      downloadCsv("mall_zones_data.csv", ["timestamp", "zone_id", "zone_name", "ir_steps", "cumulative_footfall", "active_tiles_count", "active_tile_ids", "voltage", "rectified_voltage", "capacitor_voltage", "stored_energy_j", "power_mw", "source"], state.mallRows);
    });
    document.getElementById("btn-clr-sim").addEventListener("click", () => {
      state.sectionRows = state.sectionRows.filter((r) => r.source !== "SIMULATED");
      state.mallRows = state.mallRows.filter((r) => r.source !== "SIMULATED");
      persistState();
      renderAll();
    });
    document.getElementById("btn-clr-all").addEventListener("click", () => {
      state.sectionRows = [];
      state.mallRows = [];
      state.lastHwCounters = { a: null, b: null };
      persistState();
      renderAll();
    });

    renderAll();
    resetRefreshTimer();
  }

  document.addEventListener("DOMContentLoaded", init);
})();
