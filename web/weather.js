"use strict";
/* Latency Weather — in-browser simulation (synthetic weather).
   Miniature mirror of CONTRACT.md: Gaussian weather systems with a
   ramp/decay envelope, a forecaster that only sees noisy samples,
   and Dijkstra routing on reactive vs forecast weights.
   No network, no external resources, no benchmark claims. */

const DURATION = 600;          // seconds of simulated weather, then reset
const OBSERVE_EVERY = 10;      // forecaster sample interval (sim seconds)
const HORIZON = 60;            // forecast horizon used for routing (sim seconds)
const reducedMotion = window.matchMedia("(prefers-reduced-motion: reduce)").matches;

/* ---------- deterministic RNG ---------- */
function mulberry32(seed) {
  let a = seed >>> 0;
  return function () {
    a |= 0; a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}
function gauss(rng) { // Box–Muller
  let u = 0; while (u === 0) u = rng();
  return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * rng());
}

/* ---------- scenario: 12 nodes, k-nearest links, weather systems ---------- */
function makeScenario(seed) {
  const rng = mulberry32(seed);
  const nodes = {};
  let i = 0;
  for (let row = 0; row < 3; row++) {
    for (let col = 0; col < 4; col++) {
      const id = "N" + (++i);
      nodes[id] = {
        id,
        x: 12 + col * 25 + (rng() - 0.5) * 10,
        y: 16 + row * 34 + (rng() - 0.5) * 12,
      };
    }
  }
  const ids = Object.keys(nodes);
  const seen = new Set(), links = [];
  for (const id of ids) {
    const near = ids.filter(o => o !== id)
      .map(o => [Math.hypot(nodes[o].x - nodes[id].x, nodes[o].y - nodes[id].y), o])
      .sort((p, q) => p[0] - q[0]).slice(0, 3);
    for (const [dist, other] of near) {
      const key = [id, other].sort().join("-");
      if (seen.has(key)) continue;
      seen.add(key);
      links.push({
        id: key, a: id, b: other,
        base_ms: 4 + dist * 0.35,
        x: (nodes[id].x + nodes[other].x) / 2,
        y: (nodes[id].y + nodes[other].y) / 2,
      });
    }
  }
  const systems = [];
  for (let s = 0; s < 8; s++) {
    const storm = s % 2 === 1;
    systems.push({
      kind: storm ? "storm" : "front",
      x: 10 + rng() * 80, y: 10 + rng() * 80,
      vx: (rng() - 0.5) * (storm ? 0.10 : 0.06),
      vy: (rng() - 0.5) * (storm ? 0.08 : 0.05),
      radius: storm ? 13 + rng() * 7 : 34 + rng() * 14,
      intensity_ms: storm ? 90 + rng() * 80 : 35 + rng() * 30,
      born: s * 70 - 60,                 // staggered, some already alive at t=0
      life: storm ? 220 + rng() * 120 : 340 + rng() * 160,
    });
  }
  return { nodes, links, systems };
}

/* ---------- weather model (CONTRACT gaussian / envelope) ---------- */
function envelope(sys, t) {
  const age = t - sys.born;
  if (age < 0 || age > sys.life) return 0;
  const frac = age / sys.life;
  if (frac < 0.2) return frac / 0.2;            // ramp up, first 20%
  if (frac > 0.7) return (1 - frac) / 0.3;      // decay, last 30%
  return 1;
}
function systemCentre(sys, t) {
  const age = Math.max(0, t - sys.born);
  return { x: sys.x + sys.vx * age, y: sys.y + sys.vy * age };
}
function latency(scenario, link, t) {
  let total = link.base_ms;
  for (const sys of scenario.systems) {
    const env = envelope(sys, t);
    if (env === 0) continue;
    const c = systemCentre(sys, t);
    const d = Math.hypot(link.x - c.x, link.y - c.y);
    total += sys.intensity_ms * env * Math.exp(-((d / sys.radius) ** 2));
  }
  return total; // always >= base_ms
}
function sample(scenario, link, t, rng, noise = 0.08) {
  const observed = latency(scenario, link, t) * Math.exp(gauss(rng) * noise);
  return Math.max(0.1, observed);
}

/* ---------- forecaster: noisy samples only, damped trend ---------- */
class Forecaster {
  constructor(links) {
    this.history = new Map(links.map(l => [l.id, []]));
    this.last = {};
  }
  observe(scenario, t, rng) {
    for (const link of scenario.links) {
      const v = sample(scenario, link, t, rng);
      this.history.get(link.id).push({ t, v });
      this.last[link.id] = v;
    }
  }
  predict(linkId, horizon) {
    const hist = this.history.get(linkId);
    if (!hist.length) return 1;
    const last = hist[hist.length - 1].v;
    const mean = hist.reduce((s, p) => s + p.v, 0) / hist.length;
    const recent = hist.slice(-8);
    let slope = 0;
    if (recent.length >= 2) { // least-squares slope over recent samples
      const mt = recent.reduce((s, p) => s + p.t, 0) / recent.length;
      const mv = recent.reduce((s, p) => s + p.v, 0) / recent.length;
      let num = 0, den = 0;
      for (const p of recent) { num += (p.t - mt) * (p.v - mv); den += (p.t - mt) ** 2; }
      slope = den ? num / den : 0;
    }
    const damped = last + (slope * horizon) / (1 + horizon / 120);
    const w = horizon / (horizon + 240);        // blend toward long-run mean
    return Math.max(1, (1 - w) * damped + w * mean);
  }
}

/* ---------- routing ---------- */
function dijkstra(scenario, weights, src, dst) {
  const adj = new Map(Object.keys(scenario.nodes).map(id => [id, []]));
  for (const l of scenario.links) {
    adj.get(l.a).push([l.b, l]); adj.get(l.b).push([l.a, l]);
  }
  const dist = { [src]: 0 }, prev = {}, done = new Set();
  while (true) {
    let u = null, best = Infinity;
    for (const id of Object.keys(dist)) {
      if (!done.has(id) && dist[id] < best) { best = dist[id]; u = id; }
    }
    if (u === null) break;
    if (u === dst) break;
    done.add(u);
    for (const [v, link] of adj.get(u)) {
      const nd = dist[u] + (weights[link.id] ?? Infinity);
      if (nd < (dist[v] ?? Infinity)) { dist[v] = nd; prev[v] = [u, link.id]; }
    }
  }
  if (!(dst in dist)) return null;
  const pathNodes = [dst], pathLinks = [];
  let cur = dst;
  while (cur !== src) {
    const [p, linkId] = prev[cur];
    pathLinks.unshift(linkId); pathNodes.unshift(p); cur = p;
  }
  return { nodes: pathNodes, links: pathLinks, cost: dist[dst] };
}
function trueRouteCost(scenario, pathLinks, tDepart) {
  let arrival = tDepart, total = 0;
  for (const id of pathLinks) {
    const link = scenario.links.find(l => l.id === id);
    const ms = latency(scenario, link, arrival);
    total += ms; arrival += ms / 1000;
  }
  return total;
}

/* ---------- status in words ---------- */
function status(ms) {
  if (ms < 25) return ["Calm", "calm", "#2e8b6e"];
  if (ms < 60) return ["Breezy", "breezy", "#c9a227"];
  if (ms < 120) return ["Rough", "rough", "#d97742"];
  return ["Stormy", "stormy", "#b3402e"];
}
const fmt = ms => ms.toFixed(1) + " ms";

/* ---------- app state ---------- */
const $ = id => document.getElementById(id);
const els = {};
["loading", "map", "chart", "clock", "play", "step", "reset", "speed",
 "src", "dst", "link-select", "readout", "routes", "link-rows"]
  .forEach(id => els[id] = $(id));

let scenario, forecaster, sampleRng, t, playing, lastFrame, lastObserved;
let pendingForecasts, scored, actualHistory, issuedForSelected;
let routes = { reactive: null, forecast: null };

function reset() {
  scenario = makeScenario(42);
  forecaster = new Forecaster(scenario.links);
  sampleRng = mulberry32(1234);
  t = 0; playing = false; lastObserved = -Infinity;
  pendingForecasts = []; scored = { n: 0, maeModel: 0, maePersist: 0 };
  actualHistory = new Map(scenario.links.map(l => [l.id, []]));
  issuedForSelected = [];
  observe();
  updatePlayButton();
  refresh();
}

function observe() {
  forecaster.observe(scenario, t, sampleRng);
  lastObserved = t;
  for (const link of scenario.links) {
    actualHistory.get(link.id).push({ t, v: latency(scenario, link, t) });
    pendingForecasts.push({
      linkId: link.id, validAt: t + HORIZON,
      pred: forecaster.predict(link.id, HORIZON),
      persist: forecaster.last[link.id],
    });
  }
  const sel = els["link-select"].value;
  if (sel) {
    issuedForSelected.push({
      validAt: t + HORIZON, pred: forecaster.predict(sel, HORIZON),
    });
  }
  // score forecasts whose valid time has arrived, honestly, either way
  pendingForecasts = pendingForecasts.filter(f => {
    if (f.validAt > t) return true;
    const link = scenario.links.find(l => l.id === f.linkId);
    const actual = latency(scenario, link, f.validAt);
    scored.n += 1;
    scored.maeModel += Math.abs(f.pred - actual);
    scored.maePersist += Math.abs(f.persist - actual);
    return false;
  });
}

function advance(dt) {
  t += dt;
  if (t >= DURATION) { reset(); return; }
  if (t - lastObserved >= OBSERVE_EVERY) observe();
  refresh();
}

/* ---------- drawing ---------- */
function drawMap() {
  const ctx = els.map.getContext("2d");
  const W = els.map.width, H = els.map.height, pad = 46;
  const px = x => pad + (x / 100) * (W - 2 * pad);
  const py = y => pad + (y / 100) * (H - 2 * pad);
  ctx.clearRect(0, 0, W, H);

  // weather blobs: radial gradients, fronts broad/slate, storms tight/red
  for (const sys of scenario.systems) {
    const env = envelope(sys, t);
    if (env === 0) continue;
    const c = systemCentre(sys, t);
    const r = (sys.radius / 100) * (W - 2 * pad) * 1.6;
    const grad = ctx.createRadialGradient(px(c.x), py(c.y), 0, px(c.x), py(c.y), r);
    const rgb = sys.kind === "storm" ? "179,64,46" : "70,110,160";
    grad.addColorStop(0, `rgba(${rgb},${0.42 * env})`);
    grad.addColorStop(1, `rgba(${rgb},0)`);
    ctx.fillStyle = grad;
    ctx.beginPath(); ctx.arc(px(c.x), py(c.y), r, 0, Math.PI * 2); ctx.fill();
    ctx.fillStyle = "rgba(29,36,48,.75)";
    ctx.font = "600 13px system-ui, sans-serif";
    ctx.textAlign = "center";
    ctx.fillText(sys.kind === "storm" ? "STORM" : "front", px(c.x), py(c.y) - 6);
  }

  const sel = els["link-select"].value;
  for (const link of scenario.links) {
    const ms = latency(scenario, link, t);
    const [, , colour] = status(ms);
    const a = scenario.nodes[link.a], b = scenario.nodes[link.b];
    if (link.id === sel) {
      ctx.strokeStyle = "#ffffff"; ctx.lineWidth = 9;
      ctx.beginPath(); ctx.moveTo(px(a.x), py(a.y)); ctx.lineTo(px(b.x), py(b.y)); ctx.stroke();
    }
    ctx.strokeStyle = colour;
    ctx.lineWidth = ms < 25 ? 2.5 : ms < 60 ? 3.5 : ms < 120 ? 5 : 7;
    ctx.beginPath(); ctx.moveTo(px(a.x), py(a.y)); ctx.lineTo(px(b.x), py(b.y)); ctx.stroke();
  }

  // routes: reactive dashed purple, forecast solid teal, slightly offset
  const drawRoute = (route, colour, dash, offset) => {
    if (!route) return;
    ctx.strokeStyle = colour; ctx.lineWidth = 4; ctx.setLineDash(dash);
    ctx.beginPath();
    route.nodes.forEach((id, idx) => {
      const n = scenario.nodes[id];
      const x = px(n.x) + offset, y = py(n.y) + offset;
      idx === 0 ? ctx.moveTo(x, y) : ctx.lineTo(x, y);
    });
    ctx.stroke(); ctx.setLineDash([]);
  };
  drawRoute(routes.reactive, "#7c4dbd", [9, 6], -5);
  drawRoute(routes.forecast, "#0f5e63", [], 5);

  for (const node of Object.values(scenario.nodes)) {
    const isEnd = node.id === els.src.value || node.id === els.dst.value;
    ctx.fillStyle = isEnd ? "#0f5e63" : "#fffdf7";
    ctx.strokeStyle = "#1d2430"; ctx.lineWidth = 2;
    ctx.beginPath(); ctx.arc(px(node.x), py(node.y), isEnd ? 13 : 10, 0, Math.PI * 2);
    ctx.fill(); ctx.stroke();
    ctx.fillStyle = isEnd ? "#ffffff" : "#1d2430";
    ctx.font = "700 11px system-ui, sans-serif"; ctx.textAlign = "center";
    ctx.fillText(node.id, px(node.x), py(node.y) + 4);
  }
}

function drawChart() {
  const ctx = els.chart.getContext("2d");
  const W = els.chart.width, H = els.chart.height, pad = 34;
  ctx.clearRect(0, 0, W, H);
  const sel = els["link-select"].value;
  const actual = (actualHistory.get(sel) || []).filter(p => p.t >= t - 300);
  const observed = (forecaster.history.get(sel) || []).filter(p => p.t >= t - 300);
  const issued = issuedForSelected.filter(p => p.validAt >= t - 300 && p.validAt <= t + HORIZON);
  const all = [...actual, ...observed, ...issued.map(p => ({ v: p.pred }))];
  const maxV = Math.max(40, ...all.map(p => p.v)) * 1.15;
  const x0 = Math.max(0, t - 300), x1 = t + HORIZON;
  const px = tt => pad + ((tt - x0) / (x1 - x0)) * (W - 2 * pad);
  const py = v => H - pad - (v / maxV) * (H - 2 * pad);

  ctx.strokeStyle = "#ddd5c3"; ctx.lineWidth = 1;
  ctx.beginPath(); ctx.moveTo(pad, py(0)); ctx.lineTo(W - pad, py(0)); ctx.stroke();
  ctx.fillStyle = "#5b6472"; ctx.font = "11px system-ui, sans-serif"; ctx.textAlign = "left";
  ctx.fillText("0 ms", 4, py(0));
  ctx.fillText(Math.round(maxV) + " ms", 4, py(maxV / 1.15) + 4);
  ctx.fillText("now", px(t) - 10, H - 10);
  ctx.strokeStyle = "#c9c2ae"; ctx.setLineDash([4, 4]);
  ctx.beginPath(); ctx.moveTo(px(t), pad / 2); ctx.lineTo(px(t), H - pad); ctx.stroke();
  ctx.setLineDash([]);

  ctx.strokeStyle = "#1d2430"; ctx.lineWidth = 2.5; ctx.beginPath();
  actual.forEach((p, i) => i === 0 ? ctx.moveTo(px(p.t), py(p.v)) : ctx.lineTo(px(p.t), py(p.v)));
  ctx.stroke();

  ctx.fillStyle = "#d97742";
  for (const p of observed) { ctx.beginPath(); ctx.arc(px(p.t), py(p.v), 3, 0, Math.PI * 2); ctx.fill(); }

  ctx.strokeStyle = "#0f5e63"; ctx.lineWidth = 2; ctx.setLineDash([6, 4]); ctx.beginPath();
  issued.forEach((p, i) => i === 0 ? ctx.moveTo(px(p.validAt), py(p.pred)) : ctx.lineTo(px(p.validAt), py(p.pred)));
  ctx.stroke(); ctx.setLineDash([]);

  ctx.fillStyle = "#1d2430"; ctx.fillText("— actual", pad, 16);
  ctx.fillStyle = "#d97742"; ctx.fillText("• observed (noisy)", pad + 70, 16);
  ctx.fillStyle = "#0f5e63"; ctx.fillText("- - forecast for that time", pad + 200, 16);
}

/* ---------- panels / table ---------- */
function computeRoutes() {
  const forecastWeights = {};
  for (const l of scenario.links) forecastWeights[l.id] = forecaster.predict(l.id, HORIZON);
  routes.reactive = dijkstra(scenario, forecaster.last, els.src.value, els.dst.value);
  routes.forecast = dijkstra(scenario, forecastWeights, els.src.value, els.dst.value);
}

function refresh() {
  computeRoutes();
  els.clock.textContent = `t = ${Math.floor(t)} s of ${DURATION} s (simulated)`;
  drawMap(); drawChart();

  const sel = els["link-select"].value;
  const link = scenario.links.find(l => l.id === sel);
  const nowMs = latency(scenario, link, t);
  const [word] = status(nowMs);
  const pred = forecaster.predict(sel, HORIZON);
  const persist = forecaster.last[sel];
  const maeM = scored.n ? scored.maeModel / scored.n : null;
  const maeP = scored.n ? scored.maePersist / scored.n : null;
  const skill = maeM !== null && maeP > 0 ? 1 - maeM / maeP : null;
  els.readout.innerHTML = [
    ["Link", `${link.a} – ${link.b} (base ${fmt(link.base_ms)})`],
    ["Actual now", `${fmt(nowMs)} — ${word}`],
    ["Last observed", fmt(persist)],
    [`Forecast +${HORIZON} s`, `${fmt(pred)} — ${status(pred)[0]}`],
    ["Persistence +60 s", fmt(persist)],
    ["Scored forecasts", String(scored.n)],
    ["Forecast MAE", maeM === null ? "not yet scored" : fmt(maeM)],
    ["Persistence MAE", maeP === null ? "not yet scored" : fmt(maeP)],
    ["Skill vs persistence", skill === null ? "—" : skill.toFixed(3) + (skill < 0 ? " (worse — reported as-is)" : "")],
  ].map(([k, v]) => `<dt>${k}</dt><dd>${v}</dd>`).join("");

  const routeRow = (label, route) => route
    ? `<dt>${label}</dt><dd>${route.nodes.join(" → ")} · true cost now ${fmt(trueRouteCost(scenario, route.links, t))}</dd>`
    : `<dt>${label}</dt><dd>no route</dd>`;
  els.routes.innerHTML =
    routeRow("Reactive (last observed)", routes.reactive) +
    routeRow(`Forecast (+${HORIZON} s)`, routes.forecast) +
    `<dt>Same route?</dt><dd>${routes.reactive && routes.forecast &&
      routes.reactive.nodes.join() === routes.forecast.nodes.join() ? "yes" : "no — forecast routes differently"}</dd>`;

  els["link-rows"].innerHTML = scenario.links.map(l => {
    const ms = latency(scenario, l, t);
    const [w, cls] = status(ms);
    const f = forecaster.predict(l.id, HORIZON);
    return `<tr class="${l.id === sel ? "selected" : ""}">
      <td>${l.a} – ${l.b}</td><td>${fmt(ms)}</td>
      <td class="status ${cls}">${w}</td><td>${fmt(f)} (${status(f)[0]})</td></tr>`;
  }).join("");
}

/* ---------- controls ---------- */
function updatePlayButton() {
  els.play.textContent = playing ? "Pause" : "Play";
  els.play.setAttribute("aria-pressed", String(playing));
}
function togglePlay() { playing = !playing; lastFrame = null; updatePlayButton(); }

function frame(now) {
  if (playing) {
    if (lastFrame !== null) {
      const speed = parseFloat(els.speed.value);
      // reduced motion: advance in calm discrete steps, no smooth drift
      advance(reducedMotion ? 0 : Math.min(0.1, (now - lastFrame) / 1000) * 6 * speed);
    }
    lastFrame = now;
  }
  requestAnimationFrame(frame);
}
let reducedTimer = null;
function syncReducedTimer() {
  if (reducedTimer) { clearInterval(reducedTimer); reducedTimer = null; }
  if (reducedMotion && playing) {
    reducedTimer = setInterval(() => advance(OBSERVE_EVERY), 900);
  }
}

els.play.addEventListener("click", () => { togglePlay(); syncReducedTimer(); });
els.step.addEventListener("click", () => { playing = false; updatePlayButton(); syncReducedTimer(); advance(OBSERVE_EVERY); });
els.reset.addEventListener("click", () => { reset(); syncReducedTimer(); });
els.speed.addEventListener("change", refresh);
els.src.addEventListener("change", refresh);
els.dst.addEventListener("change", refresh);
els["link-select"].addEventListener("change", () => { issuedForSelected = []; refresh(); });

document.addEventListener("keydown", e => {
  const tag = (e.target.tagName || "").toLowerCase();
  if (tag === "select" || tag === "input" || tag === "textarea") return;
  if (e.code === "Space" && tag !== "button") { e.preventDefault(); togglePlay(); syncReducedTimer(); }
  else if (e.key === "ArrowRight") { playing = false; updatePlayButton(); syncReducedTimer(); advance(OBSERVE_EVERY); }
  else if (e.key === "r" || e.key === "R") { reset(); syncReducedTimer(); }
  else if (e.key === "[" || e.key === "]") {
    const sel = els["link-select"];
    const n = sel.options.length;
    sel.selectedIndex = (sel.selectedIndex + (e.key === "]" ? 1 : -1) + n) % n;
    issuedForSelected = []; refresh();
  }
});

/* ---------- boot: loading state first, then the map ---------- */
function boot() {
  const probe = makeScenario(42);
  const nodeIds = Object.keys(probe.nodes);
  for (const id of nodeIds) {
    els.src.add(new Option(id, id));
    els.dst.add(new Option(id, id));
  }
  els.src.value = nodeIds[0];
  els.dst.value = nodeIds[nodeIds.length - 1];
  for (const l of probe.links) els["link-select"].add(new Option(`${l.a} – ${l.b}`, l.id));

  // Let the loading state paint before building the simulation.
  requestAnimationFrame(() => setTimeout(() => {
    reset();
    els.loading.hidden = true;
    els.map.hidden = false;
    refresh();
    requestAnimationFrame(frame);
  }, reducedMotion ? 60 : 350));
}
boot();
