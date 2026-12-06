
// ---------------------------------------------------------------- draw ----
// ---- the widths, from the room the roads leave on screen (openmobisim's) ----
// ROOM: the screen space (px) each drawn road direction has around it where the roads are dense: the screen is cut
// into cells of ROOM_CELL px, each cell's length of drawn road directions summed, and the room is 2 x cell area
// / that length at the cells' 75th percentile. Kept in metres from the last still frame.
const ROOM_CELL = 128, ROOM_SHARE = 0.15, WFLOOR = 1.0, WCAP = 18;
let ROOM_M = 0, EXPORTING = false;
const BASE_FLOOR = [0.6, 0.85];
function measureRoom(cand) {
  const C = ROOM_CELL, nx = Math.ceil(W / C), ny = Math.ceil(H / C), cells = new Float64Array(nx * ny);
  const lim = Math.min(Math.max(classLimit(), ZOOM.limits[1]), ZOOM.roads), bit = MODE_BIT[S.mode];
  for (const l of cand) {
    if (CLS[l] > lim || CON[l] || !(LM[l] & bit)) continue;
    for (let v = VS[l]; v < VS[l + 1] - 1; v++) {
      const ax = sx(X[v]), ay = sy(Y[v]), bx = sx(X[v + 1]), by = sy(Y[v + 1]), d = Math.hypot(bx - ax, by - ay);
      const n = Math.max(1, Math.ceil(d / (C / 2)));
      for (let i = 0; i < n; i++) {
        const t = (i + 0.5) / n, x = ax + (bx - ax) * t, y = ay + (by - ay) * t;
        if (x >= 0 && y >= 0 && x < W && y < H) cells[Math.floor(y / C) * nx + Math.floor(x / C)] += d / n;
      }
    }
  }
  const used = []; for (const c of cells) if (c > 0) used.push(c);
  if (!used.length) return;
  used.sort((a, b) => a - b);
  ROOM_M = 2 * C * C / used[Math.floor(0.75 * (used.length - 1))] * S.mpp;
}
function roomPx() { return ROOM_M > 0 ? ROOM_M / S.mpp : 40; }
const ROOM_KNEE = 32;
function ribbonMaxDrawn() { const r = roomPx(); return Math.max(2.5, Math.min(WCAP, ROOM_SHARE * Math.min(r, ROOM_KNEE) * Math.sqrt(Math.max(r, ROOM_KNEE) / ROOM_KNEE))); }
function ribbonMax() { return Math.max(WFLOOR, ribbonMaxDrawn()); }
let GAP = 2;
function ribbonOffset(l, w) { return GAP / 2 + w / 2; }
// Each car link's capacity over the large roads' (the 99th percentile of the car links' capacities; 1 without a
// limit), for the base lines' tiers; and its place on a log scale between the small roads' capacity and the large
// roads', for openmobisim's ribbon by road capacity.
const CAPS = (() => { const c = []; for (let l = 0; l < NL; l++) if ((LM[l] & CAR) && CAP[l] > 0) c.push(CAP[l]); return c; })();
const RR = (() => {
  if (!CAPS.length) return null;
  const ref = percentile(CAPS, 0.99), out = new Float32Array(NL);
  for (let l = 0; l < NL; l++) out[l] = !(LM[l] & CAR) ? 0 : CAP[l] > 0 ? CAP[l] / ref : 1;
  return out;
})();
const RLOG = (() => {
  if (!RR) return null;
  const hi = percentile(CAPS, 0.99), lo = Math.min(percentile(CAPS, 0.05), hi / 8), out = new Float32Array(NL);
  for (let l = 0; l < NL; l++) out[l] = !(LM[l] & CAR) ? 0 : CAP[l] > 0 ? Math.max(0, Math.min(1, Math.log(CAP[l] / lo) / Math.log(hi / lo))) : 1;
  return out;
})();
const RIBBON_EXTRA = 1, RIBBON_SMALL = 0.2;
function ribbonTop() { return Math.min(WCAP, ribbonMax() + RIBBON_EXTRA); }
function ribbonWidthOf(f) { return WFLOOR + (ribbonTop() - WFLOOR) * (RIBBON_SMALL + (1 - RIBBON_SMALL) * f); }
// A ribbon's width: by road capacity, openmobisim's rule (its place on the log scale above); by a flow or another
// number, in proportion to it, from 0.75 px to the widest the room leaves at the largest value; one width for all.
function ribbonWidth(l) {
  if (!WQ) return ribbonWidthOf(0.35);
  if (WQ.capacity) return ribbonWidthOf(RLOG ? RLOG[l] : 1);
  const v = WQ.values[l];
  return 0.75 + (ribbonTop() - 0.75) * Math.max(0, Math.min(1, (Number.isNaN(v) ? 0 : v) / WMAX));
}
const BASE_WIDTHS = CLASSED ? META.road_tiers : [0.5, 0.8, 1.2, 2.0, 3.0];
function baseOf(l) {
  if (!CLASSED) return BASE_WIDTHS.length - 1 - CLS[l];
  if (!(LM[l] & CAR) || !RR) return 0;
  let t = 1; for (const b of META.road_tier_bounds) if (RR[l] >= b) t++;
  return t;
}
// Which links get a ribbon now (DRAWN), the colour scale's ends and the widest value: worked out once per choice.
let DRAWN = new Uint8Array(NL), VHIGH = Infinity;
function refresh() {
  const bit = MODE_BIT[S.mode], r = RES[S.mode], flow = r && r.flow;
  Q = quantities(S.mode).find((q) => q.key === S.colour) || null;
  WQ = widths(S.mode).find((q) => q.key === S.width && q.key !== "none") || null;
  const result = (Q && Q.result) || (WQ && WQ.result), qv = [], wv = [], fv = [];
  for (let l = 0; l < NL; l++) {
    let on = S.ly.links && !CON[l] && (LM[l] & bit) && (Q || WQ) && !(result && !(flow && flow[l] > 0));
    if (on && Q) { const v = Q.values[l]; on = Q.scale === "cat" ? v !== NONE : !Number.isNaN(v); }
    if (on && WQ && !WQ.capacity) on = !Number.isNaN(WQ.values[l]);
    DRAWN[l] = on ? 1 : 0;
    if (!on) continue;
    if (Q && Q.scale !== "cat") qv.push(Q.values[l]);
    if (WQ && !WQ.capacity) wv.push(WQ.values[l]);
    if (flow) fv.push(flow[l]);
  }
  // The volume's ramp up to the 99th percentile (openmobisim's), a number's from its least to its 99th percentile.
  QHI = Math.max(1e-9, percentile(qv, 0.99)); QLO = Q && Q.scale === "linear" ? percentile(qv, 0) : 0;
  if (Q && Q.scale === "linear" && QHI <= QLO) QHI = QLO + 1;
  WMAX = wv.length ? Math.max(1e-9, Math.max(...wv.slice(0, 1), percentile(wv, 1))) : 1;
  VHIGH = fv.length ? percentile(fv, 0.95) : Infinity;
  CATS = Q && Q.scale === "cat" ? categoryColours(Q.names) : [];
}
// Link l's colour, as its place in palette().
function colourIndex(l) {
  if (!Q) return 0;
  const v = Q.values[l];
  if (Q.scale === "cat") return v;
  if (Q.scale === "bands") {
    // openmobisim's floor: a car link whose cars lose under FLOOR seconds each is in the first band.
    if (Q.floor) { const r = RES[S.mode]; if ((r.time_min[l] - r.free_flow_min[l]) * 60 < FLOOR) return 0; }
    return band(v, Q.edges);
  }
  if (Q.scale === "sqrt") return Math.max(0, Math.min(NCOL - 1, Math.round(Math.sqrt(Math.min(Math.max(v, 0), QHI) / QHI) * (NCOL - 1))));
  return Math.max(0, Math.min(NCOL - 1, Math.round((v - QLO) / (QHI - QLO) * (NCOL - 1))));
}
function palette() { return !Q ? [TH.ramp_volume[2]] : Q.scale === "bands" ? TH.bands : Q.scale === "cat" ? CATS : TABLES.volume; }
let PX = new Float32Array(4096), PY = new Float32Array(4096);
function ensure(n) { if (PX.length < n) { PX = new Float32Array(n * 2); PY = new Float32Array(n * 2); } }
// Move the n points in PX/PY to the right of travel by `off` pixels, by vertex normals, averaged, mitred at a bend.
function offsetLine(n, off) {
  if (off === 0 || n < 2) return;
  const nx = new Float32Array(n), ny = new Float32Array(n), fx = new Float32Array(n), fy = new Float32Array(n);
  for (let i = 0; i < n - 1; i++) {
    const dx = PX[i + 1] - PX[i], dy = PY[i + 1] - PY[i], m = Math.hypot(dx, dy);
    if (m < 1e-6) continue;
    const ux = -dy / m, uy = dx / m;
    nx[i] += ux; ny[i] += uy; nx[i + 1] += ux; ny[i + 1] += uy;
    if (fx[i] === 0 && fy[i] === 0) { fx[i] = ux; fy[i] = uy; }
    fx[i + 1] = ux; fy[i + 1] = uy;
  }
  for (let i = 0; i < n; i++) {
    let m = Math.hypot(nx[i], ny[i]), ax = nx[i], ay = ny[i], k = 1;
    if (m < 0.35) { ax = fx[i]; ay = fy[i]; m = Math.hypot(ax, ay) || 1; }
    else if (i > 0 && i < n - 1) k = Math.min(2, 2 / m);
    PX[i] += ax / m * off * k; PY[i] += ay / m * off * k;
  }
}
// Screen-space polyline of link l, offset to the right of travel by `off` pixels, thinned to ~`gap` px.
function screenLine(l, off, gap) {
  const v0 = VS[l], v1 = VS[l + 1]; ensure(v1 - v0 + 2);
  let n = 0, lx = 0, ly = 0;
  for (let v = v0; v < v1; v++) {
    const x = sx(X[v]), y = sy(Y[v]);
    if (n === 0 || v === v1 - 1 || Math.abs(x - lx) + Math.abs(y - ly) >= gap) { PX[n] = x; PY[n] = y; n++; lx = x; ly = y; }
  }
  offsetLine(n, off);
  return n;
}
function addLine(path, l, off, gap) {
  const n = screenLine(l, off, gap);
  if (n < 2) return 0;
  path.moveTo(PX[0], PY[0]); for (let i = 1; i < n; i++) path.lineTo(PX[i], PY[i]);
  return n;
}
let MOVING = false, LAYER_ALPHA = 1;
const DIM_ALPHA = 0.16;
// Whether link l carries enough flow to be drawn beyond this zoom's classes; whether it is drawn only faint (another
// mode's link, a path at an overview); whether its ribbon is drawn. The drawing and the pointer read the same rules.
function busyAt(l, lim) { const r = RES[S.mode]; return DRAWN[l] && r && r.flow && (r.flow[l] >= VHIGH * (S.mpp > 8 ? 1 : 0.4) || CLS[l] <= lim); }
function faintAt(l, lim) { return !(LM[l] & MODE_BIT[S.mode]) || (CLS[l] > lim && !busyAt(l, lim) && !(classLimit() >= ALL_CLASSES && S.mpp < 2.5)) || (!isRoad(l) && S.mpp > 2.5 && !DRAWN[l]); }
function ribbonAt(l, lim) { return DRAWN[l] && !faintAt(l, lim) && (CLS[l] <= lim || busyAt(l, lim) || NL < 5000); }
function hasRibbon(l) { return DRAWN[l] === 1; }
function draw() {
  ctx.setTransform(DPR, 0, 0, DPR, 0, 0);
  ctx.fillStyle = TH.surface; ctx.fillRect(0, 0, W, H);
  const hw = W / 2 * S.mpp, hh = H / 2 * S.mpp, pad = 8 * S.mpp;
  const cand = candidates(S.cx - hw - pad, S.cy - hh - pad, S.cx + hw + pad, S.cy + hh + pad);
  const lim = classLimit() - (MOVING ? ZOOM.moving : 0), gap = MOVING ? 3 : 1.2;
  if (!MOVING && !EXPORTING) measureRoom(cand);
  GAP = Math.max(1, Math.min(4, ribbonMaxDrawn() / 5));
  const dimming = S.pair >= 0;
  if (S.ly.zones && HAS_ZONES) drawZones();
  const base = BASE_WIDTHS.map(() => new Path2D()), faint = new Path2D(), buckets = new Map();
  for (const l of cand) {
    if (CON[l]) continue;  // connectors: their own layer
    if (faintAt(l, lim) && !ribbonAt(l, lim)) { if (!MOVING) addLine(faint, l, 0, gap); continue; }
    addLine(base[baseOf(l)], l, 0, gap);
    if (ribbonAt(l, lim)) {
      const w = ribbonWidth(l), wi = Math.min(127, Math.round(w * 2)), key = colourIndex(l) * 128 + wi;
      let b = buckets.get(key); if (!b) { b = new Path2D(); buckets.set(key, b); }
      addLine(b, l, ribbonOffset(l, w), gap);
    }
  }
  ctx.lineCap = "round"; ctx.lineJoin = "round";
  ctx.globalAlpha = 0.8; ctx.strokeStyle = TH.base; ctx.lineWidth = 0.55; ctx.stroke(faint); ctx.globalAlpha = 1;
  ctx.strokeStyle = TH.base; for (let t = 0; t < BASE_WIDTHS.length; t++) { const far = S.mpp > 6; ctx.lineWidth = Math.max(BASE_FLOOR[far ? 0 : 1], (far ? 0.5 : 0.9) * BASE_WIDTHS[t]); ctx.stroke(base[t]); }
  const keys = [...buckets.keys()].sort((a, b) => a - b), tbl = palette();
  const back = dimming ? DIM_ALPHA : 1;
  ctx.globalAlpha = back;
  if (TH.glow && !dimming) { for (const k of keys) { const w = (k & 127) / 2; ctx.strokeStyle = tbl[k >> 7]; ctx.globalAlpha = 0.14; ctx.lineWidth = w + Math.min(w * 1.8, GAP * 0.8); ctx.stroke(buckets.get(k)); } ctx.globalAlpha = back; }
  else if (!MOVING) { for (const k of keys) { ctx.strokeStyle = TH.surface; ctx.lineWidth = (k & 127) / 2 + 1; ctx.stroke(buckets.get(k)); } }
  for (const k of keys) { ctx.strokeStyle = tbl[k >> 7]; ctx.lineWidth = (k & 127) / 2; ctx.stroke(buckets.get(k)); }
  ctx.globalAlpha = 1;
  if (!MOVING && S.mpp < 3 && S.ly.links && !dimming) drawChevrons(cand, lim);
  LAYER_ALPHA = dimming ? DIM_ALPHA : 1;
  if (S.ly.bike && FLOWS.bike && S.mode !== "bike") drawFlow(cand, FLOWS.bike, TH.modes[1], [9, 5]);
  if (S.ly.walk && FLOWS.walk && S.mode !== "walk") drawFlow(cand, FLOWS.walk, TH.modes[2], [2, 4]);
  ctx.globalAlpha = LAYER_ALPHA;
  if (S.ly.connectors && HAS_CONNECTORS) drawConnectors(cand);
  if (S.ly.transit && HAS_TRANSIT) drawTransit();
  if (HAS_ZONES) drawZoneMarks();
  ctx.globalAlpha = 1; LAYER_ALPHA = 1;
  if (S.pair >= 0) drawTrips();
  if (S.picking) drawPick();
  highlight(S.link, TH.ink, 3); if (S.hover !== S.link) highlight(S.hover, TH.ink2, 2);
  if (S.sel) highlightItem(S.sel);
  highlightItem(S.hoverItem);
  drawScale();
}
// ---- the zones: outlines, their points, their ids ----
function zonePath(z) { const p = ZONE_POLY[z], path = new Path2D(); if (p.length < 6) return null; path.moveTo(sx(p[0]), sy(p[1])); for (let i = 2; i < p.length; i += 2) path.lineTo(sx(p[i]), sy(p[i + 1])); path.closePath(); return path; }
function drawZones() {
  for (let z = 0; z < NZ; z++) {
    const path = zonePath(z); if (!path) continue;
    ctx.globalAlpha = 0.2; ctx.fillStyle = TH.base; ctx.fill(path);
    ctx.globalAlpha = 1; ctx.strokeStyle = TH.muted; ctx.lineWidth = 0.8; ctx.stroke(path);
  }
}
// A zone's mark by its kind (A.zk), as the figures draw them: a zone on a network node a square, a centroid a star, an
// outside zone on a network node (a gateway or station at the study area's edge) a diamond; the ids where few or
// zoomed in. Drawn on any context, the map's or a legend's.
function zoneShape(c2d, kind, x, y) {
  c2d.beginPath();
  if (kind === 1) { for (let i = 0; i < 10; i++) { const a = -Math.PI / 2 + i * Math.PI / 5, q = i % 2 ? 7 * 0.45 : 7; i ? c2d.lineTo(x + q * Math.cos(a), y + q * Math.sin(a)) : c2d.moveTo(x + q * Math.cos(a), y + q * Math.sin(a)); } }
  else if (kind === 2) { c2d.moveTo(x, y - 6); c2d.lineTo(x + 6, y); c2d.lineTo(x, y + 6); c2d.lineTo(x - 6, y); }
  else { c2d.moveTo(x - 3.5, y - 3.5); c2d.lineTo(x + 3.5, y - 3.5); c2d.lineTo(x + 3.5, y + 3.5); c2d.lineTo(x - 3.5, y + 3.5); }
  c2d.closePath(); c2d.fillStyle = TH.ink; c2d.fill(); c2d.strokeStyle = TH.surface; c2d.lineWidth = 1; c2d.stroke();
}
function drawZoneMarks() {
  const label = S.ly.zones && (NZ <= 60 || S.mpp < 3);
  ctx.font = "10.5px " + FONT; ctx.textAlign = "left"; ctx.textBaseline = "alphabetic";
  for (let z = 0; z < NZ; z++) {
    const x = sx(ZX[z]), y = sy(ZY[z]);
    if (x < -20 || y < -20 || x > W + 20 || y > H + 20) continue;
    const centroid = A.zk[z] === 1;
    if (centroid ? !S.ly.connectors : !S.ly.zones) continue;
    zoneShape(ctx, A.zk[z], x, y);
    if (label && LAYER_ALPHA === 1) { ctx.lineWidth = 3; ctx.strokeStyle = TH.surface; ctx.strokeText(ZONE_IDS[z], x + 7, y - 6); ctx.fillStyle = TH.ink2; ctx.fillText(ZONE_IDS[z], x + 7, y - 6); }
  }
}
function connectorShown(l) { return CON[l] && (LM[l] & MODE_BIT[S.mode]); }
function drawConnectors(cand) {
  const p = new Path2D(); for (const l of cand) if (connectorShown(l)) addLine(p, l, 0, 0.5);
  ctx.setLineDash([4, 3]); ctx.strokeStyle = TH.muted; ctx.lineWidth = 0.9; ctx.stroke(p); ctx.setLineDash([]);
}
// The cyclists' and the walkers' flows of a run, drawn over another mode's links (openmobisim's layers): a line's
// width from 1 px, the full 8 px at FULL per hour and above, FULL the 99th percentile of the layer's flows.
function flowLayer(mode, bit) {
  const r = RES[mode]; if (!r || !r.flow) return null;
  const pos = []; for (let l = 0; l < NL; l++) if (r.flow[l] > 0 && !CON[l]) pos.push(r.flow[l]);
  return pos.length ? { v: r.flow, bit, twin: twinOf(bit), full: Math.max(1e-9, percentile(pos, 0.99)), mode } : null;
}
const FLOWS = { bike: flowLayer("bike", BIKE), walk: flowLayer("walk", WALK) };
const FLOW_GAP = 1.5;
function flowWidth(f, l) { return 1 + 7 * Math.sqrt(Math.min(f.v[l], f.full) / f.full); }
function flowOffset(f, l, w) { return f.twin[l] >= 0 ? FLOW_GAP / 2 + w / 2 : 0; }
function drawFlow(cand, f, colour, dash) {
  const faint = new Path2D(), buckets = new Map();
  for (const l of cand) {
    if (!(LM[l] & f.bit) || CON[l]) continue;
    if (!(f.v[l] > 0)) { if (!MOVING) addLine(faint, l, 0, 0); continue; }
    const w = flowWidth(f, l), key = Math.round(w * 2);
    let p = buckets.get(key); if (!p) { p = new Path2D(); buckets.set(key, p); }
    addLine(p, l, flowOffset(f, l, key / 2), 0);
  }
  ctx.globalAlpha = 0.45 * LAYER_ALPHA; ctx.strokeStyle = colour; ctx.lineWidth = 0.6; ctx.stroke(faint); ctx.globalAlpha = LAYER_ALPHA;
  const keys = [...buckets.keys()].sort((a, b) => a - b);
  for (const k of keys) { ctx.strokeStyle = TH.surface; ctx.lineWidth = k / 2 + 1.4; ctx.stroke(buckets.get(k)); }
  ctx.setLineDash(S.ly.links ? dash : []);
  for (const k of keys) { ctx.strokeStyle = colour; ctx.lineWidth = k / 2; ctx.stroke(buckets.get(k)); }
  ctx.setLineDash([]); ctx.globalAlpha = 1;
}
// A transit hop between two stops: its width (px) by its riders per hour (before a run, by its vehicles per hour),
// its ends on screen moved to the right of its travel, so a line run both ways shows as two hops side by side.
let HOP_TOP = 0;
function hopTop() { if (!HOP_TOP) { for (let i = 0; i < A.ta.length; i++) HOP_TOP = Math.max(HOP_TOP, hopValue(i)); HOP_TOP = HOP_TOP || 1; } return HOP_TOP; }
function hopWidth(i, top) { return 1.2 + 6 * Math.sqrt(hopValue(i) / (top || hopTop())); }
function hopScreen(i, w) {
  const a = A.ta[i], b = A.tb[i], x0 = sx(A.tsx[a] * 0.1), y0 = sy(A.tsy[a] * 0.1), x1 = sx(A.tsx[b] * 0.1), y1 = sy(A.tsy[b] * 0.1);
  const d = Math.hypot(x1 - x0, y1 - y0) || 1, ox = -(y1 - y0) / d * (w / 2 + 0.5), oy = (x1 - x0) / d * (w / 2 + 0.5);
  return [x0 + ox, y0 + oy, x1 + ox, y1 + oy];
}
let STOP_MOST = 0;
function stopRadius(i) { if (!HAS_RIDERS) return 2.5; if (!STOP_MOST) { for (const b of A.tsb) if (b > STOP_MOST) STOP_MOST = b; STOP_MOST = STOP_MOST || 1; } return 2 + 4 * Math.sqrt((Number.isNaN(A.tsb[i]) ? 0 : A.tsb[i]) / STOP_MOST); }
function drawTransit() {
  const top = hopTop(), order = Array.from(A.ta, (_, i) => i).sort((a, b) => hopValue(a) - hopValue(b));
  for (const i of order) {  // busiest last, on top
    const w = hopWidth(i, top), [x0, y0, x1, y1] = hopScreen(i, w);
    const p = new Path2D(); p.moveTo(x0, y0); p.lineTo(x1, y1);
    ctx.strokeStyle = TH.surface; ctx.lineWidth = w + 1.4; ctx.stroke(p);
    ctx.strokeStyle = TH.kinds[A.tk[i]]; ctx.lineWidth = w; ctx.stroke(p);
  }
  const label = (STOPS.length <= 40 || S.mpp < 3) && LAYER_ALPHA === 1;
  ctx.font = "10.5px " + FONT; ctx.textAlign = "left"; ctx.textBaseline = "alphabetic";
  for (let i = 0; i < A.tsx.length; i++) {
    const x = sx(A.tsx[i] * 0.1), y = sy(A.tsy[i] * 0.1);
    if (x < -20 || y < -20 || x > W + 20 || y > H + 20) continue;
    const r = stopRadius(i);
    ctx.beginPath(); ctx.arc(x, y, r, 0, 6.2832); ctx.fillStyle = TH.surface; ctx.fill(); ctx.strokeStyle = TH.ink2; ctx.lineWidth = 1; ctx.stroke();
    if (label) { ctx.lineWidth = 3; ctx.strokeStyle = TH.surface; ctx.strokeText(STOPS[i], x + r + 3, y - r - 1); ctx.fillStyle = TH.ink2; ctx.fillText(STOPS[i], x + r + 3, y - r - 1); }
  }
}
function drawChevrons(cand, lim) {
  ctx.fillStyle = TH.surface; ctx.globalAlpha = 0.9;
  for (const l of cand) {
    if (!ribbonAt(l, lim)) continue;
    const n = screenLine(l, ribbonOffset(l, ribbonWidth(l)), 1.2); if (n < 2) continue;
    let len = 0; for (let i = 0; i < n - 1; i++) len += Math.hypot(PX[i + 1] - PX[i], PY[i + 1] - PY[i]); if (len < 26) continue;
    const m = (n - 1) >> 1, dx = PX[m + 1] - PX[m], dy = PY[m + 1] - PY[m], d = Math.hypot(dx, dy) || 1, tx = dx / d, ty = dy / d;
    const cx = (PX[m] + PX[m + 1]) / 2, cy = (PY[m] + PY[m + 1]) / 2, s = ribbonWidth(l) * 0.42 + 0.9;
    ctx.beginPath(); ctx.moveTo(cx + tx * s, cy + ty * s); ctx.lineTo(cx - tx * s * 0.6 - ty * s * 0.75, cy - ty * s * 0.6 + tx * s * 0.75); ctx.lineTo(cx - tx * s * 0.6 + ty * s * 0.75, cy - ty * s * 0.6 - tx * s * 0.75); ctx.closePath(); ctx.fill();
  }
  ctx.globalAlpha = 1;
}
function highlight(l, colour, w) {
  if (l < 0) return;
  if (hasRibbon(l)) {
    const rw = ribbonWidth(l), p = new Path2D(); if (!addLine(p, l, ribbonOffset(l, rw), 0.5)) return;
    ctx.lineCap = "butt"; ctx.strokeStyle = colour; ctx.lineWidth = rw + 2 * w; ctx.stroke(p);
    ctx.strokeStyle = palette()[colourIndex(l)]; ctx.lineWidth = rw; ctx.stroke(p); ctx.lineCap = "round";
    return;
  }
  const p = new Path2D(); if (!addLine(p, l, 0, 0.5)) return;
  ctx.strokeStyle = TH.surface; ctx.lineWidth = w + 3; ctx.stroke(p); ctx.strokeStyle = colour; ctx.lineWidth = w; ctx.stroke(p);
}
// ---- trips between two zones: the line is the mode's; the colour is the journey's own among those on the map (its
// place among the pair's journeys shown, in the list's order: twelve colours, then grey); a journey not shown is grey ----
function journeyColour(o) {
  const palette = TH.kinds.concat(TH.journeys || []);
  if (!shownOption(o) || !isDrawn(o)) return TH.muted;
  let r = 0; for (let q = A.qs[OPT_PAIR[o]]; q < o; q++) if (shownOption(q) && isDrawn(q)) r++;
  return r < palette.length ? palette[r] : TH.muted;
}
function inkOn(fill) {
  const lum = (h) => { const v = hex(h).map((x) => { x /= 255; return x <= 0.03928 ? x / 12.92 : Math.pow((x + 0.055) / 1.055, 2.4); }); return 0.2126 * v[0] + 0.7152 * v[1] + 0.0722 * v[2]; };
  const f = lum(fill), dark = TOK.paper.ink, light = "#ffffff";
  return (f + 0.05) / (lum(dark) + 0.05) > (1.05) / (f + 0.05) ? dark : light;
}
// The line styles, by mode (openmobisim's): car a solid line, bike long dashes, walk round dots, transit thicker.
const LEG_STYLE_NAMES = { drive: "car", bus: "transit", bike: "bike", walk: "walk" };
const STYLE_OF_MODE = ["drive", "bike", "walk", "bus"];
function legStrokes(style, lw) {
  switch (style) {
    case "track": case "bus": return [[lw * 1.5, null, "round"]];
    case "bike": return [[lw, [2.4 * lw, 1.5 * lw], "butt"]];
    case "walk": return [[lw, [0.1, 1.9 * lw], "round"]];
    default: return [[lw, null, "round"]];
  }
}
function strokeLeg(c2d, path, style, colour, lw, pass) {
  const go = () => (path ? c2d.stroke(path) : c2d.stroke());
  const strokes = legStrokes(style, lw);
  if (pass === 0) {
    const wide = Math.max(...strokes.map((x) => x[0])), walk = style === "walk";
    c2d.lineCap = "round"; c2d.setLineDash(walk ? strokes[0][1] : []); c2d.strokeStyle = TH.surface; c2d.lineWidth = wide + 2; go(); c2d.setLineDash([]);
    return;
  }
  for (const [w, dash, cap] of strokes) { c2d.lineCap = cap; c2d.setLineDash(dash || []); c2d.strokeStyle = colour; c2d.lineWidth = w; go(); }
  c2d.setLineDash([]); c2d.lineCap = "round";
}
function drawSwatch(c2d, x, y, len, style, colour) {
  for (const pass of [0, 1]) { c2d.beginPath(); c2d.moveTo(x, y); c2d.lineTo(x + len, y); strokeLeg(c2d, null, style, colour, 3, pass); }
}
// A place's mark at (x, y): "A", "B" (dark discs), "stop" (a small ring), "zone<kind>" (a zone's mark, `zoneShape`) or
// "outline" (a piece of a zone's outline).
function drawMark(c2d, kind, x, y) {
  if (kind.startsWith("zone")) { zoneShape(c2d, +kind.slice(4), x, y); return; }
  if (kind === "outline") {
    c2d.beginPath(); c2d.moveTo(x - 8, y + 6); c2d.lineTo(x - 6, y - 6); c2d.lineTo(x + 7, y - 4); c2d.lineTo(x + 8, y + 6); c2d.closePath();
    c2d.globalAlpha = 0.2; c2d.fillStyle = TH.base; c2d.fill(); c2d.globalAlpha = 1; c2d.strokeStyle = TH.muted; c2d.lineWidth = 0.8; c2d.stroke(); return;
  }
  const disc = (r, fill, line, lw) => { c2d.beginPath(); c2d.arc(x, y, r, 0, 6.2832); c2d.fillStyle = fill; c2d.fill(); c2d.strokeStyle = line; c2d.lineWidth = lw; c2d.stroke(); };
  if (kind === "stop") { disc(3.6, TH.surface, TH.ink2, 1.6); return; }
  disc(9, TH.ink, TH.surface, 1.6);
  c2d.fillStyle = TH.surface; c2d.font = "700 10px " + FONT; c2d.textAlign = "center"; c2d.textBaseline = "middle"; c2d.fillText(kind, x, y + 0.5);
}
function svgOf(w, h, draw) { const rec = svgRecorder(); draw(rec); return '<svg width="' + w + '" height="' + h + '" viewBox="0 0 ' + w + " " + h + '" style="vertical-align:middle;margin-right:5px;overflow:visible">' + rec.out.join("") + "</svg>"; }
function journeyStyle(o) { return STYLE_OF_MODE[A.om[o]]; }
// A journey's legs, each {style, pts} with its points in metres: a route on links is one leg in its mode's style; a
// transit route is its rides along their lines' stops and its walks as dotted straight lines (from the origin's point to
// the first stop, between two stops, from the last stop to the destination's point); a mode without routes has none.
function journeyLegs(o) {
  if (A.ol[o + 1] > A.ol[o]) return [{ style: journeyStyle(o), pts: journeyPoints(o) }];
  const p = OPT_PAIR[o], legs = [];
  if (!(A.os[o + 1] > A.os[o])) return legs;
  let at = [ZX[A.qo[p]], ZY[A.qo[p]]], ride = null;
  const walk = (a, b) => { if (a[0] !== b[0] || a[1] !== b[1]) legs.push({ style: "walk", pts: [a[0], a[1], b[0], b[1]] }); };
  for (let i = A.os[o]; i < A.os[o + 1]; i++) {
    const pt = [A.tsx[A.xs[i]] * 0.1, A.tsy[A.xs[i]] * 0.1];
    if (A.xr[i]) { if (!ride) { ride = { style: "bus", pts: [at[0], at[1]], line: A.xl[i] }; legs.push(ride); } ride.pts.push(pt[0], pt[1]); }
    else { ride = null; walk(at, pt); }
    at = pt;
  }
  walk(at, [ZX[A.qd[p]], ZY[A.qd[p]]]);
  return legs;
}
// The box (x0, y0, x1, y1, metres) around a journey's legs.
function legsBox(legs, box) {
  for (const leg of legs) for (let i = 0; i < leg.pts.length; i += 2) { box[0] = Math.min(box[0], leg.pts[i]); box[2] = Math.max(box[2], leg.pts[i]); box[1] = Math.min(box[1], leg.pts[i + 1]); box[3] = Math.max(box[3], leg.pts[i + 1]); }
  return box;
}
// A route's points in metres, along its links' shapes.
function journeyPoints(o) {
  const out = []; let wx = NaN, wy = NaN;
  for (let i = A.ol[o]; i < A.ol[o + 1]; i++) {
    const l = A.pl[i];
    for (let v = VS[l]; v < VS[l + 1]; v++) { if (v === VS[l] && X[v] === wx && Y[v] === wy) continue; out.push(X[v], Y[v]); wx = X[v]; wy = Y[v]; }
  }
  return out;
}
let JLEGS = new Map();
function pairOptions(p) { const out = []; for (let o = A.qs[p]; o < A.qs[p + 1]; o++) out.push(o); return out; }
const MAX_SHOWN = 6;
function listedOption(o) { return S.allOpts || modeRank(o) <= MAX_SHOWN; }
function shownOption(o) { return !S.hidden.has(A.om[o]) && listedOption(o); }
function isDrawn(o) { return A.ol[o + 1] > A.ol[o] || A.os[o + 1] > A.os[o]; }
function badge(x, y, text, fill) {
  ctx.font = "700 10px " + FONT; const w = Math.max(16, ctx.measureText(text).width + 8), h = 15;
  ctx.beginPath(); const r = 3, x0 = x - w / 2, y0 = y - h / 2;
  ctx.moveTo(x0 + r, y0); ctx.lineTo(x0 + w - r, y0); ctx.lineTo(x0 + w, y0 + r); ctx.lineTo(x0 + w, y0 + h - r); ctx.lineTo(x0 + w - r, y0 + h); ctx.lineTo(x0 + r, y0 + h); ctx.lineTo(x0, y0 + h - r); ctx.lineTo(x0, y0 + r); ctx.closePath();
  ctx.fillStyle = fill; ctx.fill(); ctx.strokeStyle = TH.surface; ctx.lineWidth = 1.5; ctx.stroke();
  ctx.fillStyle = inkOn(fill); ctx.textAlign = "center"; ctx.textBaseline = "middle"; ctx.fillText(text, x, y + 0.5);
}
function ring(x, y, r, fill, line) { ctx.beginPath(); ctx.arc(x, y, r, 0, 6.2832); ctx.fillStyle = fill; ctx.fill(); ctx.strokeStyle = line; ctx.lineWidth = 1.6; ctx.stroke(); }
// A journey's number among the pair's journeys of its mode, from 1.
function modeRank(o) { let r = 0; for (let q = A.qs[OPT_PAIR[o]]; q < o; q++) if (A.om[q] === A.om[o]) r++; return r + 1; }
// The shown journeys on their streets, none hidden: where several follow the same piece of street (between the same
// two points, either way) they are one ribbon across it, a stripe each, touching, the ribbon centred on the street and
// outlined as one; a journey alone on a piece is drawn on the street itself. Each keeps its place in a ribbon (the
// order of the list), so a ribbon splits where its journeys part. Per journey, per leg: each piece's offset in stripes
// (its place in its ribbon less the ribbon's middle), signed to the right of the journey's travel.
function stripeOffsets(opts) {
  const pieces = new Map(), key = (p, i) => p[i] + "," + p[i + 1] + ";" + p[i + 2] + "," + p[i + 3], back = (p, i) => p[i + 2] + "," + p[i + 3] + ";" + p[i] + "," + p[i + 1];
  const find = (p, i) => { const e = pieces.get(key(p, i)); return e ? [e, 1] : [pieces.get(back(p, i)), -1]; };
  const order = [...opts].sort((a, b) => a - b);
  for (const o of order) for (const leg of JLEGS.get(o) || []) for (let i = 0; i + 3 < leg.pts.length; i += 2) {
    let [e] = find(leg.pts, i); if (!e) { e = []; pieces.set(key(leg.pts, i), e); }
    if (!e.includes(o)) e.push(o);
  }
  const out = new Map();
  for (const o of order) out.set(o, (JLEGS.get(o) || []).map((leg) => {
    const offs = new Float32Array(Math.max(0, leg.pts.length / 2 - 1));
    for (let i = 0; i + 3 < leg.pts.length; i += 2) { const [e, way] = find(leg.pts, i); offs[i / 2] = way * (e.indexOf(o) - (e.length - 1) / 2); }
    return offs;
  }));
  return out;
}
// Where a moved line crosses itself within 12 pieces and the part between lies within `span` px (a loop made by the
// offsets, which are smaller than that; a route's own loops are larger), the part is cut out at the crossing.
function untangle(ox, oy, span) {
  for (let i = 0; i + 1 < ox.length; i++) {
    for (let j = Math.min(ox.length - 2, i + 12); j >= i + 2; j--) {
      const ax = ox[i], ay = oy[i], bx = ox[i + 1], by = oy[i + 1], cx = ox[j], cy = oy[j], dx = ox[j + 1], dy = oy[j + 1];
      const d1 = (bx - ax) * (cy - ay) - (by - ay) * (cx - ax), d2 = (bx - ax) * (dy - ay) - (by - ay) * (dx - ax);
      const d3 = (dx - cx) * (ay - cy) - (dy - cy) * (ax - cx), d4 = (dx - cx) * (by - cy) - (dy - cy) * (bx - cx);
      if (!(d1 * d2 < 0 && d3 * d4 < 0)) continue;
      const f = d1 / (d1 - d2), hx = cx + (dx - cx) * f, hy = cy + (dy - cy) * f;
      let x0 = hx, x1 = hx, y0 = hy, y1 = hy;
      for (let k = i + 1; k <= j; k++) { x0 = Math.min(x0, ox[k]); x1 = Math.max(x1, ox[k]); y0 = Math.min(y0, oy[k]); y1 = Math.max(y1, oy[k]); }
      if (Math.max(x1 - x0, y1 - y0) > span) continue;
      ox.splice(i + 1, j - i, hx); oy.splice(i + 1, j - i, hy);
      break;
    }
  }
}
// A leg on the screen, each piece moved `offs[i]` × `step` px to the right of travel. Where the leg turns, the two
// moved pieces are cut or extended to where they meet: the inside of a turn is cut at the corner, not run past it and
// back (a loop), and the outside is mitred, or bevelled when the mitre would reach more than 3 offsets out. Where the
// leg goes on straight and its offset changes, it moves across at 45°. Pieces shorter than the offset (a curve seen
// from afar) can still make the moved line cross itself: such a crossing, within a few pieces and smaller than the
// ribbon, is cut out (`untangle`). A point closer than 1.2 px to the one kept before it is left out (the piece kept
// takes its offset). Its path, number of points, length, middle point and points (px).
function stripePath(pts, offs, step) {
  const n0 = pts.length / 2, xs = [], ys = [], os = [];
  for (let i = 0; i < n0; i++) {
    const x = sx(pts[2 * i]), y = sy(pts[2 * i + 1]), k = xs.length;
    if (k && i < n0 - 1 && Math.abs(x - xs[k - 1]) + Math.abs(y - ys[k - 1]) < 1.2) continue;
    xs.push(x); ys.push(y); os.push(i < n0 - 1 ? offs[i] * step : 0);
  }
  // Each piece: its ends, its unit normal (to the right of travel), its offset, its unit direction and its length.
  const seg = [];
  for (let j = 0; j + 1 < xs.length; j++) { const dx = xs[j + 1] - xs[j], dy = ys[j + 1] - ys[j], m = Math.hypot(dx, dy); if (m > 1e-6) seg.push([xs[j], ys[j], xs[j + 1], ys[j + 1], -dy / m, dx / m, os[j], dx / m, dy / m, m]); }
  const path = new Path2D(); if (!seg.length) return { path, n: 0, mid: null, len: 0, xs: [], ys: [] };
  const ox = [], oy = [], put = (x, y) => { ox.push(x); oy.push(y); };
  for (let k = 0; k < seg.length; k++) {
    const [x, y, , , ux, uy, d, ax, ay, ml] = seg[k];
    if (k === 0) { put(x + ux * d, y + uy * d); continue; }
    const [, , , , vx, vy, dv, bx, by, mv] = seg[k - 1], cross = bx * ay - by * ax, dot = bx * ax + by * ay;
    if (Math.abs(cross) < 0.05 && dot > 0) {
      // On straight: the same offset goes on; a new one is reached at 45°, over no more than half of either piece.
      if (d === dv) put(x + ux * d, y + uy * d);
      else { const g = Math.min(Math.abs(d - dv) / 2, 0.45 * mv, 0.45 * ml); put(x - bx * g + vx * dv, y - by * g + vy * dv); put(x + ax * g + ux * d, y + ay * g + uy * d); }
      continue;
    }
    // A turn: where the line moved dv along the piece before meets the line moved d along this one.
    const px = x + vx * dv, py = y + vy * dv, qx = x + ux * d, qy = y + uy * d;
    const t = ((qx - px) * ay - (qy - py) * ax) / cross, s = ((qx - px) * by - (qy - py) * bx) / cross;
    const mx = px + bx * t, my = py + by * t, reach = Math.max(Math.abs(d), Math.abs(dv), step);
    // The meeting point, unless it lies more than a piece back along either piece (a turn too sharp for the
    // pieces' lengths) or, outside the turn, too far out (a mitre longer than 3 offsets): then the two moved ends,
    // joined (a bevel; one inside the turn is left to `untangle`).
    const inside = t <= 0 && s >= 0;
    if (Math.abs(cross) >= 0.05 && t > -mv && s < ml && (inside || Math.hypot(mx - x, my - y) <= 3 * reach)) put(mx, my);
    else { put(px, py); put(qx, qy); }
  }
  const last = seg[seg.length - 1]; put(last[2] + last[4] * last[6], last[3] + last[5] * last[6]);
  let widest = 0; for (const g of seg) widest = Math.max(widest, Math.abs(g[6]));
  if (widest > 0) untangle(ox, oy, 3 * Math.max(widest, step) + 2);
  path.moveTo(ox[0], oy[0]); for (let i = 1; i < ox.length; i++) path.lineTo(ox[i], oy[i]);
  let len = 0; for (let i = 0; i + 1 < ox.length; i++) len += Math.hypot(ox[i + 1] - ox[i], oy[i + 1] - oy[i]);
  let half = len / 2, mid = [ox[0], oy[0]];
  for (let i = 0; i + 1 < ox.length; i++) { const d = Math.hypot(ox[i + 1] - ox[i], oy[i + 1] - oy[i]); if (half <= d) { const f = d ? half / d : 0; mid = [ox[i] + (ox[i + 1] - ox[i]) * f, oy[i] + (oy[i + 1] - oy[i]) * f]; break; } half -= d; }
  return { path, n: ox.length, mid, len, xs: ox, ys: oy };
}
function drawTrips() {
  const p = S.pair, opts = pairOptions(p).filter((o) => shownOption(o) && isDrawn(o)), offsets = stripeOffsets(opts);
  let widest = 1; for (const legs of offsets.values()) for (const offs of legs) for (const v of offs) widest = Math.max(widest, 2 * Math.abs(v) + 1);
  // A stripe is as wide as the step between stripes, so a ribbon has no gaps; one wider than half the room a road has
  // at this zoom (at least 22 px) is narrowed. All outlines are drawn first (pass 0), then all stripes (pass 1), so
  // only a ribbon's outer edge shows its outline.
  const room = roomPx(), step = Math.min(Math.max(3, Math.min(4, 0.1 * room)), Math.max(22, 0.5 * room) / widest), badges = [];
  opts.sort((a, b) => (a === S.hoverOpt) - (b === S.hoverOpt) || b - a);
  const groups = S.hoverOpt >= 0 && opts.includes(S.hoverOpt) ? [opts.filter((o) => o !== S.hoverOpt), [S.hoverOpt]] : [opts];
  const doors = [[ZX[A.qo[p]], ZY[A.qo[p]]], [ZX[A.qd[p]], ZY[A.qd[p]]]];
  for (const group of groups) for (const pass of [0, 1]) for (const o of group) {
    const hl = S.hoverOpt === o, dim = S.hoverOpt >= 0 && !hl, w = step + (hl ? 1 : 0), c = journeyColour(o);
    ctx.globalAlpha = dim ? 0.16 : 1;
    const legs = JLEGS.get(o); if (!legs || !legs.length) continue;
    // A route on links, from the zone's point to where it meets the network, when apart: a thin dotted straight line
    // (a transit route's walks are legs of its own).
    const pts = legs[0].pts, last = legs[legs.length - 1].pts;
    if (pass === 1 && A.ol[o + 1] > A.ol[o]) for (const [door, at] of [[doors[0], [pts[0], pts[1]]], [doors[1], [last[last.length - 2], last[last.length - 1]]]]) {
      if (Math.hypot(door[0] - at[0], door[1] - at[1]) < 25) continue;
      const path = new Path2D(); path.moveTo(sx(door[0]), sy(door[1])); path.lineTo(sx(at[0]), sy(at[1]));
      strokeLeg(ctx, path, "walk", c, Math.max(2, w), 1);
    }
    let longest = null;
    legs.forEach((leg, k) => {
      if (leg.pts.length < 4) return;
      const sp = stripePath(leg.pts, offsets.get(o)[k], step); if (sp.n < 2) return;
      strokeLeg(ctx, sp.path, leg.style, c, w, pass);
      if (!longest || sp.len > longest.len) longest = sp;
    });
    if (pass === 1 && hl && longest && longest.len > 40) badges.push([longest.mid, String(modeRank(o)), c]);
  }
  ctx.globalAlpha = 1;
  for (const [at, text, fill] of badges) badge(at[0], at[1], text, fill);
  drawMark(ctx, "A", sx(doors[0][0]), sy(doors[0][1])); drawMark(ctx, "B", sx(doors[1][0]), sy(doors[1][1]));
}
// Picking a pair on the map: first the zone where the trips start, then the zone where they end. Any zone can be
// clicked, and the one clicked is taken (`zoneUnder`), never another near it; rings mark the zones with trips: from
// them first, then to them from the zone picked. A pair without trips held on the page says so, and the pick goes on.
function pickPlaces() {
  const out = new Map();
  for (let p = 0; p < NP; p++) {
    if (S.picking === 2 && A.qo[p] !== S.pickFrom) continue;
    const z = S.picking === 1 ? A.qo[p] : A.qd[p];
    out.set(z, (out.get(z) || 0) + A.qn[p]);
  }
  return out;
}
function drawPick() {
  const places = pickPlaces(); let most = 1e-9; for (const n of places.values()) most = Math.max(most, n);
  for (let z = 0; z < NZ; z++) {
    if (S.picking === 2 && z === S.pickFrom) continue;
    const n = places.get(z);
    if (n === undefined) ring(sx(ZX[z]), sy(ZY[z]), 2.5, TH.surface, TH.muted);
    else ring(sx(ZX[z]), sy(ZY[z]), 3 + 5 * Math.sqrt(n / most), S.picking === 1 ? TH.ink : TH.mark, TH.surface);
  }
  if (S.picking === 2) drawMark(ctx, "A", sx(ZX[S.pickFrom]), sy(ZY[S.pickFrom]));
}
// The zone at (px, py): the one whose mark is nearest, within 10 px; else the zone without an outline (it can be
// taken only by its mark) whose mark is nearest, within 20 px; else the one whose outline holds the point; else none.
function zoneUnder(px, py) {
  const near = (limit, only) => { let best = -1, bd = limit; for (let z = 0; z < NZ; z++) { if (only && !only(z)) continue; const d = Math.hypot(sx(ZX[z]) - px, sy(ZY[z]) - py); if (d < bd) { bd = d; best = z; } } return best; };
  const marked = near(10); if (marked >= 0) return marked;
  const bare = near(20, (z) => ZONE_POLY[z].length < 6); if (bare >= 0) return bare;
  const mx = S.cx + (px - W / 2) * S.mpp, my = S.cy - (py - H / 2) * S.mpp;
  for (let z = 0; z < NZ; z++) if (ZONE_POLY[z].length >= 6 && insideZone(z, mx, my)) return z;
  return -1;
}
function pickAt(px, py) {
  const z = zoneUnder(px, py);
  if (z < 0) { pickHint("No zone there: click a zone's mark" + (HAS_OUTLINES ? " or inside its outline" : "") + " (Esc to stop)."); return; }
  if (S.picking === 1) { S.picking = 2; S.pickFrom = z; pickHint(); redraw(false); return; }
  if (z === S.pickFrom) { pickHint("That is " + zoneName(z) + " itself: trips inside one zone are not assigned. Click the zone where the trips end (Esc to stop)."); return; }
  const p = PAIR_OF.get(S.pickFrom * NZ + z);
  if (p === undefined) {
    const why = NP === META.pairs_total ? "this run has no trips between them" : "the page holds only the " + fmt(NP) + " pairs with the most trips, and this pair is not one of them";
    pickHint(zoneName(S.pickFrom) + " → " + zoneName(z) + ": no routes to show, as " + why + ". Click another zone where the trips end (rings: those with trips), or Esc.");
    return;
  }
  S.picking = 0; S.pickFrom = null; setCursor(null); selectPair(p, true);
}
function pickHint(text) {
  const held = NP === META.pairs_total ? "" : " among the " + fmt(NP) + " pairs with the most trips, which the page holds";
  $("routehint").hidden = !text && !S.picking && S.pair >= 0;
  $("routehint").textContent = text || (S.picking === 1 ? "Click the zone where the trips start (rings: the zones with trips from them" + held + ", sized by trips; Esc to stop)." : S.picking === 2 ? "From " + zoneName(S.pickFrom) + ": click the zone where the trips end (rings: the zones with trips from it" + held + ")." : $("routehint").dataset.text);
}
const FONT = getComputedStyle(document.body).fontFamily;
function niceNumber(x) { const p = Math.pow(10, Math.floor(Math.log10(x))); for (const m of [5, 2, 1]) if (m * p <= x) return m * p; return p; }
function drawScale() {
  const m = niceNumber(W * S.mpp * 0.11), px = m / S.mpp;
  $("scalebar").style.width = px + "px"; $("scalelabel").textContent = m >= 1000 ? (m / 1000) + " km" : m + " m";
}
