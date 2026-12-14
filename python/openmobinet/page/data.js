(async function () {
"use strict";
// The page's script, in four files joined in order into one function (adapted from openmobisim's map): the data and
// the view here (data.js); the drawing (draw.js); the pointer, the panels and the legend (panels.js); the exports,
// the controls and the start (start.js).
const $ = (id) => document.getElementById(id);
const fail = (e) => { document.body.dataset.state = "error"; const b = $("error"); b.hidden = false; b.textContent = "openmobinet map: " + (e && e.message ? e.message : e); console.error(e); };
window.addEventListener("error", (ev) => fail(ev.error || ev.message));
window.addEventListener("unhandledrejection", (ev) => fail(ev.reason));

const META = JSON.parse($("meta").textContent);
const LOGO = "__LOGO__";
// The two themes of openmobisim's pages (the surface, the inks, the network's grey, the mark, the colours of kinds,
// the modes' colours, the delay's ramp and its four bands, the volume's ramp).
const TOK = META.tokens;

// ---------------------------------------------------------------- data ----
async function inflate(b64) {
  const bin = Uint8Array.from(atob(b64), (c) => c.charCodeAt(0));
  const stream = new Blob([bin]).stream().pipeThrough(new DecompressionStream("deflate"));
  return new Uint8Array(await new Response(stream).arrayBuffer());
}
const raw = await inflate($("blob").textContent.trim());
const CTOR = { u8: Uint8Array, u32: Uint32Array, i32: Int32Array, f64: Float64Array };
const A = {};
for (const a of META.arrays) A[a.n] = new CTOR[a.t](raw.buffer, a.o, a.c);
const NONE = 4294967295;
const TEXT = new TextDecoder();
const texts = (bytes) => { const t = TEXT.decode(bytes).split("\0"); t.pop(); return t; };

// The network: each node's position (metres from the network's corner), each link's two ends and its shape.
const NL = META.n_links, NN = META.n_nodes, NZ = META.n_zones;
const LU = A.lu, LD = A.ld, LM = A.lm, CLS = A.cls, CON = A.con;
// Each link's vertices, VS[l] to VS[l + 1] - 1 of X, Y: its upstream end, its shape's points in order of travel, its
// downstream end (the shape's points are each in decimetres from the one before).
const VS = new Uint32Array(NL + 1), NV = 2 * NL + A.dx.length, X = new Float64Array(NV), Y = new Float64Array(NV);
{
  let cx = 0, cy = 0, v = 0;
  const end = (n) => { X[v] = A.nx[n] * 0.1; Y[v] = A.ny[n] * 0.1; v++; };
  for (let l = 0; l < NL; l++) {
    VS[l] = v; end(LU[l]);
    for (let i = A.vs[l]; i < A.vs[l + 1]; i++) { cx += A.dx[i]; cy += A.dy[i]; X[v] = cx * 0.1; Y[v] = cy * 0.1; v++; }
    end(LD[l]);
  }
  VS[NL] = v;
}
const CAR = 1, BIKE = 2, WALK = 4, MODE_BIT = { car: CAR, bike: BIKE, walk: WALK, all: 7 };
const NODE_IDS = texts(A.nid), LINK_IDS = texts(A.lid), ZONE_IDS = texts(A.zid), STOP_IDS = texts(A.sid);
const nodeId = (n) => NODE_IDS[n], linkId = (l) => LINK_IDS[l];
// A table's columns as the encoder wrote them: numbers, categories (an index into `names`) or texts.
function columnsOf(list) {
  return list.map((c) => ({ ...c, values: c.kind === "text" ? texts(A[c.arr]) : A[c.arr] }));
}
const LCOL = columnsOf(META.link_columns), ZCOL = columnsOf(META.zone_columns);
const lcol = (name) => LCOL.find((c) => c.name === name);
// A column's value of a row, as shown: a number, a word, or "" when missing.
function cellOf(c, i) {
  const v = c.values[i];
  if (c.kind === "num") return Number.isNaN(v) ? "" : v;
  if (c.kind === "cat") return v === NONE ? "" : c.names[v];
  return v;
}
const numberOf = (name) => { const c = lcol(name); return c && c.kind === "num" ? c.values : null; };
const LEN = numberOf("length_m") || new Float64Array(NL), CAP = numberOf("capacity_veh_h") || new Float64Array(NL).fill(NaN);
const LANES = numberOf("lanes"), SPD = numberOf("car_speed_km_h");
function linkKind(l) { const m = LM[l]; return CON[l] ? "connector" : m & CAR ? "car link" : (m & BIKE) && (m & WALK) ? "bike and walk link" : m & BIKE ? "bike link" : m & WALK ? "walk link" : "link"; }
// The road hierarchy, by each link's drawing class (CLS). With a road class on every link (CLASSED): openmobisim's 19
// classes in order, 0 motorway; the classes shown at each zoom up to 5, 9, 13 and 16 (every road and path); 0 to 13
// the roads, the rest (paths, cycleways) drawn only zoomed in; three fewer while moving. Without them: the classes by
// capacity, 0 the largest roads, 3 the other car links, 4 a link without cars; shown up to 1, 2, 3 and 4.
const CLASSED = !!META.road_classes, ROAD_CLASSES = META.road_classes, RC = A.rc;
const ZOOM = CLASSED ? { limits: [5, 9, 13, 16], roads: 13, moving: 3 } : { limits: [1, 2, 3, 4], roads: 3, moving: 1 };
const ALL_CLASSES = ZOOM.limits[3];
function isRoad(l) { return CLS[l] <= ZOOM.roads; }
function className(l) { return ROAD_CLASSES[RC[l]].replace(/_/g, " "); }
// Each link's other direction among the links of a mode (`bit`): the link between the same two nodes the other way
// (-1: one way). A two-way street is two links on one line, each drawn on its own side.
function twins(bit) {
  const at = new Map(), twin = new Int32Array(NL).fill(-1);
  for (let l = 0; l < NL; l++) if (LM[l] & bit) { const k = LU[l] + ":" + LD[l]; if (!at.has(k)) at.set(k, l); }
  for (let l = 0; l < NL; l++) if (LM[l] & bit) { const r = at.get(LD[l] + ":" + LU[l]); if (r !== undefined && r !== l) twin[l] = r; }
  return twin;
}
const TWINS = {};
const twinOf = (bit) => TWINS[bit] || (TWINS[bit] = twins(bit));

// The run's results per mode, one value per link (NaN where the mode has no row): flow, time, free-flow time, volume
// over capacity; and the time over the free-flow time less one, the delay.
const IS_RESULT = META.kind === "result", RES = {};
for (const [mode, columns] of Object.entries(META.results)) {
  const rows = A["M" + mode], r = {};
  for (const c of columns) { const v = new Float64Array(NL).fill(NaN), src = A["M" + mode + "." + c]; for (let i = 0; i < rows.length; i++) v[rows[i]] = src[i]; r[c] = v; }
  if (r.time_min && r.free_flow_min) { r.delay = new Float64Array(NL); for (let l = 0; l < NL; l++) r.delay[l] = r.free_flow_min[l] > 0 ? Math.max(r.time_min[l] / r.free_flow_min[l] - 1, 0) : (Number.isNaN(r.time_min[l]) ? NaN : 0); }
  RES[mode] = r;
}
const RESULT_MODES = Object.keys(RES);
const UNIT = { car: "veh/h", bike: "cyclists/h", walk: "walkers/h", all: "per hour" };
// Every quantity a link can be coloured or widened by: a run's, for the mode shown, then the links table's columns.
// `scale`: "bands" (four colours at `edges`), "sqrt" (the volume's ramp by the square root, as openmobisim colours a
// volume), "linear" (the volume's ramp from the least to the largest), "cat" (one colour per word).
function quantities(mode) {
  const out = [], r = RES[mode];
  if (r) {
    if (r.flow) out.push({ key: "flow", label: "Flow (" + UNIT[mode] + ")", values: r.flow, scale: "sqrt", result: true });
    if (r.volume_capacity) out.push({ key: "volume_capacity", label: "Volume ÷ capacity", values: r.volume_capacity, scale: "bands", edges: META.vc_bands, labels: META.vc_band_labels, result: true });
    if (r.delay && mode === "car") out.push({ key: "delay", label: "Delay over free flow", values: r.delay, scale: "bands", edges: META.delay_bands, labels: META.delay_band_labels, result: true, floor: true });
    if (r.time_min) out.push({ key: "time_min", label: "Time (min)", values: r.time_min, scale: "linear", result: true });
    if (r.free_flow_min) out.push({ key: "free_flow_min", label: "Free-flow time (min)", values: r.free_flow_min, scale: "linear", result: true });
    if (r.flow_car_equivalent && mode === "car") out.push({ key: "flow_car_equivalent", label: "Flow in car equivalents (veh/h)", values: r.flow_car_equivalent, scale: "sqrt", result: true });
  }
  for (const c of LCOL) {
    if (c.kind === "num") out.push({ key: c.name, label: c.name, values: c.values, scale: "linear" });
    else if (c.kind === "cat") out.push({ key: c.name, label: c.name, values: c.values, scale: "cat", names: c.names });
  }
  return out;
}
// The widths a link can take: a run's flow; the road capacity (openmobisim's ribbon); any number of the links table.
function widths(mode) {
  const out = [], r = RES[mode];
  if (r && r.flow) out.push({ key: "flow", label: "Flow (" + UNIT[mode] + ")", values: r.flow, result: true });
  if (numberOf("capacity_veh_h")) out.push({ key: "capacity", label: "Road capacity", values: CAP, capacity: true });
  for (const c of LCOL) if (c.kind === "num" && c.name !== "capacity_veh_h") out.push({ key: c.name, label: c.name, values: c.values });
  out.push({ key: "none", label: "One width" });
  return out;
}
// The zones: each one's point, its outline (absolute points, metres), its kind (0 on a network node, 1 a centroid, 2 an
// outside zone on a network node: a gateway or station at the study area's edge), its node.
const ZX = Float64Array.from(A.zx, (v) => v * 0.1), ZY = Float64Array.from(A.zy, (v) => v * 0.1);
const ZONE_POLY = Array.from({ length: NZ }, (_, z) => { const out = []; for (let i = A.zs[z]; i < A.zs[z + 1]; i++) out.push(A.zpx[i] * 0.1, A.zpy[i] * 0.1); return out; });
const HAS_ZONES = NZ > 0, HAS_CONNECTORS = CON.some((c) => c > 0) || A.zk.some((c) => c === 1);
const ZONE_KINDS = new Set(A.zk), HAS_OUTLINES = ZONE_POLY.some((p) => p.length >= 6);
const zoneName = (z) => { const c = ZCOL.find((x) => x.name === "name"); const n = c ? cellOf(c, z) : ""; return n ? ZONE_IDS[z] + " · " + n : ZONE_IDS[z]; };
// Transit: the stops' names, the kinds of service, the lines and each hop's lines.
const HAS_TRANSIT = A.ta.length > 0, STOPS = META.stops, KINDS = META.kinds, LINES = META.lines;
const HAS_RIDERS = HAS_TRANSIT && A.tl.some((v) => !Number.isNaN(v));
const hopLines = (i) => { const out = []; for (let j = A.hs[i]; j < A.hs[i + 1]; j++) out.push(LINES[A.hl[j]]); return out; };
const hopValue = (i) => (HAS_RIDERS ? (Number.isNaN(A.tl[i]) ? 0 : A.tl[i]) : A.tv[i]);
const LAYER_KEY = { links: "l", bike: "b", walk: "w", transit: "t", zones: "z", connectors: "c" };

// link bounding boxes and a uniform grid over them
const BX0 = new Float32Array(NL), BY0 = new Float32Array(NL), BX1 = new Float32Array(NL), BY1 = new Float32Array(NL);
let EX0 = Infinity, EY0 = Infinity, EX1 = -Infinity, EY1 = -Infinity;
for (let l = 0; l < NL; l++) {
  let x0 = Infinity, y0 = Infinity, x1 = -Infinity, y1 = -Infinity;
  for (let v = VS[l]; v < VS[l + 1]; v++) { if (X[v] < x0) x0 = X[v]; if (X[v] > x1) x1 = X[v]; if (Y[v] < y0) y0 = Y[v]; if (Y[v] > y1) y1 = Y[v]; }
  BX0[l] = x0; BY0[l] = y0; BX1[l] = x1; BY1[l] = y1;
  if (x0 < EX0) EX0 = x0; if (y0 < EY0) EY0 = y0; if (x1 > EX1) EX1 = x1; if (y1 > EY1) EY1 = y1;
}
for (const poly of ZONE_POLY) for (let i = 0; i < poly.length; i += 2) { EX0 = Math.min(EX0, poly[i]); EX1 = Math.max(EX1, poly[i]); EY0 = Math.min(EY0, poly[i + 1]); EY1 = Math.max(EY1, poly[i + 1]); }
if (!isFinite(EX0)) { EX0 = EY0 = 0; EX1 = EY1 = 1; }
const GN = 256, GCX = Math.max((EX1 - EX0) / GN, 5), GCY = Math.max((EY1 - EY0) / GN, 5);
const GW = Math.min(GN, Math.ceil((EX1 - EX0) / GCX) + 1), GH = Math.min(GN, Math.ceil((EY1 - EY0) / GCY) + 1);
const GSTART = new Uint32Array(GW * GH + 1), GLINK = (() => {
  const cnt = new Uint32Array(GW * GH + 1);
  const cell = (v, lo, c, n) => Math.min(n - 1, Math.max(0, Math.floor((v - lo) / c)));
  for (let l = 0; l < NL; l++) for (let gy = cell(BY0[l], EY0, GCY, GH); gy <= cell(BY1[l], EY0, GCY, GH); gy++) for (let gx = cell(BX0[l], EX0, GCX, GW); gx <= cell(BX1[l], EX0, GCX, GW); gx++) cnt[gy * GW + gx + 1]++;
  for (let i = 1; i < cnt.length; i++) cnt[i] += cnt[i - 1];
  GSTART.set(cnt);
  const fill = cnt.slice(), out = new Uint32Array(cnt[cnt.length - 1]);
  for (let l = 0; l < NL; l++) for (let gy = cell(BY0[l], EY0, GCY, GH); gy <= cell(BY1[l], EY0, GCY, GH); gy++) for (let gx = cell(BX0[l], EX0, GCX, GW); gx <= cell(BX1[l], EX0, GCX, GW); gx++) out[fill[gy * GW + gx]++] = l;
  return out;
})();
const SEEN = new Uint32Array(NL); let FRAME = 0;
function candidates(x0, y0, x1, y1) {
  FRAME++;
  const out = [];
  const cell = (v, lo, c, n) => Math.min(n - 1, Math.max(0, Math.floor((v - lo) / c)));
  for (let gy = cell(y0, EY0, GCY, GH); gy <= cell(y1, EY0, GCY, GH); gy++) for (let gx = cell(x0, EX0, GCX, GW); gx <= cell(x1, EX0, GCX, GW); gx++) {
    const c = gy * GW + gx;
    for (let i = GSTART[c]; i < GSTART[c + 1]; i++) { const l = GLINK[i]; if (SEEN[l] !== FRAME) { SEEN[l] = FRAME; if (BX1[l] >= x0 && BX0[l] <= x1 && BY1[l] >= y0 && BY0[l] <= y1) out.push(l); } }
  }
  return out;
}
function percentile(values, p) { if (!values.length) return 1; const s = Float64Array.from(values).sort(); return s[Math.min(s.length - 1, Math.floor(p * s.length))]; }

// The trips between two zones of a run: each pair's journeys (a route on its links, a transit route by its stops, or a
// mode without routes drawn), and what the page says of each mode's routes.
const NP = META.n_pairs, HAS_ROUTES = NP > 0, ROUTE_NOTES = META.route_notes || {};
// How the run assigned each mode: [short name, long name], as the assignments are usually named (DUE, SUE, ...).
const HOW = META.assignments || {};
// The modes assigned to shortest routes: no logsum, their value in the choice of mode is their least cost.
const LEAST_COST = new Set(META.least_cost_modes || []);
const MODES = META.modes;
const OPT_PAIR = new Uint32Array(A.om.length);
for (let p = 0; p < NP; p++) for (let o = A.qs[p]; o < A.qs[p + 1]; o++) OPT_PAIR[o] = p;
// The pair of an origin and a destination zone (origin × NZ + destination), when the page holds it.
const PAIR_OF = new Map();
for (let p = 0; p < NP; p++) PAIR_OF.set(A.qo[p] * NZ + A.qd[p], p);
// Which journeys use each link: a clicked link lists the pairs whose journeys use it.
const LOPT_START = new Uint32Array(NL + 1);
const LOPTS = (() => {
  const each = (f) => { for (let o = 0; o < A.om.length; o++) for (let i = A.ol[o]; i < A.ol[o + 1]; i++) f(A.pl[i], o); };
  each((l) => LOPT_START[l + 1]++);
  for (let i = 1; i <= NL; i++) LOPT_START[i] += LOPT_START[i - 1];
  const fill = LOPT_START.slice(), out = new Uint32Array(LOPT_START[NL]);
  each((l, o) => { out[fill[l]++] = o; });
  return out;
})();

// ------------------------------------------------------------- colours ----
function hex(h) { return [parseInt(h.slice(1, 3), 16), parseInt(h.slice(3, 5), 16), parseInt(h.slice(5, 7), 16)]; }
function rampTable(stops, n) {
  const c = stops.map(hex), out = [];
  for (let i = 0; i < n; i++) {
    const t = i / (n - 1) * (c.length - 1), k = Math.min(c.length - 2, Math.floor(t)), f = t - k;
    out.push("rgb(" + [0, 1, 2].map((j) => Math.round(c[k][j] + (c[k + 1][j] - c[k][j]) * f)).join(",") + ")");
  }
  return out;
}
const NCOL = 24;
function band(d, edges) { let b = 0; while (b < edges.length && d >= edges[b]) b++; return b; }
const FLOOR = META.delay_floor_s;
// One colour per word, in order: a mode's name takes its mode's colour, every other word the next of the colours of
// kinds, then of the modes, that no mode among the words takes (as the figures do).
function categoryColours(names) {
  const modeColour = { car: TH.modes[0], bike: TH.modes[1], walk: TH.modes[2], transit: TH.modes[3] };
  const taken = new Set(names.filter((n) => n in modeColour).map((n) => modeColour[n]));
  const free = TH.kinds.concat(TH.modes).filter((c) => !taken.has(c));
  let i = 0;
  return names.map((n) => (n in modeColour ? modeColour[n] : free[i++ % free.length]));
}
const S = { theme: "paper", mode: "all", colour: "none", width: "none", pair: -1, link: -1, zone: -1, sel: null, hover: -1, hoverItem: null, hoverOpt: -1, allOpts: false, allPairs: false, hidden: new Set(), modesChosen: false, picking: 0, pickFrom: null, cx: 0, cy: 0, mpp: 1, ly: { links: true, bike: false, walk: false, transit: false, zones: true, connectors: true } };
let TH = TOK[S.theme], TABLES = {};
// What the links are drawn by now: Q the colour's quantity (null: one colour), WQ the width's, and their scales.
let Q = null, WQ = null, QLO = 0, QHI = 1, WMAX = 1, CATS = [];
function setTheme(name) {
  S.theme = name; TH = TOK[name];
  const r = document.documentElement.style;
  r.setProperty("--surface", TH.surface); r.setProperty("--ink", TH.ink); r.setProperty("--ink2", TH.ink2); r.setProperty("--muted", TH.muted); r.setProperty("--base", TH.base); r.setProperty("--mark", TH.mark);
  TABLES = { volume: rampTable(TH.ramp_volume, NCOL) };
  if (Q && Q.scale === "cat") CATS = categoryColours(Q.names);
  renderLegend();
  $("theme").textContent = name === "paper" ? "Night" : "Paper";
}

// ---------------------------------------------------------------- view ----
const canvas = $("map");
let ctx = canvas.getContext("2d");  // `let`: an export draws the same view into another context
let W = 0, H = 0, DPR = 1;
const FIT = { mpp: 1 };
const LEVELS = ["Overview", "Region", "District", "Street", "Detail"];
let MIN_MPP = 0.25, MAX_MPP = 1;
function resize() {
  DPR = window.devicePixelRatio || 1; W = canvas.clientWidth; H = canvas.clientHeight;
  canvas.width = Math.round(W * DPR); canvas.height = Math.round(H * DPR);
}
// The cards over the map (the legend on the left, the controls on the right): fitTo leaves their width free on each side.
function panelWidth() { return W > 760 ? 372 : 0; }
function fitTo(x0, y0, x1, y1, pad) {
  const top = 78, bottom = 34;
  const w = Math.max(x1 - x0, 60), h = Math.max(y1 - y0, 60), reserve = panelWidth();
  S.mpp = Math.max(w / ((W - 2 * reserve) * (1 - pad)), h / ((H - top - bottom) * (1 - pad)));
  S.cx = (x0 + x1) / 2; S.cy = (y0 + y1) / 2 + (top - bottom) / 2 * S.mpp;
}
function levelMpp(i) { return Math.max(MIN_MPP, FIT.mpp / Math.pow(3.2, i)); }
function currentLevel() { let best = 0, bd = 1e9; for (let i = 0; i < LEVELS.length; i++) { const d = Math.abs(Math.log(S.mpp / levelMpp(i))); if (d < bd) { bd = d; best = i; } } return best; }
// The drawing classes shown at this zoom, up to the limit (the rest are drawn faint); a small network shows every
// class at every zoom.
function classLimit() { const z = ZOOM.limits; return NL < 5000 ? ALL_CLASSES : S.mpp > 25 ? z[0] : S.mpp > 8 ? z[1] : S.mpp > 2.5 ? z[2] : z[3]; }
const sx = (x) => (x - S.cx) / S.mpp + W / 2, sy = (y) => H / 2 - (y - S.cy) / S.mpp;
