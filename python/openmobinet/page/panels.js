
// ---------------------------------------------------------- interaction ----
function distToLink(l, mx, my, off) { return distToPoly(VS[l], VS[l + 1], X, Y, mx, my, off); }
function distToPoly(v0, v1, xs, ys, mx, my, off) {
  let best = Infinity;
  for (let v = v0; v < v1 - 1; v++) {
    let ax = xs[v], ay = ys[v], bx = xs[v + 1], by = ys[v + 1]; const dx = bx - ax, dy = by - ay, L = dx * dx + dy * dy;
    if (off && L > 0) { const m = Math.sqrt(L), nx = dy / m * off, ny = -dx / m * off; ax += nx; ay += ny; bx += nx; by += ny; }
    let t = L > 0 ? ((mx - ax) * dx + (my - ay) * dy) / L : 0; t = Math.max(0, Math.min(1, t));
    const d = Math.hypot(mx - (ax + t * dx), my - (ay + t * dy)); if (d < best) best = d;
  }
  return best;
}
function segDist(px, py, ax, ay, bx, by) {
  const dx = bx - ax, dy = by - ay, t = Math.max(0, Math.min(1, ((px - ax) * dx + (py - ay) * dy) / (dx * dx + dy * dy || 1)));
  return Math.hypot(px - ax - t * dx, py - ay - t * dy);
}
function insideZone(z, mx, my) {
  const p = ZONE_POLY[z]; let inside = false;
  for (let i = 0, j = p.length - 2; i < p.length; j = i, i += 2) if ((p[i + 1] > my) !== (p[j + 1] > my) && mx < (p[j] - p[i]) * (my - p[i + 1]) / (p[j + 1] - p[i + 1]) + p[i]) inside = !inside;
  return inside;
}
// What the pointer is on (openmobisim's rule): of the things drawn under it in the layers ticked (a ribbon, a
// cyclists' or walkers' line, a connector, a transit hop or stop, a zone's mark), the one drawn on top; when it is on
// none, the nearest within 4 px of its edge; when nothing drawn is in reach, the nearest link drawn as a base line
// within 7 px, else the nearest drawn faint; else the zone whose outline holds it.
function pickItem(px, py) {
  const mx = S.cx + (px - W / 2) * S.mpp, my = S.cy - (py - H / 2) * S.mpp, lim = classLimit();
  const reach = (7 + GAP + FLOW_GAP + 16 + ribbonTop()) * S.mpp;
  const cand = candidates(mx - reach, my - reach, mx + reach, my + reach);
  let best = null, bd = Infinity, on = null, onRank = -1, onD = Infinity;
  const take = (item, d, rank) => {
    if (d <= 0 && (rank > onRank || (rank === onRank && d < onD))) { on = item; onRank = rank; onD = d; }
    if (d <= 4 && d < bd) { bd = d; best = item; }
  };
  for (const l of cand) {
    if (ribbonAt(l, lim)) { const w = ribbonWidth(l); take({ kind: "road", id: l }, distToLink(l, mx, my, ribbonOffset(l, w) * S.mpp) / S.mpp - w / 2, 0); }
    for (const [kind, rank] of [["bike", 1], ["walk", 2]]) {
      const f = FLOWS[kind];
      if (!S.ly[kind] || !f || S.mode === kind || !(LM[l] & f.bit) || !(f.v[l] > 0) || CON[l]) continue;
      const w = Math.round(flowWidth(f, l) * 2) / 2;
      take({ kind, id: l }, distToLink(l, mx, my, flowOffset(f, l, w) * S.mpp) / S.mpp - w / 2, rank);
    }
    if (S.ly.connectors && connectorShown(l)) take({ kind: "road", id: l }, distToLink(l, mx, my, 0) / S.mpp - 1.5, 2.5);
  }
  if (S.ly.transit && HAS_TRANSIT) {
    for (let i = 0; i < A.tsx.length; i++) take({ kind: "transit", stop: true, id: i }, Math.hypot(sx(A.tsx[i] * 0.1) - px, sy(A.tsy[i] * 0.1) - py) - stopRadius(i), 4);
    for (let i = 0; i < A.ta.length; i++) { const w = hopWidth(i), [x0, y0, x1, y1] = hopScreen(i, w); take({ kind: "transit", stop: false, id: i }, segDist(px, py, x0, y0, x1, y1) - w / 2, 3); }
  }
  for (let z = 0; z < NZ; z++) if (A.zk[z] === 1 ? S.ly.connectors : S.ly.zones) take({ kind: "zone", id: z }, Math.hypot(sx(ZX[z]) - px, sy(ZY[z]) - py) - 6, 5);
  if (on) return on;
  if (best) return best;
  let rank = 2, l0 = -1;
  bd = 7;
  for (const l of cand) {
    if (CON[l]) continue;
    const r = faintAt(l, lim) ? 1 : 0, d = distToLink(l, mx, my, 0) / S.mpp;
    if (d <= 7 && (r < rank || (r === rank && d < bd))) { rank = r; bd = d; l0 = l; }
  }
  if (l0 >= 0) return { kind: "road", id: l0 };
  if (S.ly.zones) for (let z = 0; z < NZ; z++) if (insideZone(z, mx, my)) return { kind: "zone", id: z };
  return null;
}
function escHtml(x) { return String(x).replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/"/g, "&quot;"); }
function tipHtml(head, rows) { return "<b>" + escHtml(head) + "</b>" + rows.map((r) => "<div><span>" + escHtml(r[0]) + "</span>" + escHtml(r[1]) + "</div>").join(""); }
function sameItem(a, b) { return a === b || (!!a && !!b && a.kind === b.kind && a.id === b.id && !!a.stop === !!b.stop); }
function showTip(head, rows, ev) {
  const t = $("tip"); t.innerHTML = tipHtml(head, rows);
  t.hidden = false; t.style.left = Math.min(W - 260, ev.clientX + 14) + "px"; t.style.top = Math.min(H - 180, ev.clientY + 14) + "px";
}
function linkTrips(l) { let n = 0; for (let i = LOPT_START[l]; i < LOPT_START[l + 1]; i++) n += A.on[LOPTS[i]]; return n; }
function fmt(x) { return Number(x).toLocaleString(undefined, { maximumFractionDigits: 0 }); }
// A number as shown in a row: whole numbers from 100 on, else three significant digits.
function num(x) { if (typeof x !== "number") return String(x); if (!isFinite(x)) return String(x); const a = Math.abs(x); return a >= 100 || Number.isInteger(x) ? fmt(x) : Number(x.toPrecision(3)).toLocaleString(undefined, { maximumFractionDigits: 6 }); }
function minutes(m) { return (m < 10 ? m.toFixed(2) : m.toFixed(1)) + " min"; }
function count(n, one) { return fmt(n) + " " + one + (Math.round(n) === 1 ? "" : "s"); }
function tipItem(it, ev) {
  if (!it || it.kind === "road") { tip(it ? it.id : -1, ev); return; }
  const i = it.id, rows = [];
  if (it.kind === "zone") { showTip("zone " + zoneName(i), zoneRows(i, false), ev); return; }
  if (it.kind === "bike" || it.kind === "walk") {
    const f = FLOWS[it.kind];
    rows.push(["Length", fmt(LEN[i]) + " m"]);
    rows.push(["Direction", "from node " + nodeId(LU[i]) + " to node " + nodeId(LD[i])]);
    rows.push([it.kind === "bike" ? "Cyclists" : "Walkers", num(f.v[i]) + " per hour"]);
    if (f.twin[i] >= 0) rows.push(["Other direction", num(f.v[f.twin[i]]) + " per hour"]);
    showTip(it.kind + " link " + linkId(i), rows, ev);
  } else if (it.stop) {
    showTip("stop " + STOPS[i], [["Id", STOP_IDS[i]]].concat(HAS_RIDERS ? [["Boardings", num(A.tsb[i]) + " per hour"]] : []), ev);
  } else {
    const a = A.ta[i], b = A.tb[i];
    rows.push(["From", STOPS[a]]); rows.push(["To", STOPS[b]]); rows.push(["Lines", hopLines(i).join(", ")]);
    if (HAS_RIDERS) rows.push(["Riders", num(A.tl[i]) + " per hour on board"]);
    rows.push(["Vehicles", num(A.tv[i]) + " per hour"]);
    let back = -1; for (let j = 0; j < A.ta.length; j++) if (A.ta[j] === b && A.tb[j] === a && A.tk[j] === A.tk[i]) { back = j; break; }
    if (back >= 0 && HAS_RIDERS) rows.push(["Other direction", num(A.tl[back]) + " per hour on board"]);
    showTip(KINDS[A.tk[i]] + " between two stops", rows, ev);
  }
}
// A zone's row: its columns (all, in the panel; those that say most, in the hover).
function zoneRows(z, all) {
  const rows = [["Node", A.zn[z] === NONE ? "none" : nodeId(A.zn[z]) + [" (network node)", " (centroid)", " (network node, at the edge)"][A.zk[z]]]];
  for (const c of ZCOL) {
    if (!all && !(c.name === "kind" || c.name === "name" || /^trips_(from|to)_per_h$/.test(c.name))) continue;
    const v = cellOf(c, z); if (v !== "") rows.push([c.name, num(v)]);
  }
  return rows;
}
// A link's facts in the hover: its class and length, a car link's lanes and speed, its direction, the run's values of
// the mode shown, the colour's and the width's values; the panel holds its whole row.
function linkRows(l) {
  const rows = [[CLASSED ? "Class" : "Kind", (CLASSED ? className(l) : linkKind(l)) + " · " + fmt(LEN[l]) + " m"]];
  if ((LM[l] & CAR) && LANES && SPD) rows.push(["Lanes, speed", num(LANES[l]) + (LANES[l] === 1 ? " lane" : " lanes") + " · " + num(SPD[l]) + " km/h"]);
  rows.push(["Direction", "from node " + nodeId(LU[l]) + " to node " + nodeId(LD[l])]);
  const bit = MODE_BIT[S.mode] === 7 ? LM[l] : MODE_BIT[S.mode], twin = twinOf(bit || 7)[l];
  const r = RES[S.mode];
  if (twin >= 0) rows.push(["Other direction", "link " + linkId(twin) + (r && r.flow && !Number.isNaN(r.flow[twin]) ? ", " + num(r.flow[twin]) + " " + UNIT[S.mode] : "")]);
  if (r && r.flow && !Number.isNaN(r.flow[l])) {
    rows.push(["Flow", num(r.flow[l]) + " " + UNIT[S.mode]]);
    if (r.time_min) rows.push(["Time", minutes(r.time_min[l]) + (r.free_flow_min ? " · free flow " + minutes(r.free_flow_min[l]) : "")]);
    if (r.delay && S.mode === "car") rows.push(["Delay", fmt(r.delay[l] * 100) + "% over free flow · " + num(Math.max(0, (r.time_min[l] - r.free_flow_min[l]) * 60)) + " s per car"]);
    if (r.volume_capacity && !Number.isNaN(r.volume_capacity[l])) rows.push(["Volume ÷ capacity", num(r.volume_capacity[l])]);
  }
  if (CAP[l] > 0) rows.push(["Capacity", fmt(CAP[l]) + " veh/h"]);
  for (const q of [Q, WQ]) if (q && !q.result && !q.capacity && !rows.some((x) => x[0] === q.label)) { const c = lcol(q.key); if (c) rows.push([q.label, num(cellOf(c, l))]); }
  const n = linkTrips(l); if (n) rows.push(["Trips held", num(n) + " per hour whose journey uses it (click for their pairs)"]);
  return rows;
}
function tip(l, ev) {
  if (l < 0) { $("tip").hidden = true; return; }
  showTip((CON[l] ? "connector " : "link ") + linkId(l), linkRows(l), ev);
}
// The hovered element of a layer other than the links, outlined.
function highlightItem(it) {
  if (!it || it.kind === "road") return;
  if (it.kind === "zone") { const path = zonePath(it.id); if (path) { ctx.strokeStyle = TH.ink; ctx.lineWidth = 2; ctx.stroke(path); } ctx.beginPath(); ctx.arc(sx(ZX[it.id]), sy(ZY[it.id]), 9, 0, 6.2832); ctx.strokeStyle = TH.ink; ctx.lineWidth = 2; ctx.stroke(); return; }
  const p = new Path2D(); let at = null;
  if (it.kind === "bike" || it.kind === "walk") { const f = FLOWS[it.kind], l = it.id; addLine(p, l, f.v[l] > 0 ? flowOffset(f, l, Math.round(flowWidth(f, l) * 2) / 2) : 0, 0); }
  else if (!it.stop) { const [x0, y0, x1, y1] = hopScreen(it.id, hopWidth(it.id)); p.moveTo(x0, y0); p.lineTo(x1, y1); }
  else at = [sx(A.tsx[it.id] * 0.1), sy(A.tsy[it.id] * 0.1)];
  if (at) { ctx.beginPath(); ctx.arc(at[0], at[1], 9, 0, 6.2832); ctx.strokeStyle = TH.ink; ctx.lineWidth = 2; ctx.stroke(); return; }
  ctx.strokeStyle = TH.surface; ctx.lineWidth = 5; ctx.stroke(p); ctx.strokeStyle = TH.ink; ctx.lineWidth = 2.2; ctx.stroke(p);
}
let raf = 0, idle = 0;
function redraw(moving) {
  MOVING = !!moving; if (raf) return;
  raf = requestAnimationFrame(() => { raf = 0; draw(); });
  clearTimeout(idle); if (moving) idle = setTimeout(() => { MOVING = false; draw(); writeHash(); }, 160);
}
let drag = null;
canvas.addEventListener("pointerdown", (e) => { drag = { x: e.clientX, y: e.clientY, cx: S.cx, cy: S.cy, moved: false }; canvas.setPointerCapture(e.pointerId); });
function setCursor(it) { canvas.style.cursor = drag && drag.moved ? "grabbing" : S.picking ? "crosshair" : it ? "pointer" : "default"; }
canvas.addEventListener("pointermove", (e) => {
  if (drag) { const dx = e.clientX - drag.x, dy = e.clientY - drag.y; if (Math.abs(dx) + Math.abs(dy) > 3) drag.moved = true; S.cx = drag.cx - dx * S.mpp; S.cy = drag.cy + dy * S.mpp; setCursor(null); redraw(true); return; }
  // While picking a pair, the zone a click would take.
  const under = S.picking ? zoneUnder(e.offsetX, e.offsetY) : -1, it = S.picking ? (under >= 0 ? { kind: "zone", id: under } : null) : pickItem(e.offsetX, e.offsetY), l = it && it.kind === "road" ? it.id : -1; setCursor(it);
  if (l !== S.hover || !sameItem(it, S.hoverItem)) { S.hover = l; S.hoverItem = it; redraw(false); }
  tipItem(it, e);
});
canvas.addEventListener("pointerup", (e) => {
  if (drag && !drag.moved && S.picking) pickAt(e.offsetX, e.offsetY);
  else if (drag && !drag.moved) { const it = pickItem(e.offsetX, e.offsetY); if (it && !it.stop) selectItem(it); else if (S.pair < 0) selectItem(null); }
  drag = null; setCursor(null); writeHash();
});
canvas.addEventListener("pointerleave", () => { S.hover = -1; S.hoverItem = null; $("tip").hidden = true; redraw(false); });
canvas.addEventListener("wheel", (e) => { e.preventDefault(); zoomAt(e.offsetX, e.offsetY, Math.exp(e.deltaY * 0.0015)); }, { passive: false });
canvas.addEventListener("dblclick", (e) => zoomAt(e.offsetX, e.offsetY, 0.4));
function zoomAt(px, py, factor) {
  const mx = S.cx + (px - W / 2) * S.mpp, my = S.cy - (py - H / 2) * S.mpp;
  S.mpp = Math.max(MIN_MPP, Math.min(MAX_MPP, S.mpp * factor));
  S.cx = mx - (px - W / 2) * S.mpp; S.cy = my + (py - H / 2) * S.mpp; redraw(true); levelButtons();
}
function goLevel(i) { S.mpp = levelMpp(i); redraw(false); levelButtons(); writeHash(); }
function levelButtons() { const cur = currentLevel(); document.querySelectorAll("#levels button").forEach((b, i) => { b.classList.toggle("on", i === cur); b.disabled = i > 0 && levelMpp(i) <= MIN_MPP && levelMpp(i - 1) <= MIN_MPP; }); }

// ---------------------------------------------------------- selection ----
function pairKm(p) { return Math.hypot(ZX[A.qd[p]] - ZX[A.qo[p]], ZY[A.qd[p]] - ZY[A.qo[p]]) / 1000; }
function placeName(p, end) { const z = end ? A.qd[p] : A.qo[p]; return z === NONE ? (end ? "destination" : "origin") : zoneName(z); }
function pairText(p) { return "#" + (p + 1) + " · " + placeName(p, 0) + " → " + placeName(p, 1) + " · " + num(A.qn[p]) + " trips/h"; }
function selectPair(k, fit) {
  if (!HAS_ROUTES || !(Number.isInteger(k) && k >= -1 && k < NP)) return;
  S.pair = k; S.hoverOpt = -1; JLEGS = new Map(); S.picking = 0; S.pickFrom = null;
  // Until a mode's chip is ticked or unticked, a pair shows its busiest mode's journeys (the first in its list), each
  // in a colour of its own; once chosen, the modes shown stay from pair to pair.
  if (k >= 0 && !S.modesChosen) S.hidden = new Set(MODES.map((_, m) => m).filter((m) => m !== A.om[A.qs[k]]));
  if (k >= 0) {
    const box = [Math.min(ZX[A.qo[k]], ZX[A.qd[k]]), Math.min(ZY[A.qo[k]], ZY[A.qd[k]]), Math.max(ZX[A.qo[k]], ZX[A.qd[k]]), Math.max(ZY[A.qo[k]], ZY[A.qd[k]])];
    for (const o of pairOptions(k)) { const legs = journeyLegs(o); JLEGS.set(o, legs); legsBox(legs, box); }
    if (fit !== false) { fitTo(box[0], box[1], box[2], box[3], 0.22); S.mpp = Math.max(MIN_MPP, Math.min(MAX_MPP, S.mpp)); }
  }
  $("pairpick").value = String(k); tripPanel(); renderLegend(); if (S.sel) linkPanel(); redraw(false); levelButtons(); writeHash();
}
// The share of journey o's length on the pieces (either way) of its mode's first route; NaN for the first itself. A
// ride's piece between two stops counts as the same only on the same line.
function pieceLengths(o) {
  const out = new Map();
  for (const leg of JLEGS.get(o) || []) for (let i = 0, p = leg.pts, tag = leg.line === undefined ? "" : "line " + leg.line + ":"; i + 3 < p.length; i += 2) {
    const a = p[i] + "," + p[i + 1], b = p[i + 2] + "," + p[i + 3];
    out.set(tag + (a < b ? a + ";" + b : b + ";" + a), Math.hypot(p[i + 2] - p[i], p[i + 3] - p[i + 1]));
  }
  return out;
}
function onFirst(o) {
  const first = pairOptions(OPT_PAIR[o]).find((q) => A.om[q] === A.om[o]);
  if (first === o || !isDrawn(o) || !isDrawn(first)) return NaN;
  const mine = pieceLengths(o), theirs = pieceLengths(first); let all = 0, on = 0;
  for (const [k, len] of mine) { all += len; if (theirs.has(k)) on += len; }
  return all > 0 ? on / all : NaN;
}
function label(o) { const m = MODES[A.om[o]]; return m[0].toUpperCase() + m.slice(1); }
function optionTitle(o) {
  const same = pairOptions(OPT_PAIR[o]).filter((q) => A.om[q] === A.om[o]);
  return label(o) + (same.length > 1 ? " " + modeRank(o) : "");
}
// The pair's card: its trips per mode (each a chip that draws the mode's journeys or not, with its share and its logsum,
// or its least cost for a mode by shortest routes),
// then each journey on one line: its colour, its name, its share of the pair's trips and its time.
function tripPanel() {
  const box = $("tripcard");
  if (S.pair < 0) { box.innerHTML = ""; $("routehint").hidden = false; pickHint(); return; }
  $("routehint").hidden = true;
  const p = S.pair, total = A.qn[p], opts = pairOptions(p), byMode = new Map(), all = total || 1;
  for (const o of opts) byMode.set(A.om[o], (byMode.get(A.om[o]) || 0) + A.on[o]);
  let h = '<div class="od"><span class="mk">A</span><b>' + escHtml(placeName(p, 0)) + '</b> → <span class="mk">B</span><b>' + escHtml(placeName(p, 1)) + "</b></div>";
  h += '<div class="odsub">' + num(total) + " trips/h · " + pairKm(p).toFixed(1) + " km apart</div>";
  const modes = [...byMode.entries()].sort((a, b) => b[1] - a[1] || a[0] - b[0]);
  const valueName = (m) => (LEAST_COST.has(MODES[m]) ? "least cost" : "logsum");
  const costOf = (m) => { const o = opts.find((q) => A.om[q] === m); return o === undefined || !isFinite(A.oc[o]) ? "" : ", " + valueName(m) + " " + num(A.oc[o]); };
  h += '<div class="chips">' + modes.map(([m, n]) => '<label class="chip' + (S.hidden.has(m) ? " off" : "") + '" title="Draw this mode\'s journeys on the map, or not' + escHtml(costOf(m) + (HOW[MODES[m]] ? "; assigned by " + HOW[MODES[m]][1] : "")) + '"><input type="checkbox" data-m="' + m + '"' + (S.hidden.has(m) ? "" : " checked") + "> " + MODES[m] + (HOW[MODES[m]] ? ' <span class="how">' + escHtml(HOW[MODES[m]][0]) + "</span>" : "") + " " + (100 * n / all).toFixed(1) + "%</label>").join("") + "</div>";
  if (!S.modesChosen && modes.length > 1) h += '<div class="more">Drawn: the mode with the most trips. Tick a mode to draw its journeys too.</div>';
  h += '<div class="opthead"><span>Journey</span><span title="The share of the route\'s length on its mode\'s route 1">on 1st</span><span>share</span><span>time</span></div>';
  for (const o of opts) {
    if (!listedOption(o)) continue;
    const n = A.on[o], drawn = !S.hidden.has(A.om[o]) && isDrawn(o);
    const more = MODES[A.om[o]] + " · " + num(n) + " trips/h" + (isFinite(A.oc[o]) ? " · the mode's " + valueName(A.om[o]) + " " + num(A.oc[o]) : "") + (isDrawn(o) ? (drawn ? "" : " · not drawn") : " · not drawn: " + (ROUTE_NOTES[MODES[A.om[o]]] || "no routes"));
    h += '<div class="opt' + (drawn ? "" : " off") + (S.hoverOpt === o ? " hl" : "") + '" data-o="' + o + '" title="' + escHtml(more) + '"><i class="dot" style="background:' + journeyColour(o) + '"></i><b>' + escHtml(optionTitle(o)) + "</b>" +
      '<span class="on">' + (isFinite(onFirst(o)) ? Math.round(100 * onFirst(o)) + "%" : "") + '</span><span class="pc">' + (n / all * 100).toFixed(n / all < 0.1 ? 1 : 0) + '%</span><span class="t">' + (isFinite(A.ot[o]) ? minutes(A.ot[o]) : "") + "</span></div>";
  }
  const links = [];
  if (opts.some((o) => modeRank(o) > MAX_SHOWN)) links.push('<a id="toggleall">' + (S.allOpts ? "The first " + MAX_SHOWN + " of each mode" : "All " + opts.length + " journeys") + "</a>");
  if (A.qr[p] > 0) links.push("<span>" + num(A.qr[p]) + " trips/h without an alternative</span>");
  if (links.length) h += '<div class="more">' + links.join(" · ") + "</div>";
  // What each of the pair's modes' routes are (the routes of the equilibrium, of the logit, the transit routes of the
  // choice of mode) or why they are not drawn.
  for (const [m] of modes) if (ROUTE_NOTES[MODES[m]]) h += '<div class="more">' + escHtml(ROUTE_NOTES[MODES[m]]) + "</div>";
  // A mode whose assignment used more of the pair's routes than the page holds: how many it used.
  for (const [m] of modes) {
    const used = A.qu ? A.qu[MODES.length * p + m] : 0, shown = opts.filter((o) => A.om[o] === m && isDrawn(o)).length;
    if (used > shown) h += '<div class="more">' + escHtml(MODES[m][0].toUpperCase() + MODES[m].slice(1) + ": the " + shown + " cheapest of the " + used + " routes the assignment used.") + "</div>";
  }
  // The run's modes that none of the pair's demand rows names: none of its trips can take them.
  const closed = Object.keys(ROUTE_NOTES).filter((name) => !(A.qm[p] & (1 << MODES.indexOf(name))));
  if (closed.length) h += '<div class="more">' + escHtml(closed.map((name) => name[0].toUpperCase() + name.slice(1)).join(", ") + ": none of this pair's demand rows names " + (closed.length > 1 ? "them" : "it") + ", so none of its trips can go by " + (closed.length > 1 ? "them" : "it") + ".") + "</div>";
  box.title = "Shares of the pair's trips per hour, all classes; a route's time at the run's final times (a transit route's with its waits), a mode's without routes drawn from the skims (the mean over classes, weighted by trips). Hover a journey to see it alone; click it to zoom to it.";
  box.innerHTML = h;
  box.querySelectorAll(".chip input").forEach((c) => c.addEventListener("change", () => { const m = +c.dataset.m; S.modesChosen = true; if (c.checked) S.hidden.delete(m); else S.hidden.add(m); S.hoverOpt = -1; tripPanel(); renderLegend(); redraw(false); writeHash(); }));
  box.querySelectorAll(".opt").forEach((row) => {
    const o = +row.dataset.o;
    row.addEventListener("pointerenter", () => { if (S.hidden.has(A.om[o]) || !isDrawn(o)) return; S.hoverOpt = o; redraw(false); });
    row.addEventListener("pointerleave", () => { S.hoverOpt = -1; redraw(false); });
    row.addEventListener("click", () => {
      const [x0, y0, x1, y1] = legsBox(JLEGS.get(o) || [], [Infinity, Infinity, -Infinity, -Infinity]);
      if (isFinite(x0)) { fitTo(x0, y0, x1, y1, 0.25); S.mpp = Math.max(MIN_MPP, Math.min(MAX_MPP, S.mpp)); redraw(false); levelButtons(); writeHash(); }
    });
  });
  const ta = $("toggleall"); if (ta) ta.addEventListener("click", () => { S.allOpts = !S.allOpts; S.hoverOpt = -1; tripPanel(); redraw(false); writeHash(); });
}
// ---- link analysis: a link's or a zone's whole row, and the pairs whose journeys use a link ----
const LINK_ROWS = 8;
function selectLink(l) { selectItem(l >= 0 ? { kind: "road", id: l } : null); }
function selectItem(it) {
  if (it && !(Number.isInteger(it.id) && it.id >= 0 && it.id < (it.kind === "transit" ? A.ta.length : it.kind === "zone" ? NZ : NL))) return;
  if (it && (it.kind === "bike" || it.kind === "walk") && !(FLOWS[it.kind] && (LM[it.id] & FLOWS[it.kind].bit))) return;
  S.sel = it; S.link = it && it.kind !== "transit" && it.kind !== "zone" ? it.id : -1; S.allPairs = false; linkPanel(); redraw(false); writeHash();
}
function rowsHtml(rows) { return '<div class="rows">' + rows.map(([k, v]) => "<span title=\"" + escHtml(k) + "\">" + escHtml(k) + "</span><span title=\"" + escHtml(v) + "\">" + escHtml(v) + "</span>").join("") + "</div>"; }
// The link's row: its id, ends and every column of the links table, then every mode's results on it.
function wholeRow(l) {
  const rows = [["link_id", linkId(l)], ["upstream", nodeId(LU[l])], ["downstream", nodeId(LD[l])]];
  for (const c of LCOL) { const v = cellOf(c, l); if (v !== "") rows.push([c.name, num(v)]); }
  for (const mode of RESULT_MODES) for (const [k, v] of Object.entries(RES[mode])) if (k !== "delay" && !Number.isNaN(v[l])) rows.push([mode + " · " + k, num(v[l])]);
  return rows;
}
function linkPanel() {
  const it = S.sel, box = $("linkinfo");
  box.hidden = !it; $("linkhint").hidden = !!it;
  if (!it) return;
  const i = it.id;
  let name, facts = [], rows = [], users = null;
  if (it.kind === "zone") { name = "Zone " + zoneName(i); rows = zoneRows(i, true); }
  else if (it.kind === "transit") {
    name = KINDS[A.tk[i]] + " · " + STOPS[A.ta[i]] + " → " + STOPS[A.tb[i]];
    facts = (HAS_RIDERS ? [num(A.tl[i]) + " riders/h"] : []).concat([num(A.tv[i]) + " vehicles/h", "lines " + hopLines(i).join(", ")]);
  } else {
    name = (CON[i] ? "Connector " : "Link ") + linkId(i) + " · " + (CLASSED ? className(i) : linkKind(i)) + " · " + fmt(LEN[i]) + " m";
    const r = RES[S.mode]; if (r && r.flow && !Number.isNaN(r.flow[i])) facts = [num(r.flow[i]) + " " + UNIT[S.mode]].concat(r.volume_capacity && !Number.isNaN(r.volume_capacity[i]) ? ["volume ÷ capacity " + num(r.volume_capacity[i])] : []);
    rows = wholeRow(i); users = LOPTS.subarray(LOPT_START[i], LOPT_START[i + 1]);
  }
  let h = '<div class="lname"><b>' + escHtml(name) + '</b><a id="linkclose" title="Close">×</a></div>' + (facts.length ? '<div class="lfacts">' + escHtml(facts.join(" · ")) + "</div>" : "");
  if (users && HAS_ROUTES) {
    // The pairs whose routes use the link, per pair and mode: every mode with routes drawn on links.
    const byPair = new Map(); let n = 0;
    for (const o of users) { const key = OPT_PAIR[o] * 4 + A.om[o]; byPair.set(key, (byPair.get(key) || 0) + A.on[o]); n += A.on[o]; }
    const list = [...byPair.entries()].sort((a, b) => b[1] - a[1] || a[0] - b[0]), top = list.length ? list[0][1] : 1, pairs = new Set(list.map(([key]) => key >> 2));
    h += '<div class="lsum" title="Counted over the ' + fmt(NP) + ' busiest pairs, the ones this page holds, on the routes of every mode drawn on links">' + (list.length ? "<b>" + num(n) + "</b> trips/h · <b>" + fmt(pairs.size) + "</b> pair" + (pairs.size === 1 ? "" : "s") : "No pairs held on its routes") + "</div>";
    for (const [key, c] of list.slice(0, S.allPairs ? list.length : LINK_ROWS)) {
      const k = key >> 2;
      h += '<div class="prow' + (S.pair === k ? " on" : "") + '" data-k="' + k + '" title="' + escHtml(pairText(k) + " · by " + MODES[key & 3]) + '"><b><s>' + escHtml(placeName(k, 0) + " → " + placeName(k, 1)) + "</s><em>" + MODES[key & 3] + '</em></b><i><u style="width:' + (100 * c / top).toFixed(0) + '%"></u></i><span>' + num(c) + "</span></div>";
    }
    if (list.length > LINK_ROWS) h += '<div class="more"><a id="allpairs">' + (S.allPairs ? "Top " + LINK_ROWS + " only" : "All " + list.length + " pairs and modes") + "</a></div>";
  }
  if (rows.length) h += rowsHtml(rows);
  box.innerHTML = h;
  $("linkclose").addEventListener("click", () => selectItem(null));
  box.querySelectorAll(".prow").forEach((r) => r.addEventListener("click", () => { const k = +r.dataset.k; selectPair(S.pair === k ? -1 : k, false); }));
  const ap = $("allpairs"); if (ap) ap.addEventListener("click", () => { S.allPairs = !S.allPairs; linkPanel(); });
}

// ------------------------------------------------------------ legend ----
function subtitle() {
  const what = S.mode === "all" ? "all links" : S.mode + " links";
  const parts = S.ly.links && (Q || WQ) ? [what, "one ribbon per direction", "width = " + (WQ ? WQ.label.toLowerCase() : "one for all"), "colour = " + (Q ? Q.label.toLowerCase() : "one for all")] : [what];
  $("subtitle").textContent = parts.join(" · ");
  renderLegend();
}
function linksLegend() {
  if (!Q) return { label: "One colour", bands: [""], stops: [TH.ramp_volume[2]] };
  if (Q.scale === "bands") return { label: Q.label + (Q.floor ? "; a link whose cars lose under " + FLOOR + " s each is drawn as " + Q.labels[0] : ""), bands: Q.labels, stops: TH.bands };
  if (Q.scale === "cat") return { label: Q.label, cats: Q.names.map((n, i) => [n, CATS[i]]) };
  if (Q.scale === "sqrt") return { label: Q.label + ", by its square root", low: "0", mid: num(QHI / 4), high: num(QHI) + "+", stops: TABLES.volume };
  return { label: Q.label, low: num(QLO), mid: num((QLO + QHI) / 2), high: num(QHI) + "+", stops: TABLES.volume };
}
function bandGradient(c) { const n = c.length; return "linear-gradient(90deg," + c.map((x, i) => x + " " + (100 * i / n).toFixed(2) + "% " + (100 * (i + 1) / n).toFixed(2) + "%").join(",") + ")"; }
function tripLegendItems() {
  const has = new Set(); for (const o of pairOptions(S.pair).filter((q) => shownOption(q) && isDrawn(q))) for (const leg of JLEGS.get(o) || []) has.add(leg.style);
  return Object.keys(LEG_STYLE_NAMES).filter((st) => has.has(st)).map((st) => [LEG_STYLE_NAMES[st], TH.ink2, st]);
}
function tripJourneyItems() { return pairOptions(S.pair).filter((o) => shownOption(o) && isDrawn(o)).map((o) => [optionTitle(o), journeyColour(o), journeyStyle(o)]); }
function transitKinds() { const seen = new Set(A.tk); return KINDS.map((name, k) => [name, k]).filter(([, k]) => seen.has(k)); }
const LINK_COUNTS = [["car", CAR], ["bike", BIKE], ["walk", WALK]].map(([name, bit]) => { let n = 0; for (let l = 0; l < NL; l++) if ((LM[l] & bit) && !CON[l]) n++; return [name, n]; }).filter(([, n]) => n > 0);
// The legend, for the card on the screen and the one an export draws: a section for each layer that is on, the trips'
// marks while a pair is shown, and the network's links per mode.
function legendSections(forExport) {
  const out = [];
  if (S.pair >= 0) {
    const rows = [tripLegendItems(), [["origin", "", "mark:A"], ["destination", "", "mark:B"]]];
    out.push({ title: "Trips between two zones", rows: forExport ? [tripJourneyItems(), ...rows] : rows, note: "line = mode; colour = journey" + (forExport ? "" : ", as in the list") + "; journeys on one street drawn side by side as one ribbon" });
  }
  // How the run assigned each mode, as the assignments are usually named.
  const how = MODES.filter((name) => HOW[name]);
  if (how.length) out.push({ title: "Assignment", rows: how.map((name) => [[name + ": " + HOW[name][1], TH.modes[MODES.indexOf(name)], STYLE_OF_MODE[MODES.indexOf(name)]]]) });
  if (S.ly.links && (Q || WQ)) {
    const lg = linksLegend();
    out.push({ title: (S.mode === "all" ? "Links" : S.mode[0].toUpperCase() + S.mode.slice(1) + " links" + (HOW[S.mode] ? " (" + HOW[S.mode][0] + ")" : "")), sub: lg.label, ramp: lg.cats ? null : lg, cats: lg.cats, note: WQ ? (WQ.capacity ? "width = road capacity per direction (log scale)" : "width = " + WQ.label.toLowerCase() + ", in proportion; the widest " + num(WMAX)) : "width: one for every link" });
  }
  if (S.ly.bike && FLOWS.bike && S.mode !== "bike") out.push({ title: "Cyclists", rows: [[["cyclists", TH.modes[1], "bike"]]], note: "width = cyclists per hour, full at " + num(FLOWS.bike.full) + " and more; faint = the bike network" });
  if (S.ly.walk && FLOWS.walk && S.mode !== "walk") out.push({ title: "Walkers", rows: [[["walkers", TH.modes[2], "walk"]]], note: "width = walkers per hour, full at " + num(FLOWS.walk.full) + " and more; faint = the walk network" });
  if (S.ly.transit && HAS_TRANSIT) out.push({ title: "Transit lines", rows: [transitKinds().map(([name, k]) => [name, TH.kinds[k], "drive"])], note: (HAS_RIDERS ? "width = riders per hour on board" + (META.transit_routes === "strategies" ? " (by the optimal strategies)" : "") : "width = vehicles per hour") + "; ○ stops" + (HAS_RIDERS ? ", size = boardings" : "") });
  // The zones: each kind present on its own line, with its mark.
  const kinds = [];
  if (S.ly.zones && HAS_OUTLINES) kinds.push(["mark:outline", "zone outline"]);
  if (S.ly.connectors && ZONE_KINDS.has(1)) kinds.push(["mark:zone1", "centroid: an artificial node where a zone's trips start and end, joined to the network by connectors (dashed)"]);
  if (S.ly.zones && ZONE_KINDS.has(0)) kinds.push(["mark:zone0", "zone on a network node: its trips start and end at that node"]);
  if (S.ly.zones && ZONE_KINDS.has(2)) kinds.push(["mark:zone2", "gateway or station at the edge of the study area: an outside zone on a network node"]);
  if (HAS_ZONES && kinds.length) out.push({ title: "Zones", items: kinds });
  out.push({ title: "Network", sub: "links: " + LINK_COUNTS.map(([name, n]) => fmt(n) + " " + name).join(" · ") + (NZ ? " · " + fmt(NZ) + " zones" : "") });
  return out;
}
function renderLegend() {
  const item = ([name, c, st]) => "<span>" + (st.startsWith("mark:") ? svgOf(24, 22, (rec) => drawMark(rec, st.slice(5), 12, 11)) : svgOf(26, 10, (rec) => drawSwatch(rec, 2, 5, 22, st, c))) + escHtml(name) + "</span>";
  const ramp = (r) => r.bands
    ? '<div class="bar" style="background:' + bandGradient(r.stops) + '"></div><div class="bands">' + r.bands.map((t) => "<span>" + t + "</span>").join("") + "</div>"
    : '<div class="bar" style="background:linear-gradient(90deg,' + r.stops.join(",") + ')"></div><div class="ends"><span>' + r.low + "</span><span>" + r.mid + "</span><span>" + r.high + "</span></div>";
  const cats = (c) => '<div class="cats">' + c.map(([n, col]) => '<span><i style="background:' + col + '"></i>' + escHtml(n) + "</span>").join("") + "</div>";
  const items = (list) => '<div class="items">' + list.map(([st, text]) => "<div>" + svgOf(24, 18, (rec) => drawMark(rec, st.slice(5), 12, 9)) + "<span>" + escHtml(text) + "</span></div>").join("") + "</div>";
  $("legendbody").innerHTML = legendSections(false).map((s) => '<div class="lg"><h3>' + escHtml(s.title) + "</h3>" + (s.sub ? '<div class="sub">' + escHtml(s.sub) + "</div>" : "") + (s.ramp ? ramp(s.ramp) : "") + (s.cats ? cats(s.cats) : "") + (s.items ? items(s.items) : "") +
    (s.rows || []).map((row) => '<div class="kinds">' + row.map(item).join("") + "</div>").join("") + (s.note ? '<div class="note">' + escHtml(s.note) + "</div>" : "") + "</div>").join("");
}
// The view (theme, mode, colour, width, layers, pair, link or zone, and zoom) after # in the address.
function writeHash() {
  const p = new URLSearchParams(); p.set("t", S.theme); p.set("m", S.mode); p.set("c", S.colour); p.set("w", S.width);
  if (S.pair >= 0) p.set("p", S.pair); if (S.sel) p.set("li", S.sel.kind[0] + S.sel.id);
  if (S.modesChosen) p.set("hm", [...S.hidden].join(".") || "-"); if (S.allOpts) p.set("ao", "1");
  p.set("ly", Object.keys(LAYER_KEY).filter((k) => S.ly[k]).map((k) => LAYER_KEY[k]).join("") || "-");
  p.set("z", [S.cx.toFixed(1), S.cy.toFixed(1), S.mpp.toFixed(3)].join(","));
  history.replaceState(null, "", "#" + p.toString());
}
function readHash() {
  const p = new URLSearchParams(location.hash.slice(1));
  if (p.get("t") && TOK[p.get("t")]) S.theme = p.get("t");
  if (p.get("m") && (p.get("m") === "all" || p.get("m") in MODE_BIT)) S.mode = p.get("m");
  if (p.get("c")) S.colour = p.get("c"); if (p.get("w")) S.width = p.get("w");
  if (p.get("ly") !== null) for (const k of Object.keys(LAYER_KEY)) S.ly[k] = p.get("ly").includes(LAYER_KEY[k]);
  if (p.get("hm") !== null) { S.modesChosen = true; for (const m of p.get("hm").split(".")) if (/^[0-3]$/.test(m)) S.hidden.add(+m); }
  if (p.get("ao") === "1") S.allOpts = true;
  return p;
}
