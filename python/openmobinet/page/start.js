
// ---------------------------------------------------------------- export ----
// (openmobisim's exports, unchanged but for the words of the legend's colours per word and the wordmark)
// The view as it is, with its title, legend and provenance: a PNG at twice the screen's resolution, or an SVG drawn
// by the same `draw()` into a recorder that writes vector paths instead of pixels.
class RecPath {
  constructor() { this.d = []; }
  moveTo(x, y) { this.d.push("M" + x.toFixed(2) + " " + y.toFixed(2)); }
  lineTo(x, y) { this.d.push("L" + x.toFixed(2) + " " + y.toFixed(2)); }
  closePath() { this.d.push("Z"); }
  arc(x, y, r) { this.d.push("M" + (x - r).toFixed(2) + " " + y.toFixed(2) + "a" + r + " " + r + " 0 1 0 " + (2 * r) + " 0a" + r + " " + r + " 0 1 0 " + (-2 * r) + " 0"); }
}
function svgRecorder() {
  const out = [], esc = (t) => String(t).replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/"/g, "&quot;");
  let current = new RecPath(), dash = null;
  const style = (r) => ` opacity="${r.globalAlpha}"`;
  const r = {
    out, strokeStyle: "#000", fillStyle: "#000", lineWidth: 1, globalAlpha: 1, lineCap: "round", lineJoin: "round",
    font: "10px sans-serif", textAlign: "left", textBaseline: "alphabetic",
    setTransform() {}, setLineDash(a) { dash = a.length ? a.join(" ") : null; },
    beginPath() { current = new RecPath(); }, moveTo(x, y) { current.moveTo(x, y); }, lineTo(x, y) { current.lineTo(x, y); },
    closePath() { current.closePath(); }, arc(x, y, rad) { current.arc(x, y, rad); },
    fillRect(x, y, w, h) { out.push(`<rect x="${x}" y="${y}" width="${w}" height="${h}" fill="${r.fillStyle}"/>`); },
    stroke(path) {
      const d = (path || current).d.join(""); if (!d) return;
      out.push(`<path d="${d}" fill="none" stroke="${r.strokeStyle}" stroke-width="${r.lineWidth}" stroke-linecap="${r.lineCap}" stroke-linejoin="${r.lineJoin}"${dash ? ` stroke-dasharray="${dash}"` : ""}${style(r)}/>`);
    },
    fill(path) { const d = (path || current).d.join(""); if (d) out.push(`<path d="${d}" fill="${r.fillStyle}"${style(r)}/>`); },
    fillText(t, x, y) {
      const anchor = { center: "middle", right: "end", end: "end" }[r.textAlign] || "start";
      out.push(`<text x="${x}" y="${y}" fill="${r.fillStyle}" text-anchor="${anchor}" dominant-baseline="central" style="font:${esc(r.font)}">${esc(t)}</text>`);
    },
    // A halo behind a label (the stops' ids).
    strokeText(t, x, y) {
      const anchor = { center: "middle", right: "end", end: "end" }[r.textAlign] || "start";
      out.push(`<text x="${x}" y="${y}" fill="none" stroke="${r.strokeStyle}" stroke-width="${r.lineWidth}" stroke-linejoin="round" text-anchor="${anchor}" dominant-baseline="central" style="font:${esc(r.font)}"${style(r)}>${esc(t)}</text>`);
    },
    measureText(t) { const c = document.createElement("canvas").getContext("2d"); c.font = r.font; return c.measureText(t); },
  };
  return r;
}
// The title above the map and the provenance below it: the words the page shows.
function exportFrame() { return { title: $("title").textContent, subtitle: $("subtitle").textContent, provenance: $("provenance").textContent, source: $("source").textContent }; }
const HEAD = 64, FOOT = 46;
// A text's lines within `w` px in a font, broken at its spaces.
function wrapText(m, text, font, w) {
  m.font = font; const lines = []; let line = "";
  for (const word of String(text).split(" ")) { const t = line ? line + " " + word : word; if (line && m.measureText(t).width > w) { lines.push(line); line = word; } else line = t; }
  if (line) lines.push(line); return lines;
}
// A "#rrggbb" colour `t` of the way from `a` to `b` (the card's tint, as the page's style sheet mixes it).
function mixHex(a, b, t) { const v = (h, i) => parseInt(h.slice(1 + 2 * i, 3 + 2 * i), 16); return "#" + [0, 1, 2].map((i) => Math.round(v(a, i) + (v(b, i) - v(a, i)) * t).toString(16).padStart(2, "0")).join(""); }
// An export's legend: the screen's card where the screen has it (on the left, under the title), with the same
// sections, compass and scale, drawn into a canvas or a recorder alike.
function legendCard(c, x0, y0) {
  const m = document.createElement("canvas").getContext("2d"), pad = 18, inner = 340 - 2 * pad, left = x0 + pad, ops = [];
  let y = y0 + 16;
  const say = (t, font, colour, x, yy, align) => ops.push(() => { c.font = font; c.fillStyle = colour; c.textAlign = align || "left"; c.fillText(t, x, yy); });
  const text = (t, size, colour, height) => { const font = size + "px " + FONT; for (const line of wrapText(m, t, font, inner)) { say(line, font, colour, left, y + height / 2); y += height; } };
  text("LEGEND", "600 11", TH.muted, 14); y += 10;
  for (const s of legendSections(true)) {
    text(s.title, "600 13", TH.ink, 19);
    if (s.sub) text(s.sub, "12", TH.ink2, 16);
    if (s.ramp) {
      const r = s.ramp, n = r.stops.length, step = inner / n, top = y + 6, font = "11px " + FONT;
      ops.push(() => r.stops.forEach((colour, i) => { c.fillStyle = colour; c.fillRect(left + i * step, top, r.bands ? step - 1.5 : step + 0.3, 10); }));
      if (r.bands) r.bands.forEach((t, i) => say(t, font, TH.ink2, left + (i + 0.5) * step, top + 20, "center"));
      else [[r.low, 0, "left"], [r.mid, inner / 2, "center"], [r.high, inner, "right"]].forEach(([t, dx, align]) => say(t, font, TH.ink2, left + dx, top + 20, align));
      y = top + 28;
    }
    // A colour per word: two columns of a swatch and its word.
    if (s.cats) {
      const font = "12px " + FONT, half = inner / 2;
      s.cats.forEach(([name, colour], i) => {
        const ix = left + (i % 2) * half, iy = y + 4 + Math.floor(i / 2) * 17 + 8;
        ops.push(() => { c.fillStyle = colour; c.fillRect(ix, iy - 4, 14, 8); }); say(name, font, TH.ink2, ix + 20, iy);
      });
      y += 8 + Math.ceil(s.cats.length / 2) * 17;
    }
    for (const row of s.rows || []) {
      const height = row.some(([, , st]) => st.startsWith("mark:")) ? 22 : 17, font = "12px " + FONT; let x = 0; y += 4; m.font = font;
      for (const [name, colour, style] of row) {
        const w = 22 + m.measureText(name).width;
        if (x > 0 && x + w > inner) { x = 0; y += height; }
        const ix = left + x, iy = y + height / 2;
        ops.push(() => exportItem(c, ix, iy, colour, style)); say(name, font, TH.ink2, ix + 22, iy); x += w + 14;
      }
      y += height;
    }
    // One line per item, its mark then its words, wrapped beside the mark (the zones' kinds).
    for (const [style, words] of s.items || []) {
      const font = "12px " + FONT, lines = wrapText(m, words, font, inner - 26), top = y + 4;
      ops.push(() => exportItem(c, left, top + 8, TH.ink, style));
      lines.forEach((line, i) => say(line, font, TH.ink2, left + 26, top + 8 + i * 16));
      y = top + Math.max(18, lines.length * 16);
    }
    if (s.note) { y += 4; text(s.note, "11", TH.muted, 15); }
    y += 12;
  }
  // The compass and the scale under a line, as in the card.
  const rule = y, px = parseFloat($("scalebar").style.width) || 0, base = rule + 12 + 28; y = base + 16;
  ops.push(() => {
    const line = (pts, close) => { c.beginPath(); pts.forEach(([px2, py], i) => (i ? c.lineTo(px2, py) : c.moveTo(px2, py))); if (close) c.closePath(); };
    c.strokeStyle = mixHex(TH.surface, TH.base, 0.75); c.lineWidth = 1; line([[left, rule], [left + inner, rule]]); c.stroke();
    c.fillStyle = TH.ink; line([[9, -26], [14, -11], [9, -14.5], [4, -11]].map(([ax, ay]) => [left + ax, base + ay]), true); c.fill();
    c.strokeStyle = TH.ink; c.lineWidth = 2; line([[0, -6], [0, 0], [px, 0], [px, -6]].map(([ax, ay]) => [left + 30 + ax, base - 1 + ay])); c.stroke();
  });
  say("N", "700 8px " + FONT, TH.ink, left + 9, base - 4, "center"); say($("scalelabel").textContent, "11px " + FONT, TH.ink, left + 30, base - 15);
  c.beginPath(); c.moveTo(x0, y0); c.lineTo(x0 + 340, y0); c.lineTo(x0 + 340, y); c.lineTo(x0, y); c.closePath();
  c.fillStyle = mixHex(TH.surface, TH.base, 0.36); c.fill(); c.strokeStyle = mixHex(TH.surface, TH.base, 0.75); c.lineWidth = 1; c.stroke();
  c.textBaseline = "middle"; ops.forEach((op) => op()); c.textAlign = "left"; c.textBaseline = "alphabetic";
}
// One item of an export's legend at (x, y), 16 px wide: a place's mark ("mark:<kind>", drawn small) or a leg's style.
function exportItem(c2d, x, y, colour, style) {
  if (style.startsWith("mark:")) {
    if (c2d.save) { c2d.save(); c2d.translate(x + 8, y); c2d.scale(0.7, 0.7); drawMark(c2d, style.slice(5), 0, 0); c2d.restore(); }
    else { const inner = svgRecorder(); drawMark(inner, style.slice(5), 0, 0); c2d.out.push(`<g transform="translate(${x + 8} ${y}) scale(0.7)">${inner.out.join("")}</g>`); }
    return;
  }
  drawSwatch(c2d, x, y, 16, style || "drive", colour);
}
// An export keeps the legend's card and has no controls: what the screen shows between its two cards is centred
// between the legend and the export's right edge, at the same scale.
function viewWithMoving(drawInto) {
  const moving = MOVING, hover = S.hover, item = S.hoverItem, cx = S.cx; MOVING = false; S.hover = -1; S.hoverItem = null;
  S.cx -= panelWidth() / 2 * S.mpp; EXPORTING = true;
  try { drawInto(); } finally { MOVING = moving; S.hover = hover; S.hoverItem = item; S.cx = cx; EXPORTING = false; }
}
// Where an export's mark goes: before the wordmark (right-aligned at W - 16, baseline y + 20, bold 11 px), as measured
// in the viewer's font, and centred on its lowercase body (an "x"'s height).
function markPlace(y) {
  const c = document.createElement("canvas").getContext("2d"), s = 0.22;
  c.font = "700 11px " + FONT;
  const word = c.measureText("openmobinet").width, x = c.measureText("x").actualBoundingBoxAscent || 6;
  return { x: W - 16 - word - 4 - 51 * s, y: y + 20 - x / 2 - 32 * s, s };
}
function exportSVG() {
  const f = exportFrame(), rec = svgRecorder(), keep = ctx, keepPath = window.Path2D;
  ctx = rec; window.Path2D = RecPath;
  try { viewWithMoving(draw); } finally { ctx = keep; window.Path2D = keepPath; draw(); }
  const esc = (t) => String(t).replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/"/g, "&quot;");
  const total = H + HEAD + FOOT, parts = [];
  // The SVG namespace from the page's own compass (the page names no address anywhere).
  const ns = $("compass").querySelector("svg").namespaceURI;
  parts.push(`<svg xmlns="${ns}" width="${W}" height="${total}" viewBox="0 0 ${W} ${total}" font-family="${esc(FONT)}">`);
  parts.push(`<rect width="${W}" height="${total}" fill="${TH.surface}"/>`);
  parts.push(`<g transform="translate(0 ${HEAD})">${rec.out.join("")}</g>`);
  // The bands above and below the map, painted over whatever of it runs past the view.
  parts.push(`<rect width="${W}" height="${HEAD}" fill="${TH.surface}"/><rect y="${HEAD + H}" width="${W}" height="${FOOT}" fill="${TH.surface}"/>`);
  parts.push(`<text x="16" y="26" font-size="17" font-weight="700" fill="${TH.ink}">${esc(f.title)}</text>`);
  parts.push(`<text x="16" y="48" font-size="11.5" fill="${TH.ink2}">${esc(f.subtitle)}</text>`);
  const y = HEAD + H + 18, card = svgRecorder(); legendCard(card, 16, HEAD + 16); parts.push(card.out.join(""));
  parts.push(`<text x="${W - 16}" y="${y + 4}" font-size="9.5" text-anchor="end" fill="${TH.ink2}">${esc([f.provenance, f.source].filter(Boolean).join(" · "))}</text>`);
  parts.push(`<text x="${W - 16}" y="${y + 20}" font-size="11" font-weight="700" text-anchor="end" fill="${TH.ink}">openmobinet</text>`);
  const m = markPlace(y);
  parts.push(`<path transform="translate(${m.x.toFixed(2)} ${m.y.toFixed(2)}) scale(${m.s})" d="${LOGO}" fill="${TH.mark}"/>`);
  parts.push("</svg>");
  return parts.join("");
}
function exportPNG() {
  const f = exportFrame(), scale = 2, off = document.createElement("canvas");
  off.width = Math.round(W * scale); off.height = Math.round((H + HEAD + FOOT) * scale);
  const o = off.getContext("2d"), map = document.createElement("canvas");
  map.width = Math.round(W * scale); map.height = Math.round(H * scale);
  const keep = ctx, keepDpr = DPR; ctx = map.getContext("2d"); DPR = scale;
  try { viewWithMoving(draw); } finally { ctx = keep; DPR = keepDpr; draw(); }
  o.setTransform(scale, 0, 0, scale, 0, 0);
  o.fillStyle = TH.surface; o.fillRect(0, 0, W, H + HEAD + FOOT);
  o.drawImage(map, 0, HEAD, W, H);
  o.fillStyle = TH.ink; o.font = "700 17px " + FONT; o.fillText(f.title, 16, 26);
  o.fillStyle = TH.ink2; o.font = "11.5px " + FONT; o.fillText(f.subtitle, 16, 48);
  const y = HEAD + H + 18; legendCard(o, 16, HEAD + 16);
  o.textAlign = "right"; o.fillStyle = TH.ink2; o.font = "9.5px " + FONT;
  o.fillText([f.provenance, f.source].filter(Boolean).join(" · "), W - 16, y + 4);
  o.fillStyle = TH.ink; o.font = "700 11px " + FONT; o.fillText("openmobinet", W - 16, y + 20);
  const m = markPlace(y);
  o.save(); o.translate(m.x, m.y); o.scale(m.s, m.s); o.fillStyle = TH.mark; o.fill(new Path2D(LOGO)); o.restore();
  return off.toDataURL("image/png");
}
function download(name, url) { const a = document.createElement("a"); a.href = url; a.download = name; document.body.appendChild(a); a.click(); a.remove(); }
function exportName(ext) { return (META.title || "openmobinet map").replace(/[^\w\- ]+/g, "").trim().replace(/\s+/g, "_") + "." + ext; }
function exportAs(kind) {
  const data = kind === "svg" ? exportSVG() : exportPNG();
  download(exportName(kind), kind === "svg" ? URL.createObjectURL(new Blob([data], { type: "image/svg+xml" })) : data);
}
// ------------------------------------------------------------ controls ----
function options(select, list, chosen) {
  select.innerHTML = list.map(([value, text]) => '<option value="' + escHtml(value) + '">' + escHtml(text) + "</option>").join("");
  select.value = chosen;
}
// The mode's choices of colour and width; a choice the mode does not have falls back to the default.
function choices() {
  const qs = quantities(S.mode), ws = widths(S.mode);
  const car = S.mode === "car" && qs.some((q) => q.key === "volume_capacity") && CAPS.length;
  if (!qs.some((q) => q.key === S.colour) && S.colour !== "none") S.colour = IS_RESULT ? (car ? "volume_capacity" : "flow") : "none";
  if (!ws.some((q) => q.key === S.width)) S.width = IS_RESULT && RES[S.mode] ? "flow" : "none";
  options($("colour"), [["none", "One colour"]].concat(qs.map((q) => [q.key, q.label])), S.colour);
  options($("width"), ws.map((q) => [q.key, q.label]), S.width);
}
// The layers; the first is named after the mode shown ("Car links", "All links").
const LAYER_ROWS = [
  ["links", "", "ribbons: width and colour as chosen below"],
  ["bike", "Cyclists", "the bike flows over the links shown"],
  ["walk", "Walkers", "the walk flows over the links shown"],
  ["transit", "Transit lines", "width = riders per hour (before a run, vehicles per hour), colour = kind of service"],
  ["zones", "Zones", "outlines, zones on network nodes, the zones' ids"],
  ["connectors", "Centroids and connectors", "a zone's artificial node and links"],
];
function layerRows() {
  const present = { links: true, bike: !!FLOWS.bike && S.mode !== "bike", walk: !!FLOWS.walk && S.mode !== "walk", transit: HAS_TRANSIT, zones: HAS_ZONES, connectors: HAS_CONNECTORS };
  const mark = { links: '<i class="sw ramp" style="background:linear-gradient(90deg,' + TH.ramp_delay.join(",") + ')"></i>', bike: '<i class="sw" style="border-top:3px dashed ' + TH.modes[1] + '"></i>', walk: '<i class="sw" style="border-top:3px dotted ' + TH.modes[2] + '"></i>', transit: '<i class="sw" style="border-top:3px solid ' + TH.modes[3] + '"></i>', zones: '<i class="sw" style="border-top:2px solid ' + TH.muted + '"></i>', connectors: '<i class="sw" style="border-top:2px dashed ' + TH.muted + '"></i>' };
  const named = (k, name) => (k === "links" ? (S.mode === "all" ? "All" : S.mode[0].toUpperCase() + S.mode.slice(1)) + " links" : name);
  $("layerrows").innerHTML = LAYER_ROWS.filter(([k]) => present[k]).map(([k, name, hint]) => `<label title="${hint}"><input type="checkbox" data-layer="${k}"${S.ly[k] ? " checked" : ""}> ${mark[k]} ${named(k, name)}</label>`).join("");
  document.querySelectorAll("#layerrows input").forEach((box) => box.addEventListener("change", (e) => {
    S.ly[e.target.dataset.layer] = e.target.checked;
    $("trafficgroup").hidden = !S.ly.links; refresh(); subtitle();
    S.hover = -1; S.hoverItem = null; redraw(false); writeHash();
  }));
}
function wire() {
  $("theme").addEventListener("click", () => { setTheme(S.theme === "paper" ? "night" : "paper"); layerRows(); subtitle(); redraw(false); writeHash(); });
  $("mode").addEventListener("change", (e) => { S.mode = e.target.value; choices(); refresh(); layerRows(); subtitle(); redraw(false); writeHash(); });
  $("colour").addEventListener("change", (e) => { S.colour = e.target.value; refresh(); subtitle(); redraw(false); writeHash(); });
  $("width").addEventListener("change", (e) => { S.width = e.target.value; refresh(); subtitle(); redraw(false); writeHash(); });
  document.querySelectorAll("#levels button").forEach((b, i) => b.addEventListener("click", () => goLevel(i)));
  $("zin").addEventListener("click", () => zoomAt(W / 2, H / 2, 0.5)); $("zout").addEventListener("click", () => zoomAt(W / 2, H / 2, 2));
  $("fit").addEventListener("click", () => { fitTo(EX0, EY0, EX1, EY1, 0.06); redraw(false); levelButtons(); writeHash(); });
  $("exportpng").addEventListener("click", () => exportAs("png")); $("exportsvg").addEventListener("click", () => exportAs("svg"));
  if (HAS_ROUTES) {
    const pick = $("pairpick"), first = NP === 1 ? "1 pair" : fmt(NP) + " pairs, the most trips first";
    pick.innerHTML = '<option value="-1">' + first + "…</option>" + Array.from({ length: NP }, (_, k) => '<option value="' + k + '">' + escHtml(pairText(k)) + "</option>").join("");
    pick.addEventListener("change", (e) => selectPair(+e.target.value, true));
    $("prev").addEventListener("click", () => selectPair(S.pair <= 0 ? NP - 1 : S.pair - 1, true)); $("next").addEventListener("click", () => selectPair((S.pair + 1) % NP, true));
    $("pickmap").addEventListener("click", () => { S.picking = S.picking ? 0 : 1; S.pickFrom = null; setCursor(null); pickHint(); redraw(false); });
    $("clear").addEventListener("click", () => { S.picking = 0; setCursor(null); selectPair(-1, false); selectLink(-1); });
  }
  window.addEventListener("resize", () => { resize(); redraw(false); });
  window.addEventListener("keydown", (e) => { if (e.key === "Escape") { if (S.picking) { S.picking = 0; S.pickFrom = null; setCursor(null); pickHint(); redraw(false); return; } selectLink(-1); if (S.pair >= 0) selectPair(-1, false); } });
}

// ---------------------------------------------------------------- start ----
function start() {
  $("title").textContent = META.title;
  $("provenance").textContent = META.provenance; $("provenance").title = META.provenance; $("source").textContent = META.source; $("source").title = META.source;
  $("budget").textContent = (IS_RESULT && META.pairs_total ? fmt(NP) + " of " + count(META.pairs_total, "pair") + " held · " : "") + count(NL, "link") + " · " + count(NZ, "zone") + " · " + META.megabytes.toFixed(1) + " MB";
  document.title = META.title + " · openmobinet";
  const icon = document.createElement("link"); icon.rel = "icon";
  icon.href = "data:image/svg+xml," + encodeURIComponent(`<svg xmlns="${$("compass").querySelector("svg").namespaceURI}" viewBox="0 0 64 64"><path d="${LOGO}" fill="${TOK.paper.mark}"/></svg>`);
  document.head.appendChild(icon);
  $("routegroup").hidden = !HAS_ROUTES; $("routehint").dataset.text = $("routehint").textContent;
  // What the page opens on: the writer's choice of mode, colour and width; on a run's page the cars by volume over
  // capacity and flow (openmobisim's opening colour), on a network's the plain network. The address overrides them.
  S.mode = META.show.mode; S.colour = META.show.colour || "none"; S.width = META.show.width || "none"; S.ly.transit = !IS_RESULT;
  if (IS_RESULT && !META.show.colour) S.colour = "";
  if (IS_RESULT && !META.show.width) S.width = "";
  const p = readHash();
  // A result without link flows (transit alone) shows its network's links, as a network's page does.
  const byResult = IS_RESULT && RESULT_MODES.length > 0;
  const modes = byResult ? RESULT_MODES : ["all"].concat(LINK_COUNTS.map(([name]) => name));
  if (!modes.includes(S.mode)) S.mode = modes[0];
  options($("mode"), modes.map((m) => [m, m === "all" ? "All links" : m[0].toUpperCase() + m.slice(1) + (byResult ? " (" + UNIT[m] + ")" : " links")]), S.mode);
  setTheme(S.theme); resize(); choices(); refresh();
  fitTo(EX0, EY0, EX1, EY1, 0.06); FIT.mpp = S.mpp; MAX_MPP = FIT.mpp * 1.6; MIN_MPP = Math.max(0.25, Math.min(0.5, FIT.mpp / 200));
  subtitle(); layerRows(); wire(); $("trafficgroup").hidden = !S.ly.links;
  if (p.get("z")) { const [x, y, m] = p.get("z").split(",").map(Number); if (isFinite(m)) { S.cx = x; S.cy = y; S.mpp = Math.max(MIN_MPP, Math.min(MAX_MPP, m)); } }
  if (p.get("p") !== null && HAS_ROUTES && /^\d+$/.test(p.get("p"))) selectPair(+p.get("p"), !p.get("z"));
  if (/^[rbwtz]\d+$/.test(p.get("li") || "")) selectItem({ kind: { r: "road", b: "bike", w: "walk", t: "transit", z: "zone" }[p.get("li")[0]], id: +p.get("li").slice(1), stop: false });
  levelButtons(); draw(); writeHash();
  // What the page read, for a check: the links, the zones, the pairs, their journeys, the transit hops.
  const d = document.body.dataset;
  d.links = NL; d.zones = NZ; d.pairs = NP; d.journeys = A.om.length; d.hops = A.ta.length;
  d.state = "ready";
}
start();
})();
