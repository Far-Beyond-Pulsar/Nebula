'use strict';
// The build lanes, drawn on canvases every frame so that time moves smoothly.

const ROW = 28, GUTTER = 72, AXIS = 22, STRIP = 64, NAMED_PX = 56, JOIN_PX = 24, NAME_PX = 32;
/** The shortest and the longest time the lanes can be zoomed to, in seconds. */
const NARROWEST = 5, WIDEST = 6 * 3600;
const MONO = "'JetBrains Mono', ui-monospace, Consolas, monospace";
const STILL = matchMedia('(prefers-reduced-motion: reduce)');

const L = {
  span: 1800, zoomEnd: null, picked: null, closed: new Set(),
  /** The window on screen, which glides to a newly chosen one. */
  shown: null, from: null, since: 0,
  pointer: null, hover: null, hits: new WeakMap(), loads: new Map()
};

function choose(span, zoomEnd = null) {
  L.from = L.shown; L.since = performance.now();
  L.span = span; L.zoomEnd = zoomEnd;
}
/** Where the plot of a lane or strip canvas begins and how wide it is. */
const plotWidth = full => Math.max(50, full - GUTTER - 8);
/** Zoom the time in view by `factor`, holding the moment under `clientX` on
 * `canvas` where it is. Pointed past the plot, its nearer end is held. */
function zoomAt(factor, canvas, clientX) {
  const box = canvas?.getBoundingClientRect(), t = now();
  const at = box ? Math.min(1, Math.max(0, (clientX - box.left - GUTTER) / plotWidth(box.width))) : 1;
  const span = Math.min(WIDEST, Math.max(NARROWEST, L.span * factor));
  const held = (L.zoomEnd ?? t) - L.span * (1 - at);
  const end = held + span * (1 - at);
  // Up against the present, it keeps following the builds.
  L.span = span; L.zoomEnd = end >= t - span * .02 ? null : end;
  L.from = null;
}
/** The time shown now: its end, and how long it is. */
function windowNow() {
  const end = L.zoomEnd ?? now();
  let span = L.span, to = end;
  const part = STILL.matches ? 1 : Math.min(1, (performance.now() - L.since) / 280);
  if (L.from && part < 1) {
    const e = 1 - (1 - part) ** 3;
    // Lengths glide by their ratio, so that a zoom from minutes to seconds is even.
    span = L.from.span * (L.span / L.from.span) ** e;
    to = L.from.to + (end - L.from.to) * e;
  }
  L.shown = {span, to};
  return {from: to - span, to, span};
}

/** The rows of the machine panels, with whom each lane belongs to. */
function machines() {
  const out = [], map = byLane(), here = hereJobs();
  if (D.compiles.length) {
    const n = Math.max(1, ...here.map(j => j.index + 1)), lanes = Array.from({length: n}, () => []);
    here.forEach(j => lanes[j.index].push(j));
    out.push({key: 'here', name: 'This machine', note: 'compiles kept here, shown when they end', rows: lanes.map((jobs, i) => ({tag: String(i).padStart(2, '0'), title: 'Lanes here are laid out by overlap. Which core ran a compile is not reported.', place: 'This machine', jobs}))});
  }
  const cached = cachedJobs();
  if (cached.length) {
    const n = cached.reduce((most, j) => Math.max(most, j.index + 1), 1), lanes = Array.from({length: n}, () => []);
    cached.forEach(j => lanes[j.index].push(j));
    out.push({key: 'cache', name: 'From cache', note: `${cached.length} compiles the cluster had done before`, rows: lanes.map((jobs, i) => ({tag: String(i).padStart(2, '0'), title: 'The cluster had done these compiles before, so no agent ran them. Lanes here are laid out by overlap.', place: 'From cache', jobs}))});
  }
  for (const g of together(agents())) {
    const rows = [], gpus = sum(g.agents, a => a.gpus.length);
    for (const gpu of [false, true]) {
      let number = 0;
      for (const a of g.agents) for (let i = 0; i < (gpu ? a.gpus.length : a.cpu_lanes); i++, number++) {
        const place = `${a.name} · ${laneName({machine: a.name, gpu, index: i})}`, tag = gpu ? (gpus === 1 ? 'GPU' : `GPU${number}`) : String(number).padStart(2, '0');
        // Each agent tells the load of the whole machine.
        const load = gpu ? gpuLoad(a, i) : g.agents[0].load.core_percent[number];
        const said = load == null ? (gpu ? 'How busy the card is, is not known.' : 'The machine has no core of this number.') : gpu ? `The graphics card is ${load}% busy.` : `Core ${tag} of the machine is ${load}% busy. Jobs are not tied to a core.`;
        rows.push({id: `${g.key}/${tag}`, tag, load, title: said, place, jobs: map.get(`${a.name}|${gpu ? 'g' : 'c'}${i}`) ?? []});
      }
    }
    out.push({key: g.key, name: g.name, group: g, gpus, rows});
  }
  return out;
}

/** Short jobs in a row share a bar. Running jobs keep one of their own. */
function barsOf(jobs, from, to, width, t) {
  const px = s => s / (to - from) * width, out = [];
  // The first job of the lane that can be seen.
  let lo = 0, hi = jobs.length;
  while (lo < hi) { const mid = lo + hi >> 1; if ((jobs[mid].end ?? t) < from) lo = mid + 1; else hi = mid; }
  const narrow = j => j.end != null && px(j.end - j.start) < NAMED_PX;
  for (let i = lo; i < jobs.length && jobs[i].start <= to; i++) {
    const j = jobs[i], end = j.end ?? t, last = out.at(-1);
    if (last && narrow(j) && narrow(last.jobs[last.jobs.length - 1]) && px(j.start - last.end) <= JOIN_PX) {
      last.jobs.push(j); last.end = Math.max(last.end, end);
      if (end - j.start > (last.named.end ?? t) - last.named.start) last.named = j;
    } else out.push({jobs: [j], start: j.start, end, named: j});
  }
  return out;
}

const widths = new Map();
// Names measured before the web font came are measured again.
document.fonts?.addEventListener('loadingdone', () => widths.clear());
function textWidth(ctx, text) {
  let w = widths.get(text);
  if (w === undefined) { if (widths.size > 20000) widths.clear(); widths.set(text, w = ctx.measureText(text).width); }
  return w;
}
function fit(ctx, text, room) {
  if (textWidth(ctx, text) <= room) return text;
  let lo = 0, hi = text.length;
  while (lo < hi) { const mid = lo + hi + 1 >> 1; if (textWidth(ctx, text.slice(0, mid) + '…') <= room) lo = mid; else hi = mid - 1; }
  return lo ? text.slice(0, lo) + '…' : '';
}
/** The longest names of a shared bar that fit, and how many more there are. */
function names(ctx, jobs, room) {
  const list = [...jobs].sort((a, b) => (b.end - b.start) - (a.end - a.start)).map(j => unitOf(j.title));
  let said = '';
  for (let i = 0; i < list.length; i++) {
    const next = (i ? `${said}, ` : '') + list[i], left = list.length - i - 1;
    if (i && textWidth(ctx, next + (left ? ` +${left}` : '')) > room) return fit(ctx, `${said} +${left + 1}`, room);
    said = next;
  }
  return fit(ctx, said, room);
}

const TICKS = [1, 2, 5, 10, 15, 30, 60, 120, 300, 600, 900, 1800, 3600, 7200];
/** The times to mark, as seconds before now. */
function ticks(from, to, width) {
  const t = now(), step = TICKS.find(s => s >= (to - from) / Math.max(2, width / 150)) ?? 7200, out = [];
  for (let back = Math.ceil((t - to) / step) * step; back <= t - from; back += step) out.push({back, x: (t - back - from) / (to - from) * width});
  return out;
}

function prepare(canvas, height) {
  const dpr = devicePixelRatio || 1, width = canvas.clientWidth;
  if (canvas.style.height !== `${height}px`) canvas.style.height = `${height}px`;
  if (canvas.width !== Math.round(width * dpr) || canvas.height !== Math.round(height * dpr)) { canvas.width = Math.round(width * dpr); canvas.height = Math.round(height * dpr); }
  const ctx = canvas.getContext('2d');
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  return {ctx, width};
}

function block(ctx, x, y, w, h, r) {
  ctx.beginPath();
  if (ctx.roundRect) ctx.roundRect(x, y, w, h, Math.max(0, Math.min(r, w / 2))); else ctx.rect(x, y, w, h);
}

/** Lines of time, the starts of builds, and where the pointer is. */
function backdrop(ctx, w, x, width, height, top = 0) {
  ctx.fillStyle = 'rgba(255,255,255,.06)';
  for (const k of ticks(w.from, w.to, width)) ctx.fillRect(Math.round(x + k.x) - .5, top, 1, height);
  ctx.strokeStyle = 'rgba(250,250,250,.28)'; ctx.lineWidth = 1; ctx.setLineDash([3, 3]);
  for (const s of sessions()) {
    if (s.start < w.from || s.start > w.to) continue;
    const at = Math.round(x + (s.start - w.from) / w.span * width) - 1.5;
    ctx.beginPath(); ctx.moveTo(at, top); ctx.lineTo(at, top + height); ctx.stroke();
  }
  ctx.setLineDash([]);
}
function crosshair(ctx, x, width, height) {
  const p = L.pointer;
  if (!p || p.x < x || p.x > x + width) return;
  ctx.fillStyle = 'rgba(250,250,250,.16)';
  ctx.fillRect(Math.round(p.x), 0, 1, height);
}

/** One job, or several short ones that share a bar. */
function drawBar(ctx, b, y, at, edge, far, t, flash, hovered) {
  // The bar as far as it is on screen; the times within it keep their places.
  const x = Math.max(edge - 4, at(b.start)), w = Math.min(far + 4, at(b.end)) - x;
  const j = b.named, shared = b.jobs.length > 1, running = j.end == null && !shared;
  const colorFor = q => q.fate === 'failed' ? '#ef4444' : q.fate ? '#eab308' : q.cached ? CACHE : colorOf(buildOf(q));
  const solid = colorFor(j), fill = shared ? mix('#0a0a0a', solid, .46) : solid, h = ROW - 4;
  ctx.globalAlpha = L.picked && b.jobs.every(q => buildOf(q) !== L.picked) ? .15 : 1;
  const apart = w > 4 ? 1 : 0, wide = Math.max(1.5, w - apart);
  ctx.save();
  block(ctx, x, y, wide, h, 3);
  ctx.fillStyle = hovered ? mix(fill, '#ffffff', .14) : fill; ctx.fill();
  ctx.clip();
  if (!shared && j.run != null && w > 3) {
    const fetching = at(j.run);
    if (fetching - at(j.start) >= 1) { ctx.fillStyle = '#848484'; ctx.fillRect(x, y, fetching - x, h); }
  }
  // A compile that came here after it failed on the cluster.
  if (!shared && j.redo) { ctx.fillStyle = '#eab308'; ctx.fillRect(x, y, 4, h); }
  // A light edge along the top gives the bar some depth.
  ctx.fillStyle = 'rgba(255,255,255,.14)'; ctx.fillRect(x, y, wide, 1);
  if (running && !STILL.matches) {
    const step = 12, shift = (performance.now() / 45) % step;
    ctx.fillStyle = 'rgba(255,255,255,.1)';
    for (let s = x - h - step + shift; s < x + wide; s += step) { ctx.beginPath(); ctx.moveTo(s, y + h); ctx.lineTo(s + 5, y + h); ctx.lineTo(s + 5 + h, y); ctx.lineTo(s + h, y); ctx.fill(); }
    const tail = Math.min(26, wide / 3), head = ctx.createLinearGradient(x + wide - tail, 0, x + wide, 0);
    head.addColorStop(0, 'rgba(255,255,255,0)'); head.addColorStop(1, 'rgba(255,255,255,.32)');
    ctx.fillStyle = head; ctx.fillRect(x + wide - tail, y, tail, h);
  }
  if (shared) {
    for (const q of b.jobs) { ctx.fillStyle = colorFor(q); ctx.fillRect(at(q.start), y + h - 4, Math.max(1, at(q.end ?? t) - at(q.start) - (b.jobs.length * 2 < w ? 1 : 0)), 4); }
  }
  // The name stays in sight when the bar began before the window.
  const text = Math.max(x, edge), room = x + wide - text - 8;
  if (room >= NAME_PX - 8) {
    const name = shared ? names(ctx, b.jobs, room) : fit(ctx, unitOf(j.title), room);
    ctx.fillStyle = ink(!shared && j.run != null && at(j.run) - text > room / 2 ? '#848484' : fill);
    ctx.fillText(name, text + 4, y + h / 2 + .5 - (shared ? 2 : 0));
  }
  if (flash > 0) { ctx.fillStyle = `rgba(255,255,255,${.6 * flash})`; ctx.fillRect(x, y, wide, h); }
  ctx.restore();
  if (running || hovered) {
    ctx.strokeStyle = '#fafafa'; ctx.lineWidth = 1;
    block(ctx, x + .5, y + .5, Math.max(1, wide - 1), h - 1, 3); ctx.stroke();
  }
  ctx.globalAlpha = 1;
}

function drawLanes(canvas, machine, w) {
  const rows = machine.rows, height = rows.length * ROW + AXIS, {ctx, width: full} = prepare(canvas, height);
  const x = GUTTER, width = plotWidth(full), t = now(), hits = [];
  // Only the rows on screen are drawn.
  const box = canvas.getBoundingClientRect(), view = $('#view').getBoundingClientRect();
  const first = Math.max(0, Math.floor((view.top - box.top) / ROW)), last = Math.min(rows.length, Math.ceil((view.bottom - box.top) / ROW));
  ctx.clearRect(0, 0, full, height);
  for (let i = first; i < last; i++) if (i % 2) { ctx.fillStyle = 'rgba(56,189,248,.055)'; ctx.fillRect(0, i * ROW, full, ROW); }
  backdrop(ctx, w, x, width, rows.length * ROW);

  ctx.font = `10.5px ${MONO}`; ctx.textBaseline = 'middle';
  const hovered = L.hover?.canvas === canvas ? L.hover.key : null;
  for (let i = first; i < last; i++) {
    const row = rows[i], y = i * ROW + 2;
    // The number's color follows the load of its core, gently.
    let load = null;
    if (row.load != null) { const old = L.loads.get(row.id) ?? row.load; load = old + (row.load - old) * .08; L.loads.set(row.id, load); }
    const color = load == null ? '#262626' : heat(load);
    block(ctx, 16, y, 40, ROW - 4, 4); ctx.fillStyle = color; ctx.fill();
    if (load == null) { ctx.strokeStyle = '#333333'; ctx.stroke(); }
    ctx.fillStyle = load == null ? '#fafafa' : ink(color); ctx.textAlign = 'center'; ctx.font = `500 10.5px ${MONO}`;
    ctx.fillText(row.tag, 36, y + 12.5);
    ctx.textAlign = 'left'; ctx.font = `10.5px ${MONO}`;
    hits.push({x: 16, y, w: 40, h: ROW - 4, key: `n${i}`, row});

    ctx.save(); ctx.beginPath(); ctx.rect(x, i * ROW, width, ROW); ctx.clip();
    const per = width / w.span, at = s => x + (s - w.from) * per;
    for (const b of barsOf(row.jobs, w.from, w.to, width, t)) {
      const left = Math.max(x - 4, at(b.start)), right = Math.min(x + width + 4, at(b.end)), key = `${i}:${b.jobs[0].start}`;
      const ended = D.ended.get(b.named.key), flash = ended && b.jobs.length === 1 ? 1 - (performance.now() - ended) / 700 : 0;
      drawBar(ctx, b, y, at, x, x + width, t, flash, hovered === key);
      hits.push({x: Math.max(x, left), y, w: Math.max(3, right - Math.max(x, left)), h: ROW - 4, key, bar: b, place: row.place});
    }
    ctx.restore();
  }

  ctx.fillStyle = '#a1a1a1'; ctx.font = `10.5px ${MONO}`; ctx.textBaseline = 'middle';
  ctx.fillStyle = '#0a0a0a'; ctx.fillRect(0, rows.length * ROW, full, AXIS);
  ctx.fillStyle = '#8a8a8a';
  for (const k of ticks(w.from, w.to, width)) {
    ctx.textAlign = k.x < 30 ? 'left' : k.x > width - 30 ? 'right' : 'center';
    ctx.fillText(ago(k.back), x + k.x, rows.length * ROW + AXIS / 2);
  }
  ctx.textAlign = 'left';
  crosshair(ctx, x, width, rows.length * ROW);
  L.hits.set(canvas, hits);
}

/** How many lanes were busy, over the same time as the lanes below. */
function drawStrip(canvas, w) {
  const {ctx, width: full} = prepare(canvas, STRIP), x = GUTTER, width = plotWidth(full);
  ctx.clearRect(0, 0, full, STRIP);
  const capacity = Math.max(1, sum(agents().filter(a => a.alive), lanesOf));
  const n = Math.max(20, Math.floor(width / 3)), step = w.span / n;
  // Whole parts of time, so that the shape does not shimmer as it moves.
  const from = Math.floor(w.from / step) * step, count = n + 2;
  const there = busy(D.jobs.values(), from, from + count * step, count);
  const here = busy(hereJobs(), from, from + count * step, count);
  const t = now(), top = 8, base = STRIP - 6, y = v => base - Math.min(1, v / capacity) * (base - top);
  const at = i => x + (from + (i + .5) * step - w.from) / w.span * width;
  ctx.save(); ctx.beginPath(); ctx.rect(x, 0, width, STRIP); ctx.clip();
  backdrop(ctx, w, x, width, STRIP);
  const area = (values, line, fill) => {
    ctx.beginPath(); ctx.moveTo(at(0), base);
    let end = 0;
    for (let i = 0; i < count && from + i * step < t; i++) { ctx.lineTo(at(i), y(values[i])); end = i; }
    ctx.lineTo(at(end), base); ctx.closePath(); ctx.fillStyle = fill; ctx.fill();
    ctx.beginPath();
    for (let i = 1; i <= end; i++) if (values[i] > 0 || values[i - 1] > 0) { ctx.moveTo(at(i - 1), y(values[i - 1])); ctx.lineTo(at(i), y(values[i])); }
    ctx.strokeStyle = line; ctx.lineWidth = 1.5; ctx.stroke();
  };
  const grade = ctx.createLinearGradient(0, top, 0, base);
  grade.addColorStop(0, 'rgba(57,135,229,.5)'); grade.addColorStop(1, 'rgba(57,135,229,.08)');
  area(there, '#5aa2f2', grade);
  if (here.some(v => v > 0)) area(here, '#c98500', 'rgba(201,133,0,.18)');
  ctx.strokeStyle = 'rgba(250,250,250,.18)'; ctx.lineWidth = 1; ctx.setLineDash([2, 4]);
  ctx.beginPath(); ctx.moveTo(x, top - .5); ctx.lineTo(x + width, top - .5); ctx.stroke(); ctx.setLineDash([]);
  ctx.restore();
  // Where nothing was seen yet, say so, not to look broken.
  const oldest = sessions()[0]?.start, gap = oldest == null ? 0 : (oldest - w.from) / w.span * width;
  if (gap > 260) { ctx.font = `11px ${MONO}`; ctx.fillStyle = '#6b6b6b'; ctx.textAlign = 'center'; ctx.textBaseline = 'middle'; ctx.fillText(`no compiles seen before ${clock(oldest)}`, x + gap / 2, STRIP / 2); }
  // The same count as at the top of the page and at the head of each machine.
  const current = sum(agents().filter(a => a.alive), a => a.running);
  ctx.textAlign = 'center'; ctx.textBaseline = 'alphabetic';
  ctx.fillStyle = '#fafafa'; ctx.font = `500 18px ${MONO}`; ctx.fillText(String(current), 36, 32);
  ctx.fillStyle = '#8a8a8a'; ctx.font = `10.5px ${MONO}`; ctx.fillText(`of ${capacity}`, 36, 48);
  ctx.textAlign = 'left';
  crosshair(ctx, x, width, STRIP);
  L.hits.set(canvas, [{x, y: 0, w: width, h: STRIP, key: 'strip', strip: {from: w.from, span: w.span, width}}]);
}

/** What is under the pointer, as the lines of a tip. */
function tipOf(hit, at) {
  const t = now();
  if (hit.row) return [hit.row.place, hit.row.title];
  if (hit.strip) {
    const when = hit.strip.from + (at - hit.x) / hit.strip.width * hit.strip.span;
    if (when > t) return null;
    const count = list => { let n = 0; for (const j of list) if (j.start <= when && (j.end ?? t) > when) n++; return n; };
    return [`${clock(when)} · ${ago(t - when)}`, `${count(D.jobs.values())} lanes busy on the cluster`, `${count(hereJobs())} compiles on this machine`, 'Click to zoom in.'];
  }
  const b = hit.bar, took = j => j.cached && !j.timed ? 'from cache' : dur((j.end ?? t) - j.start);
  const marked = j => ({failed: ' · failed', redone: ' · failed, then compiled here', again: D.troubles.get(j.trouble)?.builds ? ' · failed, sent again' : ' · given up, run again'})[j.fate] ?? '';
  if (b.jobs.length === 1) {
    const j = b.jobs[0], lines = [j.title];
    if (!j.here && (j.label || j.title) !== j.title) lines.push(`Build: ${j.label}`);
    lines.push(hit.place);
    let said = took(j) + (j.end == null ? ' so far' : '');
    if (j.run != null && j.run - j.start > .1) said += `, ${dur(j.run - j.start)} of it fetching inputs`;
    if (j.cached) lines.push('No agent ran it: the cluster had done this compile before.', j.timed ? `${said}, started ${clock(j.start)}` : `Answered at ${clock(j.end)}`);
    else lines.push(said, `Started ${clock(j.start)}`);
    if (j.here && !j.redo) lines.push(`Kept on this machine: ${j.kept}`);
    const trouble = D.troubles.get(j.trouble);
    if (trouble) lines.push({tone: trouble.fate === 'failed' ? 'err' : 'warn', why: verdict(trouble)}, {why: clip(trouble.line?.why && !j.why ? readable(trouble.line.why) : reasonFor(j), 700)}, 'Click for everything about it.');
    return lines;
  }
  const longest = [...b.jobs].sort((x, y) => (y.end - y.start) - (x.end - x.start));
  return [`${b.jobs.length} jobs on ${hit.place}`, ...longest.slice(0, 12).map(j => `${unitOf(j.title)} · ${took(j)}${marked(j)}`), ...(b.jobs.length > 12 ? [`and ${b.jobs.length - 12} more`] : []), 'Click to zoom in.'];
}
const clip = (text, n) => text.length > n ? `${text.slice(0, n)}…` : text;

/** What the pointer is over on a canvas. */
function hitAt(canvas, clientX, clientY) {
  const box = canvas.getBoundingClientRect(), x = clientX - box.left, y = clientY - box.top;
  const found = L.hits.get(canvas)?.find(h => x >= h.x && x <= h.x + h.w && y >= h.y && y <= h.y + h.h);
  return found ? {...found, canvas, at: x} : null;
}
function pressLane(hit) {
  if (hit.strip) {
    const when = hit.strip.from + (hit.at - hit.x) / hit.strip.width * hit.strip.span, span = Math.max(15, hit.strip.span / 6);
    choose(span, Math.min(now(), when + span / 2));
    return true;
  }
  const b = hit.bar;
  if (!b) return false;
  const j = b.jobs[0];
  if (b.jobs.length > 1) { const around = (b.end - b.start) / 10, span = Math.max(5, b.end - b.start + 2 * around); choose(span, b.start - around + span); }
  // A failed one opens its record; any other points its build out.
  else if (j.trouble && D.troubles.has(j.trouble)) return {trouble: j.trouble};
  else L.picked = L.picked === buildOf(j) ? null : buildOf(j);
  return true;
}
