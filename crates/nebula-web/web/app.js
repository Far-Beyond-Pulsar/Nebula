'use strict';
// The cluster panel of the editor, drawn from what nebula-web has seen.
// Only what the cluster or nebula-rustc said is shown.

const $ = s => document.querySelector(s);
const esc = s => String(s ?? '').replace(/[&<>"']/g, c => `&#${c.charCodeAt(0)};`);
const ICONS = {
  TriangleAlert:'<path d="m21.7 18-8-14a2 2 0 0 0-3.4 0l-8 14A2 2 0 0 0 4 21h16a2 2 0 0 0 1.7-3M12 9v4M12 17h.01"/>',
  CircleX:'<circle cx="12" cy="12" r="10"/><path d="m15 9-6 6M9 9l6 6"/>',
  CircleCheck:'<circle cx="12" cy="12" r="10"/><path d="m9 12 2 2 4-4"/>',
  Info:'<circle cx="12" cy="12" r="10"/><path d="M12 16v-4M12 8h.01"/>',
  Activity:'<path d="M22 12h-4l-3 9L9 3l-3 9H2"/>'
};
const ic = n => `<svg class="i" viewBox="0 0 24 24" aria-hidden="true">${ICONS[n]}</svg>`;
const st = (tone, icon, word) => `<span class="st ${tone}">${ic(icon)}${esc(word)}</span>`;
const empty = (title, next) => `<div class="empty">${ic('Info')}<b>${esc(title)}</b><span>${esc(next)}</span></div>`;

/* ---------------- what was seen ---------------- */
const TABS = [['overview','Overview'],['lanes','Build lanes'],['stats','Statistics'],['plugins','Plugins'],['alerts','Alerts'],['log','Log']];
const SPANS = [['30 s',30],['2 min',120],['5 min',300],['10 min',600],['30 min',1800]];
const SERIES = ['#3987e5','#199e70','#9085e9','#d55181','#c98500','#2aa7b8'];
const ROW = 28, GUTTER = 72, NAMED_PX = 56, JOIN_PX = 24, CHAR_PX = 7.2, NAME_PX = 32;

let D = fresh(0);
function fresh(epoch) {
  return {epoch, rev:0, now:0, at:0, status:null, set:null, lost:null, builds:new Map(), jobs:new Map(), compiles:[], colors:new Map(), agents:new Set(), gone:new Set(), limits:{jobs:20000, builds:20000}};
}
let tab = 'overview', span = 1800, zoomEnd = null, picked = null, logBuild = null, logLines = null, closed = new Set(), bars = [], down = false, page = true;

const now = () => D.now + (performance.now() - D.at) / 1000;
const secs = ns => ns == null ? null : ns / 1e9;
const dur = s => s < 10 ? `${Math.max(0, s).toFixed(1)} s` : s < 60 ? `${Math.round(s)} s` : `${Math.floor(s / 60)} min ${Math.round(s % 60)} s`;
const ago = s => { s = Math.round(s); const m = Math.floor(s / 60); return !s ? 'now' : !m ? `-${s} s` : s % 60 ? `-${m} min ${s % 60} s` : `-${m} min`; };
const bytes = b => b >= 2 ** 30 ? `${(b / 2 ** 30).toFixed(1)} GB` : `${Math.round(b / 2 ** 20)} MB`;

function take(s) {
  if (s.epoch !== D.epoch) D = fresh(s.epoch);
  D.rev = s.rev; D.now = s.now_ns / 1e9; D.at = performance.now(); D.status = s.status; D.set = s.set; D.lost = s.lost; D.limits = s.limits;
  const trim = (map, max) => { for (const k of map.keys()) { if (map.size <= max) break; map.delete(k); } };
  for (const b of s.builds) D.builds.set(b.id, b);
  for (const j of s.jobs) D.jobs.set(`${j.build}/${j.job}/${j.machine}/${j.gpu}/${j.index}/${j.start_ns}`, {...j, start:secs(j.start_ns), run:secs(j.run_ns), end:secs(j.end_ns)});
  trim(D.builds, s.limits.builds); trim(D.jobs, s.limits.jobs);
  // A build script's trial compile has no crate name.
  for (const c of s.compiles) D.compiles.push(c.line.crate === '?' ? {...c.line, crate:`${c.line.package} (trial)`} : c.line);
  D.compiles.splice(0, D.compiles.length - 5000);
  if (D.status) {
    const listed = new Set(D.status.agents.map(a => a.name));
    listed.forEach(n => { D.agents.add(n); D.gone.delete(n); });
    D.agents.forEach(n => listed.has(n) || D.gone.add(n));
  }
}

// Each crate cargo compiles on the cluster is a build of its own, and nothing says which run of cargo asked for it.
const partOf = label => label.startsWith('rustc ') ? 'Rust compiles' : label;
const labelOf = j => j.label || j.title;
const buildOf = j => partOf(labelOf(j));
const unitOf = t => (t.includes(': ') ? t.slice(t.indexOf(': ') + 2) : t.replace(/^rustc /, '')) || t;
function colorOf(build) {
  if (!D.colors.has(build)) D.colors.set(build, D.colors.size % SERIES.length);
  return SERIES[D.colors.get(build)];
}
const agents = () => D.status?.agents ?? [];
const lanesOf = a => a.cpu_lanes + a.gpus.length;
// Numbered agents on alike machines are one machine, as several agents on one PC are.
function together(list) {
  const groups = new Map();
  for (const a of [...list].sort((x, y) => x.name.localeCompare(y.name, undefined, {numeric:true}))) {
    const stem = a.name.match(/^(.+)[-_]\d+$/)?.[1];
    const key = stem ? `${stem}|${a.os}|${a.arch}|${a.memory_bytes}|${a.load.disk_total_bytes}|${a.load.core_percent.length}` : a.name;
    if (!groups.has(key)) groups.set(key, {key, stem:stem ?? a.name, agents:[]});
    groups.get(key).agents.push(a);
  }
  return [...groups.values()].map(g => ({...g, name: g.agents.length > 1 ? `${g.stem} · ${g.agents.length} agents` : g.agents[0].name}));
}
const agentState = a => !a.alive ? st('err','CircleX','Lost') : a.paused ? st('warn','TriangleAlert','Paused') : st('ok','CircleCheck','Ready');

/* ---------------- this machine: compiles nebula-rustc kept ---------------- */
function hereJobs() {
  const ends = [];
  return D.compiles.filter(c => c.place === 'pc').map(c => ({title:`rustc ${c.crate}`, start:c.start_ms / 1000, end:c.end_ms / 1000, kept:c.why || c.code, here:true}))
    .sort((a, b) => a.start - b.start)
    .map(j => { let i = ends.findIndex(e => e <= j.start); if (i < 0) i = ends.length; ends[i] = j.end; return {...j, index:i}; });
}

/* ---------------- alerts ---------------- */
function alerts() {
  const out = [], s = D.status, add = (tone, text) => out.push({tone, text});
  if (D.lost) add('err', `No contact with the cluster: ${D.lost}. Either too few coordinators are left to choose a leader, or their addresses cannot be reached.`);
  if (!s) return out;
  const alive = s.coordinators.filter(c => c.alive).length, needed = Math.floor(s.coordinators.length / 2) + 1;
  s.coordinators.filter(c => !c.alive).forEach(c => add('err', `Coordinator ${c.id} (${c.addr}) does not answer.`));
  if (s.coordinators.length && alive < needed) add('err', `Quorum is lost: ${alive} of ${s.coordinators.length} coordinators are alive and ${needed} are needed.`);
  else if (alive === needed && alive < s.coordinators.length) add('warn', 'One more coordinator failing loses the quorum.');
  for (const a of s.agents) {
    if (!a.alive) add('err', `Agent ${a.name} is lost.`);
    if (a.sync_error) add('warn', `Agent ${a.name} did not sync the plugin set: ${a.sync_error}`);
    for (const r of a.refused) add(r.retrying ? 'inf' : 'warn', r.retrying ? `Agent ${a.name} is still fetching plugin ${r.id} ${r.version}: ${r.reason}` : `Agent ${a.name} refused plugin ${r.id} ${r.version}: ${r.reason}`);
  }
  D.gone.forEach(n => add('err', `Agent ${n} is lost: the cluster no longer lists it.`));
  for (const b of D.builds.values()) if (b.failed > 0) add('err', `${b.label}: ${b.failed} of ${b.jobs} jobs failed.`);
  return out.sort((a, b) => (a.tone !== 'err') - (b.tone !== 'err'));
}

/* ---------------- tabs ---------------- */
function overview() {
  const s = D.status;
  if (!s.cells.length && !s.agents.length) return empty('No agents', "Start an agent and give it the coordinators' addresses.");
  const rows = s.cells.length
    ? s.cells.map(c => `<div class="line"><b class="grow">${esc(c.name)}</b><span class="mono">${c.running} of ${c.lanes} lanes</span>${c.alive ? st('ok','CircleCheck','Up') : st('err','CircleX','Down')}</div>`).join('') + '<div class="line mut">This page does not open the cells.</div>'
    : s.agents.map(a => `<div class="line"><span class="grow">${esc(a.name)}</span><span class="mono nw">${esc(a.os)}-${esc(a.arch)}</span><span class="mono nw">${a.cpu_lanes} CPU</span><span class="grow">${a.gpus.length ? a.gpus.map(g => `${esc(g.name)} ${bytes(g.video_memory_bytes)}`).join(', ') : 'no GPU'}</span><span class="mono nw">${bytes(a.free_memory_bytes)} free of ${bytes(a.memory_bytes)}</span><span class="mono nw">${a.running} running</span>${agentState(a)}</div>`).join('');
  const coordinators = s.coordinators.map(c => `<div class="line"><span class="grow mono">${c.id} ${esc(c.addr)}</span>${!c.alive ? st('err','CircleX','Dead') : st('ok','CircleCheck', s.leader === c.addr ? 'Leads' : 'Follows')}</div>`).join('');
  const all = [...D.builds.values()], open = b => b.done < b.jobs;
  const builds = all.sort((a, b) => open(b) - open(a) || b.seen_ns - a.seen_ns).slice(0, 50).map(b => `<div class="line" data-build="${esc(b.id)}" style="cursor:pointer;display:block;padding:4px 0"><div class="lanehead"><span class="grow">${esc(b.label)}</span>${b.failed ? st('err','CircleX','Failed') : open(b) ? st('inf','Activity','Running') : st('ok','CircleCheck','Done')}</div><div class="xs mut">${b.done} of ${b.jobs} jobs · ${b.failed} failed · plugin set ${b.set}</div></div>`).join('');
  return `<div class="split"><div><div class="bar header"><h2>${s.cells.length ? 'Cells' : 'Agents'}</h2></div>${rows}</div><div class="side"><h2>Coordinators</h2>${coordinators}<h2>Builds</h2>${builds || '<span class="mut">No build has been sent to this cluster.</span>'}</div></div>`;
}

// Where each job goes: by agent and lane.
function byLane() {
  const m = new Map();
  for (const j of D.jobs.values()) {
    const key = `${j.machine}|${j.gpu ? 'g' : 'c'}${j.index}`;
    if (!m.has(key)) m.set(key, []);
    m.get(key).push(j);
  }
  m.forEach(list => list.sort((a, b) => a.start - b.start));
  return m;
}
function window_() { const to = zoomEnd ?? now(); return [to - span, to]; }

// Short jobs in a row share a bar. Running jobs keep one of their own.
function barsOf(jobs, width, t) {
  const px = s => s / span * width, endOf = j => j.end ?? t, narrow = j => j.end != null && px(j.end - j.start) < NAMED_PX, out = [];
  for (const j of jobs) {
    const last = out.at(-1);
    if (last && narrow(j) && narrow(last.jobs.at(-1)) && px(j.start - last.end) <= JOIN_PX) {
      last.jobs.push(j); last.end = Math.max(last.end, endOf(j));
      if (j.end - j.start > last.named.end - last.named.start) last.named = j;
    } else out.push({jobs:[j], start:j.start, end:endOf(j), named:j});
  }
  return out;
}
function names(jobs, room) {
  const list = [...jobs].sort((a, b) => (b.end - b.start) - (a.end - a.start)).map(j => unitOf(j.title));
  let said = '';
  for (let i = 0; i < list.length; i++) {
    const left = list.length - i - 1, wide = said.length + (i ? 2 : 0) + list[i].length + (left ? ` +${left}`.length : 0);
    if (i && wide > room) return `${said} +${left + 1}`;
    said += (i ? ', ' : '') + list[i];
  }
  return said;
}
const HEAT = ['#1f28de','#67e8f0','#70e650','#f0e45a','#e0392b'];
const heat = load => { const x = Math.max(0, Math.min(100, load)) / 25, i = Math.min(3, Math.floor(x)); return mix(HEAT[i], HEAT[i + 1], x - i); };
// An agent tells of every card of its machine, also of those it gives no lane.
function gpuLoad(a, i) {
  const name = a.gpus[i].name, nth = a.gpus.slice(0, i).filter(g => g.name === name).length;
  return a.load.gpus.filter(g => g.name === name)[nth]?.busy_percent;
}
const ink = hex => { const [r, g, b] = [1, 3, 5].map(i => parseInt(hex.slice(i, i + 2), 16) / 255).map(v => v <= .04 ? v / 12.9 : ((v + .055) / 1.055) ** 2.4); return .2126 * r + .7152 * g + .0722 * b > .18 ? '#000' : '#fff'; };
const mix = (a, b, t) => '#' + [1, 3, 5].map(i => Math.round(parseInt(a.slice(i, i + 2), 16) * (1 - t) + parseInt(b.slice(i, i + 2), 16) * t).toString(16).padStart(2, '0')).join('');

function told(b, place, t) {
  const took = j => dur((j.end ?? t) - j.start);
  if (b.jobs.length === 1) {
    const j = b.jobs[0], lines = [j.title];
    if (!j.here && labelOf(j) !== j.title) lines.push(`Build: ${labelOf(j)}`);
    lines.push(place);
    let said = took(j) + (j.end == null ? ' so far' : '');
    if (j.run != null && j.run - j.start > .1) said += `, ${dur(j.run - j.start)} of it fetching inputs`;
    if (j.failed) said += ' · failed';
    lines.push(said);
    if (j.kept) lines.push(`Kept on this machine: ${j.kept}`);
    return lines.join('\n');
  }
  const longest = [...b.jobs].sort((x, y) => (y.end - y.start) - (x.end - x.start));
  return [`${b.jobs.length} jobs on ${place}`, ...longest.slice(0, 12).map(j => `${unitOf(j.title)} · ${took(j)}${j.failed ? ' · failed' : ''}`), ...(b.jobs.length > 12 ? [`and ${b.jobs.length - 12} more`] : []), 'Click to zoom in.'].join('\n');
}

function track(jobs, place, width) {
  const [from, to] = window_(), t = now(), pc = s => (Math.min(to, Math.max(from, s)) - from) / span * 100;
  return barsOf(jobs.filter(j => (j.end ?? t) >= from && j.start <= to), width, t).map(b => {
    const j = b.named, shared = b.jobs.length > 1, left = pc(b.start), wide = pc(b.end) - left, room = wide / 100 * width;
    const colorFor = x => x.failed ? '#ef4444' : colorOf(x.here ? 'Rust compiles' : buildOf(x));
    const solid = colorFor(j), fill = shared ? mix('#0a0a0a', solid, .45) : solid;
    let inner = '';
    if (!shared && j.run != null) {
      const part = (pc(j.run) - left) / Math.max(wide, 1e-6);
      if (part * room >= 1) inner += `<i style="left:0;top:0;bottom:0;width:${part * 100}%;background:#848484"></i>`;
    }
    if (shared) inner += b.jobs.map(x => `<i style="bottom:0;height:4px;left:${(pc(x.start) - left) / Math.max(wide, 1e-6) * 100}%;width:${Math.max((pc(x.end ?? t) - pc(x.start)) / Math.max(wide, 1e-6) * 100, 100 / Math.max(room, 1))}%;background:${colorFor(x)}"></i>`).join('');
    const name = room >= NAME_PX ? (shared ? names(b.jobs, Math.floor((room - 8) / CHAR_PX)) : unitOf(j.title)) : '';
    const faded = picked && b.jobs.every(x => (x.here ? 'Rust compiles' : buildOf(x)) !== picked);
    bars.push({said:told(b, place, t), b});
    return `<div class="job${j.end == null ? ' live' : room >= 4 ? ' apart' : ''}" data-bar="${bars.length - 1}" style="left:${left}%;width:${wide}%;background:${fill};color:${ink(fill)};opacity:${faded ? .15 : 1}">${inner}<span>${esc(name)}</span></div>`;
  }).join('');
}

function panel(key, name, note, state, rows, width) {
  const open = !closed.has(key), [from] = window_();
  const head = `<div class="line head" data-panel="${esc(key)}"><span>${open ? '▾' : '▸'}</span><span class="grow">${esc(name)}</span><span class="xs mono mut">${esc(note)}</span>${state}</div>`;
  if (!open) return `<div class="machine">${head}</div>`;
  const lanes = rows.map((r, i) => `<div class="lane${i % 2 ? ' stripe' : ''}"><span class="num"${r.load == null ? '' : ` style="background:${heat(r.load)};color:${ink(heat(r.load))}"`} title="${esc(r.title)}">${r.tag}</span><span class="track">${track(r.jobs, r.place, width)}</span></div>`).join('');
  const t = now(), axis = [0, 1, 2, 3, 4].map(i => `<span>${ago(Math.max(0, t - (from + span * i / 4)))}</span>`).join('');
  return `<div class="machine">${head}${lanes}<div class="lane axis"><span class="num none"></span><span class="track xs mono mut">${axis}</span></div></div>`;
}

function lanes() {
  bars = [];
  const width = Math.max(200, $('#view').clientWidth - 26 - GUTTER), map = byLane(), t = now(), [from] = window_(), panels = [];
  const here = hereJobs().filter(j => j.end >= from);
  if (D.compiles.length) {
    const n = Math.max(1, ...here.map(j => j.index + 1));
    panels.push(panel('here', 'This machine', 'compiles kept here, shown when they end', '', Array.from({length:n}, (_, i) => ({tag:String(i).padStart(2, '0'), title:'Lanes here are laid out by overlap. Which core ran a compile is not reported.', place:'This machine', jobs:here.filter(j => j.index === i)})), width));
  }
  for (const g of together(agents())) {
    const rows = [], gpus = g.agents.reduce((a, x) => a + x.gpus.length, 0);
    for (const gpu of [false, true]) {
      let number = 0;
      for (const a of g.agents) for (let i = 0; i < (gpu ? a.gpus.length : a.cpu_lanes); i++, number++) {
        const place = `${a.name} · ${gpu ? 'GPU' : 'CPU'} lane ${i + 1}`, tag = gpu ? (gpus === 1 ? 'GPU' : `GPU${number}`) : String(number).padStart(2, '0');
        // Each agent tells the load of the whole machine.
        const load = gpu ? gpuLoad(a, i) : g.agents[0].load.core_percent[number];
        const said = load == null ? (gpu ? 'How busy the card is, is not known.' : 'The machine has no core of this number.') : gpu ? `The graphics card is ${load}% busy.` : `Core ${tag} of the machine is ${load}% busy. Jobs are not tied to a core.`;
        rows.push({tag, load, title:`${place}\n${said}`, place, jobs:map.get(`${a.name}|${gpu ? 'g' : 'c'}${i}`) ?? []});
      }
    }
    const running = g.agents.reduce((a, x) => a + x.running, 0), slots = g.agents.reduce((a, x) => a + lanesOf(x), 0);
    const worst = g.agents.find(a => !a.alive) ?? g.agents.find(a => a.paused) ?? g.agents[0];
    panels.push(panel(g.key, g.name, `${running}/${slots} lanes busy${gpus ? ` · ${gpus} GPU lane${gpus > 1 ? 's' : ''}` : ''}`, agentState(worst), rows, width));
  }
  const inView = new Set([...D.jobs.values()].filter(j => (j.end ?? t) >= from).map(buildOf));
  if (here.length) inView.add('Rust compiles');
  const legend = [...inView].map(b => `<button data-pick="${esc(b)}" aria-pressed="${picked === b}" title="${picked === b ? 'Show every build alike' : 'Point this build out'}"><i class="sw" style="--c:${colorOf(b)}"></i>${esc(b)}</button>`).join('');
  let spread = '';
  if (picked) {
    const count = new Map(), kept = new Map(), add = (m, k) => m.set(k, (m.get(k) ?? 0) + 1);
    const groups = together(agents());
    for (const j of D.jobs.values()) if (buildOf(j) === picked) add(count, groups.find(g => g.agents.some(a => a.name === j.machine))?.stem ?? j.machine);
    if (picked === 'Rust compiles') for (const j of hereJobs()) { add(count, 'This machine'); add(kept, j.kept); }
    const listed = m => [...m].sort((a, b) => b[1] - a[1]).map(([k, n]) => `${esc(k)} ${n}`).join(' · ');
    spread = `<div class="bar header xs"><b>${esc(picked)}</b><span>${listed(count)}</span>${kept.size ? `<span class="mut grow">Kept on this machine: ${listed(kept)}</span>` : ''}</div>`;
  }
  const key = `<span class="legend">Core idle ${HEAT.map(c => `<i style="--c:${c}"></i>`).join('')} full</span>`;
  return `<div class="bar header"><span>Window</span>${SPANS.map(([l, v]) => `<button data-span="${v}" aria-pressed="${!zoomEnd && span === v}">${l}</button>`).join('')}<span class="divider"></span>${key}<span class="sp"></span><span class="xs mut">${zoomEnd ? `Zoomed in, ending ${ago(Math.max(0, t - zoomEnd))}. Choose a window to follow the builds again.` : ''}</span></div>
    <div class="bar header xs mut">${legend}<span>Outlined: running</span><span>Grey: fetching inputs</span><span>Pale: short jobs together, click to zoom in</span><span class="err">Red: failed</span></div>${spread}
    ${panels.join('') || empty('No agents', "Start an agent and give it the coordinators' addresses.")}`;
}

function stats() {
  const s = D.status, live = agents().filter(a => a.alive), builds = [...D.builds.values()];
  const sum = (list, f) => list.reduce((a, x) => a + f(x), 0), up = s.cells.filter(c => c.alive);
  const n = s.cells.length ? {agents:sum(up, c => c.agents), lanes:sum(up, c => c.lanes), running:sum(up, c => c.running)} : {agents:live.length, lanes:sum(live, lanesOf), running:sum(live, a => a.running)};
  const tile = (l, v) => `<div class="tile"><span>${l}</span><b>${v}</b></div>`;
  const platforms = new Map();
  for (const a of live) {
    const k = `${a.os}-${a.arch}`, p = platforms.get(k) ?? {running:0, lanes:0, hosts:new Map()};
    p.running += a.running; p.lanes += lanesOf(a);
    // Agents on one PC each tell of the whole PC's memory.
    p.hosts.set(together(live).find(g => g.agents.includes(a)).key, a);
    platforms.set(k, p);
  }
  const meter = (label, used, of, text) => `<div class="lanehead"><span class="grow">${esc(label)}</span><span class="mono">${text}</span></div><div class="meter2"><u style="width:${used / Math.max(of, 1) * 100}%"></u></div>`;
  const use = [...platforms].map(([k, p]) => { const hosts = [...p.hosts.values()], total = sum(hosts, a => a.memory_bytes), used = total - sum(hosts, a => a.free_memory_bytes); return meter(`${k} lanes`, p.running, p.lanes, `${p.running} of ${p.lanes}`) + meter(`${k} memory`, used, total, `${bytes(used)} of ${bytes(total)}`); }).join('');
  const compiled = D.compiles.filter(c => c.place === 'pc').length, sent = D.compiles.length - compiled;
  const why = new Map(); D.compiles.filter(c => c.place === 'pc').forEach(c => why.set(c.why || c.code, (why.get(c.why || c.code) ?? 0) + 1));
  return `<div class="page"><div class="tiles">${tile('Agents', n.agents)}${tile('Lanes', n.lanes)}${tile('Jobs running', n.running)}${tile('Jobs waiting', s.waiting_jobs)}${tile('Builds running', builds.filter(b => b.done < b.jobs).length)}${tile('Failed jobs', sum(builds, b => b.failed))}</div>
    <h2>Use by platform</h2>${use || '<span class="mut">No agent is alive.</span>'}
    <h2>Where compiles ran</h2>${D.compiles.length ? `<div class="tiles">${tile('Sent to the cluster', sent)}${tile('Kept on this machine', compiled)}</div>${[...why].sort((a, b) => b[1] - a[1]).slice(0, 20).map(([w, c]) => `<div class="lanehead"><span class="grow" title="${esc(w)}">${esc(w)}</span><span class="mono">${c}</span></div>`).join('')}` : '<span class="missing">No report of nebula-rustc was given (start nebula-web with --report).</span>'}</div>`;
}

function plugins() {
  const s = D.set, live = agents().filter(a => a.alive);
  const rows = s.plugins.map(p => {
    const have = live.filter(a => a.ready_set >= s.number && !a.refused.some(r => r.set === s.number && r.id === p.id)).length;
    return `<div class="line"><span class="grow">${esc(p.id)}</span><span class="mono">${esc(p.version)}</span><span class="grow">${p.builders.map(b => esc(b.builder.id)).join(', ')}</span><span class="mono">${esc(p.host_version)}</span>${have === live.length ? st('ok','CircleCheck',`${have} of ${live.length}`) : st('warn','TriangleAlert',`${have} of ${live.length}`)}</div>`;
  }).join('');
  return `<div class="page"><div class="lanehead"><span class="mut">Plugin set</span><span class="mono">${s.number}</span></div><div class="lanehead"><span class="mut">Signatures</span><span>${s.settings.require_signed_plugins ? 'required' : 'not required'}</span></div>
    <h2>Build check</h2><span class="missing">This page has no builders to ask about.</span>
    <h2>Plugins</h2>${rows || '<span class="mut">The set is empty. Add one with nebula plugins add.</span>'}</div>`;
}

function alertsPage() {
  const list = alerts(), icon = {err:'CircleX', warn:'TriangleAlert', inf:'Info'}, tone = {err:'danger', warn:'warning', inf:'info'};
  if (!list.length) return empty('No alerts', 'Lost coordinators and agents, refused plugins and failed jobs are listed here.');
  return `<div class="pad">${list.slice(0, 200).map(a => `<div class="finding" style="--t:var(--${tone[a.tone]})">${ic(icon[a.tone])}<span>${esc(a.text)}</span></div>`).join('')}</div>`;
}

function logPage() {
  if (!logBuild) return empty('No build chosen', 'Choose a build under Overview to read its output.');
  const head = `<div class="bar header"><h2>${esc(D.builds.get(logBuild)?.label ?? logBuild)}</h2></div>`;
  if (logLines?.build !== logBuild) return head + empty('Reading…', '');
  if (logLines.error) return head + empty('The output could not be read', logLines.error);
  const lines = logLines.lines;
  return head + (lines.length ? `<div class="log">${lines.map(l => `<div style="grid-template-columns:200px 1fr"><span class="mut">${esc(l.title)}</span><span>${esc(l.text)}</span></div>`).join('')}</div>` : empty('No output', "Lines that the build's jobs write are listed here."));
}

/* ---------------- drawing and input ---------------- */
const VIEWS = {overview, lanes, stats, plugins, alerts:alertsPage, log:logPage};
const tip = $('#tip');
let pointer = null;
function tooltip() {
  const el = pointer && document.elementFromPoint(pointer.clientX, pointer.clientY)?.closest('[data-bar]');
  if (!el) { tip.hidden = true; return; }
  tip.textContent = bars[+el.dataset.bar].said; tip.hidden = false;
  tip.style.left = Math.min(pointer.clientX + 12, innerWidth - tip.offsetWidth - 6) + 'px';
  tip.style.top = Math.min(pointer.clientY + 14, innerHeight - tip.offsetHeight - 6) + 'px';
}
let last = {};
function set(id, html) {
  if (last[id] === html) return;
  // The overview's two columns scroll by themselves, and keep their place.
  const scrolled = [...$(id).querySelectorAll('.split>*')].map(e => e.scrollTop);
  $(id).innerHTML = last[id] = html;
  $(id).querySelectorAll('.split>*').forEach((e, i) => e.scrollTop = scrolled[i] ?? 0);
}
function render() {
  // A press that is held must not have its target replaced under it.
  if (down) return;
  const count = alerts().length;
  set('#toolbar', TABS.map(([k, l]) => `<button role="tab" data-tab="${k}" aria-selected="${k === tab}">${l}${k === 'alerts' && count ? ` <span class="count bad">${count}</span>` : ''}</button>`).join(''));
  set('#banner', !page ? '<div class="banner err">nebula-web does not answer: this is what it last said.</div>' : D.lost && D.status && tab !== 'alerts' ? '<div class="banner err">No contact with the cluster: this is what it last said.</div>' : '');
  set('#view', !D.status && tab !== 'alerts' ? empty(D.lost ? 'No contact with the cluster' : 'Connecting…', D.lost ?? '') : VIEWS[tab]());
  const s = D.status;
  set('#status', s ? `<span>${s.cell ? `Cell ${esc(s.cell)}` : s.cells.length ? 'Root of the cells' : 'Cluster'}</span><span>Leader ${esc(s.leader ?? 'none')}</span><span>Term ${s.term}</span><span>Plugin set ${s.set}</span>` : '<span>Cluster</span>');
  tooltip();
}
addEventListener('click', e => {
  const el = e.target.closest('[data-tab],[data-span],[data-pick],[data-panel],[data-build],[data-bar]'); if (!el) return;
  const d = el.dataset;
  if (d.tab) { tab = d.tab; history.replaceState(null, '', '#' + tab); $('#view').scrollTop = 0; }
  else if (d.span) { span = +d.span; zoomEnd = null; }
  else if (d.pick !== undefined) picked = picked === d.pick ? null : d.pick;
  else if (d.panel !== undefined) closed.has(d.panel) ? closed.delete(d.panel) : closed.add(d.panel);
  else if (d.build !== undefined) { logBuild = d.build; tab = 'log'; }
  else {
    const {b} = bars[+d.bar]; if (b.jobs.length < 2) return;
    const around = (b.end - b.start) / 10; span = Math.max(5, b.end - b.start + 2 * around); zoomEnd = b.start - around + span;
  }
  down = false; render();
});
addEventListener('pointerdown', () => down = true);
addEventListener('pointerup', () => setTimeout(() => down = false));
addEventListener('pointercancel', () => down = false);
addEventListener('pointermove', e => { pointer = e; tooltip(); });
document.documentElement.addEventListener('pointerleave', () => { pointer = null; tip.hidden = true; });
addEventListener('resize', render);
if (TABS.some(t => t[0] === location.hash.slice(1))) tab = location.hash.slice(1);

async function poll() {
  try {
    const answer = await fetch(`/state?since=${D.rev}`);
    if (!answer.ok) throw new Error(answer.status);
    const s = await answer.json();
    // A restarted server counts from nothing again.
    if (D.epoch && s.epoch !== D.epoch) { D = fresh(0); } else take(s);
    if (tab === 'log' && logBuild) {
      const build = logBuild, log = await fetch(`/log?build=${encodeURIComponent(build)}`);
      if (log.ok) logLines = {...await log.json(), build};
    }
    page = true;
  } catch { page = false; }
  render();
  setTimeout(poll, 500);
}
poll();
