'use strict';
// What the server told, and what follows from it. Only what the cluster or
// nebula-rustc said is kept; nothing here is made up.

const $ = s => document.querySelector(s);
const esc = s => String(s ?? '').replace(/[&<>"']/g, c => `&#${c.charCodeAt(0)};`);
const SERIES = ['#3987e5', '#199e70', '#9085e9', '#d55181', '#c98500', '#2aa7b8'];
const HEAT = ['#1f28de', '#67e8f0', '#70e650', '#f0e45a', '#e0392b'];
/** A pause between compiles longer than this starts a new build. */
const PAUSE = 60;

let D = fresh(0);
function fresh(epoch) {
  return {epoch, rev: 0, data: 0, now: 0, at: 0, status: null, set: null, lost: null, builds: new Map(), jobs: new Map(), compiles: [], colors: new Map(), agents: new Set(), gone: new Set(), events: [], ended: new Map(), heard: false, limits: {jobs: 20000, builds: 20000}};
}

const now = () => D.now + (performance.now() - D.at) / 1000;
const secs = ns => ns == null ? null : ns / 1e9;
const dur = s => s < 10 ? `${Math.max(0, s).toFixed(1)} s` : s < 60 ? `${Math.round(s)} s` : s < 3600 ? `${Math.floor(s / 60)} min ${Math.round(Math.floor(s) % 60)} s` : `${Math.floor(s / 3600)} h ${Math.round(s % 3600 / 60)} min`;
const ago = s => { s = Math.round(s); const m = Math.floor(s / 60); return !s ? 'now' : !m ? `-${s} s` : s % 60 ? `-${m} min ${s % 60} s` : `-${m} min`; };
const clock = s => new Date(s * 1000).toLocaleTimeString([], {hour12: false});
const bytes = b => b >= 2 ** 40 ? `${(b / 2 ** 40).toFixed(1)} TB` : b >= 2 ** 30 ? `${(b / 2 ** 30).toFixed(1)} GB` : b >= 2 ** 20 ? `${Math.round(b / 2 ** 20)} MB` : `${Math.round(b / 1024)} KB`;
const rate = b => `${bytes(b)}/s`;
const sum = (list, f) => list.reduce((a, x) => a + f(x), 0);
const mix = (a, b, t) => '#' + [1, 3, 5].map(i => Math.round(parseInt(a.slice(i, i + 2), 16) * (1 - t) + parseInt(b.slice(i, i + 2), 16) * t).toString(16).padStart(2, '0')).join('');
const heat = load => { const x = Math.max(0, Math.min(100, load)) / 25, i = Math.min(3, Math.floor(x)); return mix(HEAT[i], HEAT[i + 1], x - i); };
const inks = new Map();
/** Black or white, whichever reads better on `hex`. */
function ink(hex) {
  let said = inks.get(hex);
  if (!said) {
    const [r, g, b] = [1, 3, 5].map(i => parseInt(hex.slice(i, i + 2), 16) / 255).map(v => v <= .04 ? v / 12.9 : ((v + .055) / 1.055) ** 2.4);
    inks.set(hex, said = .2126 * r + .7152 * g + .0722 * b > .18 ? '#000000' : '#ffffff');
  }
  return said;
}

// Each crate cargo compiles on the cluster is a build of its own, and nothing says which run of cargo asked for it.
const partOf = label => label.startsWith('rustc ') ? 'Rust compiles' : label;
const buildOf = j => j.here ? 'Rust compiles' : partOf(j.label || j.title);
const unitOf = t => (t.includes(': ') ? t.slice(t.indexOf(': ') + 2) : t.replace(/^rustc /, '')) || t;
function colorOf(build) {
  if (!D.colors.has(build)) D.colors.set(build, D.colors.size % SERIES.length);
  return SERIES[D.colors.get(build)];
}

const agents = () => D.status?.agents ?? [];
const lanesOf = a => a.cpu_lanes + a.gpus.length;
/** Numbered agents on alike machines are one machine, as several agents on one PC are. */
function together(list) {
  const groups = new Map();
  for (const a of [...list].sort((x, y) => x.name.localeCompare(y.name, undefined, {numeric: true}))) {
    const stem = a.name.match(/^(.+)[-_]\d+$/)?.[1];
    const key = stem ? `${stem}|${a.os}|${a.arch}|${a.memory_bytes}|${a.load.disk_total_bytes}|${a.load.core_percent.length}` : a.name;
    if (!groups.has(key)) groups.set(key, {key, stem: stem ?? a.name, agents: []});
    groups.get(key).agents.push(a);
  }
  // `short` names the machine in counts, `name` heads its panel.
  return [...groups.values()].map(g => g.agents.length > 1 ? {...g, short: g.stem, name: `${g.stem} · ${g.agents.length} agents`} : {...g, short: g.agents[0].name, name: g.agents[0].name});
}
// An agent tells of every card of its machine, also of those it gives no lane.
function gpuLoad(a, i) {
  const name = a.gpus[i].name, nth = a.gpus.slice(0, i).filter(g => g.name === name).length;
  return a.load.gpus.filter(g => g.name === name)[nth]?.busy_percent;
}

/** Make `f` answer from what it said last until new data came. */
function once(f) {
  let data = -1, of = null, said;
  return () => { if (data !== D.data || of !== D) { said = f(); data = D.data; of = D; } return said; };
}

/** Compiles nebula-rustc kept on this machine, laid out in lanes by overlap. */
const hereJobs = once(() => {
  const ends = [];
  return D.compiles.filter(c => c.place === 'pc')
    .map(c => ({title: `rustc ${c.crate}`, start: c.start_ms / 1000, end: c.end_ms / 1000, kept: c.why || c.code, code: c.code, here: true}))
    .sort((a, b) => a.start - b.start)
    .map(j => { let i = ends.findIndex(e => e <= j.start); if (i < 0) i = ends.length; ends[i] = j.end; return {...j, index: i}; });
});

/** The cluster's jobs by agent and lane, each lane in order of start. */
const byLane = once(() => {
  const m = new Map();
  for (const j of D.jobs.values()) {
    const key = `${j.machine}|${j.gpu ? 'g' : 'c'}${j.index}`;
    if (!m.has(key)) m.set(key, []);
    m.get(key).push(j);
  }
  m.forEach(list => list.sort((a, b) => a.start - b.start));
  return m;
});

/** Runs of compiles with no long pause between them, oldest first. */
const sessions = once(() => {
  const out = [];
  for (const j of [...D.jobs.values(), ...hereJobs()].sort((a, b) => a.start - b.start)) {
    let s = out.at(-1);
    if (!s || j.start > s.reach + PAUSE) out.push(s = {start: j.start, reach: j.start, end: j.start, jobs: [], cluster: 0, here: 0, failed: 0, running: []});
    s.jobs.push(j);
    s.reach = Math.max(s.reach, j.end ?? D.now);
    s.end = Math.max(s.end, j.end ?? D.now);
    if (j.here) s.here++;
    else if (j.end == null) s.running.push(j);
    else s.cluster++;
    if (j.failed) s.failed++;
  }
  return out;
});

/** How many lanes were busy in each of `n` parts of the time from `from` to `to`. */
function busy(jobs, from, to, n) {
  const out = new Float64Array(n), wide = (to - from) / n, t = now();
  if (!(wide > 0)) return out;
  for (const j of jobs) {
    const a = Math.max(from, j.start), b = Math.min(to, j.end ?? t);
    for (let i = Math.max(0, Math.floor((a - from) / wide)); i < n && from + i * wide < b; i++) {
      const covered = Math.min(b, from + (i + 1) * wide) - Math.max(a, from + i * wide);
      if (covered > 0) out[i] += covered / wide;
    }
  }
  return out;
}

const REASONS = {
  'this-machine': 'Must run on this machine', small: 'Too small to be worth sending', query: 'Only a question to the compiler',
  arguments: 'Arguments the cluster cannot take', 'not-rustc': 'Not a compile', 'no-cluster': 'The cluster could not be reached',
  cluster: 'The cluster failed the request', 'failed-there': 'Failed on an agent, so built here', 'compile-error': 'Error in the code', io: 'A file could not be read or written'
};
const reasonOf = code => REASONS[code] ?? code ?? 'No reason given';

/** Take in one answer of the server. */
function take(s) {
  if (s.epoch !== D.epoch) D = fresh(s.epoch);
  const before = D.status, first = !D.heard;
  D.heard = true;
  D.rev = s.rev; D.now = s.now_ns / 1e9; D.at = performance.now(); D.status = s.status; D.set = s.set; D.lost = s.lost; D.limits = s.limits;
  const trim = (map, max) => { for (const k of map.keys()) { if (map.size <= max) break; map.delete(k); } };
  for (const b of s.builds) D.builds.set(b.id, b);
  for (const j of s.jobs) {
    const key = `${j.build}/${j.job}/${j.machine}/${j.gpu}/${j.index}/${j.start_ns}`, old = D.jobs.get(key);
    // A job seen to end lights up for a moment.
    if (!first && j.end_ns != null && old?.end == null) D.ended.set(key, performance.now());
    D.jobs.set(key, {...j, key, start: secs(j.start_ns), run: secs(j.run_ns), end: secs(j.end_ns)});
  }
  trim(D.builds, s.limits.builds); trim(D.jobs, s.limits.jobs);
  for (const [k, at] of D.ended) if (performance.now() - at > 2000) D.ended.delete(k);
  // A build script's trial compile has no crate name.
  for (const c of s.compiles) D.compiles.push(c.line.crate === '?' ? {...c.line, crate: `${c.line.package} (trial)`} : c.line);
  D.compiles.splice(0, D.compiles.length - 5000);
  if (D.status) {
    const listed = new Set(D.status.agents.map(a => a.name));
    const say = (tone, source, text) => D.events.push({at: D.now, tone, source, text});
    if (before) {
      for (const n of listed) if (!D.agents.has(n) || D.gone.has(n)) say('inf', 'cluster', `Agent ${n} joined.`);
      for (const n of D.agents) if (!listed.has(n) && !D.gone.has(n)) say('err', 'cluster', `Agent ${n} is no longer listed.`);
      if (before.leader !== D.status.leader) say('warn', 'cluster', D.status.leader ? `${D.status.leader} leads now (term ${D.status.term}).` : 'No coordinator leads.');
    }
    listed.forEach(n => { D.agents.add(n); D.gone.delete(n); });
    D.agents.forEach(n => listed.has(n) || D.gone.add(n));
    D.events.splice(0, D.events.length - 500);
  }
  // Running jobs and builds grow with time, so each answer counts as new data.
  D.data++;
}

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
