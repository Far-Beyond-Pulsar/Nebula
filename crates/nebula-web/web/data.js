'use strict';
// What the server told, and what follows from it. Only what the cluster or
// nebula-rustc said is kept; nothing here is made up.

const $ = s => document.querySelector(s);
const esc = s => String(s ?? '').replace(/[&<>"']/g, c => `&#${c.charCodeAt(0)};`);
const SERIES = ['#3987e5', '#199e70', '#9085e9', '#d55181', '#c98500', '#2aa7b8'];
// A busy core ends in orange, not in red: red is a failure on this page.
const HEAT = ['#1f28de', '#67e8f0', '#70e650', '#f0e45a', '#f97316'];
/** Compiles that came from the cluster's cache. */
const CACHE = '#8b5cf6';
/** A pause between compiles longer than this starts a new build. */
const PAUSE = 60;
/** The cluster's clock and the PC's may differ by this much. */
const SLACK = 5;
/** Why nebula-rustc did not use what the cluster did, when it is a failure there. */
const FAILED_THERE = new Set(['failed-there', 'compile-error', 'cluster']);

let D = fresh(0);
function fresh(epoch) {
  return {epoch, rev: 0, data: 0, now: 0, at: 0, status: null, set: null, lost: null, builds: new Map(), jobs: new Map(), compiles: [], colors: new Map(), agents: new Set(), gone: new Set(), events: [], ended: new Map(), troubles: new Map(), heard: false, limits: {jobs: 20000, builds: 20000}};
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

/** Whether a compile on this machine failed. A build script that tries out the
 * compiler takes a failure as its answer. */
const broke = c => c.exit > 0 && c.code !== 'probe';

/** Compiles nebula-rustc kept on this machine, laid out in lanes by overlap. */
const hereJobs = once(() => {
  const ends = [];
  return D.compiles.filter(c => c.place === 'pc')
    .map(c => ({title: `rustc ${c.crate}`, start: c.start_ms / 1000, end: c.end_ms / 1000, kept: c.why || c.code, code: c.code, redo: FAILED_THERE.has(c.code), trouble: FAILED_THERE.has(c.code) ? `${c.crate}/${c.start_ms}` : null, failed: broke(c), fate: broke(c) ? 'failed' : null, here: true, key: `here/${c.crate}/${c.start_ms}`}))
    .sort((a, b) => a.start - b.start)
    .map(j => { let i = ends.findIndex(e => e <= j.start); if (i < 0) i = ends.length; ends[i] = j.end; return {...j, index: i}; });
});

/** Compiles the cluster's cache answered, which no agent ran: laid out in lanes
 * by overlap, at the times nebula-rustc reported, or else when first seen. */
const cachedJobs = once(() => {
  const told = new Map();
  for (const c of D.compiles) {
    if (c.place !== 'cluster' || c.machine || c.code) continue;
    if (!told.has(c.crate)) told.set(c.crate, []);
    told.get(c.crate).push(c);
  }
  const ends = [];
  return [...D.builds.values()].filter(b => b.cached).map(b => {
    const seen = b.seen_ns / 1e9, line = told.get(unitOf(b.label))?.find(c => Math.abs(c.end_ms / 1000 - seen) < 2 * SLACK);
    const end = line ? line.end_ms / 1000 : seen, start = line ? line.start_ms / 1000 : seen - .5;
    return {title: b.label, label: b.label, build: b.id, start, end, timed: !!line, cached: true, machine: 'From cache', fate: null, failed: false, key: `cache/${b.id}`};
  }).sort((a, b) => a.start - b.start)
    .map(j => { let i = ends.findIndex(e => e <= j.start); if (i < 0) i = ends.length; ends[i] = j.end; return {...j, index: i}; });
});

/** Where each agent's lanes begin in its panel, by agent. */
const lanePlaces = once(() => {
  const m = new Map();
  for (const g of together(agents())) {
    let cpu = 0, gpu = 0;
    const gpus = sum(g.agents, a => a.gpus.length);
    for (const a of g.agents) { m.set(a.name, {cpu, gpu, gpus}); cpu += a.cpu_lanes; gpu += a.gpus.length; }
  }
  return m;
});
/** A job's lane, named as the number on its square. */
function laneName(j) {
  const at = lanePlaces().get(j.machine), n = j.index + ((j.gpu ? at?.gpu : at?.cpu) ?? 0);
  if (!j.gpu) return `CPU lane ${String(n).padStart(2, '0')}`;
  return at?.gpus === 1 ? 'GPU lane' : `GPU lane ${n}`;
}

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
  for (const j of [...D.jobs.values(), ...hereJobs(), ...cachedJobs()].sort((a, b) => a.start - b.start)) {
    let s = out.at(-1);
    if (!s || j.start > s.reach + PAUSE) out.push(s = {start: j.start, reach: j.start, end: j.start, jobs: [], cluster: 0, here: 0, cached: 0, running: []});
    s.jobs.push(j);
    s.reach = Math.max(s.reach, j.end ?? D.now);
    s.end = Math.max(s.end, j.end ?? D.now);
    if (j.here) s.here++;
    else if (j.cached) s.cached++;
    else if (j.end == null) s.running.push(j);
    else s.cluster++;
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

/** How nebula-rustc begins what it says of a compile that an agent failed. */
const REMOTE = /^the remote compile exited with -?\d+ on [^:]+: /;
/** What rustc said. An older nebula-rustc gives it in the JSON that rustc wrote
 * it in, as far as it came. */
function readable(why) {
  const head = why?.match(REMOTE)?.[0] ?? '', json = why?.slice(head.length) ?? '';
  if (!json.startsWith('{"')) return why ?? '';
  const field = name => {
    const found = json.match(new RegExp(`"${name}":"((?:[^"\\\\]|\\\\.)*)`))?.[1];
    if (found == null) return null;
    try { return JSON.parse(`"${found}"`); } catch { return found; }
  };
  const code = json.match(/"code":"(E\d+)"/)?.[1], message = field('message');
  const text = field('rendered') ?? (message && `error${code ? `[${code}]` : ''}: ${message}`);
  return text ? head + text.replace(/\u001b\[[0-9;]*m/g, '') : why;
}
const exitOf = why => why?.match(/exited with (-?\d+)/)?.[1];
const firstLine = text => (text ?? '').split('\n').find(l => l.trim()) ?? '';

/** How a note on a compile that was sent again ends: the builds of the tries
 * that failed. */
const SENT = /\nFailed builds: ([0-9a-f -]+)$/;

/** The compiles that went wrong on the cluster: each with the runs it was tried
 * in and what nebula-rustc said of it. Also marks each run with its fate:
 * 'again' (given up and run again by the cluster, or failed and sent again by
 * nebula-rustc, which then compiled it), 'redone' (failed there, then compiled
 * on this machine) or 'failed'. */
function judge() {
  const told = new Map(), troubles = new Map(), tries = new Map(), sent = new Map();
  const of = c => {
    const key = `${c.crate}/${c.start_ms}`;
    let t = troubles.get(key);
    if (!t) troubles.set(key, t = {key, crate: c.crate, line: c, runs: [], fate: c.place === 'pc' && !(c.exit > 0) ? 'redone' : 'failed', at: c.end_ms / 1000});
    return t;
  };
  for (const c of D.compiles) {
    const failed = c.code === 'retried' && c.why.match(SENT);
    if (failed) {
      const t = {key: `sent/${c.crate}/${c.start_ms}`, crate: c.crate, line: {...c, why: c.why.slice(0, failed.index)}, runs: [], builds: failed[1].split(' '), fate: 'again', at: c.end_ms / 1000};
      troubles.set(t.key, t);
      for (const build of t.builds) sent.set(build, t);
    }
    if (!FAILED_THERE.has(c.code)) continue;
    if (!told.has(c.crate)) told.set(c.crate, []);
    told.get(c.crate).push(c);
    of(c);
  }
  for (const j of D.jobs.values()) {
    j.fate = null; j.line = null; j.trouble = null;
    // Every run of a build that was sent again is of a try that failed.
    const t = sent.get(j.build);
    if (t) { t.runs.push(j); j.line = t.line; j.fate = t.fate; j.trouble = t.key; continue; }
    const job = `${j.build}/${j.job}`;
    if (!tries.has(job)) tries.set(job, []);
    tries.get(job).push(j);
  }
  // A job runs again when its agent gives it up or is lost. The run that ended
  // so is no failed compile.
  for (const [job, runs] of tries) {
    if (runs.length < 2) continue;
    const last = runs.sort((a, b) => a.start - b.start).at(-1), given = runs.filter(j => j !== last && j.failed);
    if (!given.length) continue;
    const t = {key: `again/${job}`, crate: unitOf(last.title), line: null, runs: given, last, fate: 'again', at: given.at(-1).end};
    troubles.set(t.key, t);
    for (const j of given) { j.fate = t.fate; j.trouble = t.key; }
  }
  for (const j of D.jobs.values()) {
    if (j.end == null || j.fate) continue;
    const around = told.get(unitOf(j.title))?.filter(c => c.start_ms / 1000 - SLACK <= j.start && j.end <= c.end_ms / 1000 + SLACK);
    // The shortest of them is the compile that sent this run.
    const line = around?.length ? around.reduce((a, b) => b.end_ms - b.start_ms < a.end_ms - a.start_ms ? b : a) : null;
    if (!line && !j.failed) continue;
    const t = line ? of(line) : {key: j.key, crate: unitOf(j.title), line: null, runs: [], fate: 'failed', at: j.end};
    if (!line) troubles.set(t.key, t);
    t.runs.push(j);
    j.line = line; j.fate = t.fate; j.trouble = t.key;
  }
  // The runs come in no order of time.
  for (const t of troubles.values()) t.runs.sort((a, b) => a.start - b.start);
  D.troubles = new Map([...troubles].sort((a, b) => b[1].at - a[1].at));
}

/** What became of a compile that went wrong, in a sentence. */
function verdict(t) {
  if (t.builds) return `${t.builds.length > 1 ? `${t.builds.length} tries of it failed on the cluster and were` : 'A try of it failed on the cluster and was'} sent again. It compiled after that.`;
  if (t.fate === 'again') {
    const then = t.last.end == null ? 'It is running again.' : t.last.failed ? 'The run after that failed.' : 'It compiled after that.';
    return `${t.runs.length > 1 ? `${t.runs.length} runs of it were` : 'A run of it was'} given up and run again. ${then}`;
  }
  if (t.fate === 'redone') return 'Failed on the cluster, then compiled on this machine.';
  if (t.line?.place === 'pc') return `Failed on the cluster, and compiling it on this machine failed too (exit ${t.line.exit}).`;
  if (t.line) return 'Failed on the cluster, and the build was given the error.';
  return D.compiles.length ? 'Failed. Whether it was compiled elsewhere is told once nebula-rustc is done with it.'
    : 'Failed. Whether it was compiled elsewhere is not known: nebula-rustc told nothing (no report, and a cluster that keeps no notes).';
}
/** The reason the cluster gave for one run, or why there is none. */
const reasonFor = j => j.why ? readable(j.why) : j.missing ?? (j.failed ? 'Asking the cluster why…' : 'The agent ran rustc, which failed. Its messages were sent to nebula-rustc, not kept by the cluster.');
/** The shortest way to say why a compile went wrong. */
const gist = t => firstLine(t.line?.why ? readable(t.line.why) : t.runs.map(reasonFor)[0]).replace(REMOTE, '');

const REASONS = {
  'this-machine': 'Must run on this machine', small: 'Too small to be worth sending', query: 'Only a question to the compiler',
  arguments: 'Arguments the cluster cannot take', 'not-rustc': 'Not a compile', 'no-cluster': 'The cluster could not be reached',
  cluster: 'The cluster failed the request', 'failed-there': 'Failed on an agent, so built here', 'compile-error': 'Error in the code', io: 'A file could not be read or written',
  probe: "A build script's test of the compiler"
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
  judge();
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
  const troubles = [...D.troubles.values()], redone = troubles.filter(t => t.fate === 'redone').length, again = troubles.filter(t => t.fate === 'again').length;
  if (redone) add('warn', `${redone} compile${redone > 1 ? 's' : ''} failed on the cluster and ${redone > 1 ? 'were' : 'was'} then compiled on this machine. The Log says why.`);
  if (again) add('warn', `${again} job${again > 1 ? 's were' : ' was'} run again after failing or being given up. The Log says why.`);
  for (const t of troubles.filter(t => t.fate === 'failed').slice(0, 100)) add('err', `${t.crate} failed${t.runs[0] ? ` on ${t.runs[0].machine}` : ''}: ${gist(t)}`);
  // A failed build whose runs are not in the lane history, and that was not
  // sent again.
  const seen = new Set([...D.jobs.values()].map(j => j.build)), resent = new Set(troubles.flatMap(t => t.builds ?? []));
  for (const b of D.builds.values()) if (b.failed > 0 && !seen.has(b.id) && !resent.has(b.id)) add('err', `${b.label}: ${b.failed} of ${b.jobs} jobs failed. Why is no longer known: the run is not in the lane history.`);
  return out.sort((a, b) => (a.tone !== 'err') - (b.tone !== 'err'));
}
