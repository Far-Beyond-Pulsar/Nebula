'use strict';
// The tabs of the editor's cluster panel, and what keeps them current.

const ICONS = {
  grid: '<rect x="3" y="3" width="7" height="9" rx="1"/><rect x="14" y="3" width="7" height="5" rx="1"/><rect x="14" y="12" width="7" height="9" rx="1"/><rect x="3" y="16" width="7" height="5" rx="1"/>',
  lanes: '<path d="M3 5h8M9 12h10M5 19h9"/>',
  chart: '<path d="M3 3v16a2 2 0 0 0 2 2h16M8 17v-4M13 17V7M18 17v-7"/>',
  plug: '<path d="M12 22v-5M9 8V2M15 8V2M18 8v5a4 4 0 0 1-4 4h-4a4 4 0 0 1-4-4V8Z"/>',
  log: '<path d="M15 12h-5M15 8h-5M19 17V5a2 2 0 0 0-2-2H4M8 21h12a2 2 0 0 0 2-2v-1a1 1 0 0 0-1-1H11a1 1 0 0 0-1 1v1a2 2 0 1 1-4 0V5a2 2 0 1 0-4 0v2a1 1 0 0 0 1 1h3"/>',
  monitor: '<rect x="2" y="3" width="20" height="14" rx="2"/><path d="M8 21h8M12 17v4"/>',
  server: '<rect x="2" y="3" width="20" height="8" rx="2"/><rect x="2" y="13" width="20" height="8" rx="2"/><path d="M6 7h.01M6 17h.01"/>',
  TriangleAlert: '<path d="m21.7 18-8-14a2 2 0 0 0-3.4 0l-8 14A2 2 0 0 0 4 21h16a2 2 0 0 0 1.7-3M12 9v4M12 17h.01"/>',
  CircleX: '<circle cx="12" cy="12" r="10"/><path d="m15 9-6 6M9 9l6 6"/>',
  CircleCheck: '<circle cx="12" cy="12" r="10"/><path d="m9 12 2 2 4-4"/>',
  Info: '<circle cx="12" cy="12" r="10"/><path d="M12 16v-4M12 8h.01"/>',
  Activity: '<path d="M22 12h-4l-3 9L9 3l-3 9H2"/>'
};
const ic = n => `<svg class="i" viewBox="0 0 24 24" aria-hidden="true">${ICONS[n]}</svg>`;
const st = (tone, icon, word) => `<span class="st ${tone}">${ic(icon)}${esc(word)}</span>`;
const empty = (title, next) => `<div class="empty">${ic('Info')}<b>${esc(title)}</b><span>${esc(next)}</span></div>`;
const agentState = a => !a.alive ? st('err', 'CircleX', 'Lost') : a.paused ? st('warn', 'TriangleAlert', 'Paused') : st('ok', 'CircleCheck', 'Ready');

const TABS = [['overview', 'Overview', 'grid'], ['lanes', 'Build lanes', 'lanes'], ['stats', 'Statistics', 'chart'], ['plugins', 'Plugins', 'plug'], ['alerts', 'Alerts', 'TriangleAlert'], ['log', 'Log', 'log']];
const SPANS = [['30 s', 30], ['2 min', 120], ['5 min', 300], ['10 min', 600], ['30 min', 1800]];
let tab = 'overview', logBuild = null, logLines = null, logTrouble = null, level = 'all', filter = '', page = true, down = false;

/* ---------------- parts ---------------- */
const card = (title, note, body, cls = '') => `<section class="panel ${cls}"><div class="bar header"><h2>${title}</h2><span class="sp"></span><span class="xs mut">${note}</span></div>${body}</section>`;
const tile = (label, value, note, tone = '') => `<div class="tile ${tone}"><span>${esc(label)}</span><b>${value}</b><span>${note}</span></div>`;
const meter = (label, part, text, cls = '') => `<div class="meter"><span class="mut">${label}</span><div class="track"><u class="${cls}" style="width:${Math.max(0, Math.min(100, part * 100)).toFixed(1)}%"></u></div><span>${text}</span></div>`;

/** A small line of how many lanes a build kept busy. */
function spark(s, t) {
  const n = 120, end = s.running.length ? t : s.end, values = busy(s.jobs.filter(j => !j.cached), s.start, Math.max(end, s.start + 1), n);
  const top = Math.max(1, ...values), at = (v, i) => `${(i / (n - 1) * 240).toFixed(1)},${(25 - v / top * 22).toFixed(1)}`;
  const line = Array.from(values, at).join(' ');
  return `<svg class="spark" viewBox="0 0 240 26" preserveAspectRatio="none" aria-hidden="true"><polygon points="0,26 ${line} 240,26"/><polyline points="${line}"/></svg>`;
}
const machineChips = jobs => {
  const count = new Map(), groups = together(agents());
  for (const j of jobs) { const name = j.here ? 'This machine' : groups.find(g => g.agents.some(a => a.name === j.machine))?.short ?? j.machine; count.set(name, (count.get(name) ?? 0) + 1); }
  return [...count].sort((a, b) => b[1] - a[1]).map(([name, n]) => `<span class="chip">${esc(name)} ×${n}</span>`).join('');
};
const stateOf = (s, latest, t) => s.running.length ? st('inf', 'Activity', 'Running') : latest && t - s.end < PAUSE ? st('inf', 'Activity', 'Between compiles') : s.jobs.some(j => j.fate === 'failed') ? st('err', 'CircleX', 'Failed') : st('ok', 'CircleCheck', 'Done');

function node(g) {
  const a = g.agents[0], load = a.load, slots = sum(g.agents, lanesOf), running = sum(g.agents, x => x.running);
  const cpu = load.core_percent.length ? sum(load.core_percent, x => x) / load.core_percent.length : null;
  const used = a.memory_bytes - a.free_memory_bytes;
  const worst = g.agents.find(x => !x.alive) ?? g.agents.find(x => x.paused) ?? a;
  const cores = load.core_percent.map((p, i) => `<i style="background:${heat(p)}" title="Core ${i}: ${p}% busy"></i>`).join('');
  const gpus = load.gpus.map((gpu, i) => meter(load.gpus.length > 1 ? `GPU${i}` : 'GPU', (gpu.busy_percent ?? 0) / 100, gpu.busy_percent == null ? '<em class="missing">not known</em>' : `${gpu.busy_percent}%`)).join('');
  const disk = load.disk_total_bytes;
  return `<article class="node${worst.alive ? '' : ' off'}" data-key="${esc(g.key)}">
    <h3>${ic('monitor')}${esc(g.name)}${agentState(worst)}</h3>
    <div class="xs mut">${esc(a.os)} · ${esc(a.arch)} · ${slots} lanes · <b class="lit">${running}</b> building</div>
    ${cpu == null ? '<div class="xs missing">Core load is not reported.</div>' : `${meter('CPU', cpu / 100, `${Math.round(cpu)}%`)}<div class="cores" style="--n:${Math.min(32, load.core_percent.length)}">${cores}</div>`}
    ${gpus}
    ${meter('RAM', used / Math.max(1, a.memory_bytes), `${bytes(used)} / ${bytes(a.memory_bytes)}`, used / a.memory_bytes > .9 ? 'hot' : '')}
    ${disk ? meter('Disk', 1 - load.disk_free_bytes / disk, `${bytes(load.disk_free_bytes)} free`, load.disk_free_bytes / disk < .1 ? 'hot' : '') : ''}
    <div class="io xs mono"><span title="Network, received and sent"><i class="mut">net</i> ↓ ${rate(load.net_receive_rate)} ↑ ${rate(load.net_send_rate)}</span><span title="Disks, read and written"><i class="mut">disk</i> r ${rate(load.disk_read_rate)} w ${rate(load.disk_write_rate)}</span></div>
  </article>`;
}

function failedTile() {
  const count = fate => [...D.troubles.values()].filter(t => t.fate === fate).length;
  const failed = count('failed'), redone = count('redone'), again = count('again');
  const more = [redone && `${redone} more failed on the cluster, then compiled here`, again && `${again} failed or given up, then run again`].filter(Boolean).join(' · ');
  return tile('Failed', failed, more ? `<span class="warn">${more}</span>` : 'compiles', failed ? 'bad' : '');
}

function now_building(s, t) {
  const list = [...s.running].sort((a, b) => a.start - b.start);
  return list.length ? `<div class="now">${list.map(j => `<span class="unit" data-key="${esc(j.key)}" style="--c:${colorOf(buildOf(j))}"><b>${esc(unitOf(j.title))}</b><i>${dur(t - j.start)}</i></span>`).join('')}</div>` : '<div class="pad mut">Nothing is compiling on the cluster right now.</div>';
}

/* ---------------- tabs ---------------- */
function overview() {
  const s = D.status, t = now(), all = sessions(), last = all.at(-1);
  if (!s.cells.length && !s.agents.length && !last) return empty('No agents', "Start an agent and give it the coordinators' addresses.");
  const live = agents().filter(a => a.alive), slots = sum(live, lanesOf), running = sum(live, a => a.running);
  const recent = [...D.jobs.values()].filter(j => j.end != null && j.end > t - 60).length;
  const tiles = [
    tile('Lanes busy', `${running}<small>/${slots}</small>`, `${live.length} of ${s.agents.length} agents alive`, running ? 'live' : ''),
    tile('Compiles done', last ? last.cluster + last.cached : 0, !last ? 'none seen yet' : last.cached ? `${last.cached} of them from the cache` : `on the cluster since ${clock(last.start)}`),
    tile('Per minute', recent, 'finished in the last 60 s'),
    tile('Kept on this machine', D.compiles.length ? (last ? last.here : 0) : '<small class="missing">not known</small>', D.compiles.length ? 'in this build' : 'no report of nebula-rustc'),
    failedTile(),
    tile('Build time', last ? dur((last.running.length ? t : last.end) - last.start) : '–', last ? (last.running.length ? 'and counting' : `ended ${clock(last.end)}`) : 'no build yet')
  ];
  const named = [...D.builds.values()].filter(b => !b.label.startsWith('rustc '));
  const rows = [
    ...named.sort((a, b) => b.seen_ns - a.seen_ns).slice(0, 20).map(b => {
      const jobs = [...D.jobs.values()].filter(j => j.build === b.id);
      const start = Math.min(...jobs.map(j => j.start), b.seen_ns / 1e9), end = Math.max(...jobs.map(j => j.end ?? t), start);
      return `<tr class="click" data-build="${esc(b.id)}" data-key="${esc(b.id)}"><td><i class="sw" style="--c:${colorOf(b.label)}"></i> ${esc(b.label)}</td><td>${b.failed && !(jobs.length && jobs.every(j => j.fate !== 'failed')) ? st('err', 'CircleX', 'Failed') : b.done < b.jobs ? st('inf', 'Activity', 'Running') : st('ok', 'CircleCheck', 'Done')}</td><td><div class="prog" style="--c:${colorOf(b.label)}"><i class="d" style="width:${(b.done - b.failed) / Math.max(1, b.jobs) * 100}%"></i><i class="f" style="width:${b.failed / Math.max(1, b.jobs) * 100}%"></i></div></td><td class="mono">${b.done}/${b.jobs}</td><td>${machineChips(jobs)}</td><td class="mono">${dur(end - start)}</td></tr>`;
    }),
    ...all.slice(-8).reverse().map(x => {
      const jobs = x.jobs.filter(j => buildOf(j) === 'Rust compiles'), running = jobs.filter(j => !j.here && j.end == null).length;
      if (!jobs.length) return '';
      const latest = x === last;
      return `<tr class="click" data-zoom="${x.start},${x.running.length ? 0 : x.end}" data-key="s${x.start}"><td><i class="sw" style="--c:${colorOf('Rust compiles')}"></i> Rust compiles<div class="xs mut">from ${clock(x.start)}</div></td><td>${stateOf(x, latest, t)}</td><td class="wide">${spark(x, t)}</td><td class="mono">${jobs.length}${running ? ` <span class="inf xs">${running} running</span>` : ''}</td><td>${machineChips(jobs)}</td><td class="mono">${dur((x.running.length ? t : x.end) - x.start)}</td></tr>`;
    })
  ].join('');
  const coordinators = s.coordinators.map(c => `<div class="coordinator" data-key="${c.id}">${ic('server')}<span class="mono">${esc(c.addr)}</span><span class="sp"></span>${!c.alive ? st('err', 'CircleX', 'Dead') : s.leader === c.addr ? st('ok', 'CircleCheck', 'Leads') : st('ok', 'CircleCheck', 'Follows')}</div>`).join('');
  const cells = s.cells.map(c => `<div class="coordinator"><b>${esc(c.name)}</b><span class="mono mut">${c.running} of ${c.lanes} lanes</span><span class="sp"></span>${c.alive ? st('ok', 'CircleCheck', 'Up') : st('err', 'CircleX', 'Down')}</div>`).join('');
  return `<div class="pad">
    <div class="tiles">${tiles.join('')}</div>
    ${last ? card('Compiling now', last.running.length ? `${last.running.length} on the cluster` : '', now_building(last, t)) : ''}
    ${card('Builds', 'click a row to see it in the lanes', rows ? `<div class="scrollx"><table><thead><tr><th>Build</th><th>State</th><th>Lanes busy over its time</th><th>Compiles</th><th>Machines</th><th>Time</th></tr></thead><tbody>${rows}</tbody></table></div>` : empty('No build yet', 'Builds sent to this cluster are listed here.'))}
    ${s.cells.length ? card('Cells', 'this page does not open them', `<div class="rows">${cells}</div>`) : card('Node health', '', `<div class="nodes">${together(agents()).map(node).join('')}</div>`)}
    ${card('Coordinators', `term ${s.term}`, `<div class="rows">${coordinators}</div>`)}
  </div>`;
}

function lanes() {
  const list = machines(), t = now(), from = (L.zoomEnd ?? t) - L.span;
  const inView = new Set();
  for (const j of D.jobs.values()) if ((j.end ?? t) >= from) inView.add(buildOf(j));
  if (hereJobs().some(j => j.end >= from) || cachedJobs().some(j => j.end >= from)) inView.add('Rust compiles');
  const legend = [...inView].map(b => `<button class="pick" data-pick="${esc(b)}" aria-pressed="${L.picked === b}" title="${L.picked === b ? 'Show every build alike' : 'Point this build out'}"><i class="sw" style="--c:${colorOf(b)}"></i>${esc(b)}</button>`).join('');
  let spread = '';
  if (L.picked) {
    const count = new Map(), kept = new Map(), add = (m, k) => m.set(k, (m.get(k) ?? 0) + 1), groups = together(agents());
    for (const j of D.jobs.values()) if (buildOf(j) === L.picked) add(count, groups.find(g => g.agents.some(a => a.name === j.machine))?.short ?? j.machine);
    if (L.picked === 'Rust compiles') for (const j of hereJobs()) { add(count, 'This machine'); add(kept, j.kept); }
    const listed = m => [...m].sort((a, b) => b[1] - a[1]).map(([k, n]) => `${esc(k)} <b class="lit">${n}</b>`).join(' · ');
    spread = `<div class="bar header xs"><b>${esc(L.picked)}</b><span>${listed(count)}</span>${kept.size ? `<span class="mut grow">Kept on this machine: ${listed(kept)}</span>` : ''}</div>`;
  }
  const key = `<span class="legend">Core idle ${HEAT.map(c => `<i style="--c:${c}"></i>`).join('')} full</span>`;
  const panels = list.map(m => {
    const open = !L.closed.has(m.key);
    let note = m.note ?? '', state = '';
    if (m.group) {
      const a = m.group.agents[0], running = sum(m.group.agents, x => x.running), slots = sum(m.group.agents, lanesOf);
      const cpu = a.load.core_percent.length ? Math.round(sum(a.load.core_percent, x => x) / a.load.core_percent.length) : null;
      note = `${running}/${slots} lanes busy${m.gpus ? ` · ${m.gpus} GPU lane${m.gpus > 1 ? 's' : ''}` : ''}${cpu == null ? '' : ` · CPU ${cpu}%`} · RAM ${bytes(a.memory_bytes - a.free_memory_bytes)} / ${bytes(a.memory_bytes)} · net ↓ ${rate(a.load.net_receive_rate)}`;
      state = agentState(m.group.agents.find(x => !x.alive) ?? m.group.agents.find(x => x.paused) ?? a);
    }
    return `<section class="machine" data-key="${esc(m.key)}"><div class="bar header head" data-panel="${esc(m.key)}"><span class="fold">${open ? '▾' : '▸'}</span><h2>${esc(m.name)}</h2><span class="sp"></span><span class="xs mono mut">${esc(note)}</span>${state}</div>${open ? `<canvas data-lanes="${esc(m.key)}"></canvas>` : ''}</section>`;
  }).join('');
  const marks = `${cachedJobs().length ? `<span><i class="sw" style="--c:${CACHE}"></i> From cache</span>` : ''}<span class="warn">Amber: failed or given up, then run again</span><span class="err">Red: failed</span>`;
  return `<div class="sticky"><div class="bar header"><span>Window</span>${SPANS.map(([l, v]) => `<button data-span="${v}" aria-pressed="${!L.zoomEnd && L.span === v}">${l}</button>`).join('')}<span class="divider"></span>${key}<span class="sp"></span>${L.zoomEnd ? `<span class="xs mut">Zoomed in, ending ${ago(Math.max(0, t - L.zoomEnd))}</span><button class="outline" data-span="${L.span}">Follow the builds</button>` : ''}</div>
    <div class="bar header xs mut">${legend}<span>Outlined: running</span><span>Grey: fetching inputs</span><span>Pale: short jobs together, click to zoom in</span>${marks}<span class="sp"></span><span>Ctrl + scroll or pinch zooms the time</span></div>${spread}
    <div class="strip" title=""><canvas data-strip></canvas></div></div>
    ${panels || empty('No agents', "Start an agent and give it the coordinators' addresses.")}`;
}

function stats() {
  const s = D.status, t = now(), last = sessions().at(-1), live = agents().filter(a => a.alive), slots = sum(live, lanesOf);
  if (!last) return empty('Nothing to count yet', 'The figures of a build appear here while it runs.');
  const end = last.running.length ? t : last.end, took = Math.max(1, end - last.start);
  // A compile from the cache took no lane.
  const there = last.jobs.filter(j => !j.here && !j.cached);
  const building = sum(there, j => (j.end ?? t) - (j.run ?? j.start)), fetching = sum(there, j => (j.run ?? j.start) - j.start);
  const capacity = Math.max(slots * took, building + fetching, 1), used = (building + fetching) / capacity;
  const tiles = [
    tile('Lane use', `${Math.round(used * 100)}%`, `of ${slots} lanes over ${dur(took)}`),
    tile('Work done', dur(building), 'of compiling, lane by lane'),
    tile('Fetching inputs', dur(fetching), fetching + building ? `${Math.round(fetching / (fetching + building) * 100)}% of the time on lanes` : ''),
    tile('Jobs waiting', s.waiting_jobs, 'for a free lane now', s.waiting_jobs ? 'live' : '')
  ];
  // The use of the lanes over the build.
  const n = 240, values = busy(there, last.start, end, n), top = Math.max(1, slots);
  const points = Array.from(values, (v, i) => `${(i / (n - 1) * 1000).toFixed(1)},${(150 - Math.min(1, v / top) * 140).toFixed(1)}`).join(' ');
  const chart = `<div class="chart"><div class="scale xs mono mut"><span>${top}</span><span>${Math.round(top / 2)}</span><span>0</span></div><svg viewBox="0 0 1000 150" preserveAspectRatio="none" aria-hidden="true"><path class="rule" d="M0 10H1000M0 80H1000M0 150H1000"/><polygon points="0,150 ${points} 1000,150"/><polyline points="${points}"/></svg><div class="under xs mono mut"><span>${clock(last.start)}</span><span>${clock(end)}</span></div></div>`;
  const share = [['Compiling', building, '#3987e5'], ['Fetching inputs', fetching, '#848484'], ['Idle', capacity - building - fetching, '#303030']];
  const stack = `<div class="stack">${share.map(([, v, c]) => `<i style="width:${v / capacity * 100}%;background:${c}"></i>`).join('')}</div><div class="legend pad">${share.map(([l, v, c]) => `<span><i style="--c:${c}"></i>${l} <b class="lit mono">${Math.round(v / capacity * 100)}%</b></span>`).join('')}</div>`;
  const groups = together(agents()).map(g => {
    const names_ = new Set(g.agents.map(a => a.name)), mine = there.filter(j => names_.has(j.machine));
    const part = sum(mine, j => (j.end ?? t) - j.start) / Math.max(1, sum(g.agents, lanesOf) * took);
    return `<div class="hbar"><span>${esc(g.short)}</span><div class="track"><u style="width:${Math.min(100, part * 100)}%"></u></div><span>${Math.round(part * 100)}%</span></div>`;
  }).join('');
  const slowest = last.jobs.filter(j => !j.cached).sort((a, b) => ((b.end ?? t) - b.start) - ((a.end ?? t) - a.start)).slice(0, 12);
  const most = Math.max(1, ...slowest.map(j => (j.end ?? t) - j.start));
  const table = `<div class="scrollx"><table><thead><tr><th>Crate</th><th>Machine</th><th>Fetching</th><th>Time</th><th class="wide"></th></tr></thead><tbody>${slowest.map(j => `<tr><td class="mono">${esc(unitOf(j.title))}${j.end == null ? ' <span class="inf xs">running</span>' : ''}</td><td>${esc(j.here ? 'This machine' : j.machine)}</td><td class="mono mut">${j.run != null ? dur(j.run - j.start) : '–'}</td><td class="mono">${dur((j.end ?? t) - j.start)}</td><td class="wide"><div class="track bare"><u style="width:${((j.end ?? t) - j.start) / most * 100}%;background:${j.fate === 'failed' ? '#ef4444' : j.fate ? '#eab308' : j.here ? '#c98500' : '#3987e5'}"></u></div></td></tr>`).join('')}</tbody></table></div>`;
  const kept = last.jobs.filter(j => j.here), why = new Map();
  for (const j of kept) { const w = why.get(j.code) ?? {n: 0, time: 0, example: j.kept}; w.n++; w.time += j.end - j.start; why.set(j.code, w); }
  const whys = [...why].sort((a, b) => b[1].n - a[1].n), mostWhy = Math.max(1, ...whys.map(w => w[1].n));
  const reasons = !D.compiles.length ? '<div class="pad missing">No report of nebula-rustc was given (start nebula-web with --report).</div>'
    : !whys.length ? '<div class="pad mut">Every compile of this build went to the cluster.</div>'
      : `<div class="rows">${whys.map(([code, w]) => `<div class="hbar why" title="${esc(w.example)}"><span>${esc(reasonOf(code))}</span><div class="track"><u style="width:${w.n / mostWhy * 100}%;background:#c98500"></u></div><span>${w.n}</span></div>`).join('')}</div>`;
  return `<div class="pad"><div class="tiles">${tiles.join('')}</div>
    ${card('Lanes busy over time', `the build from ${clock(last.start)}`, chart)}
    ${card('Where lane time went', '', stack)}
    <div class="two">${card('Lane use by machine', '', `<div class="rows">${groups || '<div class="pad mut">No agent.</div>'}</div>`)}${card('Why compiles stayed on this machine', D.compiles.length ? `${kept.length} of ${last.jobs.length}` : '', reasons)}</div>
    ${card('Slowest compiles', 'the ones worth splitting up', table)}</div>`;
}

function plugins() {
  const s = D.set, live = agents().filter(a => a.alive);
  const rows = s.plugins.map(p => {
    const have = live.filter(a => a.ready_set >= s.number && !a.refused.some(r => r.set === s.number && r.id === p.id)).length;
    return `<tr><td>${esc(p.id)}</td><td class="mono">${esc(p.version)}</td><td>${p.builders.map(b => `<span class="chip">${esc(b.builder.id)}</span>`).join('')}</td><td class="mono">${esc(p.host_version)}</td><td>${have === live.length ? st('ok', 'CircleCheck', `${have} of ${live.length}`) : st('warn', 'TriangleAlert', `${have} of ${live.length}`)}</td></tr>`;
  }).join('');
  const sync = agents().map(a => `<tr><td>${esc(a.name)}</td><td class="mono">${a.ready_set}</td><td>${a.sync_error ? `<span class="err">${esc(a.sync_error)}</span>` : a.ready_set >= s.number ? st('ok', 'CircleCheck', 'Synced') : st('warn', 'TriangleAlert', 'Syncing')}</td><td>${a.refused.map(r => `<span class="chip" title="${esc(r.reason)}">${esc(r.id)} ${esc(r.version)}</span>`).join('') || '<span class="mut">none</span>'}</td></tr>`).join('');
  return `<div class="pad"><div class="tiles">${tile('Plugin set', s.number, 'committed by the coordinators')}${tile('Plugins', s.plugins.length, 'in the set')}${tile('Signatures', s.settings.require_signed_plugins ? 'Required' : 'Not required', 'for a plugin file')}</div>
    ${card('Plugins', '', rows ? `<div class="scrollx"><table><thead><tr><th>Plugin</th><th>Version</th><th>Builders</th><th>Host</th><th>Agents with it</th></tr></thead><tbody>${rows}</tbody></table></div>` : empty('The set is empty', 'Add one with nebula plugins add.'))}
    ${card('Agent sync', '', sync ? `<div class="scrollx"><table><thead><tr><th>Agent</th><th>Set</th><th>State</th><th>Refused</th></tr></thead><tbody>${sync}</tbody></table></div>` : empty('No agents', ''))}
    ${card('Build check', '', '<div class="pad missing">This page has no builders to ask about.</div>')}</div>`;
}

function alertsPage() {
  const list = alerts(), icon = {err: 'CircleX', warn: 'TriangleAlert', inf: 'Info'}, tone = {err: 'danger', warn: 'warning', inf: 'info'};
  if (!list.length) return empty('No alerts', 'Lost coordinators and agents, refused plugins and failed jobs are listed here.');
  return `<div class="pad">${list.slice(0, 200).map(a => `<div class="finding" style="--t:var(--${tone[a.tone]})">${ic(icon[a.tone])}<span>${esc(a.text)}</span></div>`).join('')}</div>`;
}

const WORDS = {err: 'failed', warn: 'redone', inf: 'info', ok: 'done', pc: 'here'};
function logRows() {
  const out = [...D.events];
  for (const j of D.jobs.values()) {
    // A failed compile is listed once, below, with all its runs.
    if (j.fate) continue;
    if (j.end == null) out.push({at: j.start, tone: 'inf', source: j.machine, text: `${unitOf(j.title)} started on ${laneName(j)}`});
    else out.push({at: j.end, tone: 'ok', source: j.machine, text: `${unitOf(j.title)} compiled in ${dur(j.end - j.start)}`, build: j.build});
  }
  for (const t of D.troubles.values()) out.push({at: t.at, tone: t.fate === 'failed' ? 'err' : 'warn', word: t.fate === 'again' ? 'again' : null, source: t.runs.at(-1)?.machine ?? (t.builds ? 'cluster' : 'this machine'), trouble: t.key, text: `${t.crate}: ${verdict(t)} ${gist(t)}`});
  for (const j of cachedJobs()) out.push({at: j.end, tone: 'ok', source: 'cache', text: `${unitOf(j.title)} came from the cache`, build: j.build});
  for (const j of hereJobs()) if (!j.redo) out.push({at: j.end, tone: 'pc', source: 'this machine', text: `${unitOf(j.title)} in ${dur(j.end - j.start)}. ${reasonOf(j.code)}${j.code === 'probe' ? ', where failing is an answer' : `: ${j.kept}`}`});
  return out.sort((a, b) => b.at - a.at);
}

/** Everything that is known of a compile that went wrong. */
function record(t) {
  const row = (name, value) => `<dt>${name}</dt><dd>${value}</dd>`, none = words => `<span class="missing">${words}</span>`;
  const part = (title, body) => `<section><h3>${title}</h3>${body}</section>`;
  const asked = j => j.why != null || j.missing != null || !j.failed;
  const runs = t.runs.map((j, i) => part(`Run ${i + 1} of ${t.runs.length}: ${esc(j.machine)} · ${laneName(j)} · ${dur(j.end - j.start)} from ${clock(j.start)}`,
    `<pre>${esc(reasonFor(j))}</pre>${j.lines.length ? `<pre class="mut">${esc(j.lines.join('\n'))}</pre>` : asked(j) ? '<p class="missing">No lines of this run are kept.</p>' : ''}`)).join('');
  let facts = row('What happened', esc(verdict(t))), said = '';
  // A run that was given up is no failed compile, so nebula-rustc says nothing of it.
  if (t.builds) said = part('What nebula-rustc said', `<pre>${esc(readable(t.line.why))}</pre>`);
  else if (t.fate !== 'again') {
    const code = exitOf(t.line?.why) ?? (t.line?.place === 'cluster' ? t.line.exit : null);
    const here = t.line?.place === 'pc' ? `Yes, done ${dur((t.line.end_ms - t.line.start_ms) / 1000)} after the first try${t.line.exit != null ? ` (exit ${t.line.exit})` : ''}` : t.line ? 'No' : none('Not told yet');
    facts += row('Exit code', code != null ? `${esc(code)}, from rustc on the agent` : none('None reported: rustc gave no code for it')) + row('Compiled on this machine', here);
    said = part('What nebula-rustc said', t.line
      ? `<pre>${esc(readable(t.line.why))}</pre>${exitOf(t.line.why) != null ? '<p class="missing">nebula-rustc keeps the errors, cut short, not all the compiler wrote.</p>' : ''}`
      : `<p class="missing">${D.compiles.length ? 'Nothing yet.' : 'Nothing: no report was given, and this cluster keeps no notes.'}</p>`);
  }
  const body = `<div class="record"><dl>${facts}</dl>${said}${runs || part('Runs', '<p class="missing">No run of it is in the lane history.</p>')}</div>`;
  return card(esc(t.crate), '<button class="outline" data-close>Close</button>', body, t.fate === 'failed' ? 'failed' : 'redone');
}

function logPage() {
  const levels = [['all', 'All'], ['err', 'Failed'], ['warn', 'Run again'], ['pc', 'Kept here'], ['inf', 'Running']];
  const head = `<div class="sticky"><div class="bar header">${levels.map(([k, l]) => `<button data-level="${k}" aria-pressed="${level === k}">${l}</button>`).join('')}<span class="divider"></span><input id="filter" type="search" placeholder="Filter by crate or machine" aria-label="Filter the log" autocomplete="off"></div></div>`;
  let output = '';
  const trouble = D.troubles.get(logTrouble);
  if (trouble) output = `<div class="pad" data-key="${esc(trouble.key)}">${record(trouble)}</div>`;
  else if (logBuild) {
    const lines = logLines?.build === logBuild ? logLines.lines : null, label = D.builds.get(logBuild)?.label ?? logBuild;
    const forgotten = logLines?.error?.includes('unknown build');
    const body = !lines ? '<div class="pad mut">Reading…</div>'
      : logLines.error ? empty('The output cannot be read', forgotten ? 'The cluster no longer remembers this build (it keeps the latest 128 finished ones), so what it wrote is gone.' : logLines.error)
        : lines.length ? `<div class="log output">${lines.map(l => `<div><span class="mut">${esc(l.title)}</span><span>${esc(l.text)}</span></div>`).join('')}</div>`
          : '<div class="pad mut">Its jobs wrote no lines.</div>';
    output = `<div class="pad">${card(`Output of ${esc(label)}`, '<button class="outline" data-close>Close</button>', body)}</div>`;
  }
  const needle = filter.toLowerCase();
  const rows = logRows().filter(r => (level === 'all' || r.tone === level) && (!needle || `${r.text} ${r.source}`.toLowerCase().includes(needle))).slice(0, 600);
  const list = rows.length ? `<div class="log">${rows.map(r => `<div class="t-${r.tone}"${r.trouble ? ` data-trouble="${esc(r.trouble)}"` : r.build ? ` data-build="${esc(r.build)}"` : ''}><span class="mut">${clock(r.at)}</span><span class="tone">${r.word ?? WORDS[r.tone]}</span><span class="mut">${esc(r.source)}</span><span>${esc(r.text)}</span></div>`).join('')}</div>`
    : empty('Nothing to show', 'What starts, finishes and fails is listed here, newest first.');
  return head + output + list;
}

/* ---------------- drawing and input ---------------- */
const VIEWS = {overview, lanes, stats, plugins, alerts: alertsPage, log: logPage};
const tip = $('#tip');

/** Change `from` into `to` node by node, so that what stays is not built again. */
function patch(from, to) {
  const old = [...from.childNodes], next = [...to.childNodes];
  next.forEach((b, i) => {
    const a = old[i];
    if (!a) from.appendChild(b);
    else if (a.nodeName !== b.nodeName || (a.nodeType === 1 && (a.getAttribute('data-key') !== b.getAttribute('data-key') || a.getAttribute('data-lanes') !== b.getAttribute('data-lanes')))) a.replaceWith(b);
    else if (a.nodeType === 3) { if (a.data !== b.data) a.data = b.data; }
    else if (a.nodeName !== 'CANVAS') {
      for (const { name } of [...a.attributes]) if (!b.hasAttribute(name)) a.removeAttribute(name);
      for (const { name, value } of [...b.attributes]) if (a.getAttribute(name) !== value) a.setAttribute(name, value);
      if (a.nodeName !== 'INPUT') patch(a, b);
    }
  });
  old.slice(next.length).forEach(n => n.remove());
}
const said = {};
function set(selector, html) {
  if (said[selector] === html) return;
  said[selector] = html;
  const t = document.createElement('template');
  t.innerHTML = html;
  patch($(selector), t.content);
}

function header() {
  const list = alerts(), errors = list.filter(a => a.tone === 'err').length, warns = list.filter(a => a.tone === 'warn').length;
  const health = !page ? st('err', 'CircleX', 'nebula-web does not answer') : D.lost ? st('err', 'CircleX', 'No contact with the cluster') : !D.status ? st('inf', 'Info', 'Connecting') : errors ? st('err', 'CircleX', `${errors} error${errors > 1 ? 's' : ''}`) : warns ? st('warn', 'TriangleAlert', `${warns} warning${warns > 1 ? 's' : ''}`) : st('ok', 'CircleCheck', 'Healthy');
  const live = agents().filter(a => a.alive), running = sum(live, a => a.running), slots = sum(live, lanesOf);
  set('#toolbar', `<h1>Build cluster</h1><span class="divider"></span><span class="pill">${health}</span><span class="sp"></span>${D.status ? `<span class="figure"><b>${running}</b><span class="mut">of ${slots} lanes busy</span></span><span class="gauge" title="Lanes busy"><i style="width:${slots ? running / slots * 100 : 0}%"></i></span>` : ''}<span class="beat${running && page && !D.lost ? ' on' : ''}" title="${running ? 'Building' : 'Quiet'}"></span>`);
  set('#tabs', TABS.map(([k, l, i]) => `<button role="tab" data-tab="${k}" aria-selected="${k === tab}">${ic(i)}${l}${k === 'alerts' && list.length ? ` <span class="count bad">${list.length}</span>` : ''}${k === 'lanes' && running ? ` <span class="count">${running}</span>` : ''}</button>`).join(''));
  const s = D.status;
  set('#status', s ? `<span>${s.cell ? `Cell ${esc(s.cell)}` : s.cells.length ? 'Root of the cells' : 'Cluster'}</span><span>Leader ${esc(s.leader ?? 'none')}</span><span>Term ${s.term}</span><span>Plugin set ${s.set}</span><span class="sp"></span><span>${page ? `as of ${clock(D.now)}` : 'not updating'}</span>` : '<span>Cluster</span>');
  document.title = running ? `(${running}) Build cluster` : 'Pulsar build cluster';
}
function render() {
  // A press that is held must not have its target changed under it.
  if (down) return;
  header();
  set('#banner', !page ? '<div class="banner err">nebula-web does not answer: this is what it last said.</div>' : D.lost && D.status && tab !== 'alerts' ? '<div class="banner err">No contact with the cluster: this is what it last said.</div>' : '');
  set('#view', !D.status && tab !== 'alerts' ? empty(D.lost ? 'No contact with the cluster' : 'Connecting…', D.lost ?? '') : VIEWS[tab]());
  const box = $('#filter');
  if (box && box.value !== filter && document.activeElement !== box) box.value = filter;
}

/** Draw what moves, every frame. */
function frame() {
  if (tab === 'lanes' && D.status) {
    const w = windowNow(), list = new Map(machines().map(m => [m.key, m]));
    const strip = $('canvas[data-strip]');
    if (strip) drawStrip(strip, w);
    for (const canvas of document.querySelectorAll('canvas[data-lanes]')) { const m = list.get(canvas.dataset.lanes); if (m) drawLanes(canvas, m, w); }
  }
  tooltip();
  requestAnimationFrame(frame);
}
let pointer = null, tipped = '';
function tooltip() {
  const canvas = pointer && document.elementFromPoint(pointer.clientX, pointer.clientY);
  const hit = canvas?.nodeName === 'CANVAS' ? hitAt(canvas, pointer.clientX, pointer.clientY) : null;
  L.hover = hit;
  L.pointer = canvas?.nodeName === 'CANVAS' ? {x: pointer.clientX - canvas.getBoundingClientRect().left} : null;
  if (canvas?.nodeName === 'CANVAS') canvas.style.cursor = hit?.bar || hit?.strip ? 'pointer' : 'default';
  const lines = hit ? tipOf(hit, hit.at) : null;
  if (!lines) { tip.hidden = true; tipped = ''; return; }
  const html = `<b>${esc(lines[0])}</b>${lines.slice(1).map(l => typeof l === 'string' ? `<span>${esc(l)}</span>` : `<span class="why ${l.tone ?? ''}">${esc(l.why)}</span>`).join('')}`;
  if (html !== tipped) tip.innerHTML = tipped = html;
  tip.hidden = false;
  tip.style.left = Math.max(6, Math.min(pointer.clientX + 14, innerWidth - tip.offsetWidth - 6)) + 'px';
  tip.style.top = Math.max(6, pointer.clientY + 18 + tip.offsetHeight > innerHeight ? pointer.clientY - tip.offsetHeight - 10 : pointer.clientY + 18) + 'px';
}

function openTrouble(key) {
  logTrouble = key; logBuild = null;
  if (tab !== 'log') go('log'); else $('#view').scrollTop = 0;
}
function go(to) {
  tab = to;
  history.replaceState(null, '', '#' + tab);
  $('#view').scrollTop = 0;
}
addEventListener('click', e => {
  const canvas = e.target.closest('canvas');
  if (canvas) {
    const hit = hitAt(canvas, e.clientX, e.clientY), pressed = hit && pressLane(hit);
    if (pressed?.trouble) openTrouble(pressed.trouble);
    if (pressed) render();
    return;
  }
  const el = e.target.closest('[data-tab],[data-span],[data-pick],[data-panel],[data-trouble],[data-build],[data-zoom],[data-level],[data-close]');
  if (!el) return;
  const d = el.dataset;
  if (d.tab) go(d.tab);
  else if (d.span) choose(+d.span);
  else if (d.pick !== undefined) L.picked = L.picked === d.pick ? null : d.pick;
  else if (d.panel !== undefined) L.closed.has(d.panel) ? L.closed.delete(d.panel) : L.closed.add(d.panel);
  else if (d.level) { level = d.level; logBuild = logTrouble = null; }
  else if (d.close !== undefined) logBuild = logTrouble = null;
  else if (d.trouble !== undefined) openTrouble(d.trouble);
  else if (d.build !== undefined) { logBuild = d.build; logTrouble = null; if (tab !== 'log') go('log'); else $('#view').scrollTop = 0; }
  else if (d.zoom) {
    const [start, end] = d.zoom.split(',').map(Number), to = end || now(), span = Math.max(15, (to - start) * 1.08);
    // A running build is followed; one that ended is held still.
    choose(span, end ? to + (to - start) * .04 : null);
    go('lanes');
  }
  render();
});
addEventListener('input', e => { if (e.target.id === 'filter') { filter = e.target.value; render(); } });
// Ctrl and the wheel, which is also how a browser tells of a pinch on a
// trackpad, zoom the time of the lanes and not the page.
addEventListener('wheel', e => {
  if (!e.ctrlKey || tab !== 'lanes') return;
  e.preventDefault();
  const delta = e.deltaY * (e.deltaMode === 1 ? 33 : e.deltaMode === 2 ? 800 : 1);
  // A pinch comes in small steps, a wheel in large ones.
  zoomAt(Math.exp(delta * (Math.abs(delta) < 50 ? .01 : .0025)), e.target.closest('canvas') ?? $('canvas[data-strip]'), e.clientX);
  render();
}, {passive: false});
addEventListener('pointerdown', () => down = true);
addEventListener('pointerup', () => setTimeout(() => down = false));
addEventListener('pointercancel', () => down = false);
addEventListener('pointermove', e => pointer = e);
document.documentElement.addEventListener('pointerleave', () => pointer = null);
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
requestAnimationFrame(frame);
