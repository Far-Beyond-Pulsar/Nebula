# Making the editor's Nebula window match this page

This lists what differs between the editor's Nebula window and the page `nebula-web` serves, so that the window can be
changed to match. The window is `ui_nebula` (`crates/editor/ui_nebula`) on Pulsar-Native branch
`claude/project-thread-vtjk2s` at `6c33041f`. The page is `web/` beside this file.

**The two stay the same:** a change to how the page looks is written here in the same commit.

The pictures in `ui-spec/` show the page with made-up data. Since `18da67c`, busy cores end in orange instead of red,
compiles answered from the cache have their own panel, and Statistics no longer counts them as lane work.

## Rules

- Sizes are CSS pixels at the default 14 px font. The editor's text sizes are the same numbers: `text_xs` 10.5,
  `text_sm` 12.25, `text_base` 14, `text_lg` 15.75. One spacing step (`p_1`) is 3.5 px.
- Where a size is within 2 px of a step or a `ui_common::chrome` piece, use the step or the piece. `chrome::toolbar`,
  `header` and `status_bar` already have the page's bar heights (40, 32 and 24).
- Four texts on the page have no token: tile figures (22 px), the strip's lane count (18 px), log level words (9.5 px)
  and the strip's note (11 px). Use `text_lg` for the first two and `text_xs` for the others, or ask the person before
  adding a size to `tokens.rs`.
- Run `cargo repo-check design` afterwards.

## Colors

| Use | Page | In the editor |
| --- | --- | --- |
| Background | `#0a0a0a` | `theme.background` |
| Text | `#fafafa` | `theme.foreground` |
| Quiet text | `#a1a1a1` | `mix(theme.muted_foreground, theme.foreground, 0.34)` (today `muted_foreground`, `#737373`) |
| Axis labels | `#8a8a8a` | `Palette::muted` |
| Lines and borders | `#262626` | `theme.border` |
| Tiles, panel heads, tab strip | `#171717` | `theme.secondary` |
| Hover and selected | `#262626` | `theme.list_hover` |
| Ready, done, leads | `#22c55e` | `theme.green` (today `theme.success`, `#14532d`, hard to read as text) |
| Failed, lost, red bars | `#ef4444` | `theme.red` |
| Warnings, run again | `#eab308` | `theme.yellow` |
| "Running" | `#38bdf8` | `theme.cyan` is nearest |
| Meters, and when nearly full | `#3b82f6`, `#eab308` | `theme.blue`, `theme.yellow` |
| Builds | `#3987e5 #199e70 #9085e9 #d55181 #c98500 #2aa7b8` | `style::SERIES` (same) |
| Core heat, idle to full | `#1f28de #67e8f0 #70e650 #f0e45a #f97316` | `style::HEAT`: change the last stop from `#e0392b` (`view/timeline.rs` uses it too) |
| From cache | `#8b5cf6` | new |
| Fetching inputs | `#848484` | `mix(background, foreground, 0.5)` (same) |
| This machine in charts | `#c98500` | `SERIES[4]` |
| Charts | line `#5aa2f2`, area `#3987e5` at 20% | new |

## Frame (`toolbar`, `status_bar`, `render`)

**Title bar** (40 px, new: today the toolbar holds the tabs):

- The back button (the editor's own), "Build cluster" (14 px semibold), a divider, and a health pill (`#171717`, border,
  fully rounded, 1 by 10 px padding): "Healthy" (green CircleCheck), "2 warnings" (amber TriangleAlert), "2 errors"
  (red CircleX), "No contact with the cluster" (red CircleX) or "Connecting" (blue Info). The numbers count alerts.
- On the right: "17" (15.75 px mono) "of 32 lanes busy" (quiet), a 120 by 6 px gauge filled with a gradient `#3987e5`
  to `#67c8f0` that eases over 0.45 s, and an 8 px dot: `#525252`, or green with a ring that grows and fades every 1.4 s
  while anything runs. Only agents that are alive count.

**Tab strip** (32 px, `#171717`, bottom border): each tab has a 14 px icon, 6 px gap, the word, 14 px side padding and a
border on its right; quiet text, the chosen one on `#0a0a0a` in medium. Build lanes shows the number running in a grey
badge (10.5 px mono, `#262626`, 8 px radius); Alerts shows its count in the red badge the editor already has.

**Banner**: as today.

**Status bar** (quiet, 14 px gaps): "Cluster" (or "Cell x", or "Root of the cells"), "Leader x", "Term 2",
"Plugin set 3", and on the right "as of 00:31:24". Agents, lanes and "Queued" leave the bar (title bar, Overview and
Statistics have them). Keep "Cache N% hits in this editor's builds" after the plugin set.

## Build lanes

Pictures: [lanes](ui-spec/lanes.png), [a tooltip](ui-spec/lanes-tip.png).

### Above the lanes (does not scroll)

1. **Window row**: "Window"; 30 s, 2 min, 5 min, 10 min, 30 min (opens on 30; one is selected only while the lanes
   follow the builds with that span); a divider; "Core idle", five 10 px squares of the heat stops (3 px radius), "full".
   Zoomed, on the right: "Zoomed in, ending -3 min 31 s" and an outlined button "Follow the builds" (same span, ending
   now). Today it says "Idle … Full" and "Choose a window to follow the builds again."
2. **Legend row** (quiet, wraps): a button per build in view (9 px swatch and name, selected when picked); "Outlined:
   running"; "Grey: fetching inputs"; "Pale: short jobs together, click to zoom in"; "From cache" with a purple swatch,
   when there are any; "Amber: failed or given up, then run again" in amber; "Red: failed" in red; on the right "Ctrl +
   scroll or pinch zooms the time". A build has one color and no colors or words per stage: `color_builds` keys on the
   build alone, and colors go in order of first appearance.
3. **Picked build**: as today. The page has no "N of M jobs ended" there; the editor knows it and may keep it.
4. **Strip** (new; 64 px, `#0d0d0d`, bottom border, 13 px side padding so its time lines up with the panels):
   - In the 72 px gutter, the jobs running now (18 px mono medium, baseline 32) over "of 32" (10.5 px `#8a8a8a`,
     baseline 48).
   - Over the same window as the lanes: lanes busy on the cluster as an area (line `#5aa2f2` 1.5 px, fill `#3987e5` from
     50% at the top to 8%), and compiles on this machine as another (line `#c98500`, fill 18%). One bin per 3 px, at
     least 20, on whole multiples of the bin so the shape does not shimmer. 0 is at y = 58 and the number of lanes at
     y = 8, marked by a dotted line (2 on, 4 off, white 18%).
   - The grid, build starts and pointer line of the lanes (below).
   - If nothing was seen for more than 260 px at the left: "no compiles seen before 00:24:27" (`#6b6b6b`) there.
   - A click shows a sixth of the span (at least 15 s) around that moment. Tooltip: "00:27:10 · -40 s", "18 lanes busy
     on the cluster", "4 compiles on this machine", "Click to zoom in."

### Machine panels (scroll)

Order: "This machine", "From cache", then the agents, grouped as `model::together` does, names sorted with numbers in
order. Each panel has 12 px around it, a border and 6 px radius. Its head (32 px, `#171717`, a click folds the panel):
"▾" or "▸" (quiet), the name (12.25 px semibold), a note on the right (10.5 px mono quiet) and for a machine its state.

- This machine: "compiles kept here, shown when they end". The editor knows its own running jobs, so it keeps "R/S lanes
  busy" and its state too.
- From cache: "14 compiles the cluster had done before".
- A machine: "19/32 lanes busy · 1 GPU lane · CPU 53% · RAM 31.1 GB / 64.0 GB · net ↓ 40 MB/s" (CPU is the mean of the
  cores, when told). CPU, RAM and net are new.

Lane rows are 28 px (`h_8` is that already), then a 22 px time axis. A `uniform_list` cannot have 32 px heads and 22 px
axes, so use a list whose rows have their own heights, or draw a panel as one element. Opening only the first 16
machines (`OPENED`) may stay.

Odd lanes are tinted `rgba(56,189,248,.055)` across the row (today `mix(background, info, 0.16)`).

**Number square**: 40 by 24 px at x = 16, 4 px radius, 10.5 px mono medium (today 35 by 21, `rounded_sm`, bordered). With
a load: its heat color, black or white digits, and a change eases in (8% of the way each frame). Without: `#262626` with
a `#333333` border. Tooltips as today. On This machine and From cache the page has no loads, and says "Lanes here are
laid out by overlap. Which core ran a compile is not reported." and "The cluster had done these compiles before, so no
agent ran them. Lanes here are laid out by overlap." The editor's own This machine lanes keep their loads.

**Lane names** go by the number on the square: "windows-1 · CPU lane 03" (not today's per-agent "CPU lane 4"), "GPU
lane" or "GPU lane 1". The page's This machine rows say only "This machine".

**Bars** (`track`):

- 24 px high, 2 px above and below, 3 px radius (today square), a 1 px white 14% line along the top. A bar over 4 px wide
  is drawn 1 px short so neighbours stay apart (today a right border); none is under 1.5 px.
- Fill: red if failed; amber if given up and run again, or failed there and then compiled here; purple from cache; else
  the build's color. Fetching inputs: `#848484` from the start to when the work began (as today).
- A shared bar (same rule as `model::bars`, 56 and 24 px): `mix(#0a0a0a, its longest job's color, 0.46)` (today 0.45 from
  the background), with 4 px marks along the foot, one per job in its own color, 1 px apart where there is room.
- On This machine, a compile that came here after failing on the cluster has a 4 px amber strip at its left.
- Running: a 1 px `#fafafa` outline, white 10% stripes (5 px wide, every 12 px) moving right at 22 px/s, and a bright
  leading edge (to white 32% over the last 26 px, or a third of the bar). No motion when the system asks for less.
- Pointed at: 14% toward white, outlined, with a hand pointer (on every bar).
- A job that just ended flashes white (60%, fading over 0.7 s).
- With a build picked, other bars are at 15% (as today).
- Label: 10.5 px mono, 4 px in from the bar's left or the plot's, shown when 24 px are left (today 32), cut with "…".
  Black or white by the fill, or by the grey where that covers more than half. Shared bars: names, longest first, then
  "+3" for the rest, 2 px higher.

**Axis and backdrop** (today five labels spread over the window, and no grid):

- Ticks at round times before now: the smallest of 1, 2, 5, 10, 15, 30 s, 1, 2, 5, 10, 15, 30 min, 1 and 2 h that leaves
  150 px between them. Labels "now", "-30 s", "-1 min 30 s" (10.5 px mono `#8a8a8a`, on `#0a0a0a`), aligned inward near
  the ends.
- Behind the bars a white 6% line at each tick, a dashed line (3 on, 3 off, `rgba(250,250,250,.28)`) where each build
  began, and over lanes and strip a 1 px `rgba(250,250,250,.16)` line at the pointer.

A **build** on the page is a session: jobs, compiles kept here and cache answers by start, and a gap of over 60 s starts
a new one.

### Zoom, clicks and tooltips

- Ctrl + wheel, or a pinch, zooms the time around the moment under the pointer, at once: factor `exp(Δ × k)`, Δ in px (a
  line counts 33, a page 800), k = 0.01 when |Δ| < 50 and 0.0025 otherwise; 5 s to 6 h. When the zoomed window would
  end within 2% of its length from now, the lanes follow the builds again. A plain wheel scrolls. The editor handles no
  wheel on the lanes today.
- A window chosen by a button or a click glides in over 0.28 s (ease-out cubic, the length by ratio).
- A shared bar: its time and 10% each side, at least 5 s (as today).
- A failed, given-up or rebuilt-here bar: its record opens on Log. Any other bar: picks its build, and again unpicks
  (today single bars do nothing).
- Tooltips follow the pointer (14 right and 18 below, above when there is no room): `#0a0a0a`, border, 6 px radius,
  shadow, at most 560 px, the first line 12.25 px semibold and the rest quiet.
  - One job: title; "Build: x" when it differs; place; "9.3 s, 0.5 s of it fetching inputs" (and " so far" while it
    runs); "Started 00:27:16"; from cache: "No agent ran it: the cluster had done this compile before." with "2.1 s,
    started 00:27:16" or "Answered at 00:27:20"; "Kept on this machine: why"; for trouble, the verdict (red if failed,
    else amber), the reason (mono, at most 700 characters) and "Click for everything about it." Keep the step the editor
    knows.
  - Shared: "12 jobs on place", the 12 longest as "name · 6.5 s", each followed by " · failed", " · failed, then compiled
    here", " · given up, run again" or " · failed, sent again" where so, "and 4 more", "Click to zoom in."

### Numbers

The cluster view writes numbers as the page does, not with `view::time` (which recorded sessions keep): "6.5 s", "25 s",
"2 min 45 s", "2 h 29 min"; "512 MB", "29.3 GB" (a TB from 1024 GB); times of day "00:27:16"; counts without separators.

## What the page knows and the editor does not ask yet

This is `cluster/watch.rs` and `pulsar_nebula/src/cluster/monitor.rs`. Nebula at `5eec844`, which the branch pins, has
all of it. The page's code is `src/collect.rs` and `web/data.js`.

1. **Why a run failed.** For each lane run that ends with `succeeded == Some(false)`, read its build's events for that
   job (`Monitor::events`): the run that began at its `start_ns` is the one. Keep the last 40 log lines and the text of
   `Finished(Failed)`. A line starting "giving the job up: " means "The agent gave it up: …". With no reason, say which
   case it is (the five messages in `collect.rs`). Ask at once: a cluster keeps only its latest 128 finished builds.
2. **Given up, or sent again, is not failed.** When the same job has a later run, its earlier failed runs are amber:
   "given up and run again". A note with code `retried` means that `nebula-rustc` sent a compile again after a try had
   failed, and the cluster then compiled it. Its last line, "Failed builds: <id> <id>", names the builds of those tries:
   every run of them is amber, never red, whatever the note's times. The text before that line is why the first try
   failed. A run that failed in a build no such note names stays red unless another rule makes it amber.
3. **What `nebula-rustc` said** (why a compile stayed here, its exit code, whether it was then built here):
   `Client::notes(after)`, for which `Monitor` needs a `notes` method. Use a connection of its own and ask less often
   (2 s to 60 s) when it fails, because an older cluster closes it. A note with code `failed-there`, `compile-error` or
   `cluster` claims the runs of its crate within its times (5 s to spare; the shortest such note wins). Placed `pc` with
   exit 0 it is amber ("then compiled on this machine"), otherwise red. See `judge`, `verdict`, `REASONS` and `readable`
   (older notes carry rustc's JSON) in `data.js`.
4. **Compiles kept on this machine** that `nebula-rustc` told of (notes placed `pc`) belong under This machine, laid out
   in lanes by overlap, beside the editor's own jobs.
5. **Cache answers.** For a finished "rustc …" build with no lane run, ask `Monitor::build`; when every job is done with
   `Outcome::Cached` it goes under From cache, at its note's times (placed `cluster`, no machine, empty code, same crate,
   ending within 10 s) or else when it was first seen.
6. **History.** The page keeps up to 20 000 runs and builds while it runs. Zooming out to 6 h needs more than the
   editor's 30 minutes (`HISTORY_NS`).

## Overview (`overview`) — [picture](ui-spec/overview.png)

One column with 12 px padding and gaps, at most 1800 px wide, in place of the agent list and the side panel. A "panel"
here and below is a bordered box (6 px radius) with a 32 px `#171717` head: a title (12.25 px semibold) and a quiet note
on the right.

**Six tiles**, at least 160 px each (`#171717`, border, 6 px radius, 8 by 12 px; label and note 10.5 px quiet, figure
22 px mono medium). While anything runs, the first has a 2 px blue light sweeping along its foot every 2 s.

| Label | Figure | Note |
| --- | --- | --- |
| Lanes busy | "17/32" ("/32" 14 px quiet) | "1 of 1 agents alive" |
| Compiles done | cluster and cache compiles of the latest build | "14 of them from the cache", "on the cluster since 00:24:27" or "none seen yet" |
| Per minute | cluster jobs ended in the last 60 s | "finished in the last 60 s" |
| Kept on this machine | those of the latest build, or "not known" (14 px italic quiet) | "in this build", or that `nebula-rustc` told nothing |
| Failed | failed compiles; red, in a red border, when any | "1 more failed on the cluster, then compiled here · 2 failed or given up, then run again" (amber), or "compiles" |
| Build time | the latest build's, or "–" | "and counting", "ended 00:31:02" or "no build yet" |

**Compiling now** (note "17 on the cluster"): the running compiles, oldest first, in columns at least 190 px wide, 6 px
apart. Each has a 3 px left edge in its build's color, 4 px radius, a wash of that color (16%, gone by 70%), the name
(mono, cut with "…") and the time so far (quiet). A new one slides in over 0.25 s. None: "Nothing is compiling on the
cluster right now."

**Builds** (note "click a row to see it in the lanes"): columns Build, State, Lanes busy over its time, Compiles,
Machines, Time.

- First the builds that are not single `rustc` compiles, newest first, 20 at most: swatch and label; Failed, Running or
  Done; an 8 px progress bar (`#262626`, done in the build's color, failed red); "done/jobs"; chips "windows-1 ×891";
  duration. A click shows its output on Log.
- Then the last 8 sessions of Rust compiles: "Rust compiles" over "from 00:24:27"; Running, "Between compiles" (the
  latest, ended under 60 s ago), Failed or Done; a 26 px line of lanes busy over it; the count, with "17 running"; chips;
  duration. A click shows it on the lanes (1.08 of its length, at least 15 s).
- None: "No build yet", "Builds sent to this cluster are listed here."

**Node health**: a card per machine group (at least 330 px wide, 12 px apart): icon, name and state; "windows · x86_64 ·
32 lanes · 17 building"; a CPU meter with the mean, and under it a 12 px square per core in its heat color (at most 32 in
a row, tooltip "Core 3: 55% busy"); a GPU meter per card ("not known" when untold); RAM "29.3 GB / 64.0 GB" (amber over
90%); Disk "681.7 GB free" (amber under 10% free); then "net ↓ 36 MB/s ↑ 23 MB/s" and "disk r 49 MB/s w 81 MB/s". A lost
machine is at 55%. Where the cluster has cells, keep the editor's list of them instead (the page does not open cells).

**Coordinators** (note "term 2"): a server icon, the address (mono), and "Leads", "Follows" or "Dead".

## Statistics (`statistics`) — [picture](ui-spec/statistics.png)

All of it is about the latest build, in place of the six figures and "Use by platform". Compiles from the cache and
compiles kept here took no lane. None yet: "Nothing to count yet", "The figures of a build appear here while it runs."

- Tiles: "Lane use" "65%" ("of 32 lanes over 7 min 24 s"); "Work done" ("of compiling, lane by lane"); "Fetching inputs"
  ("4% of the time on lanes"); "Jobs waiting" ("for a free lane now").
- "Lanes busy over time" (note "the build from 00:24:27"): a 180 px area chart (240 samples), labels 32, 16 and 0 with
  lines, the start and end times under it.
- "Where lane time went": an 18 px stacked bar of Compiling `#3987e5`, Fetching inputs `#848484` and Idle `#303030`,
  with "Compiling 63%" and so on under it.
- Side by side, one under the other below 900 px: "Lane use by machine" (name, 10 px bar, percent) and "Why compiles
  stayed on this machine" (note "104 of 1009"; reason, `#c98500` bar, count, an example on hover). Without notes, say
  that `nebula-rustc` told nothing; with none kept, "Every compile of this build went to the cluster."
- "Slowest compiles" (note "the ones worth splitting up"): the 12 longest agents or this machine compiled: Crate (with
  "running"), Machine, Fetching, Time, and a bar against the longest (red failed, amber run again, `#c98500` here,
  `#3987e5` otherwise).

## Plugins (`plugins`)

Tiles "Plugin set", "Plugins" and "Signatures" ("Required" or "Not required"). Panel "Plugins": a table of Plugin,
Version, Builders (chips), Host and Agents with it ("1 of 1"); none: "The set is empty", "Add one with nebula plugins
add." Panel "Agent sync": Agent, Set, State (the sync error in red, "Synced" or "Syncing") and Refused (chips "id
version" with the reason on hover, or "none"), in place of "Left out". Panel "Build check": the editor's own check, as
now (the page has no builders and says so).

## Alerts (`model::alerts`, `alerts_page`) — [picture](ui-spec/alerts.png)

The same list of `chrome::finding`, with 12 px around and between them (today they touch). For failures, these replace
"label: 2 of 5 jobs failed.":

- "rodio failed on windows-1: error[E0463]: mismatched types", one per failed compile, up to 100, with the first line of
  the reason.
- "1 compile failed on the cluster and was then compiled on this machine. The Log says why." and "2 jobs were run again
  after failing or being given up. The Log says why." (warnings).
- A failed build whose runs are not in the history, and that was not sent again: "label: 1 of 2 jobs failed. Why is no
  longer known: the run is not in the lane history."

Keep the editor's alerts for cells and for a missing platform. The tones of `chrome::finding` are darker than the page's;
changing them changes every panel, so ask first.

## Log (`log`) — [picture](ui-spec/log.png)

A list of what happened, with a build's output as one part of it.

- Head, which stays: "All", "Failed", "Run again", "Kept here", "Running"; a divider; a 280 px field "Filter by crate or
  machine".
- Rows newest first, 600 at most, columns 70, 42, 130 px and the rest, every other one `#171717` at 80%: time; the level
  in 9.5 px capitals (failed red, redone and again amber, info blue, done green, here `#c98500`); source (a machine,
  "cache", "this machine", "cluster", which a compile sent again with no run kept has); text (red when failed, amber for
  warnings).
  - "name started on CPU lane 03"; "name compiled in 6.5 s"; "name came from the cache"; "name in 2.1 s. Too small to be
    worth sending: why" (for a build script's probe, ", where failing is an answer"); for trouble, "name: verdict first
    line of the reason"; "Agent x joined.", "Agent x is no longer listed.", "127.0.0.1:7441 leads now (term 3)."
  - A click on trouble opens its record; on a done or cached row, that build's output.
- **Record** (a panel, red border if failed, else amber; the crate's name; "Close"): "What happened" (the verdict); "Exit
  code" ("1, from rustc on the agent" or "None reported: rustc gave no code for it"); "Compiled on this machine" ("Yes,
  done 41 s after the first try (exit 0)", "No" or "Not told yet"); "What nebula-rustc said" (its text, and for a compile
  error "nebula-rustc keeps the errors, cut short, not all the compiler wrote."); then each run, "Run 1 of 3: windows-1 ·
  CPU lane 02 · 6.5 s from 00:28:40", with its reason and its lines ("No lines of this run are kept."). A given-up job
  has only what happened and its runs. A compile sent again says "A try of it failed on the cluster and was sent again.
  It compiled after that." (or "2 tries of it failed on the cluster and were sent again. …"), then "What nebula-rustc
  said" and its runs.
- **Output** ("Output of x"): "Reading…"; the lines (200 px job title, text); "Its jobs wrote no lines."; or "The output
  cannot be read" and "The cluster no longer remembers this build (it keeps the latest 128 finished ones), so what it
  wrote is gone."

## Keep, though the page has none

The way back to recorded sessions; the lanes-only view a session embeds (with the same lanes); cells; the build check;
this machine's own lanes and core loads; step names; the note about running jobs whose lane is not known.

## Where it goes

| What | Files in `ui_nebula/src` |
| --- | --- |
| Frame, tabs, strip, lanes, tooltips | `cluster/render.rs` (worth splitting up) |
| Lane names, rows, alerts | `cluster/model.rs` |
| One color per build, zoom, filter, open record, folded panels | `cluster/mod.rs` |
| Events, notes, cache answers, history | `cluster/watch.rs` and `pulsar_nebula`'s `cluster/monitor.rs` |
| Heat and cache colors | `view/style.rs` |
