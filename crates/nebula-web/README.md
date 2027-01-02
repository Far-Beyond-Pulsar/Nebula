# nebula-web

The editor's cluster panel as a page in a browser, for watching a build from outside the editor. It only reads the
cluster.

Every coordinator can serve it itself, beside its other work:

```sh
nebula-coordinator ... --web 127.0.0.1:7480
```

Open any coordinator's page to see the same cluster. When one coordinator stops, the others go on. The page reads with
`NEBULA_SUBMIT_KEY`, which the coordinator must have and which no browser is sent.

It also runs on its own:

```sh
cargo run --release -p nebula-web -- --env-file path/to/cluster.env
```

Open <http://127.0.0.1:7480/>.

| Option | What |
|---|---|
| `--coordinators` | Their addresses (`NEBULA_COORDINATORS`); by default `127.0.0.1:7440` to `7442` |
| `--env-file` | A file with a `NEBULA_SUBMIT_KEY=` line, and perhaps a `NEBULA_VIEW_KEY=` one |
| `--report` | The file `nebula-rustc` writes (`NEBULA_RUSTC_REPORT`). It is only needed for a cluster that keeps no compile notes |
| `--bind` | The address to listen on, by default 127.0.0.1 |
| `--port` | The port, by default 7480 |

[UI-SPEC.md](UI-SPEC.md) says how the page looks, for the editor's Nebula window to match. A change to the look is
written there in the same commit.

## Who may see it

A browser on the same machine that asks for `127.0.0.1` or `localhost` is let in. Any other needs the view key,
`NEBULA_VIEW_KEY`, which the page asks for, and without a view key it is refused. The view key reads the page and
nothing more, and the page answers `GET` only.

A coordinator in a container sees a browser on the host arrive from outside. `--web-published-locally`
(`NEBULA_WEB_PUBLISHED_LOCALLY=1`) lets such a browser in without the view key. Use it only when the port is published
on the host's 127.0.0.1, and remember that anything else that can reach the port, such as another container on the
same network, is let in too.

## What it shows

Build lanes opens on 30 minutes. Ctrl with the scroll wheel, or a pinch on a trackpad, zooms the time around the
pointer. Click the graph above the lanes to zoom to that time, a pale bar to zoom to its jobs, any other bar to point
its build out, and a build under Overview to see it in the lanes.

A red bar is a compile that failed. An amber one was run again and is no failure: its agent gave the job up, or it
failed and `nebula-rustc` sent it to the cluster again, which compiled it, or it failed on an agent and was then
compiled on this machine. Click either for the reason, what `nebula-rustc` said, and what is missing when there is
none. A cluster forgets finished builds, so the program asks why as soon as a run fails.

The lanes come from the cluster's lane history, so a page opened during a build shows what ran before. Compiles that
stayed on the machine cargo runs on come from the notes `nebula-rustc` sends the cluster. The program keeps up to
20,000 runs and 5,000 compiles, and writes nothing to disk. It needs a cluster of the same protocol (6); a cluster
whose compile notes are older than this program's shows everything but them. Numbered agents with the same hardware
(`windows-1`, `windows-2`) are shown as one machine. What the cluster does not report is said to be missing on the
page.
