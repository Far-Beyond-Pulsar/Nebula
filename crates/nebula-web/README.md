# nebula-web

The editor's cluster panel as a page in a browser, for watching a build from outside the editor. It only reads the
cluster.

```sh
cargo run --release -p nebula-web -- --env-file path/to/cluster.env
```

Open <http://127.0.0.1:7480/>. It listens on 127.0.0.1 only and answers `GET` only. The submit key is read from
`--env-file` or `NEBULA_SUBMIT_KEY` and is never sent to the browser.

| Option | What |
|---|---|
| `--coordinators` | Their addresses (`NEBULA_COORDINATORS`); by default `127.0.0.1:7440` to `7442` |
| `--env-file` | A file with a `NEBULA_SUBMIT_KEY=` line |
| `--report` | The file `nebula-rustc` writes (`NEBULA_RUSTC_REPORT`), to show the compiles that stayed on this machine |
| `--port` | The port, by default 7480 |

Build lanes opens on 30 minutes. Click the graph above the lanes to zoom to that time, a pale bar to zoom to its
jobs, any other bar to point its build out, and a build under Overview to see it in the lanes.

The lanes come from the cluster's lane history, so a page opened during a build shows what ran before. The program
keeps up to 20,000 of those runs, and writes nothing to disk. It needs a cluster of the same protocol (6). Numbered agents with the same hardware (`windows-1`, `windows-2`) are shown as one machine.
What the cluster does not report is said to be missing on the page.
