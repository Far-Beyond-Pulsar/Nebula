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

The program keeps what it has seen since it started (a cluster forgets finished builds), up to 20,000 jobs, and
writes nothing to disk. Numbered agents with the same hardware (`windows-1`, `windows-2`) are shown as one machine.
What the cluster does not report is said to be missing on the page.
