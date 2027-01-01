# The shared compile cache

sccache, used as a cache only (never its distributed mode), stores its entries
in a Garnet cluster of three primaries and three replicas. Nebula does the
distributing, and `nebula-rustc` sits in front of sccache. Each build machine
runs `nebula-cache-proxy`, and sccache talks to that and not to the cluster:

```
cargo → nebula-rustc → sccache → nebula-cache-proxy (this machine) → Garnet
```

| File | What it is |
|---|---|
| `compose.yaml` | the six nodes, on the host's network, ports 7000 to 7005 |
| `garnet.conf` | what every node runs with |
| `form-cluster.sh` | joins the nodes, gives out the slots, attaches the replicas |
| `Dockerfile.nuget`, `build-image.sh` | a Garnet image from Microsoft's NuGet package |
| `nebula-cache-watch` | promotes a replica when a primary dies (a binary of `crates/nebula-rustc`) |
| `nebula-cache-proxy` | what each machine's sccache talks to (a binary of `crates/nebula-rustc`) |

## Running it

```sh
export NEBULA_CACHE_PASSWORD=...     # required: who can write the cache can run code in every build
export NEBULA_CACHE_IP=10.0.0.5      # the address build machines reach; default 127.0.0.1
docker compose -p nebula-cache up -d
./form-cluster.sh                    # once; running it again changes nothing

NEBULA_CACHE_NODES=$NEBULA_CACHE_IP:7000,$NEBULA_CACHE_IP:7001,$NEBULA_CACHE_IP:7002 \
    cargo run -p nebula-rustc --bin nebula-cache-watch
```

Run one watcher for the cluster, not several. Keep it running under whatever
restarts your services: without it the slots of a dead primary stay without a
cache.

`NEBULA_CACHE_MEMORY` (default `256m`) is what each node caches, so three
primaries hold about 768 MB. `NEBULA_CACHE_CONTAINER_MEMORY` (default `2g`) is
the limit of each container and has to be far higher than that.

All six nodes are on one machine, which survives a node dying and not the
machine. To spread them, run `node0` to `node5` on separate hosts with each
host's own `NEBULA_CACHE_IP` (`docker compose up -d node0 node3`, say), and
change the addresses `form-cluster.sh` uses, which assumes one. Put no
replica on the host of its primary. This has not been tried here.

Nothing is encrypted: the password and the entries cross the network in the
clear. Keep the ports on a private network.

## Pointing a build at it

Put `nebula-cache-proxy` in the same folder as `nebula-rustc`, and set:

```sh
export NEBULA_CACHE_NODES=10.0.0.5:7000,10.0.0.5:7001,10.0.0.5:7002
export NEBULA_CACHE_PASSWORD=...     # the cluster's
export SCCACHE_REDIS_ENDPOINT=tcp://127.0.0.1:6390    # the proxy
export SCCACHE_REDIS_PASSWORD=$NEBULA_CACHE_PASSWORD
unset SCCACHE_REDIS_CLUSTER_ENDPOINTS   # never point sccache at the cluster itself
export CARGO_INCREMENTAL=0           # sccache does not cache incremental compiles

export RUSTC_WRAPPER=nebula-rustc
export NEBULA_RUSTC_CACHE=sccache    # compiles that stay here go through sccache
export NEBULA_COORDINATORS=...  NEBULA_SUBMIT_KEY=...
cargo build
```

A machine whose sccache server was started with other settings needs one
`sccache --stop-server` when it changes to these.

### The proxy

`nebula-rustc` starts the proxy when a compile finds none listening, and while a
compile runs through sccache it looks every 500 ms and starts it again if it has
died. If none can be started, the compile runs without the cache. The proxy
stays running, with the settings of whoever started it, so stop it after
changing them.

- **On Windows `nebula-rustc` does not start it**, because the proxy would hold
  cargo's pipes open and cargo would not end. Run it as a service; without one,
  compiles run uncached.
- To use sccache without `nebula-rustc`, run the proxy as a service too.
  A sccache server cannot start while its proxy is not there.
- It listens on the loopback and asks for the cluster's password, since whoever
  can write the cache can run code in every build.

| Variable | Default | |
|---|---|---|
| `NEBULA_CACHE_NODES` | none | nodes of the cluster; any of them will do. Without it `nebula-rustc` starts no proxy |
| `NEBULA_CACHE_PASSWORD` | none | required |
| `NEBULA_CACHE_PROXY` | `127.0.0.1:6390` | where the proxy listens |
| `NEBULA_CACHE_READ_MS` | 2000 | how long a read waits for the cluster to get well before it is a miss |
| `NEBULA_CACHE_WRITE_MS` | 3000 | how long a write waits before it is dropped. The compile waits for its write |

The proxy answers every command whatever state the cluster is in. A read it
cannot serve is a miss and a write it cannot make is dropped, and once a node
has failed for longer than those times, commands for it are answered at once
until the proxy's own checks, five a second, find it well. So a dead cache means
compiling without one. `redis-cli -p 6390 -a ... INFO` counts the reads, the
writes and those given up.

### Which wraps which

**`nebula-rustc` wraps sccache.** It is `RUSTC_WRAPPER`, and with
`NEBULA_RUSTC_CACHE=sccache` every compile it does itself runs as
`sccache rustc ...`.

The other order would be better if it worked, since sccache would answer from
the cache before anything was sent. It does not. With
`RUSTC_WRAPPER=sccache` and `RUSTC` set to a link named `rustc` that points at
`nebula-rustc`, sccache asks it for `--print=sysroot` and then runs
`<sysroot>/bin/rustc` itself on a miss. In the test, 48 misses reached the
wrapper zero times.

So a compile that is sent to the cluster neither reads nor fills the sccache
cache. sccache holds what is compiled here: the crates under
`NEBULA_RUSTC_MIN_SOURCE_KB` and anything compiled here because the cluster
could not help. Reusing the results of large crates is left to the cluster's own
result cache.

## What was measured

On one Linux machine with 4 cores, rustc 1.100.1, sccache 0.16.0 and Garnet
2.2.14, all over the loopback. The project was 48 independent libraries of 100
small functions each, so it measures hits and misses and not what a real
build saves.

`ghcr.io/microsoft/garnet` could not be pulled where this was tested, so the
image was built from the NuGet package (`./build-image.sh`, then
`GARNET_IMAGE=nebula-garnet:2.2.14`). **The official image has not been run with
this compose file.** It is expected to take the same arguments.

sccache came from its PyPI package:

```sh
pip download sccache==0.16.0 --no-deps --only-binary=:all: -d wheel
python3 -I -m zipfile -e wheel/sccache-*.whl unpacked
# the binary is unpacked/sccache-0.16.0.data/scripts/sccache
```

Each round was:

```sh
cargo clean -q
sccache --zero-stats
cargo build -q
sccache --show-stats
```

with `RUSTC_WRAPPER=sccache` (for the runs with the proxy, `nebula-rustc` with
`NEBULA_RUSTC_CACHE=sccache`), the variables for Redis and
`CARGO_INCREMENTAL=0`. A primary was killed with
`docker compose -p nebula-cache kill node1` and brought back with `... start node1`.

### Why sccache does not talk to the cluster itself

sccache 0.16.0 follows Garnet's slots while nothing changes, and does not
recover cleanly from a failover. This was read from the source of sccache
0.16.0, opendal 0.55.0, redis 0.32.7 and bb8 0.9.0, and agrees with the server's
trace log:

- The Redis cluster client is built with **no response timeout** and its default
  of 16 retries, whose wait starts at 1.3 s and doubles up to 655 s.
- opendal keeps its connections in a bb8 pool, which gives up after **30 s**.
  Before handing one out it sends `PING`, which this client sends to every
  primary the connection knows of.
- A checkout that is given up leaves its connection in the pool as it was.
- sccache limits a read of the cache to 60 s and **a write not at all**, and the
  compile waits for its write.

In the log every slow read ends after 30.05 s with
`get connection from pool failed`. sccache has no setting for any of these
times or retries, so no configuration fixes it. No report of it was found in a
web search.

A round is a clean build of the 48 crates, alternating between builds that are
in the cache and builds that are not, with a primary killed during the load:

| sccache talks to | Longest round after the kill |
|---|---|
| the cluster (two runs) | 146 s and more than 150 s, then 30 s again later |
| the cluster, server restarted 4 s after the kill | 16 s |
| the proxy (seven runs) | 2.5 to 3.9 s, against 0.5 to 2 s before the kill |

Restarting the server also needs something on each machine to notice the
failover, and does nothing for a dead cache, where a server does not start.
Timing out in the wrapper would bound a compile and leave the server broken.

### Failures, with the proxy

Measured as above while another build was using the same machine, so the times
vary more than the ones further up.

| What was done | Longest round | Then |
|---|---|---|
| a primary killed | 2.5 to 3.9 s | in the last three runs, no miss in any cached round |
| a primary paused, so that it takes connections and says nothing | 7.1 to 8.2 s | normal |
| all six nodes killed for 20 s | 4.2 to 8.4 s, the round they died in | compiled uncached at about the usual speed; 48 hits of 48 again 5 to 9 s after they were started |
| the proxy killed during a build | 1.7 to 2.5 s | normal. 69 s before `nebula-rustc` watched the proxy during a compile |
| no node up when the build and the sccache server started | 4.3 s, then 1.1 s | 96 misses, no error |

No compile failed in any run, and no server was stopped or restarted in one.

The watcher promotes the replica 1.5 to 3.7 s after a kill, and a probe writing
to each primary every 100 ms saw the dead node's slots refuse writes for 2.0 s.
The node is made a replica again when it comes back. Replication is
asynchronous, so a write made just before a crash can be lost. In one run, a
failover to a replica that had been restarted earlier missed 21 of 96 cached
compiles; why was not found.

Without the watcher nothing promotes a replica: Garnet does not fail over by
itself
([replication](https://microsoft.github.io/garnet/docs/cluster/replication);
a [pull request](https://github.com/microsoft/garnet/pull/2291) says it "requires
an external coordinator"). The dead node's share of the cache is then misses.

### Size limit

1400 MiB of 2 MiB values were written to the cluster, about twice what it holds.
Every write succeeded, the newest were all still there, 42 of a hundred from the
middle and none of the oldest. A single 20 MiB value was stored and read back.
Afterwards each node used 0.8 to 1.2 GiB.

With a container limit of `1g`, the same test ran a node out of memory
(`System.OutOfMemoryException`), after which it dropped connections while still
answering `PING`. The watcher only pings, so it would not have noticed. Hence
the default of `2g` for a cache of `256m`. An idle node uses about 35 MiB.
Nothing is written to disk: the replication log goes to a null device.

## Checked with Nebula itself

One coordinator, one agent and a three-crate workspace (a library with a build
script, a library using it, and a program), with
`NEBULA_RUSTC_MIN_SOURCE_KB=0`: both libraries were compiled on the cluster for
`cargo build` and `cargo check`, the program linked against them and ran. A type
error came out as usual (after a second, local compile), a crate keeping
`env!("CARGO_MANIFEST_DIR")` was compiled here, and with no agent everything
was. The agent and the wrapper were on the same machine.

`deploy/cluster/run.sh --cache cache` runs the failover and a dead cache with
the proxy, one sccache server throughout. `crates/nebula-rustc/tests` runs the
proxy against stand-ins for the nodes that die, hang and fail over.

With no coordinator listening, and sccache behind the wrapper, the 48 crate
project took 1.3 s cold and 0.5 s warm, the same as without the wrapper.

## How `nebula-rustc` works

Set as `RUSTC_WRAPPER`, it compiles here: queries, build scripts, anything that
needs a linker (programs, tests, proc macros, `dylib`, `cdylib`, `staticlib`),
incremental compiles, native libraries (`-l`), `-Z`, `target-cpu=native`,
profile files, unknown arguments, and crates with little source. The rest goes
to the cluster, and comes back here if anything goes wrong, including a compile
that fails.

| Variable | Default | |
|---|---|---|
| `NEBULA_COORDINATORS` | none | addresses, separated by commas; without it nothing is sent |
| `NEBULA_SUBMIT_KEY` | none | |
| `NEBULA_RUSTC_MIN_SOURCE_KB` | 64 | crates with less Rust than this stay. A guess, not measured |
| `NEBULA_RUSTC_MAX_INPUT_MB` | 512 | compiles that read more than this stay |
| `NEBULA_RUSTC_QUEUE_MS` | 10000 | wait for an agent to take the job |
| `NEBULA_RUSTC_TIMEOUT_MS` | 600000 | wait for it then to finish |
| `NEBULA_RUSTC_CACHE` | none | program that local compiles run through |
| `NEBULA_RUSTC_LOG` | none | file saying where each compile ran, and why |

**What is sent.** A first pass of rustc that stops at dep-info
(`-Zbinary-dep-depinfo`, allowed on a stable compiler by `RUSTC_BOOTSTRAP=1`)
names the sources and every compiled crate loaded, direct or not. To those are
added everything under the crate's folder (not `.git` or target folders) and
under `OUT_DIR`, the `CARGO_*` variables and those the crate reads. Variables
whose names contain `TOKEN`, `SECRET`, `PASSWORD`, `CREDENTIAL` or `KEY` are
sent only if the crate reads them. **A file under the crate's folder is sent
whether or not it is used.**

**Paths.** The agent writes each file under a work root at its own absolute path
(`/home/u/p/src/lib.rs` at `<root>/home/u/p/src/lib.rs`), moves every path in
the command line and environment the same way, and gives
`--remap-path-prefix=<root>=/`. Messages, debug info, `file!()` and dep-info
then read as they would locally. An output that still names the root (a crate
that keeps `env!("CARGO_MANIFEST_DIR")` as a string, say) is refused and the
crate is compiled here, at the cost of compiling it twice. A proc macro that
turns such a path into something else would not be caught.

An output compiled elsewhere is not byte for byte the local one: in the test it
had the same size and differed in rustc's crate hashes.
