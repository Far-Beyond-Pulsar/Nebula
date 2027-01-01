# The shared compile cache

sccache, used as a cache only (never its distributed mode), stores its entries
in a Garnet cluster of three primaries and three replicas. Nebula does the
distributing, and `nebula-rustc` sits in front of sccache.

| File | What it is |
|---|---|
| `compose.yaml` | the six nodes, on the host's network, ports 7000 to 7005 |
| `garnet.conf` | what every node runs with |
| `form-cluster.sh` | joins the nodes, gives out the slots, attaches the replicas |
| `Dockerfile.nuget`, `build-image.sh` | a Garnet image from Microsoft's NuGet package |
| `nebula-cache-watch` | promotes a replica when a primary dies (a binary of `crates/nebula-rustc`) |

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
restarts your services: without it a dead primary stalls builds (see below).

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

```sh
export SCCACHE_REDIS_CLUSTER_ENDPOINTS=redis://10.0.0.5:7000,redis://10.0.0.5:7001,redis://10.0.0.5:7002
export SCCACHE_REDIS_PASSWORD=$NEBULA_CACHE_PASSWORD
export CARGO_INCREMENTAL=0           # sccache does not cache incremental compiles

export RUSTC_WRAPPER=nebula-rustc
export NEBULA_RUSTC_CACHE=sccache    # compiles that stay here go through sccache
export NEBULA_COORDINATORS=...  NEBULA_SUBMIT_KEY=...
cargo build
```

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

with `RUSTC_WRAPPER=sccache`, the three variables above for Redis and
`CARGO_INCREMENTAL=0`. A primary was killed with
`docker compose -p nebula-cache kill node1` and brought back with `... start node1`.

### sccache and Garnet's cluster mode

It works. sccache's Redis cluster client follows Garnet's slots. The 48
entries and sccache's own check key spread over the primaries 10, 23 and 17,
and each replica held the same number as its primary.

| Round | Hits | Misses | Time |
|---|---|---|---|
| cold | 0 | 48 | 1.3 to 1.5 s |
| warm | 48 | 0 | 0.5 to 0.7 s |

### Killing a primary, with the watcher running

The watcher pings every 500 ms and fails over after 4 misses. It promoted the
replica 1.5 to 3.7 s after the kill, and a probe writing to each primary every
100 ms saw the dead node's slots refuse writes for **2.0 s**. The node was made
a replica again when it came back, without anything being done by hand.

Under a load that alternated cached and new builds, every round before the kill
had 48 hits or 48 new writes. After the failover **a fresh sccache server had
48 hits of 48**, so nothing was lost in these runs. Replication is
asynchronous, so a write made just before a crash can be.

**A sccache server that was running during the failover does not recover
cleanly.** This is the main thing that did not work. Seen in different runs:

- rounds of 30 s instead of 0.5 s, with 1 to 3 of the 48 misses, round after
  round, also after the dead node was back;
- one round that had a compile still waiting after 100 s, and the next one
  normal;
- no stall at all once the server had been restarted (`sccache --stop-server`),
  which gave 48 hits in 0.6 s at once.

The server's log shows `get connection from pool failed`. After a failover,
**run `sccache --stop-server` on the build machines** (the next compile starts
it again), or wait for its idle timeout.

### Killing a primary without the watcher

Garnet does not fail over by itself
([replication](https://microsoft.github.io/garnet/docs/cluster/replication);
a [pull request](https://github.com/microsoft/garnet/pull/2291) says it "requires
an external coordinator"). Nor does sccache carry on without the node:

- builds hung: one was stopped after 900 s, and the compiles that had not
  finished were waiting on the cache;
- a sccache server could not be started
  (`Timed out waiting for server startup`), and cargo **failed** rather than
  compiling without a cache. cargo keeps a failed `rustc -vV` in
  `target/.rustc_info.json`, so delete the target folder if it repeats that
  error after the cluster is back.

Starting the watcher promoted the replica within 2 s.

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
