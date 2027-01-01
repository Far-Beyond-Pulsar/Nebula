# The cluster test

This test starts a Nebula cluster in Docker, three coordinators and four agents
in separate containers, sends builds to it, and kills and cuts off machines
while they run. It then checks that every build ended the way it should have.
It needs Docker with Linux containers and nothing else: the binaries are built
inside Docker, and the test itself runs in a container that controls the others
through the Docker socket.

## The one command

From the repository, in Windows PowerShell:

```powershell
powershell -ExecutionPolicy Bypass -File .\deploy\cluster\run.ps1
```

On Linux or macOS:

```sh
./deploy/cluster/run.sh
```

The script builds the image, runs the test, removes the containers, prints
`cluster test: PASS` or `cluster test: FAIL`, and exits with the status of the
test. The test itself prints `PASS` or `FAIL` for each scenario and a table of
all of them at the end. When a scenario fails, it also prints the last lines
that each coordinator and agent logged.

To run only some scenarios, name them, or parts of their names:
`run.sh partition rustc`. To add the shared cache, give `--cache` first, and to
add a large cluster of cells, `--cells`: `run.sh --cache --cells`.

The scripts are wrappers around Compose. The test can also be run with
`docker compose -f deploy/cluster/compose.yaml run --build --rm test`,
followed by `docker compose -f deploy/cluster/compose.yaml down`.

## What it checks

A build ends correctly when each of its jobs has the expected outcome and the
expected bytes of output, and a client following the build was told each job's
outcome exactly once, with event numbers that only go up. The jobs use the
pretend builders of `nebula-testhost`, so the expected output of every job is
known. Containers have no graphics card, so each agent offers a pretend one
(`--gpu fake:8192`) for the `test.gpu` builder.

| Scenario | What happens and what must hold |
|---|---|
| `baseline` | Builds run on more than one agent, including jobs on the graphics cards. |
| `kill-leader` | The leader is killed partway through a build. The build and a later one end correctly. |
| `kill-follower` | The same with a follower. |
| `kill-agents` | An agent running the build is killed, and later another. Their jobs are given out again. |
| `kill-together` | The leader and two agents are killed at once. |
| `partition-leader` | The leader is disconnected from the network. Another leads within 12 seconds and builds go on. The old one comes back. |
| `partition-agent` | A working agent is disconnected. Its jobs run elsewhere, and what it reports on return changes nothing. |
| `quorum-loss` | Two of the three coordinators die. Nothing is accepted until they are back, and then the build ends. |
| `restart-coordinators` | All coordinators are killed and started again. The plugin set, the settings, finished builds and a running build are kept. |
| `follow-failover` | A client follows a build of 48 jobs across two changes of leader and loses or repeats no outcome. |
| `unsigned-plugin` | A plugin with an unsigned file is not taken into a set. Every agent refuses one signed with another key, one whose file was changed after signing and one whose builder list was changed, and only that plugin: new signed builds run while it is in the set. A build that needs its builder is refused, or, if it was accepted before the agents said so, fails naming the plugin. |
| `signing-off` | An unsigned plugin is not taken while signatures are required; without that it is taken and runs. |
| `plugin-update` | A plugin is updated while a build runs, and agents restart. The build finishes on the old version and a new one uses the new version. |
| `cancel-and-fail` | A failing job, the jobs that need it, and a build cancelled after a change of leader all end. |
| `random-killer` | Forty builds run at once while machines are killed or cut off at random. |
| `rustc` | A Rust project of nine libraries and a program is compiled with `cargo` and `nebula-rustc` while agents are killed. The program prints the right number, and all nine libraries were compiled on the cluster. |
| `cache` | Only with `--cache`. One sccache server stores in the Garnet cluster of `deploy/cache` through `nebula-cache-proxy`. A primary is killed during a build and then all six nodes. Builds go on, compile without the cache while it is dead, and are answered from it again after it is back, with no server stopped or restarted. |
| `cells` | Only with `--cells`, which adds `compose.cells.yaml`: a root of three coordinators, a cell of three and a cell of one, with two agents each. Builds are placed on both cells. One too big for its cell borrows lanes from the other while its leader is killed. Then a whole cell is killed: its build is reported as unavailable, the other cell's is not disturbed, the same build sent again runs on the other cell, and the dead cell joins again. |

The random killer follows a seed, so `NEBULA_TEST_SEED=7` chooses the same
builds and the same faults again. The timing of a real cluster still differs
from run to run, so a failure may take several runs to appear.

An agent leaves a plugin it refuses out of the folder its builder host reads
and syncs the others; `nebula status` lists what each agent refused and why. A
build that needs a builder which every agent that could run it has refused
fails after `NEBULA_REFUSED_WAIT_MS` (30 seconds by default, 5 in this test),
in which an agent with another key or platform can join and take it.

## Memory and settings

Every container has a memory limit. With the defaults the limits add up to
17.5 GB, or 23.7 GB with the cache. They are ceilings, not reservations: in a
run on a machine with 4 cores and 15 GB, the containers together used about
3 GB at their highest, cache included.

| Variable | Default | |
|---|---|---|
| `NEBULA_TEST_COORDINATOR_MEMORY` | `512m` | the limit of each of the three coordinators |
| `NEBULA_TEST_AGENT_MEMORY` | `3g` | the limit of each of the four agents |
| `NEBULA_TEST_CELL_AGENT_MEMORY` | `512m` | the limit of each of the four agents of the cells |
| `NEBULA_TEST_DRIVER_MEMORY` | `4g` | the limit of the test container, where `cargo` runs |
| `NEBULA_TEST_AGENT_LANES` | `2` | jobs each agent runs at once on the processor |
| `NEBULA_TEST_SEED` | `1` | what the random killer does |
| `NEBULA_TEST_BUILDS` | `40` | how many builds run under the random killer |
| `NEBULA_TEST_ONLY` | all | words, separated by commas, that choose scenarios |
| `NEBULA_CACHE_CONTAINER_MEMORY` | `1g` | the limit of each of the six cache nodes |
| `NEBULA_CACHE_MEMORY` | `64m` | what each cache node holds |
| `NEBULA_TEST_CACHE_SUBNET`, `NEBULA_TEST_CACHE_IP` | `172.29.213.0/24`, `.10` | change both if that range is in use |

On Windows, set one with `$env:NEBULA_TEST_SEED = "7"` before the command.

## Behind a proxy

Where a proxy with its own certificate authority stands between Docker and
crates.io, set `NEBULA_BUILD_CA` to the certificate file and `HTTPS_PROXY` to
the proxy. The scripts then add `compose.proxy.yaml`, which passes the
certificate to the build as a secret and builds on the host's network.
Without `NEBULA_BUILD_CA` none of this happens.

## The shared cache

`--cache` adds `compose.cache.yaml`: six Garnet nodes, `form-cluster.sh` and
`garnet.conf` from `deploy/cache` as they are, and `nebula-cache-watch`. It
differs from `deploy/cache/compose.yaml` in three ways. The nodes share the
network of one container and not the host's, they run with
`--device-type=RandomAccess` because the .NET image lacks `libaio`, and the
image comes from Microsoft's NuGet package, about 130 MB, since
`ghcr.io/microsoft/garnet` cannot be pulled everywhere.

## Keys

The keys in `compose.yaml` are for this test only. No port of the cluster is
published.
