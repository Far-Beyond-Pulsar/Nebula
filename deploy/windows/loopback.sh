#!/usr/bin/env bash
# A throwaway cluster of one coordinator and one agent on 127.0.0.1, and a check
# that a few crates compile on it: `bash deploy/windows/loopback.sh`, from the
# repository root. Everything is x86_64 Windows, also on a Windows ARM64 machine,
# where it runs under emulation: nebula-rustc sends a compile only to an agent of
# its own system and processor. The keys are made for the run and never printed.
# NEBULA_WORK is the folder to work in, best a short path; on Windows,
# RUSTUP_X64_HOME keeps the x86_64 toolchain out of the machine's own rustup.
# ROUNDS (2) is how often the crates are built each way; OWN_ARM64=0 leaves out
# the build with the machine's own ARM64 toolchain.
# On other systems it uses the machine's toolchain, to try the script itself.
set -eo pipefail

channel=1.99.1
crate=${CRATE:-nebula-net}
jobs=8
port=17440

windows=
case "$(uname -s)" in MINGW* | MSYS* | CYGWIN*) windows=1 ;; esac
work=$(mktemp -d "${NEBULA_WORK:-${TMPDIR:-/tmp}}/nb.XXXX")
pids=()
finish() {
    local code=$?
    for pid in "${pids[@]}"; do kill "$pid" 2>/dev/null || true; done
    for pid in "${pids[@]}"; do wait "$pid" 2>/dev/null || true; done
    if [ "$code" != 0 ]; then
        for log in "$work"/*.log; do
            [ -f "$log" ] || continue
            echo "--- ${log##*/}"
            tail -n 30 "$log" | sed -E 's/[0-9a-fA-F]{32,}/<hex>/g'
        done
    fi
    rm -rf "$work" || echo "could not remove $work"
}
trap finish EXIT
native() { if [ -n "$windows" ]; then cygpath -m "$1"; else echo "$1"; fi; }

arm_bin=
if [ -n "$windows" ]; then
    # The machine's own toolchain, for one more figure to compare with.
    arm_bin=$(rustup which --toolchain "$channel-aarch64-pc-windows-msvc" rustc 2>/dev/null || true)
    [ -z "$arm_bin" ] || arm_bin=$(dirname "$(cygpath -u "$arm_bin")")
    target=x86_64-pc-windows-msvc
    (
        if [ -n "$RUSTUP_X64_HOME" ]; then export RUSTUP_HOME; RUSTUP_HOME=$(cygpath -w "$RUSTUP_X64_HOME"); fi
        rustup toolchain install "$channel-$target" --profile minimal --force-non-host --no-self-update
        rustup which --toolchain "$channel-$target" rustc >"$work/rustc-path"
    )
    toolbin=$(dirname "$(cygpath -u "$(tr -d '\r' <"$work/rustc-path")")")
else
    target=$(rustc +"$channel" -vV | sed -n 's/^host: //p')
    toolbin=$(dirname "$(rustup which --toolchain "$channel" rustc)")
fi
# The compiler itself comes first on the path, for cargo and the agent alike.
unset RUSTUP_TOOLCHAIN RUSTC RUSTFLAGS
export PATH="$toolbin:$PATH"
echo "machine: $(uname -s) $(uname -m), PROCESSOR_ARCHITECTURE=${PROCESSOR_ARCHITECTURE:-}"
rustc -vV | grep -E '^(release|host):'

cargo fetch -q --locked
cargo build --release --locked -j "$jobs" --target "$target" \
    -p nebula-coordinator -p nebula-agent -p nebula-rustc -p nebula-cli
mkdir -p "$work/bin"
exe=${windows:+.exe}
for program in nebula-coordinator nebula-agent nebula-rustc nebula-cli; do
    cp "${CARGO_TARGET_DIR:-target}/$target/release/$program$exe" "$work/bin/"
done

eval "$("$work/bin/nebula-cli" keygen | tr -d '\r' | sed 's/^/export /')"
cluster=127.0.0.1:$port
"$work/bin/nebula-coordinator" --id 1 --listen "$cluster" --peers "1=$cluster" \
    --data-dir "$(native "$work/c")" >"$work/coordinator.log" 2>&1 &
pids+=($!)
"$work/bin/nebula-agent" --coordinator "$cluster" --name loopback --data-dir "$(native "$work/a")" \
    --blob-listen 127.0.0.1:$((port + 10)) --advertise 127.0.0.1:$((port + 10)) \
    --cpu-lanes "$jobs" >"$work/agent.log" 2>&1 &
pids+=($!)
unset NEBULA_CLUSTER_KEY NEBULA_ADMIN_KEY NEBULA_PLUGIN_SIGN_SECRET NEBULA_PLUGIN_PUBLIC_KEY
up=
for _ in $(seq 60); do
    if "$work/bin/nebula-cli" --coordinators "$cluster" status >"$work/status" 2>&1 && grep -q loopback "$work/status"; then
        up=1
        break
    fi
    sleep 1
done
cat "$work/status"
[ -n "$up" ] || { echo "the agent did not join"; exit 1; }

now() { date +%s.%N; }
since() { awk -v a="$1" -v b="$(now)" 'BEGIN { printf "%.1f", b - a }'; }
times=
# build <name> <target> [variable=value...]
build() {
    local name=$1 triple=$2 start
    shift 2
    rm -rf "$work/t-$name"
    start=$(now)
    env CARGO_TARGET_DIR="$(native "$work/t-$name")" "$@" \
        cargo build --release --locked --offline -j "$jobs" -p "$crate" --target "$triple" || return 1
    times="$times$name: $(since "$start") s"$'\n'
}
through=(RUSTC_WRAPPER="$(native "$work/bin/nebula-rustc$exe")" NEBULA_COORDINATORS="$cluster"
    NEBULA_RUSTC_MIN_SOURCE_KB=0 NEBULA_RUSTC_QUEUE_MS=60000)
for round in $(seq "${ROUNDS:-2}"); do
    build "without-cluster-$round" "$target"
    build "through-cluster-$round" "$target" "${through[@]}" NEBULA_RUSTC_LOG="$(native "$work/wrapper-$round.log")"
    echo "round $round: $(grep -c 'compiled on the cluster' "$work/wrapper-$round.log" || true) compiles ran on the agent; compiled here:"
    grep 'compiling here' "$work/wrapper-$round.log" | sed 's/^/  /' || true
done
# Cargo reads the dep-info the agent sent back: nothing may be built again.
env CARGO_TARGET_DIR="$(native "$work/t-through-cluster-${ROUNDS:-2}")" "${through[@]}" \
    cargo build -v --release --locked --offline -j "$jobs" -p "$crate" --target "$target" >"$work/again.out" 2>&1
again=$(grep -cE '^ *(Compiling|Dirty) ' "$work/again.out" || true)
echo "built again by a second cargo build: $again lines"
grep -E '^ *Dirty ' "$work/again.out" | head -n 5 || true
if [ -n "$arm_bin" ] && [ "${OWN_ARM64:-1}" != 0 ]; then
    (
        export PATH="$arm_bin:$PATH"
        triple=aarch64-pc-windows-msvc
        build own-arm64-toolchain "$triple"
        printf '%s' "$times" | tail -n 1
    ) || echo "the ARM64 build failed"
fi
echo "wall times of cargo build -p $crate (release, $jobs jobs):"
printf '%s' "$times"
grep -q 'compiled on the cluster' "$work/wrapper-1.log" || { echo "nothing ran on the agent"; exit 1; }
[ "$again" = 0 ] || { echo "cargo built again what the cluster built"; exit 1; }
