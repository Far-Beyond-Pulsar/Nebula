#!/bin/sh
# Join the six nodes of compose.yaml into a cluster: the slots are split over
# nodes 0 to 2, and node i + 3 replicates node i. Running it again on a formed
# cluster changes nothing.
set -eu
ip=${NEBULA_CACHE_IP:-127.0.0.1}
: "${NEBULA_CACHE_PASSWORD:?set the password compose.yaml was started with}"

# The password goes through the environment, not the command line.
export REDISCLI_AUTH="$NEBULA_CACHE_PASSWORD"
if command -v redis-cli >/dev/null 2>&1; then
    cli() { redis-cli -h "$ip" -p "$@"; }
else
    cli() { docker run --rm --network host -e REDISCLI_AUTH redis:7-alpine redis-cli -h "$ip" -p "$@"; }
fi

# redis-cli exits with 0 on an error reply, so look at what it says.
ok() {
    reply=$(cli "$@")
    case $reply in
        OK*) ;;
        *) echo "form-cluster: $* answered: $reply" >&2; exit 1 ;;
    esac
}

wait_for() {
    what=$1
    shift
    tries=0
    until "$@"; do
        tries=$((tries + 1))
        if [ "$tries" -gt 60 ]; then
            echo "form-cluster: gave up waiting for $what" >&2
            exit 1
        fi
        sleep 0.5
    done
}

answers() { [ "$(cli "$1" PING 2>/dev/null)" = PONG ]; }
# Garnet says "cluster_state:ok" of a node with no slots, so count them.
state_ok() { cli "$1" CLUSTER INFO | grep -q cluster_slots_ok:16384; }
knows_all() { cli "$1" CLUSTER INFO | grep -q cluster_known_nodes:6; }
linked() { cli "$1" INFO REPLICATION | grep -q master_link_status:up; }

for port in 7000 7001 7002 7003 7004 7005; do
    wait_for "node $port" answers "$port"
done
if state_ok 7000; then
    echo "form-cluster: already formed"
    exit 0
fi

# Different epochs, so that no two primaries dispute a slot.
epoch=1
for port in 7000 7001 7002 7003 7004 7005; do
    ok "$port" CLUSTER SET-CONFIG-EPOCH "$epoch"
    epoch=$((epoch + 1))
done
for port in 7001 7002 7003 7004 7005; do
    ok 7000 CLUSTER MEET "$ip" "$port"
done
ok 7000 CLUSTER ADDSLOTSRANGE 0 5460
ok 7001 CLUSTER ADDSLOTSRANGE 5461 10922
ok 7002 CLUSTER ADDSLOTSRANGE 10923 16383
for port in 7000 7001 7002 7003 7004 7005; do
    wait_for "node $port to know the others" knows_all "$port"
done
for i in 0 1 2; do
    primary=$(cli "700$i" CLUSTER MYID)
    ok "700$((i + 3))" CLUSTER REPLICATE "$primary"
done
for port in 7000 7001 7002; do
    wait_for "the slots at $port" state_ok "$port"
done
for port in 7003 7004 7005; do
    wait_for "replica $port" linked "$port"
done
echo "form-cluster: three primaries and three replicas are ready"
