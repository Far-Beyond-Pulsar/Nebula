#!/bin/sh
# Build the cluster, run the test against it, remove it. Exits with the test's
# status. Words given are the scenarios to run; none runs all. --cache before
# them adds the shared cache, --cells a large cluster of two cells and a root.
set -u
cd "$(dirname "$0")" || exit 2
files="-f compose.yaml"
while true; do
    case "${1:-}" in
        --cache) files="$files -f compose.cache.yaml" ;;
        --cells) files="$files -f compose.cells.yaml" ;;
        *) break ;;
    esac
    shift
done
if [ $# -gt 0 ]; then
    NEBULA_TEST_ONLY=$(echo "$*" | tr ' ' ',')
    export NEBULA_TEST_ONLY
fi
if [ -n "${NEBULA_BUILD_CA:-}" ]; then
    files="$files -f compose.proxy.yaml"
fi
# $files is meant to split into words.
docker compose $files down --volumes --remove-orphans >/dev/null 2>&1
docker compose $files build || exit 2
docker compose $files run --rm test
status=$?
docker compose $files down --volumes --remove-orphans >/dev/null 2>&1
if [ $status -eq 0 ]; then echo "cluster test: PASS"; else echo "cluster test: FAIL ($status)"; fi
exit $status
