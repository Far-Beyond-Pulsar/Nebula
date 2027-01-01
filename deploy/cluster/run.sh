#!/bin/sh
# Build the cluster, run the test against it, remove it. Exits with the test's
# status. Words given are the scenarios to run; none runs all. --cache as the
# first word adds the shared cache.
set -u
cd "$(dirname "$0")" || exit 2
files="-f compose.yaml"
if [ "${1:-}" = "--cache" ]; then
    shift
    files="$files -f compose.cache.yaml"
fi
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
