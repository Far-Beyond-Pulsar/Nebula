#!/bin/sh
# Build nebula-garnet:<version> from the NuGet package. Give a package that is
# already downloaded as the first argument, or it is fetched.
set -eu
version=${GARNET_VERSION:-2.2.14}
here=$(cd "$(dirname "$0")" && pwd)
context=$(mktemp -d)
trap 'rm -rf "$context"' EXIT
if [ $# -gt 0 ]; then
    cp "$1" "$context/garnet-server.nupkg"
else
    curl -fsSLo "$context/garnet-server.nupkg" \
        "https://api.nuget.org/v3-flatcontainer/garnet-server/$version/garnet-server.$version.nupkg"
fi
cp "$here/Dockerfile.nuget" "$context/Dockerfile"
# The host's network and proxy, for machines that reach packages through one.
docker build --network host \
    --build-arg http_proxy="${http_proxy:-}" --build-arg https_proxy="${https_proxy:-}" \
    -t "nebula-garnet:$version" "$context"
