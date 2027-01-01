# The image of every machine of the cluster test: the coordinators, the agents
# and the test itself, which compiles a Rust project through the agents and so
# needs the same compiler as they do. The build context is the repository.

# "yes" adds sccache, which only the test of the shared cache uses.
ARG WITH_SCCACHE=no

FROM rust:1.99-bookworm AS build
WORKDIR /src
COPY Cargo.toml Cargo.lock ./
COPY crates crates
# The secret is a certificate to trust while fetching crates, for machines
# behind a proxy that has its own. Without it nothing is changed.
RUN --mount=type=secret,id=ca,required=false \
    if [ -s /run/secrets/ca ]; then export CARGO_HTTP_CAINFO=/run/secrets/ca; fi; \
    cargo build --release --locked \
        -p nebula-coordinator -p nebula-agent -p nebula-testhost -p nebula-cli \
        -p nebula-rustc -p nebula-cluster-test \
 && mkdir /out \
 && cd target/release \
 && cp nebula-coordinator nebula-agent nebula-testhost nebula-cli nebula-rustc nebula-cache-watch \
        nebula-cache-proxy nebula-cluster-test /out/

FROM docker:29-cli AS docker

FROM rust:1.99-bookworm AS sccache-no
RUN mkdir /sccache

FROM rust:1.99-bookworm AS sccache-yes
ADD --checksum=sha256:0bc1d09991eec9f266f495920e669715906cf610a759d2685156e69f9fcde995 \
    https://files.pythonhosted.org/packages/ae/e4/ca484e91e2267b812f20fd73d131db302e25b6d824ce19e3abb5b2152dec/sccache-0.16.0-py3-none-manylinux_2_17_x86_64.manylinux2014_x86_64.whl \
    /sccache.whl
RUN mkdir /sccache \
 && unzip -p /sccache.whl sccache-0.16.0.data/scripts/sccache > /sccache/sccache \
 && chmod +x /sccache/sccache

FROM sccache-${WITH_SCCACHE} AS sccache

FROM rust:1.99-bookworm
# The test kills and cuts off containers through the mounted socket.
COPY --from=docker /usr/local/bin/docker /usr/local/bin/docker
COPY --from=sccache /sccache/ /usr/local/bin/
COPY --from=build /out/ /usr/local/bin/
