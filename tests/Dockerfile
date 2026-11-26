# The same homebrew and Linux toolchains used by .github/workflows/ci.yml.
# devkitPro distributes its host tools for x86-64, independently of the
# architecture used to execute Switch2pc itself.
ARG DEVKITPRO_PLATFORM=linux/amd64
FROM --platform=$DEVKITPRO_PLATFORM devkitpro/devkita64:latest AS homebrew
WORKDIR /workspace
COPY scripts/ scripts/
COPY examples/ examples/
RUN chmod +x scripts/*.sh && scripts/ci_homebrew.sh

FROM ubuntu:24.04 AS runtime
ARG TARGETARCH
WORKDIR /workspace
COPY scripts/setup_arm64_native.sh scripts/cloud_setup.sh scripts/
RUN case "$TARGETARCH" in \
        arm64) bash scripts/setup_arm64_native.sh ;; \
        amd64) bash scripts/cloud_setup.sh && \
            apt-get install -y --no-install-recommends build-essential python3 git ;; \
        *) echo "Unsupported Docker architecture: $TARGETARCH" >&2; exit 1 ;; \
    esac && rm -rf /var/lib/apt/lists/*

COPY . .
COPY --from=homebrew /workspace/build/artifacts.tar.gz /tmp/homebrew.tar.gz
RUN tar -xzf /tmp/homebrew.tar.gz && rm /tmp/homebrew.tar.gz && \
    chmod +x scripts/*.sh tests/docker-test.sh && S2PC_NO_TESTS=1 scripts/build.sh

ENTRYPOINT ["/workspace/tests/docker-test.sh"]
