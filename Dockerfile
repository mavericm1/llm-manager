# Dockerfile — PRODUCTION runtime image for llm-manager (llmmgr).
#
# Ubuntu 26.04 LTS base (glibc 2.43, Mesa 26.2 / Vulkan 1.4) so ALL six
# prebuilt-upstream engines, NVIDIA `--gpus all` passthrough, and Intel/AMD
# `/dev/dri` Vulkan inference run UNMODIFIED out of the box: the standard
# FHS loader (/lib64/ld-linux-x86-64.so.2) and ldconfig are present, so
# upstream release binaries need zero patching inside this image.
#
# This is the production runtime image — clearly separate from the Nix dev
# environment (Dockerfile.dev + docker-compose.yml). Full guide:
# docs/docker.md.
#
# Build/run:
#   docker build -t llmmgr:local .                       # default: source build
#   docker run --rm -p 127.0.0.1:8080:8080 \
#     -e LLMMGR_API_KEY=secret llmmgr:local
#   docker build --target prebuilt \
#     --build-arg LLMMGR_BIN=llmmgr-v0.2-linux-x86_64 ...  # CI release path

# ---------------------------------------------------------------------------
# Stage 1 — builder: compile the static control-plane binary from source.
# ---------------------------------------------------------------------------
FROM golang:1.27-bookworm AS builder

ARG VERSION=dev
ARG COMMIT=unknown
ARG BUILD_DATE=1970-01-01T00:00:00Z

WORKDIR /src

# Cache Go modules cleanly: dependency download is a separate layer that
# only invalidates when go.mod/go.sum change.
COPY go.mod go.sum ./
RUN go mod download

# Source + embedded recipe catalog (recipes_embed.go //go:embed recipes/*/*.toml).
COPY recipes_embed.go ./
COPY recipes ./recipes
COPY cmd ./cmd
COPY internal ./internal

# Fully static binary (CGO_ENABLED=0): zero DT_NEEDED, no PT_INTERP.
RUN CGO_ENABLED=0 GOOS=linux GOARCH=amd64 go build -trimpath \
    -ldflags "-s -w -X main.version=${VERSION} -X main.commit=${COMMIT} -X main.date=${BUILD_DATE}" \
    -o /out/llmmgr ./cmd/llmmgr

# ---------------------------------------------------------------------------
# Stage 2 — runtime-base: the Ubuntu 26.04 LTS production runtime layer.
# ---------------------------------------------------------------------------
FROM ubuntu:26.04 AS runtime-base

# Minimal runtime dependency set:
#   - ca-certificates: TLS for GitHub Releases + Hugging Face downloads
#   - curl: Compose /healthz healthchecks + in-container debugging
#   - libgomp1, libstdc++6, libgcc-s1: host base libs the
#     prebuilt-upstream engines DT_NEED (glibc/C/C++ runtime allowlist)
#   - libvulkan1, vulkan-tools, mesa-vulkan-drivers: Vulkan loader +
#     Intel ANV & AMD RADV ICDs + vulkaninfo, so `--device /dev/dri:/dev/dri`
#     (llama.cpp/prebuilt-vulkan) works out of the box
#   - tini: PID 1 signal forwarding (incl. SIGHUP catalog hot-reload) and
#     zombie reaping for supervised engine subprocesses
RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        ca-certificates \
        curl \
        libgomp1 \
        libstdc++6 \
        libgcc-s1 \
        libvulkan1 \
        vulkan-tools \
        mesa-vulkan-drivers \
        tini \
    && rm -rf /var/lib/apt/lists/*

# Dedicated non-root system user. NOTE: Ubuntu already has UID 1000
# (`ubuntu`), so the container user uses 10001 to avoid host collisions
# when /data is bind-mounted.
RUN groupadd --system --gid 10001 llmmgr \
    && useradd --system --uid 10001 --gid llmmgr --home-dir /data --shell /usr/sbin/nologin llmmgr

# Pre-create the full XDG tree owned by llmmgr so a fresh automatic /data
# volume is writable by the container user on first run.
RUN mkdir -p \
        /data/share/llm-manager/engines \
        /data/share/llm-manager/models \
        /data/state/llm-manager \
        /data/cache/llm-manager \
        /data/config/llm-manager \
        /models \
    && chown -R llmmgr:llmmgr /data /models \
    && chmod -R 0755 /data /models

# Point every XDG base at /data so engines, pulled models, the five JSON
# state files, config and cache all live on ONE persistent volume.
ENV XDG_DATA_HOME=/data/share \
    XDG_STATE_HOME=/data/state \
    XDG_CACHE_HOME=/data/cache \
    XDG_CONFIG_HOME=/data/config \
    NVIDIA_DRIVER_CAPABILITIES=compute,utility

# NVIDIA_DRIVER_CAPABILITIES is safe on non-NVIDIA hosts (the toolkit only
# acts when GPUs are actually requested) and ensures BOTH libcuda.so.1 and
# nvidia-smi are injected whenever GPUs are requested via --gpus or Compose
# capabilities: [gpu].

LABEL org.opencontainers.image.title="llmmgr" \
      org.opencontainers.image.description="Package manager and runtime orchestrator for LLM inference engines and models" \
      org.opencontainers.image.source="https://github.com/mavericm1/llm-manager" \
      org.opencontainers.image.licenses="MIT"

EXPOSE 8080

USER llmmgr
WORKDIR /data

# CRITICAL: a single root VOLUME /data — Docker automatically creates a
# persistent volume for engines, pulled models, JSON state, config and cache
# when users don't bind /data explicitly. One root volume avoids nested-
# volume footguns and keeps /data/cache + /data/share on the same
# filesystem for atomic os.Rename state writes.
VOLUME ["/data"]

ENTRYPOINT ["/usr/bin/tini", "--", "/usr/local/bin/llmmgr"]
CMD ["serve", "--host", "0.0.0.0", "--port", "8080"]

# ---------------------------------------------------------------------------
# Stage 3 — prebuilt: CI release target. Embeds the EXACT Nix-verified
# static release binary (scripts/package-llmmgr.sh output) with zero
# recompilation — the image bit-identically matches the released artifact.
# ---------------------------------------------------------------------------
FROM runtime-base AS prebuilt

ARG LLMMGR_BIN=llmmgr-linux-x86_64
COPY --chmod=0755 ${LLMMGR_BIN} /usr/local/bin/llmmgr

# ---------------------------------------------------------------------------
# Stage 4 — runtime (MUST BE LAST: plain `docker build .` defaults to this
# source-build target).
# ---------------------------------------------------------------------------
FROM runtime-base AS runtime

COPY --from=builder --chmod=0755 /out/llmmgr /usr/local/bin/llmmgr
