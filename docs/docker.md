# Docker — production runtime guide

This guide covers the **production** container: the `Dockerfile` +
`docker-compose.serve.yml` pair that runs the released `llmmgr` binary on
Ubuntu 26.04 LTS with GPU passthrough, persistent storage and non-root
security. For developing or contributing with Nix inside Docker, see
[`contributing.md`](contributing.md) instead.

## Production vs dev containers at a glance

| | Production | Dev / contributing |
| --- | --- | --- |
| Files | `Dockerfile`, `docker-compose.serve.yml` | `Dockerfile.dev`, `docker-compose.yml` |
| Base image | `ubuntu:26.04` (glibc 2.43, Mesa 26.2 / Vulkan 1.4) | `nixos/nix` |
| Contents | the static `llmmgr` binary + runtime libs only | Nix; every tool comes from the pinned flake at runtime |
| User | non-root `llmmgr` (UID/GID `10001`) | root (unprivileged container, `filter-syscalls = false`) |
| Purpose | run `llmmgr serve` / engines / models in production | build, test, lint, `nix flake check` |
| Start | `docker compose -f docker-compose.serve.yml up -d` | `docker compose run --rm dev` |

The production image deliberately ships **no** Nix and **no** Go
toolchain: it only carries the runtime libraries the prebuilt-upstream
engines need (`libgomp1`, `libstdc++6`, `libgcc-s1`), the Vulkan loader +
Intel/AMD ICDs (`libvulkan1`, `mesa-vulkan-drivers`, `vulkan-tools`),
`ca-certificates`, `curl` (healthchecks) and `tini` (PID 1 signal
forwarding + zombie reaping for supervised engine subprocesses).

## Multi-arch support (linux/amd64 + linux/arm64)

The GHCR image is published as a **multi-arch manifest list** for
`linux/amd64` and `linux/arm64`: `docker pull` / `docker compose`
automatically selects the image matching your host architecture — no extra
flags needed. Each variant embeds the exact Nix-verified static release
binary for its architecture (`llmmgr-<version>-linux-x86_64` in the amd64
image, `llmmgr-<version>-linux-arm64` in the arm64 image), built by
`scripts/package-llmmgr.sh --target all`.

> **Apple Silicon Macs:** Docker containers always run a **Linux kernel**
> (Docker Desktop runs a Linux VM). On an M-series Mac, `docker pull`
> selects `linux/arm64` — CPU-only, **without Metal GPU acceleration**.
> For native Metal inference on Apple Silicon, use the `darwin-arm64`
> binary instead: the one-line `install.sh` installer or
> `nix run github:mavericm1/llm-manager -- ...` (the macOS `prebuilt-metal`
> and `vllm/prebuilt-cpu-macos` engine recipes for `llama.cpp`, `mistral.rs`,
> `prism-llama.cpp`, `stable-diffusion.cpp` and `vllm` require the native
> macOS binary). Note also that the minimal production runtime container
> excludes a host C compiler (`gcc`), which vLLM CUDA Triton needs at runtime.

## Quick start

```sh
# Pull the released image (published automatically on every v* tag):
docker pull ghcr.io/mavericm1/llm-manager:latest

# Or use the production Compose file (binds 127.0.0.1:8080):
export LLMMGR_API_KEY="$(openssl rand -hex 16)"   # required: the router
                                                  # binds 0.0.0.0 inside the
                                                  # container and refuses
                                                  # non-loopback binds without
                                                  # a bearer API key
docker compose -f docker-compose.serve.yml up -d

# The router is up:
curl -fsS http://127.0.0.1:8080/healthz           # always open, no auth
curl -fsS -H "Authorization: Bearer ${LLMMGR_API_KEY}" \
  http://127.0.0.1:8080/v1/models
curl -fsS -H "Authorization: Bearer ${LLMMGR_API_KEY}" \
  http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model": "<your-catalog-model>", "messages": [{"role": "user", "content": "hi"}]}'
```

Send `SIGHUP` to reload the catalog and external engine definitions.
`tini` forwards signals as PID 1. Restart to apply changes to bind addresses
or router limits.

```sh
docker exec <container> kill -s HUP 1
# or via Compose:
docker compose -f docker-compose.serve.yml kill -s HUP llmmgr
```

## Volumes & persistent storage

### Automatic volume creation

The image declares a single root `VOLUME ["/data"]` and pre-creates the
whole XDG tree owned by `llmmgr:llmmgr` (`10001:10001`):

| Directory in the image | Contents |
| --- | --- |
| `/data/share/llm-manager/engines` | installed engine packages (`XDG_DATA_HOME=/data/share`) |
| `/data/share/llm-manager/models` | models pulled/imported into the store (`XDG_DATA_HOME`) |
| `/data/state/llm-manager` | the five JSON state files, `locks/`, `logs/` (`XDG_STATE_HOME=/data/state`) |
| `/data/cache/llm-manager` | `downloads/`, `indexes/`, `benchmarks/`, `symlink-verify.json`, `tui-sessions.json` (`XDG_CACHE_HOME=/data/cache`) |
| `/data/config/llm-manager` | `config.toml`, `aliases.toml`, `profiles.toml`, `external-engines.toml`, optional private `credentials.toml` (`XDG_CONFIG_HOME=/data/config`) |
| `/models` | conventional mount point for a host model library (read-only) |

For [external engines](external-engines.md), the executable, working directory
and dependencies must be accessible **inside the container** to UID 10001.
Run `llmmgr engine external validate` there to check the mounted configuration.

With **zero** `-v` flags, Docker automatically creates a persistent
anonymous volume for `/data`: engines, pulled models, the catalog/state
JSONs, config and cache survive container recreation. `docker-compose.serve.yml`
binds a named volume `llmmgr-data:/data` for the same effect under Compose
management (`docker volume ls`, `docker volume rm <project>_llmmgr-data`).
A single root volume (rather than one per XDG base) avoids nested-volume
footguns and keeps `/data/cache` + `/data/share` on the same filesystem,
which the state stores rely on for atomic `rename` writes.

### Mounting an existing host model library (zero-copy)

Mount your model library read-only at `/models` and register everything by
symlink — no copying, no duplication:

```yaml
# docker-compose.serve.yml → services.llmmgr.volumes:
    volumes:
      - llmmgr-data:/data
      - /path/to/your/models:/models:ro
```

```sh
# then inside the container:
docker compose -f docker-compose.serve.yml exec llmmgr \
  llmmgr import --scan /models --catalog
# plain docker run equivalent (pass the same /data volume so state persists):
docker run --rm -v llmmgr-data:/data -v /path/to/your/models:/models:ro \
  ghcr.io/mavericm1/llm-manager:latest import --scan /models --catalog
```

### Replacing `/data` with a host bind mount

Prefer your own directory layout? Swap the named volume for a bind mount
(`./data` is created owned by your user; chown it to `10001:10001` first,
or run as yourself with `--user`):

```yaml
    volumes:
      # - llmmgr-data:/data        # ← comment out / replace with:
      - ./data:/data
```

Or bind **separate** host directories for engines and models (e.g. engine
packages on a fast SSD, models on a big HDD):

```yaml
    volumes:
      - llmmgr-data:/data
      - /fast-ssd/llmmgr-engines:/data/share/llm-manager/engines
      - /big-hdd/llmmgr-models:/data/share/llm-manager/models
```

### Bind-mount permissions (UID/GID `10001`)

The container runs as `llmmgr` with UID/GID **10001** (deliberately not
`1000`, which Ubuntu and most host users already occupy). Host bind mounts
must be writable by that UID/GID:

```sh
sudo chown -R 10001:10001 ./data
```

…or run the container as **your** user instead (works because the image
creates no other assumptions about the user):

```sh
docker run --rm --user "$(id -u):$(id -g)" \
  -v ./data:/data ghcr.io/mavericm1/llm-manager:latest --version
```

## GPU passthrough — both methods

### Method 1: NVIDIA via GPU capabilities (`nvidia-container-toolkit`)

Requires [nvidia-container-toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html)
on the host. The image pre-sets
`NVIDIA_DRIVER_CAPABILITIES=compute,utility`, so **both** `libcuda.so.1`
and `nvidia-smi` are injected automatically whenever GPUs are requested —
the `prebuilt-cuda12` and `prebuilt-cuda13` engines just work:

```sh
docker run --rm --gpus all \
  -e LLMMGR_API_KEY=secret \
  -p 127.0.0.1:8080:8080 \
  ghcr.io/mavericm1/llm-manager:latest

# one specific GPU only:
docker run --rm --gpus '"device=0"' ... 
```

Compose (`docker-compose.serve.yml` — uncomment the `deploy:` block):

```yaml
    deploy:
      resources:
        reservations:
          devices:
            - driver: nvidia
              count: all            # ...or device_ids: ["0"] for one GPU
              capabilities: [gpu]
```

### Method 2: Direct device bindings (`--device` / `devices:`)

No NVIDIA container toolkit needed. The image bundles the Vulkan loader +
Intel ANV and AMD RADV ICDs (Mesa 26.2 / Vulkan 1.4) plus `vulkaninfo`, so
`llama.cpp/prebuilt-vulkan` runs out of the box:

**Intel Arc / Intel iGPU / AMD Vulkan:**

```sh
docker run --rm \
  --device /dev/dri:/dev/dri \
  --group-add "$(stat -c '%g' /dev/dri/renderD128)" \
  --group-add video \
  ghcr.io/mavericm1/llm-manager:latest \
  engine recipes --no-sync        # verify: prebuilt-vulkan HOST COMPAT: yes
```

```yaml
    devices:
      - "/dev/dri:/dev/dri"
    # group_add does not expand shell commands — paste the numeric GID:
    # group_add: ["109"]            # stat -c '%g' /dev/dri/renderD128
```

**AMD ROCm (KFD) + DRI** (both, for ROCm-backed engines):

> **Userspace runtime note:** the default Ubuntu 26.04 runtime image bundles
> Vulkan ICDs (`mesa-vulkan-drivers`) and OpenSSL 3 (`libssl3t64`), **not**
> AMD ROCm HIP/hipBLAS or Intel oneAPI/Level Zero userspace libraries. To run
> `--backend rocm` or `--backend sycl` inside a container, build a derived
> image with the matching ROCm or Intel oneAPI/Level Zero runtime packages
> installed, or use Vulkan (`--device /dev/dri:/dev/dri`) out of the box.

```sh
docker run --rm \
  --device /dev/kfd:/dev/kfd \
  --device /dev/dri:/dev/dri \
  ...
```

**CDI (Docker 25+ / Podman):** after `cdi create` generates the NVIDIA CDI
spec, GPUs are just devices:

```sh
docker run --rm --device nvidia.com/gpu=all ...
```

```yaml
    devices:
      - "nvidia.com/gpu=all"
```

**Manual `/dev/nvidia*` bindings** (when nvidia-container-toolkit is
unavailable — you must also mount the host driver libraries yourself, so
prefer Method 1 whenever possible):

```sh
docker run --rm \
  --device /dev/nvidia0:/dev/nvidia0 \
  --device /dev/nvidiactl:/dev/nvidiactl \
  --device /dev/nvidia-uvm:/dev/nvidia-uvm \
  --device /dev/nvidia-uvm-tools:/dev/nvidia-uvm-tools \
  -v /usr/lib/x86_64-linux-gnu/libcuda.so.1:/usr/lib/x86_64-linux-gnu/libcuda.so.1:ro \
  -v "$(command -v nvidia-smi)":/usr/bin/nvidia-smi:ro \
  ...
```

## First-run provisioning workflow inside Docker

The image ships the full recipe catalog **embedded in the binary** — no
repository checkout needed:

```sh
C="docker compose -f docker-compose.serve.yml exec llmmgr"

# 1. See what fits THIS host (glibc 2.43 + Vulkan 1.4 are verified in-image;
#    CUDA recipes need an injected NVIDIA driver, see above):
$C llmmgr engine recipes

# 2. Install & activate an engine by short name (SHA-256-pinned download):
$C llmmgr engine install-prebuilt llama.cpp/prebuilt-cpu --activate
#    ...or llama.cpp/prebuilt-cuda12 with a GPU passed through

# 3. Register an existing host model library (mounted at /models, read-only,
#    zero-copy symlinks) or pull from Hugging Face:
$C llmmgr import --scan /models --catalog
$C llmmgr pull hf:<org>/<repo>:<quant>     # HF_TOKEN env unlocks gated repos

# 4. Expose models through the OpenAI-compatible router (with optional engine/context overrides):
$C llmmgr catalog add <catalog-id> <model-ref> --engine-policy llama.cpp --ctx 8192

# 5. Reload the catalog and external engine definitions:
docker compose -f docker-compose.serve.yml kill -s HUP llmmgr
```

## Building locally

```sh
# Default target: compiles the static binary from source inside the image
# (golang:1.27-bookworm builder stage, cross-compiled natively for the
# target platform) onto the Ubuntu 26.04 runtime:
docker build -t llmmgr:local .
docker run --rm llmmgr:local --version

# Inject version metadata:
docker build --build-arg VERSION=0.6.3 \
             --build-arg COMMIT=$(git rev-parse --short HEAD) \
             --build-arg BUILD_DATE=$(date -u +%Y-%m-%dT%H:%M:%SZ) \
             -t llmmgr:local .

# CI release target (multi-arch): stage the per-arch verified release
# binaries into a docker context (amd64/llmmgr + arm64/llmmgr) and build
# both platforms — the `prebuilt` target resolves LLMMGR_BIN to
# ${TARGETARCH}/llmmgr automatically:
nix develop --command ./scripts/package-llmmgr.sh --version v0.6.3 --target all --out-dir /tmp/llmmgr-release
mkdir -p /tmp/llmmgr-context/amd64 /tmp/llmmgr-context/arm64
cp /tmp/llmmgr-release/llmmgr-v0.6.3-linux-x86_64 /tmp/llmmgr-context/amd64/llmmgr
cp /tmp/llmmgr-release/llmmgr-v0.6.3-linux-arm64  /tmp/llmmgr-context/arm64/llmmgr
docker buildx build -f Dockerfile --target prebuilt \
  --platform linux/amd64,linux/arm64 -t llmmgr:prebuilt /tmp/llmmgr-context

# Single-arch local release build (no buildx): embed one raw release
# binary via the explicit LLMMGR_BIN override:
docker build -f Dockerfile --target prebuilt \
  --build-arg LLMMGR_BIN=llmmgr-v0.6.3-linux-x86_64 \
  -t llmmgr:prebuilt /tmp/llmmgr-release
```

The release pipeline (`.github/workflows/release-llmmgr.yml`) builds the
`prebuilt` target automatically on every `v*` tag for **both** platforms
(`linux/amd64` + `linux/arm64`) and pushes
`ghcr.io/mavericm1/llm-manager:<tag>`, `:<version>` and `:latest` (prerelease
tags skip `:latest`) using only the built-in `GITHUB_TOKEN` — zero manual
secrets. CI (`.github/workflows/ci.yml`) smoke-tests the default `runtime`
target on every push/PR.
