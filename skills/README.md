# Agent skills for `llmmgr`

| Skill | When to use it |
| --- | --- |
| [llm-manager](llm-manager/SKILL.md) | Install engines, manage models, configure profiles and operate or troubleshoot the router. Includes [CLI](llm-manager/references/cli-reference.md), [configuration](llm-manager/references/config-and-state.md) and [router API](llm-manager/references/router-api.md) references. |
| [llm-manager-cluster](llm-manager-cluster/SKILL.md) | Configure mesh or master/worker routing, verify handoffs and troubleshoot busy replicas and missing models. |
| [llm-manager-external](llm-manager-external/SKILL.md) | Connect a custom local HTTP server, check its launch arguments without starting it and verify its catalog routes. Includes a [CPU llama-server example](llm-manager-external/assets/local-cpu.toml). |
| [llm-manager-tune](llm-manager-tune/SKILL.md) | Compare engines and runtime settings for a model on this host. Verify output quality, latency and memory before recommending a command. Includes an optional Python 3 chat probe. |

## Diagnose a cluster

> Use $llm-manager-cluster to check why my worker shows a model that the master
> does not list. Inspect registration, model conflicts and placement before
> changing anything.

> Use $llm-manager-cluster to diagnose why node A sees node B's models but
> B cannot see A's. Check both peer lists and live providers without restarting.

See [cluster operations](llm-manager/references/cluster.md) and the
[setup guide](../docs/cluster.md) for llmmgr 0.6.0 and later.

## Try an external engine

> Use $llm-manager-external to check my local-cpu definition with my GGUF
> model at 4096 context. Show the launch arguments without starting the server.

See the [external engine guide](../docs/external-engines.md) for Python
environments, GPU placement and other example definitions.

## Try the tuning skill

> Use $llm-manager-tune to find the fastest engine for my local Qwen model at
> 8192 context on this machine. Compare against my current profile, keep
> 2 GiB of VRAM free and leave my configuration unchanged.

The agent needs access to `llmmgr`, the model and compatible engines on the
target host. Results apply to the tested hardware, model files and workload.

## Project discovery

The repository links all bundled skills from `.agents/skills/` for agents that
discover project skills there. The source files live under `skills/`.
For other agents, run the commands below from the repository root.
Substitute `llm-manager-cluster`, `llm-manager-external` or `llm-manager-tune` for `llm-manager` in both
the source and destination to link another skill.

### OpenCode

Skills are discovered from `~/.config/opencode/skills/` (global) or
`.opencode/skills/` (per project). Link the bundled skill (recommended —
stays in sync with the repo):

```sh
mkdir -p ~/.config/opencode/skills
ln -sfn "$(pwd)/skills/llm-manager" ~/.config/opencode/skills/llm-manager
```

Or per project:

```sh
mkdir -p .opencode/skills
ln -sfn ../../skills/llm-manager .opencode/skills/llm-manager
```

Then just ask your agent, e.g. *"set up llmmgr and serve a local GGUF model
through the OpenAI-compatible router"* — the skill is loaded automatically
when the task matches.

### Claude Code

Skills live in `~/.claude/skills/` (global) or `.claude/skills/` (project):

```sh
mkdir -p ~/.claude/skills
ln -sfn "$(pwd)/skills/llm-manager" ~/.claude/skills/llm-manager
```

### Any other agent

Point the agent at the chosen `SKILL.md` and keep its sibling resources
together. Each skill can be used independently.

## Maintenance

When the CLI changes, check examples against command help and source in
`cmd/llmmgr/`. Verify measurements against `internal/bench/` and router
discovery against `internal/router/routes.go`.
Run the offline chat probe tests with
`nix develop --command python3 -m unittest discover -s tests/skills`.
