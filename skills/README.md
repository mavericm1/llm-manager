# Agent Skills for `llmmgr`

This directory contains **Agent Skills** — self-contained instruction bundles
that let AI coding agents (OpenCode, Claude Code, and any agent that follows
the [Agent Skills `SKILL.md` standard](https://agentskills.io)) install,
configure, operate and troubleshoot **llm-manager** (`llmmgr`) correctly the
first time.

Every command, flag, config key, state-file field and HTTP endpoint documented
here was verified against the actual source code (`cmd/llmmgr/`,
`internal/config/`, `internal/router/`, `internal/store/`) — not guessed.

## What's included

```text
skills/
├── README.md                     ← this file
└── llm-manager/
    ├── SKILL.md                  ← the skill: quick-start decision tree,
    │                               catalog → profile → serve workflows,
    │                               --json recipes, safety rules
    └── references/               ← loaded on demand to keep SKILL.md crisp
        ├── cli-reference.md      ← every verified CLI command, subcommand
        │                           and flag (esp. --json / non-interactive)
        ├── config-and-state.md   ← config.toml, aliases.toml, profiles.toml,
        │                           downloadableModels.json schema, XDG paths,
        │                           the five JSON state files
        └── router-api.md         ← llmmgr serve endpoints, curl examples,
                                    auth, model naming, troubleshooting
```

## How to install / link the skill for your agent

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

Point the agent directly at the skill file:

```text
Read and follow skills/llm-manager/SKILL.md — it is the operating guide for
the llmmgr CLI in this repository. Load the files under
skills/llm-manager/references/ when you need exact CLI flags, config schemas
or router API details.
```

## Conventions

- `SKILL.md` follows the Agent Skills standard: YAML frontmatter with `name`
  and `description`, then task-oriented instructions. It is intentionally
  compact; the three `references/*.md` files carry the exhaustive detail.
- When this repository changes, re-verify the skill against
  `llmmgr <command> --help` and the source before trusting it.
