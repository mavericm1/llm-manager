# TUI — the interactive control plane (`llmmgr tui`)

`llmmgr tui` is the built-in Bubble Tea terminal user interface: **every
llmmgr capability — serve, run, search, pull, downloads, import, engines,
catalog, aliases, profiles, bench, optimize, logs and config — in one
screen**, over
the exact same internal packages and invariants as the CLI (no behavior
fork). Every keybinding, flag and behavior in this guide is verified
against the source (`cmd/llmmgr/cmd_tui.go`, `internal/tui/*.go`).

Project overview: [`../README.md`](../README.md); turnkey walkthrough:
[`quickstart.md`](quickstart.md); design: [`../ARCHITECTURE.md`](../ARCHITECTURE.md)
(frozen).

## Launching

```sh
llmmgr tui [options]

options:
  --tab             initial tab (default "dashboard")
  --no-mouse        disable mouse support (clicks and wheel scrolling)
  --registry-url    registry base URL (overrides config engine.registry_url)
  --channel         registry channel: stable (default) or experimental
  --pubkey          trusted Minisign public key file or inline key (repeatable)
  -h                print this help
```

Valid `--tab` values: `dashboard`, `models`, `hub`, `downloads`, `infer`
(aliases `inference`, `chat`), `engines`, `catalog`, `aliases`, `profiles`,
`logs`, `bench`, `config`. An unknown `--tab` exits with status 2 (like every
other flag error); `--tab downloads` opens Tab 3 (**Hub**) directly on its
**Downloads** sub-view; `--tab profiles` opens Tab 7 directly on the
**Profiles** sub-view; `llmmgr tui --help` exits 0. The registry flags behave
exactly like the same flags on every other networked command and can also be
changed mid-session (Config tab, `R`).

## Interface layout

```text
llmmgr 0.6.3  [GPU: …]  ○ SERVE stopped  ● 0 model runs
[1] Dashboard [2] Models [3] Hub [4] Infer [5] Engines [6] Catalog [7] Aliases/Profiles [8] Logs [9] Bench [0] Config
[s Start] [S Configure] [c Cluster] [n Run] [X Stop Inst] [l Logs]        ← clickable action bar
… active tab body …
██████░░░░░░░░░░ 42% pull org/model [download] 18s · 420 MiB/1 GiB
✓ status message, or the contextual key hints of the active tab   [? Help] [: Palette]
```

- **Header** — brand + version, hardware badge (GPU / VRAM / RAM probe),
  live `SERVE` status (stopped or running), and the number of direct model
  runs managed by this TUI, including reattached runs.
- **Tab strip** — ten tabs, `1`–`9` and `0` digits jump directly (`0` is
  the tenth tab, Config). On narrow terminals the strip automatically
  switches to compact `1:Dash … 0:Config` labels so **every** tab stays
  visible on one line. Tabs are clickable in both layouts.
- **Action bar** — the contextual action buttons of the active tab
  (`[s Start]`, `[/ Filter]`, …) directly under the tab strip; every
  button is clickable and dispatches the exact keyboard shortcut. Buttons
  that would overflow the terminal width are dropped (the keyboard
  shortcuts stay available).
- **Job progress** appears above the footer while a job is running and
  below any open dialog. When several TUI jobs are running, the row
  cycles through them every three seconds. `[2/3]` means the second of
  three active jobs. The meter and percentage precede long names and
  paths so they stay visible on narrow terminals. Transfers use bytes when
  the total is known and fall back to member counts when available.
- **Footer** — the last status (`✓`/`✗`) or contextual key hints, plus the
  clickable `[? Help]` and `[: Palette]` quick buttons; while a `/` filter
  is active the footer becomes the inline filter bar.
- **Command palette** — `:` or `Ctrl+P` opens a filterable list of every
  quick action in the app.
- **Help overlay** — `?` toggles the full keyboard & mouse reference
  (scrollable viewer).

### Global controls

| Key | Action |
| --- | --- |
| `1`–`9` / `0` | jump to tab (`0` = the tenth tab, Config) |
| `Tab` / `Shift+Tab` | next / previous tab |
| `PgUp` / `PgDn` | page up / page down through lists, tables, forms, pickers or viewers (on Infer, scrolls the transcript by 8 lines) |
| `:` or `Ctrl+P` | command palette |
| `?` | keyboard-shortcuts overlay |
| `F5` / `r` | refresh current view (`F5` everywhere; `r` on tabs where `r` is not bound to Run) |
| `q` | quit (prompts to stop or detach active server/runs) — not bound on Hub search/quants or Aliases/Profiles (active inside Hub → Downloads) |
| `Ctrl+C` | quit from **any** tab (even where `q` is bound) |

### Mouse controls

Mouse support is **on by default** (`--no-mouse` disables it for terminals
with flaky mouse reporting — the TUI then stays pure keyboard):

| Action | Effect |
| --- | --- |
| click a tab | jump to it (full **and** compact strip layouts) |
| click an action-bar button | runs the exact keyboard shortcut of that button |
| click a table row | selects it |
| double-click a table row | opens it (the tab's `Enter` action, e.g. inspect/detail) |
| mouse wheel | scrolls the active table, form fields, palette matches or viewer |
| click `[? Help]` / `[: Palette]` | footer quick buttons (bottom-right) |
| click a modal field / `Submit` / `Cancel` | focuses / toggles / cycles fields; submits or cancels |
| click `Confirm` / `Cancel` | the confirm dialog buttons |
| click a `d` / `s` / `c` line | the quit dialog's detach / stop-all / cancel choices |
| click `[ Close ]` | closes a viewer |
| click a palette entry | runs it; clicking **outside** the palette closes it |

Hit tests are computed from the exact rendered layout (the same span
math the renderer uses), so a click always lands on the target that is
actually on screen — at any terminal size, scrolled or not. To copy text
with the mouse, hold **Shift** while dragging (terminal-native selection;
the TUI ignores Shift-modified events).

### Modals, forms & viewers

- `Tab` / `Shift+Tab` / `↑` / `↓` navigate fields (`PgUp`/`PgDn` jump a full page); `Enter` advances (and
  submits on the last field or the Submit row).
- Model-reference fields (Catalog `ref`, Run `model ref`, Bench/Optimize `model`, Alias `hf_ref`) display an inline `[Pick]` button (`Ctrl+L` / `F2` or mouse click) that opens a filterable, scrollable picker of local and currently running models while still allowing free-form typing.
- `Space` toggles booleans, cycles choices — and **types a space into text
  fields**. `←`/`→` cycle choice fields or move the text cursor.
- `Ctrl+S` submits from anywhere; `Esc` cancels. Required fields block the
  submission with an inline `required` error; validation hooks render their
  messages the same way.
- API-key fields are **masked password inputs** (`•`) — the value is never
  echoed, logged or rendered in plaintext.
- Forms and pickers scroll on small terminals (80×24 and up): hidden items are flagged
  with `▲ n more above` / `▼ n more below`, `PgUp`/`PgDn` scroll a full page, and the Submit/Cancel row stays
  visible.
- Viewers scroll with `↑`/`↓`/`j`/`k`, `g`/`G` and `Home`/`End`; `Esc`/`q`
  close them.

### Safe exit, detach & automatic reattach

When you start the router server (`serve`) or a direct model run (`run`)
from `llmmgr tui`, each runs in its own detached session (`Setsid: true`)
logging under `<StateHome>/logs/` with its verified PID + process start
identity recorded in `<CacheHome>/tui-sessions.json` (zero secrets stored;
any bearer API key travels only in the child's environment).

Quitting (`q` or `Ctrl+C`) while a server or model run is active opens a
3-way prompt:

- **`[d]` Detach & quit** — leaves the router server and/or model runs alive
  in the background and exits cleanly. Launching `llmmgr tui` again
  **automatically reattaches** to every live session (live `/metrics`
  polling, `SIGHUP` catalog hot-reload, log viewing and clean `SIGTERM`
  stop). Dead or recycled PIDs are pruned automatically on startup.
- **`[s]` Stop all & quit** — runs `ShutdownAll` to cleanly stop the router
  server, direct runs and every supervised engine (**zero orphan engine
  processes survive**).
- **`[c]` / `Esc` Cancel** — stay in the TUI.

Non-fatal service warnings are routed into the activity feed, never to
stderr (the alternate screen owns it).

## Tab guide

### 1. Dashboard — serve, run, instances

At 96 columns or wider, the left column shows **Router Server** above
**Cluster**. The right column shows **Instances (ps)** above **Instance Details**.
Move the selection with `j` or `k` to update the details. **Activity** spans
the width below both columns when space permits.

On very short screens with the router stopped, only the top row and Activity
are shown.

**Cluster** refreshes automatically. Press `r` to refresh immediately.
The pane indicates when the router is stopped, running standalone or unable
to report metrics. A count like `2 of 5 nodes` means three nodes are hidden.
Masters and mesh peers show node and
model counts. Workers show registration status and the master address.
As space allows, the pane shows slot usage, active requests, queues and
when each node was last seen. Press `c` for the complete list.
Below 96 columns, the panes stack and the router heading carries the
cluster summary.

| Key | Action |
| --- | --- |
| `s` | start the router server with the configured bind |
| `S` | configure one launch when stopped, or edit saved defaults while running |
| `C` | edit saved router and cluster defaults |
| `c` | open the live cluster monitor |
| `x` | stop the router server |
| `R` | hot-reload the running server catalog (no dropped streams) |
| `t` | probe the server (`/healthz` + `/v1/models`) |
| `m` | all client URLs and router metrics, including [mean startup, admission, first body and stream timings](operations.md#find-out-where-a-request-spent-its-time) with sample counts |
| `n` | start a model run (every `llmmgr run` flag) |
| `X` | stop the selected instance |
| `l` | open the logs tab for the selected instance |
| `j`/`k` | move the instance selection |

**Bind** shows the actual listener, including the assigned port. For example,
with `[::]:18081` on a dual-stack host, copy **Local** `http://127.0.0.1:18081`
for a client on this machine. The router instance uses the same URL. For
other machines, the dashboard lists **LAN** and **Tailscale** URLs from
active interfaces when available. These are suggestions based on local
addresses. Reachability still depends on routing, firewalls and access rules.
Press `m` for additional addresses, including IPv6, or when space is tight.
An IPv4 wildcard lists only IPv4 URLs. An explicit bind shows only that
host, so a loopback bind never suggests a remote URL.

**Local catalog** counts router entries on this machine. **Provisioned**
counts those with the required local assets available. **Local resident**
shows loaded slots against this router's capacity. A mesh or master also
shows the combined count of distinct cluster model IDs. For example, a
two-node mesh can have 55 cluster models and 41 local entries. A running
router can have zero residents and zero direct model runs.

In the cluster monitor, press `v` to switch between nodes and models. Select
a row with the mouse or `j` and `k`. Press Enter for details and Esc to go back.
The master shows heartbeat age, occupied slots, requests, queues and model
placement. A worker shows its own state and whether registration succeeded.
The local node's **ready models** column also shows direct runs started or
reattached by the TUI. These appear first in the cluster Models view as
**local (direct)**. They use separate endpoints and leave router slot counts
and mesh availability unchanged. The corresponding catalog entry can still
show **unloaded**.
See [cluster setup](cluster.md) for network and credential requirements.

The serve form includes cluster role, join URL, host, **tri-state port**
(`-1` = configured, `0` = ephemeral, `N` = explicit), masked API key and cluster token,
idle TTL, load timeout, startup timeout, orphan-load grace, min residency,
max queue, max body MB (the global concurrent body budget follows the
CLI's 4× rule), max loaded and placement policy. The Run form includes
`startup-timeout` and the tri-state `gpu-layers` and `flash-attention` fields
(unset = engine default).

For external engines, a positive `startup-timeout` in either form overrides
the [engine readiness deadline](external-engines.md#health-checks). Leaving
it blank in Run uses the engine deadline. Leaving it blank in Serve inherits
a positive `router.startup_timeout_seconds` first.

The **Instances (ps)** table unifies three sources: TUI-run engines, the
router server itself and **external leased processes**. Stopping an
external lease verifies PID **and** process start identity first — a
recycled PID is never signalled.

### 2. Models — the local store

At startup and each time you open or refresh Models, the TUI checks that
each file exists at its configured location and matches its recorded size.
It flags unavailable models and keeps their inventory entries. Press Enter
to inspect the expected paths. Restore the files or correct the storage
path in Config, then press F5 to recheck.

Opening the TUI also starts a background check of large linked catalog
files, even with the router stopped. The progress row shows the catalog
ID, reason and bytes read. In Catalog the router column shows `wait` for
an enabled entry awaiting verification and `no` for a disabled entry.
The saved toggle stays unchanged. You can start serving while the check
runs. Dashboard shows the number of local IDs still being verified.

The **loaded** badge marks a model set with a ready local engine, including
direct runs and router residents. It follows the model set digest even when
the engine uses a different alias.

| Key | Action |
| --- | --- |
| `j`/`k`, `g`/`G` | move / top / bottom |
| `/` | filter the model list — matches the display ID, set digest, model-set aliases **and the linked catalog IDs** (typing `ct256` finds every set with a `…-ct256k` catalog entry) |
| `Enter` / `s` | inspect (members, hashes, metadata, aliases, **catalog ids**, lease) |
| `r` | run the selected model (every run flag) |
| `e` | explain engine selection (read-only, no side effects) |
| `a` | set model-set aliases (`modelInventory.json`) |
| `c` | add to the router catalog |
| `p` | pull a model by reference |
| `i` | import a local GGUF file / safetensors snapshot dir (`--copy`/symlink, `--alias`, `--mmproj`) |
| `I` | scan-import a directory: `import --scan --dry-run` preview first, then confirmed bulk import |
| `b` | benchmark the selected model |
| `o` | optimize the selected model |
| `d` | remove the selected model (confirm; lease-safe) |

The **aliases / catalog** column combines the set's recorded aliases with
every `downloadableModels.json` ID that resolves to the set (each catalog
entry is mapped back to its local set via `CatalogModelRef`), so linked
router IDs are visible and searchable right where the files live.

### 3. Hub — Hugging Face search & quant browser

| Key | Action |
| --- | --- |
| `s` / `/` | search form (query, format, sort, limit — every `llmmgr search` flag) |
| `f` | cycle format filter (`gguf`/`safetensors`/`all`) |
| `o` | cycle sort (`downloads`/`likes`/`trending`/`lastModified`) |
| `r` | refresh the search |
| `j`/`k` | move the results |
| `Enter` | browse the selected repo's quants **inline** (`j`/`k`/`g`/`G`, `Esc` back) |
| `q` | quant browser for any `hf:` ref or alias |
| `p` / `a` / `c` | pull / save as alias / add catalog entry (results **and** quant browser) |

The quant browser shows the **pinned commit**, per-quant shard counts and
sizes, advisory **HOST FIT** badges derived from the probed hardware
(`vram` / `ram` / `tight` / `no` / `unknown` — never fabricated when host
memory is unknown), and vision projectors. In the browser,
`Enter`/`p` pull the exact quant set, `a` saves an alias with a
store-valid name, `c` adds a catalog entry (router-exposed, auto engine
policy — the `catalog add` defaults), `q`/`s` browse another reference and
`r` reloads. When a repository contains multiple vision projectors
(`mmproj-*.gguf`) and you enable `include-vision`, the pull form offers a
selectable list of the available projectors (with file sizes) and opens a
filterable picker modal on submit rather than requiring you to type a
filename — including when pulling directly from search results or other
tabs.

Press **p** on a search result or quant to open **Pull model**. Click
**Companion files** or focus it and press Enter to open the checklist.
Space toggles individual files or **Select all**. Ctrl+S applies the selection
and returns to the pull form. Esc discards submenu edits. The form shows the
selected count and total size. Press Ctrl+S on the pull form to start downloading.

The checklist includes DFlash, MTP, LoRA and imatrix files plus optional
support files such as `config.json`, `generation_config.json`, `params` and
`template`. Support files do not change engine settings. Other weight
quantizations and vision projectors stay separate. If you see a
**companions** text field, click **[Pick]** or press Ctrl+L to check the
current reference.

#### Hub → Downloads sub-view (`D` from Hub, `Esc` back; or `--tab downloads`)

One table with **four kinds of rows**: **active** in-TUI downloads (running
pull jobs with live byte-based progress from the job registry and the shared
download tracker), **external** CLI pulls (other `llmmgr pull` processes
tracked via the cross-process activity journal), **interrupted/resumable**
`.partial` transfers (scanned from the model store and joined with their
resume bookkeeping — dest, size and age), and **recent** completions/failures
(a bounded in-session/journaled list). Pulls resume natively: re-pulling a
reference resumes its `.partial` mid-file.

After restart, files from one interrupted model pull share a resumable row.
Press Enter for individual paths, sizes and the saved vision projector.
Press `p` to reopen the pull form with the pinned revision, quant and
original projector path. For a paused job still running in this TUI,
`p` resumes it directly. Press `D` to discard an individual file or
choose **Discard all** for this model. With only one partial file, `D` goes
straight to the whole-download confirmation. Review the paths and total size
before confirming. This includes finished shards and vision projectors from
the interrupted download. Files used by installed models or other interrupted
downloads are kept. Without a matching download record, only partial files
are removed.

The percentage covers the entire model, including shards, companion files,
reused files and resumed bytes. When a file size is unknown, the percentage
uses the number of verified files. At 100% the transfer is complete, and
verification or model validation may still be running.

| Key | Action |
| --- | --- |
| `j`/`k`, `g`/`G` | move / top / bottom |
| `/` | filter (label / ref / phase / path) — `Esc` clears |
| `p` | pull / resume the selected ref (opens the pull form when no ref is known) |
| `x` | stop the selected active download (cancels the job; re-pull resumes from the `.partial`) |
| `Space` | pause / resume the selected active download — the tracker pauses **all files** in the selected pull between chunks, including queued transfers; when the transfer is not streaming yet (resolving/probing/verifying) it stops with a note that re-pulling resumes |
| `Enter` | detail viewer (bytes, resumed-from, phase, elapsed, bookkeeping path) |
| `D` | discard the interrupted download or one partial file after confirmation |
| `U` / `u` | check the selected model / **all** local models for a newer Hub revision (see below) |
| `d` | remove a finished row from the recent list (files untouched) |
| `r` | refresh the partial scan |
| `Esc` | return to Hub search |

Press `u` to check all installed Hub models or `U` to check the selected
repository. In the report, press `p` or click **Pull update**. If several
updates are available, choose one from the searchable list. Review the
revision, GGUF path, vision projector and affected catalog IDs before confirming.

For GGUF updates, the check compares published SHA-256 hashes with the
installed weights. When several files share a quant, it also checks the
previous revision to exclude unchanged variants. If several candidates
remain, pick the desired path. Selecting any shard pulls the complete set.
The same path is saved for resume. The CLI accepts the equivalent
`llmmgr pull --gguf-file <repository-path> <model-ref>` option.

The pull uses the exact commit from the check and keeps the older files.
After verification, the listed Hub entries switch to the new revision.
Their IDs, engine policies and runtime settings stay intact. An explicit
projector path follows the model if it pointed to the old set's projector.
Digest pins, other branches, local imports and unrelated quants stay put.
Resuming an interrupted update shows the catalog confirmation again.

In Catalog, press Enter on an exposed model to inspect resolved POST paths and other operations. The Infer picker highlights extra routes on chat models. Ranking and image-only IDs remain available in Catalog.

### 4. Infer — interactive chat & streaming inference

Tab 4 (`Infer`, compact label `AI`, `--tab infer|inference|chat`) provides a
built-in streaming `/v1/chat/completions` console against the running router
server, any direct `llmmgr run` instance, or an arbitrary OpenAI-compatible
endpoint URL (with optional masked bearer key).

| Key | Action |
| --- | --- |
| `↑` / `↓`, mouse wheel | browse the endpoint model list before chatting. Press Enter or click a row to select |
| `u` | unselect the model and keep the transcript and running engine |
| `i` / `Enter` | focus prompt input when not browsing and send a streaming chat turn |
| `t` | pick target (running router server, active engine instance, or custom URL) |
| `m` | pick a model from `/v1/models` or auto-launch a local model |
| `p` | edit endpoint, model, system prompt, temperature, `max_tokens`, and masked API key |
| `x` | abort in-flight generation |
| `c` | clear conversation transcript |
| `j`/`k`, `g`/`G`, `PgUp`/`PgDn`, `Ctrl+U`/`Ctrl+D` | scroll transcript |
| `r` | refresh discovered `/v1/models` |

### 5. Engines — installed packages, recipes & external servers

Registry downloads report combined progress for an engine and its companion
archives. Recipe downloads report each file separately using the HTTP size
when available. For unknown sizes the progress row shows transferred bytes.

The Engines tab switches between **Installed engines**, **Recipes**, and
**External** views using `v` / `[` / `]`. Each view uses two rows of clickable
commands. Shared controls stay in the same positions when you switch views. At
80 columns, shorter labels keep every command visible. Press `h` for full
descriptions or to reach hidden commands on smaller screens. Opening the tab or
pressing `r` / `F5` reads local data. There is no periodic registry check. In
managed views, `S` writes local recipes to `knownRecipes.json`.

Press `/` or click **Filter**, type part of a name, variant, backend, version,
adapter or linkage, then press Enter. Matching ignores case. The filter
stays active when you switch views and combines with the recipe mode and
compatibility filters. Press Esc to clear the text filter. **Update all**
and **Prune** still apply to the full inventory.

In **Installed engines**, press `R` to fetch and verify the signed registry
without installing any packages. The header shows the channel, cached snapshot
and number of variants with updates. An absent or expired snapshot needs a
fresh check. The **update** column shows the newest available version for each
name/variant, including pinned variants. All local versions count, even staged
ones. Use `A` to switch to a version you already have.

Press `I` in **Installed engines** to browse the signed registry. The picker
uses the cached snapshot and refreshes it if absent or expired. For a new
check at any time, press `R` before opening the picker. Compatible builds
appear first. **Local** shows an active or installed copy of that release,
or the version already present for that variant. Highlight a row to see
why it cannot be selected. Use `A` for an existing install or `u` to unpin
a variant before switching versions.

Use Space or click a row to toggle selection. Choose up to one release per
variant, then press Enter to install and activate all checked engines.
Escape closes the picker without installing. If one install fails, the
remaining selections still run and the results identify the failures.

Both update actions refresh the registry before installing and activating
newer releases. They skip pinned variants unless you select **Move existing
pins**, which moves a pin within the same variant. If the registry uses
a new variant name for the release, unpin the old name first. A higher
recipe revision counts as an update. Repackaging the same version and revision
under a different digest does not.

**Installed engines:**

| Key | Action |
| --- | --- |
| `A` | activate / promote the selected engine |
| `p` / `u` | pin the selected engine / unpin the family |
| `b` | rollback the selected family |
| `R` | check the registry for updates without installing |
| `U` | update only the highlighted engine and variant |
| `W` | update all installed variants, optionally filtered by engine or variant |
| `D` / `d` | deactivate the variant / delete the selected version |
| `P` | prune unreferenced engines |
| `x` / `m` | export / import an offline bundle |
| `I` | browse the signed registry and select engines to install |
| `B` | build from a recipe file or ingest `--staged-dir` |

**Recipes:**

| Key | Action |
| --- | --- |
| `m` | cycle mode filter (all / prebuilt / build) |
| `f` | cycle compat filter (compatible-only ↔ all) |
| `Enter` / `a` | install prebuilt **with activation** |
| `i` | install prebuilt **staged** (no activation) |
| `I` | advanced install-prebuilt form (every flag) |
| `B` | build the selected recipe from its catalog file |
| `D` | recipe details viewer |

The status column combines the live badges (`active`, `pinned`, last-known-
good; revoked wins; staged fallback).

**External engines:**

The **External** view lists operator-defined local HTTP engines from
`$XDG_CONFIG_HOME/llm-manager/external-engines.toml` with live status badges
(`available`, `disabled`, `missing`, `invalid`), backend, supported formats,
and operator-declared capabilities without executing any binary:

| Key | Action |
|---|---|
| `n` | add an external engine (also in the command palette `:` / `Ctrl+P` as **Add external engine**, with `custom`, `llama.cpp`, `vllm`, `sglang`, and `mistral.rs` starter presets; saved atomically with `0600` permissions) |
| `E` | edit the selected external engine (lossless `args` round-trip with no 512-char truncation, preserving advanced TOML sections such as `optional_args`, `defaults`, and `environment`) |
| `t` | toggle `enabled` / `disabled` for the selected external engine |
| `Enter` / `i` | inspect full static config, executable SHA-256, operator-declared capabilities & redacted env |
| `e` | dry-run explain against a local model (command, health probe & scheduling policy) |
| `r` | reload `external-engines.toml` |

Configured `external:<name>` engines can be selected explicitly in the **Run**,
**Catalog**, **Bench** (server API), and **Optimize** forms (never auto-selected
under `auto`, and cannot be combined with `--engine-bin`). See
[External Inference Engines](external-engines.md).

### 6. Catalog — the router-allowed model catalog

Saving a catalog entry or activating a managed engine refreshes the catalog
and requests a hot reload of the managed router. Editing or toggling an
external definition refreshes the External view. Press `R` on Dashboard or
Catalog to apply that change to a running router. Existing streams continue.
Check **engine ver** in the table or open a model for its resolved engine
and version.

An update follows the same hardware variant across versioned registry names.
For example, upgrading `prebuilt-cuda12` to `prebuilt-cuda12-b13581` moves
matching catalog entries to the new name. Deleting that release can switch
them back to another active release of the same variant. Other policies,
including `auto`, and model settings stay intact.

- **Choose engine** means the selected variant is no longer installed. Press
  `e` to choose a replacement or reinstall it from Engines.
- **Vulkan check** or **CUDA check** means the GPU probe failed. The table
  still shows the active version. On Linux, `nix run . -- tui` and the Nix
  development shell include `vulkaninfo`. CUDA detection uses `nvidia-smi`.
- **Blocked** means the engine could not run this model with its current
  settings. Press `Enter` for the full reason.
- **Provisioned** means the model and engine resolved locally. Actual memory
  allocation happens at startup. An explicit `gpu_layers=-1` keeps the
  all-layers request even when the VRAM estimate is uncertain.

| Key | Action |
| --- | --- |
| `j`/`k`, `g`/`G` | move / top / bottom |
| `/` | filter by id / ref / quant / description / status |
| `Enter` | full catalog-entry detail viewer (id, hf_ref, quant, revision, engine policy, router flag, status, capabilities, description and **every parsed runtime option** — `context_size`, `extra_args`, …) |
| `n` / `a` | add an entry (full runtime options + optional profile persistence; `Ctrl+L` / `F2` or click `[Pick]` on `ref` opens a filterable local/running model picker while still allowing free typing) |
| `e` | edit the selected entry |
| `c` | clone the selected entry (prefilled, non-colliding ID) |
| `t` | toggle router-exposed |
| `d` | remove the selected entry |
| `R` | hot-reload the **running** server catalog |
| `p` | pull a missing HF model |
| `r` | run the selected entry **pre-filled** (model ref, engine policy, alias and every persisted runtime option) — `F5` refreshes |

The first visit checks provisioning locally without downloading anything.
The TUI keeps display results for the current catalog in memory. Profiles
sharing a GGUF file reuse its capability metadata. Revisiting the tab
checks for changes to model files, engine installs, the registry
and catalog settings. Press `F5` for a full recheck, including hardware.
Starting a model and reloading the router run their own verification.

Press `t` to save the router flag and update both Catalog and Aliases.
This keeps the current provisioning results. Press `R` to apply the saved
catalog to the running router. For a detached router, the TUI waits for
the router's reload counters before showing the new counts. If it cannot
confirm the result within 20 seconds or cannot read `/metrics`, check the
server log in the Logs tab. A rejected reload keeps the previous catalog.
When the saved entries, their provisioning and verification counts, and
the files behind the preview are unchanged, `R` skips the extra local
hardware check. Moving a linked model can change which rows are available
even when the total stays the same.
Use `F5` for an explicit local hardware refresh.

In the catalog add/edit form, open **companions** with Enter or a click.
Choose a drafter, vision projector or LoRA adapter with the arrow keys.
Local drafters come from the selected model directory. Shared files come
from other directories and need a compatible target. Use **Embedded MTP**
only when the model includes prediction heads. For DFlash files with
ambiguous names, set the version explicitly.

Press Ctrl+S to review the engine policy and generated arguments. Esc goes
back without applying the preview. Confirm to update the editor, then press
Ctrl+S to save. The next launch uses the saved options. Custom LoRA lists
and scaled adapters remain in `extra-arg`. Imatrix data is for calibration.

In the catalog add/edit form, toggling `vision` or `embeddings` automatically
adds or removes the corresponding slug in `capabilities` (informational catalog
metadata; `/v1/models` derives runtime capabilities such as `multimodal` from
the resolved engine and workload). Enabling `vision` also discovers local
projectors for the current `ref` (typed or picked), exposes an `mmproj`
projector selector whenever at least one local projector is found (`(auto)`
uses the model set's recorded `mmproj` member; explicit choices pin `--mmproj`),
and displays an inline note naming the default or selected projector that will
load.

### 7. Aliases & Profiles — unified aliases + `profiles.toml`

The **Aliases** sub-view is a single unified, filterable table of **every
alias across all three sources**:

| Source | Record | Badge |
| --- | --- | --- |
| `catalog` | every `downloadableModels.json` entry (quant, engine policy, `ctx=<N>` and `router=no` summarized in the details column) | green `catalog` |
| `model` | every per-set alias recorded in `modelInventory.json` (one row per alias × set, digest + format in details) | cyan `model` |
| `global` | every `aliases.toml` entry (quant + description in details) | magenta `global` |

Rows are sorted by name (then source); refreshing (tab switch, `v` toggle
or `F5`) reloads `aliases.toml`, `modelInventory.json`,
`downloadableModels.json` and `profiles.toml`, so the table is fresh after
every edit or delete — even when `aliases.toml` does not exist.

| Key | Action |
| --- | --- |
| `j`/`k`, `g`/`G` | move / top / bottom |
| `v` / `[` / `]` | switch aliases ↔ profiles |
| `f` | cycle the source filter: `all` → `catalog` → `model` → `global` |
| `/` | case-insensitive filter over name / source / target / details (typing `ct256` immediately finds `qwen4-atx-4.6bpw-ct256k`) |
| `n` / `a` | add a **global** alias (`aliases.toml`, prefilled from the selected row with `name` blank) |
| `C` | add a **catalog** entry (`downloadableModels.json`, prefilled from the selected row with `id` blank) |
| `e` / `d` | edit / delete the selected row (source-aware — see below) |

Context-aware row actions:

- **global rows**: `e` edit (renames are applied **atomically** — one save,
  a failed validation never loses the old alias), `d` delete (confirm),
  `p` pull, `q` / `Enter` quants of the alias' repo, `r` run.
- **model rows**: `e` edit the set's aliases (`modelInventory.json`),
  `Enter` inspect the set, `r` run, `c` add the set to the catalog.
- **catalog rows**: `e` edit the entry, `d` remove (confirm; model files
  are never touched), `Enter` the full detail viewer, `r` run pre-filled,
  `t` toggle router-exposed, `p` pull.

**Profiles** sub-view: `n`/`a` add, `e` edit, `d` delete (confirm), `r`
refresh, `Enter`/`s` open the detail viewer (fingerprint + tri-state
runtime options). Profile renames are atomic the same way, and a rename
onto an existing name is refused.

### 8. Logs — live instance logs, inline preview & activity feed

Logs currently being written to by open `llmmgr` or engine processes
(detected via active runtime sessions, engine leases and open write file
descriptors on Linux) are highlighted with a green **`● LIVE`** badge,
show their writer PID and resolved model/engine source, and are pinned to
the top of the list (followed by closed logs newest-first). Moving the
cursor streams an inline tail preview in the right pane automatically.

| Key | Action |
| --- | --- |
| `j`/`k`, `g`/`G` | move / top / bottom (updates the inline preview) |
| `Enter` | open the selected log in the full-screen scrollable viewer |
| `d` / `Del` / `Backspace` | delete selected inactive log (confirms; refuses active logs) |
| `P` | prune all inactive log files (confirms; keeps active logs) |
| `a` | toggle **LIVE-only** filter (only logs currently being written) |
| `v` | switch right pane between **Live Log Preview** and **Activity Feed** |
| `f` | follow-tail toggle (enabled by default) |
| `+` / `=` / `-` | grow / shrink the tail size (default 64 KiB) |
| `/` | search filter (matches ID, model/source, writer process or PID) |
| `c` | clear the activity feed |
| `r` | refresh |

Instance logs include the last **failed start**, so crashes are diagnosable
without leaving the TUI. Standalone CLI `llmmgr serve` sessions are also
recorded in `<CacheHome>/tui-sessions.json` so `llmmgr tui` reattaches to
them automatically on launch.

### 9. Bench & Optimize

| Key | Action |
| --- | --- |
| `j`/`k`, `g`/`G` | move / top / bottom |
| `/` | filter by model |
| `b` | run a benchmark: server-API or `llama-bench` kernel mode, with engine, profile, runtime settings, prompt/gen tokens, runs, warmup and `--no-save` |
| `o` | run optimize: goal (`balanced`/`throughput`/`latency`/`memory`), candidate profiles, tokens/runs/warmup, `--save-profile`, `--force` → ranked comparison report |
| `c` | import a signed community benchmark bundle (bundle + optional Minisign signature) |
| `Enter` | record detail viewer |

For an external server, enter `external:<name>` in **engine** and leave
**engine-bin**, **variant** and **llama-bench** empty where shown. Use
**(any)** or a matching backend. Bench and Optimize require streaming chat
support and `chat_completions = true`. To override the external startup
timeout for one measurement, use the CLI's `--startup-timeout`.

### 10. Config & About

| Key | Action |
| --- | --- |
| `C` | save router and cluster defaults for the next start |
| `c` | open the Dashboard cluster monitor |
| `e` | edit `config.toml` (every field, validated, atomic save) |
| `p` | edit storage path overrides (`config.toml [paths]`) |
| `R` | session registry overrides (`--registry-url` / `--channel` / `--pubkey` equivalents) |
| `r` | refresh |

Use `C` on Config or Dashboard to edit the masked router API key and cluster
token. Ctrl+S writes them to [credentials.toml](configuration.md#credentialstoml)
with owner-only permissions. Clear a field to remove that saved value.
Environment variables take priority over saved credentials. When stopped,
Dashboard `S` configures one launch. While running, `S` opens the same
saved defaults as `C` for the next start. The editor warns when credentials
are missing for a non-loopback listener or remote master.

The tab shows version/commit/build date, the XDG path layout and the
**redacted** secrets status (`<set>`/`<unset>` — values are never displayed,
logged or rendered anywhere).

## CLI ↔ TUI parity matrix

The table maps interactive workflows to TUI keys. Run `llmmgr verify` and
`llmmgr catalog check` from the CLI. Use `catalog check --require` to test
whether a model exposes a particular route.

| CLI command | TUI tab | Keys |
| --- | --- | --- |
| `llmmgr version` | Config | view |
| `llmmgr run <ref>` | Models / Dashboard / Catalog / Aliases | `r` / `n` / `r` (full run form) / `r` |
| `llmmgr serve` | Dashboard / Config | `s` start, `S` launch options, `C` saved defaults |
| `llmmgr cluster status` | Dashboard / Config | `c` monitor, `v` nodes or models |
| interactive chat (`/v1/chat/completions`) | Infer | `i`/`Enter` prompt, `t` target, `m` model, `p` params, `x` abort |
| `llmmgr search <query>` | Hub | `s` / `/` |
| `llmmgr quants <ref\|alias>` | Hub / Aliases | `Enter`, `q` / `q`, `Enter` (global rows) |
| `llmmgr pull <ref>` | Models / Hub / Hub → Downloads / Catalog / Aliases | `p` (Downloads: live progress, pause/resume, stop) |
| `llmmgr import <file\|dir>` | Models | `i` |
| `llmmgr import --scan <dir>` | Models | `I` (dry-run preview → bulk import) |
| `llmmgr list` | Models | view |
| `llmmgr inspect <ref>` | Models | `Enter` / `s` |
| `llmmgr rm <ref>` | Models | `d` |
| `llmmgr ps` | Dashboard | Instances (ps) table |
| `llmmgr logs` / `logs rm` / `logs prune` | Logs | `Enter` (also Dashboard `l`), `d` delete, `P` prune |
| `llmmgr engine list` | Engines | view |
| `llmmgr engine external list` / `show` / `explain` / `validate` | Engines | `v` (external view), `Enter` (show), `e` (explain). Reloading validates `external-engines.toml`. |
| `llmmgr engine install` / `install-prebuilt` | Engines | `I` (registry), recipes `Enter`/`a`/`i`/`I` |
| `llmmgr engine recipes` | Engines | `v` (recipes view) |
| `llmmgr engine update` | Engines | `U` selected / `W` all |
| `llmmgr engine activate` / `deactivate` / `rm` | Engines | `A` activate, `D` deactivate, `d` delete |
| `llmmgr engine pin` / `unpin` | Engines | `p` / `u` |
| `llmmgr engine rollback` | Engines | `b` |
| `llmmgr engine prune` | Engines | `P` |
| `llmmgr engine build` | Engines | `B` (recipe file or `--staged-dir`) |
| `llmmgr engine export` / `import` | Engines | `x` / `m` |
| `llmmgr catalog add` / `list` / `rm` | Catalog / Aliases | `n` / view / `d` (+ `e`, `c` clone, `t`, `Enter`, `r`) / `C`, `e`, `d`, `Enter`, `r`, `t` on `catalog` rows |
| `llmmgr profile list` / `show` / `set` / `rm` | Aliases & Profiles | profiles view: view / `Enter`, `n`+`e`, `d` |
| `llmmgr bench` (run, list) | Bench | `b`, view |
| `llmmgr bench import-community` | Bench | `c` |
| `llmmgr optimize <model>` | Bench / Models | `o` |
| `config.toml` & `[paths]` editing | Config | `e` (config), `p` (storage paths) |
| `aliases.toml` CRUD | Aliases & Profiles | aliases view (`global` rows: `n`, `e`, `d`) |
| registry overrides (`--registry-url` etc.) | Config | `R` |

## Architecture, state & security guarantees

- **One implementation**: the TUI reuses the exact frozen internal packages
  the CLI uses (`modelstore`, `engines/{adapters,supervisor,installer,
  resolver,index}`, `router`, `bench`, `profiles`, `config`,
  `catalog/aliases`, `hwdetect`, `store`, `download`) — it never forks CLI
  behavior and never imports the `cmd` package.
- **Same state**: the five schema-1 JSON state files (`knownRecipes.json`,
  `downloadableModels.json`, `modelInventory.json`, `engineList.json`,
  `engineInventory.json`) plus atomic, validated TOML writes for
  `config.toml`, `aliases.toml`, `profiles.toml`, `external-engines.toml`
  and optional private `credentials.toml`. For reattachment, provide the
  running router's API key through the environment or saved credentials.
- **Strict no-download router**: the TUI's serve catalog resolves with
  `AllowAcquire=false` — exactly like `llmmgr serve`, it never downloads.
- Non-loopback binds require a bearer API key. Network clusters require
  a separate shared token.
- Credential fields are masked (`•`). The TUI keeps credentials out of logs,
  command arguments, session metadata and `config.toml`.
- **Lease safety**: external processes are only signalled after PID **and**
  process-start-time verification (recycled PIDs are refused).
- **Static binary**: `CGO_ENABLED=0`, fully static ELF (zero `DT_NEEDED`),
  enforced by the `verify-elf` gate in the Nix build.
