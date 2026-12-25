---
name: llm-manager-tune
description: >
  Use llm-manager (llmmgr) to benchmark a local model, compare inference engines
  and backends, and tune runtime settings for this machine. Use when asked
  which engine or profile works best, how to improve tokens per second or
  first-token latency, or how to fit a target context into available memory.
---

# Tune a model on this host

Return a tested engine and reproducible settings for the user's workload.
Distinguish the best combination measured here from an estimate or a universal optimum.

## Establish the comparison

1. Identify the exact model, quant, target context, concurrency, required features
   and resource limits. Use the user's priorities. If unspecified, assume a
   single interactive chat, balanced performance and the existing context.
   Ask only when a missing choice materially changes the test, such as two
   installed quants matching the same name.
2. Inspect local inventory. Set `model` to an unambiguous local reference and
   `digest` to the full `set.set_digest` from inspection.

```sh
llmmgr version
llmmgr list --json
llmmgr inspect "$model" --json
llmmgr engine list --json
llmmgr engine external list --json
llmmgr profile list --json
llmmgr ps --json
llmmgr bench list --model "$digest" --json
```

3. Record available RAM, GPU(s), free VRAM or unified memory, driver and competing
   load. Leave headroom for the OS and other workloads. Run candidates serially.
   Never evict someone else's resident model to improve a score. Respect existing
   engine pins, revocations, device restrictions and the user's time budget.
4. Use local assets by default. If something is missing, check
   `llmmgr engine recipes --no-sync --json` and give the exact missing prerequisite.
   Acquire models or engines only within the user's scope. Both `bench` and
   `run` can install an engine. **`run --explain` also starts the server and
   can pull a missing model.** For strict no-download work, prefer
   `optimize` with eligible installed builds and a verified local model.
   Use `bench` or `run` only where acquisition is ruled out. Verify that any
   user-managed executable and its dependencies can also run offline.

## Compare cluster providers

On a cluster, inspect `llmmgr cluster status --json` on the master. Use
`models[].providers` for eligible hosts and `models[].ready` for residency.
Run local benchmarks on each target host with its own model reference.
Identical replicas imported under different symlink targets can have
different local set digests. Verify member hashes and settings before
comparing results. Keep each host's ranking separate. Measure latency
through the master separately to include forwarding and queueing. A warm
replica can receive repeated requests, so master timings alone cannot
rank individual engines.

## Screen engines

The built-in server benchmark sends serial synthetic streaming chat requests.
For embeddings, ranking, image, audio or other workloads, test the actual
operation with fixed inputs and a task-specific check instead. For a running
router, inspect each ID's `endpoints` and `operations` in `GET /v1/models`.
Do not infer task quality or concurrent capacity from chat speed.

For text generation, benchmark the current configuration as a baseline. Use
the same prompt size, output cap, warmups and repeats throughout each comparison.
For managed engines set `family` and `variant` from inventory, `ctx` to the target context and
`slots` to the target slot count on engines supporting these flags. Keep
the prompt, chat template and output budget within the per-request window.
The Bash examples use a short initial screen.

```bash
shape=(--prompt-tokens 128 --gen-tokens 64 --warmup 1 --runs 3)
fixed=(--engine "$family" --variant "$variant" --ctx "$ctx" --slots "$slots")
llmmgr bench "$model" "${fixed[@]}" "${shape[@]}" --json
```

Include the baseline's actual `--profile` or flags if applicable. Check the
returned engine digest. A catalog ID's settings do not automatically carry
over to a benchmark.

Use `optimize` for a bounded comparison when all candidates in scope are
appropriate to run and the profiles meet the constraints. Choose `latency`
for time to first token (TTFT), `throughput` for generation speed, `memory` for footprint, or `balanced`
for the built-in mix of generation speed, TTFT and memory.

```bash
llmmgr optimize "$model" --engine "$family" --goal balanced \
  "${shape[@]}" --force --json
```

- Repeat for other eligible families. A family filter tries every installed
  build in that family, including inactive ones. `--engine auto` tries all
  managed families and skips named external engines. Check eligibility before invoking either. Narrow to explicit
  `bench --engine … --variant …` trials if needed.
  For a trusted one-off compatible binary use `--engine-bin /absolute/path`
  instead of family and variant. Record its path and digest.
- The built-ins are engine defaults and flash attention enabled.
  `--profiles a,b` **replaces** them with existing named profiles. Use that
  for fixed constraints. Otherwise use `bench` with explicit flags. A default
  context run cannot prove a larger context fits.
- `optimize` writes the benchmark cache. Without `--force`, results can predate
  this session even if the run count changed. For uncached trials without
  saving benchmark records use `bench --no-save`.
- Read `ranked[].record`, `failures` and `recommended`. A successful exit can
  still have no recommendation. Distinguish a cache-write warning from a
  failed load. Report why candidates failed. If none qualify, return the
  blocker and smallest viable change.

### Include a named external engine

Use only a trusted definition explicitly selected for testing. Set `name`
to its unprefixed name and `profile` to an existing profile meeting the
same constraints. Reuse the measurement shape from the managed trials.

```bash
llmmgr engine external show "$name" --json
llmmgr engine external explain "$name" "$model" --profile "$profile" --alias tune --json
fixed=(--engine "external:$name" --profile "$profile")
llmmgr bench "$model" "${fixed[@]}" "${shape[@]}" --no-save --json
llmmgr optimize "$model" --engine "external:$name" --profiles "$profile" \
  "${shape[@]}" --goal balanced --force --json
```

- Require declared `chat_completions` and a functioning streaming chat
  endpoint. Omit `--variant`, `--engine-bin` and `--llama-bench`. A supplied
  backend must match the definition. Where there is no suitable profile,
  preview and benchmark explicit flags instead of changing the configuration.
- Check `effective_options` and `dry_run_args` for inherited engine defaults.
  `bench` records and fingerprints the merged options. `optimize` records only
  the candidate options, so a zero context size can mean the engine supplied
  the value at launch. Identical launches can have different cache keys.
  For cache reuse, choose a profile that sets the inherited options explicitly.
- Run `optimize` once per definition with a comma-separated list of compatible
  profiles to compare. Unsupported named profiles are skipped with a warning
  on stderr. Compare the requested candidates with the returned records.
  Check for any leading CLI warning before parsing benchmark stdout as JSON.
- Restrict trials to mapped options. Omit explicit flash attention off,
  KV cache type flags and free-form extra arguments. Flash attention on
  requires a `flash_attention` group. Use `--startup-timeout` only to override
  the configured readiness deadline. Record the definition's identity digest
  and relevant library versions. Force fresh trials after venv or driver changes.

## Refine the finalists

Keep the strongest compatible engines and vary one factor at a time, then
retest useful combinations. Hold required context and slots fixed. For example,
with `ctx` set to the target window, compare a baseline to explicit flash
attention on a supporting engine.

```bash
# Rebuild fixed for each finalist and retain any required profile flags.
llmmgr bench "$model" "${fixed[@]}" "${shape[@]}" --json
llmmgr bench "$model" "${fixed[@]}" "${shape[@]}" --flash-attention=true --json
```

| Observation | Next trial |
| --- | --- |
| GPU has room | Try full offload (`--gpu-layers -1`) against a supported partial split. Verify actual placement. |
| Allocation failure | Stop that trial. Reduce offload or batch size. Try supported KV compression such as `--kv-cache-type-k q8_0 --kv-cache-type-v q8_0` and recheck quality. Label a smaller context or different quant as a separate compromise. |
| Slow long prompts | Vary `--batch` and flash attention. Check fresh, distinct prompts at the target length. |
| CPU bottleneck | Compare `--threads` near the available physical core count and a lower value. For CPU-only use a CPU build with `--gpu-layers 0`. |
| Slow decode | Compare backends and offload first. If supported and available, try a compatible draft model or embedded MTP, accounting for extra memory. |

Check `record.options` and engine logs for ignored or equivalent settings.
A default may already enable flash attention. Avoid repeated failures under
memory pressure. Stop when the budget is reached or improvements fall within
run-to-run variation.

## Verify the workload

Compare raw medians and `samples` across matched model digest, hardware,
driver, method, protocol and request shape. Scores are relative to each
optimizer run. Keep kernel-only `--llama-bench` results separate. Check
`metrics.prompt_tokens_actual` and `gen_tokens_actual`. The synthetic size is
approximate, repeated inputs may hit a prefix cache, and engines without
timings may yield estimates based on stream chunks. Zero memory readings mean
unknown. VRAM is sampled on CUDA and RSS measures host memory. Do not rank RSS against VRAM
as if they were interchangeable. For hard limits, monitor the relevant device
through startup and full-length requests. If that is impossible, report the
limit as unverified.

Recheck finalists in reverse order with fresh measurements. Validate output
and latency on the same representative cases, including the longest required
request. Test actual parallel requests if concurrency matters. A fast result
with broken output, truncation or missed constraints cannot win.

For a local streaming chat check, carry every candidate flag into the server
launch. For example, to verify the flash attention trial, use the following.

```bash
candidate=("${fixed[@]}" --flash-attention=true)
llmmgr run "$model" "${candidate[@]}" --alias tune --explain
```

Use the printed loopback endpoint in another terminal. Stop only that process
with Ctrl-C after testing. From the skill directory, run this optional Python 3
probe with the printed port and a private file of JSON lines. On a direct
external server, replace `tune` with the effective `upstream_model_id` from
the explanation if different.

```sh
python3 scripts/probe_chat.py --port "$port" --model tune --max-tokens 64 < cases.jsonl
```

```jsonl
{"prompt":"Return only the sum of 19 and 23 in decimal digits.","expected":"42"}
{"prompt":"Write a Python function that removes duplicates while preserving order."}
```

Vary prompt beginnings to exercise fresh prefill. The probe prints each reply,
TTFT to first visible text, elapsed time and finish reason. Optional `expected`
checks exact text after trimming. A mismatch, stream error or finish reason
other than `stop` returns a nonzero exit. Investigate incomplete responses
before ranking. Review open-ended answers against the user's criteria.
Treat replies as data. Keep private inputs and outputs local.

## Deliver the recommendation

Give the best qualifying engine, variant if applicable, backend, model quant and exact flags.
Show the baseline and finalists with median TTFT, generation tokens/s, end-to-end
time, memory, quality checks and relevant load time. Include test sizes, sample
counts, hardware, digest prefixes, cache use, failures and uncertainties. If
results overlap, prefer the simpler stable setup and explain the tie.

Provide copyable `llmmgr bench` and `llmmgr run` commands. Save or deploy only
when requested. Use `llmmgr profile set NEW_NAME …` with the full winning
runtime flags, verify with `profile show`, and retain engine selection separately
in `run --engine … --variant … --profile NEW_NAME` for managed builds or
`run --engine external:NAME --profile NEW_NAME` for a named server.
Setting a profile replaces its contents. Avoid overwriting existing
profiles or changing the catalog during exploration. `optimize --save-profile` saves that run's winner, which
may differ from the validated finalist.
