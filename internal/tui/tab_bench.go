package tui

// Bench tab: the full `llmmgr bench` surface (run with every flag, list
// with the --model filter, import-community with --sig) and `llmmgr
// optimize` (goal, profiles, engine, engine-bin, sizing, --save-profile,
// --force) with the ranked comparison report.

import (
	"context"
	"fmt"
	"strings"

	tea "github.com/charmbracelet/bubbletea"
	"github.com/mavericm1/llm-manager/internal/bench"
	"github.com/mavericm1/llm-manager/internal/config"
)

// benchState is the bench tab state.
type benchState struct {
	records []bench.Record
	cursor  int
	filter  string
	loaded  bool
}

// refreshBench reloads the benchmark records.
func (m *Model) refreshBench() tea.Cmd {
	svc := m.svc
	filter := m.bench.filter
	return m.startJob("bench list", func(ctx context.Context, _ jobEmitter) (any, error) {
		return svc.ListBenchRecords(ctx, filter)
	}, func(value any, err error) tea.Cmd {
		if err != nil {
			m.setStatusErr("bench: %v", err)
			return nil
		}
		m.bench.records, _ = value.([]bench.Record)
		m.bench.loaded = true
		if m.bench.cursor >= len(m.bench.records) {
			m.bench.cursor = max(0, len(m.bench.records)-1)
		}
		return nil
	})
}

// selectedBenchRecord returns the cursor-selected record.
func (m *Model) selectedBenchRecord() (bench.Record, bool) {
	if m.bench.cursor >= len(m.bench.records) {
		return bench.Record{}, false
	}
	return m.bench.records[m.bench.cursor], true
}

// updateBench routes the bench tab keys.
func (m *Model) updateBench(key tea.KeyMsg) (tea.Model, tea.Cmd) {
	count := len(m.bench.records)
	switch key.String() {
	case "j", "down":
		if m.bench.cursor < count-1 {
			m.bench.cursor++
		}
		return m, nil
	case "k", "up":
		if m.bench.cursor > 0 {
			m.bench.cursor--
		}
		return m, nil
	case "g":
		m.bench.cursor = 0
		return m, nil
	case "G":
		if count > 0 {
			m.bench.cursor = count - 1
		}
		return m, nil
	case "/":
		m.inputMode = "filter bench records"
		m.input.SetValue(m.bench.filter)
		m.input.Focus()
		return m, nil
	case "b": // run a benchmark
		prefill := ""
		if rec, ok := m.selectedBenchRecord(); ok {
			prefill = rec.ModelRef
		}
		return m, m.openBenchForm(prefill)
	case "o": // optimize
		prefill := ""
		if rec, ok := m.selectedBenchRecord(); ok {
			prefill = rec.ModelRef
		}
		return m, m.openOptimizeForm(prefill)
	case "c": // import a signed community bundle
		return m, m.openCommunityImportForm()
	case "enter": // record detail
		if rec, ok := m.selectedBenchRecord(); ok {
			m.openModal(newViewerModal("Benchmark Record", formatBenchRecord(rec), m.width, m.height))
		}
		return m, nil
	case "r": // refresh
		return m, m.refreshTab()
	}
	return m, nil
}

// formatBenchRecord renders one benchmark record.
func formatBenchRecord(rec bench.Record) string {
	var b strings.Builder
	fmt.Fprintf(&b, "model:    %s\n", rec.ModelRef)
	fmt.Fprintf(&b, "engine:   %s %s (%s, %s)\n", rec.EngineName, rec.EngineVariant, orDash(rec.EngineBackend), rec.EngineOrigin)
	fmt.Fprintf(&b, "profile:  %s\n", orDash(rec.ProfileName))
	fmt.Fprintf(&b, "method:   %s\n", rec.Key.Method)
	fmt.Fprintf(&b, "runs:     %d\n", rec.Runs)
	fmt.Fprintf(&b, "measured: %s\n\n", rec.MeasuredAt)
	b.WriteString(formatBenchMetrics(rec.Metrics))
	b.WriteString("\nkey:\n")
	fmt.Fprintf(&b, "  model set:   %s\n  engine:      %s\n  executable:  %s\n  profile fp:  %s\n  hardware fp: %s\n  prompt/gen:  %d/%d\n",
		ShortDigest(rec.Key.ModelSetDigest), ShortDigest(rec.Key.EngineDigest), ShortDigest(rec.Key.ExecutableSHA256),
		ShortDigest(rec.Key.ProfileFingerprint), ShortDigest(rec.Key.HardwareFingerprint),
		rec.Key.PromptTokens, rec.Key.GenTokens)
	return b.String()
}

// formatBenchMetrics renders the median metrics of one record.
func formatBenchMetrics(mt bench.Metrics) string {
	var b strings.Builder
	b.WriteString("metrics (median):\n")
	fmt.Fprintf(&b, "  cold load:      %.0f ms\n", mt.ColdLoadMs)
	fmt.Fprintf(&b, "  TTFT:           %.1f ms\n", mt.TTFTMs)
	fmt.Fprintf(&b, "  prefill:        %.1f tok/s\n", mt.PrefillTokensPerSec)
	fmt.Fprintf(&b, "  generation:     %.1f tok/s\n", mt.GenTokensPerSec)
	fmt.Fprintf(&b, "  end-to-end:     %.0f ms\n", mt.EndToEndMs)
	fmt.Fprintf(&b, "  peak RSS:       %s\n", humanBytesOrUnknown(int64(mt.PeakRSSBytes)))
	fmt.Fprintf(&b, "  peak VRAM:      %s\n\n", humanBytesOrUnknown(int64(mt.PeakVRAMBytes)))
	return b.String()
}

// openBenchForm opens the full bench form (every `llmmgr bench` flag).
func (m *Model) openBenchForm(prefill string) tea.Cmd {
	modelField := attachModelPicker(
		newRequiredTextField("model", prefill, "local model ref (never pulls) · Ctrl+L or [Pick] to choose"),
		func(m *Model, fm *formModal) tea.Cmd {
			return m.openRefModelPicker(fm, "Select Local Model (bench)", "model")
		},
	)
	fields := []formField{
		modelField,
		newTextField("engine", "auto", "engine family: auto, managed family, or external:<name>"),
		newTextField("variant", "", "explicit engine variant filter"),
		newChoiceField("backend", backendOptions, 0),
		newTextField("engine-bin", "", "external engine binary (absolute path)"),
		newTextField("profile", "", "named runtime profile (explicit fields override it)"),
	}
	fields = append(fields, runtimeFormFields()...)
	fields = append(fields,
		newTextField("prompt-tokens", fmt.Sprintf("%d", bench.DefaultPromptTokens), "synthetic prompt size"),
		newTextField("gen-tokens", fmt.Sprintf("%d", bench.DefaultGenTokens), "generated tokens per completion"),
		newTextField("runs", fmt.Sprintf("%d", bench.DefaultRuns), "measured iterations"),
		newTextField("warmup", fmt.Sprintf("%d", bench.DefaultWarmup), "unrecorded warmup completions"),
		newTextField("llama-bench", "", "llama-bench binary path (kernel throughput instead of the server API)"),
		newBoolField("no-save", false),
	)
	f := &formModal{
		title:  "Benchmark — every llmmgr bench flag",
		fields: fields,
		onSubmit: func(m *Model, values map[string]string, checks map[string]bool, choices map[string]int) tea.Cmd {
			opts := BenchRunOpts{
				Query:        strings.TrimSpace(values["model"]),
				EngineFamily: strings.TrimSpace(values["engine"]),
				Variant:      strings.TrimSpace(values["variant"]),
				Backend:      values["backend"],
				EngineBin:    strings.TrimSpace(values["engine-bin"]),
				ProfileName:  strings.TrimSpace(values["profile"]),
				LlamaBench:   strings.TrimSpace(values["llama-bench"]),
				NoSave:       checks["no-save"],
			}
			if opts.Backend == "(any)" {
				opts.Backend = ""
			}
			if opts.EngineFamily == "" {
				opts.EngineFamily = "auto"
			}
			if config.IsExternalEnginePolicy(opts.EngineFamily) && opts.EngineBin != "" {
				m.setStatusErr("bench: --engine %s cannot be combined with --engine-bin (use the engine's executable in external-engines.toml)", opts.EngineFamily)
				return nil
			}
			if config.IsExternalEnginePolicy(opts.EngineFamily) && opts.LlamaBench != "" {
				m.setStatusErr("bench: --llama-bench cannot be used with external engine %s", opts.EngineFamily)
				return nil
			}
			rtOpts, err := runtimeOptionsFromForm(values, checks)
			if err != nil {
				m.setStatusErr("%v", err)
				return nil
			}
			opts.Options = rtOpts
			for _, spec := range []struct {
				label     string
				dst       *int
				def       int
				allowZero bool
			}{
				{"prompt-tokens", &opts.PromptTokens, bench.DefaultPromptTokens, false},
				{"gen-tokens", &opts.GenTokens, bench.DefaultGenTokens, false},
				{"runs", &opts.Runs, bench.DefaultRuns, false},
				{"warmup", &opts.Warmup, bench.DefaultWarmup, true},
			} {
				raw := strings.TrimSpace(values[spec.label])
				if raw == "" {
					*spec.dst = spec.def
					continue
				}
				n, perr := parseOptInt(spec.label, raw)
				if perr != nil {
					m.setStatusErr("%v", perr)
					return nil
				}
				if n == 0 && !spec.allowZero {
					n = spec.def
				}
				*spec.dst = n
			}
			if opts.PromptTokens < 1 || opts.GenTokens < 1 || opts.Runs < 1 || opts.Warmup < 0 {
				m.setStatusErr("bench: prompt-tokens/gen-tokens/runs must be >= 1 and warmup >= 0")
				return nil
			}
			if opts.Query == "" {
				m.setStatusErr("bench: model reference is required")
				return nil
			}
			svc := m.svc
			return m.startJob("bench "+opts.Query, func(ctx context.Context, emit jobEmitter) (any, error) {
				emit("measuring", "engine + profile matrix", -1, 0, 0)
				return svc.RunBenchmark(ctx, opts)
			}, func(value any, err error) tea.Cmd {
				if err != nil {
					m.setStatusErr("bench: %v", err)
					return nil
				}
				rec, _ := value.(bench.Record)
				m.setStatus("bench %s: %.1f gen tok/s, TTFT %.1f ms", rec.ModelRef,
					rec.Metrics.GenTokensPerSec, rec.Metrics.TTFTMs)
				return m.refreshBench()
			})
		},
	}
	return m.openModal(f)
}

// openOptimizeForm opens the full optimize form (every `llmmgr optimize`
// flag).
func (m *Model) openOptimizeForm(prefill string) tea.Cmd {
	goals := []string{string(bench.GoalBalanced), string(bench.GoalThroughput), string(bench.GoalLatency), string(bench.GoalMemory)}
	modelField := attachModelPicker(
		newRequiredTextField("model", prefill, "local model ref · Ctrl+L or [Pick] to choose"),
		func(m *Model, fm *formModal) tea.Cmd {
			return m.openRefModelPicker(fm, "Select Local Model (optimize)", "model")
		},
	)
	fields := []formField{
		modelField,
		newChoiceField("goal", goals, 0),
		newTextField("profiles", "", "comma-separated named profiles (empty = conservative built-in candidates)"),
		newTextField("engine", "auto", "all managed engines (auto), explicit family, or external:<name>"),
		newTextField("engine-bin", "", "external engine binary (absolute path)"),
		newTextField("prompt-tokens", "32", "synthetic prompt size"),
		newTextField("gen-tokens", "32", "generated tokens per completion"),
		newTextField("runs", "2", "measured iterations"),
		newTextField("warmup", "1", "unrecorded warmup completions"),
		newTextField("save-profile", "", "save the winning options as this named profile"),
		newBoolField("force", false),
	}
	f := &formModal{
		title:  "Optimize — every llmmgr optimize flag",
		fields: fields,
		onSubmit: func(m *Model, values map[string]string, checks map[string]bool, choices map[string]int) tea.Cmd {
			goal, err := bench.ParseGoal(values["goal"])
			if err != nil {
				m.setStatusErr("%v", err)
				return nil
			}
			opts := OptimizeOpts{
				Query:     strings.TrimSpace(values["model"]),
				Goal:      goal,
				Engine:    strings.TrimSpace(values["engine"]),
				EngineBin: strings.TrimSpace(values["engine-bin"]),
				Force:     checks["force"],
			}
			if opts.Engine == "" || opts.Engine == "auto" {
				opts.Engine = ""
			}
			if config.IsExternalEnginePolicy(opts.Engine) && opts.EngineBin != "" {
				m.setStatusErr("optimize: --engine %s cannot be combined with --engine-bin (use the engine's executable in external-engines.toml)", opts.Engine)
				return nil
			}
			opts.ProfileNames = parseCSV(values["profiles"])
			opts.SaveProfileName = strings.TrimSpace(values["save-profile"])
			for _, spec := range []struct {
				label string
				dst   *int
			}{
				{"prompt-tokens", &opts.PromptTokens},
				{"gen-tokens", &opts.GenTokens},
				{"runs", &opts.Runs},
				{"warmup", &opts.Warmup},
			} {
				n, perr := parseOptInt(spec.label, values[spec.label])
				if perr != nil {
					m.setStatusErr("%v", perr)
					return nil
				}
				*spec.dst = n
			}
			if opts.Query == "" {
				m.setStatusErr("optimize: model reference is required")
				return nil
			}
			svc := m.svc
			return m.startJob("optimize "+opts.Query, func(ctx context.Context, emit jobEmitter) (any, error) {
				emit("measuring", "engine × profile candidates", -1, 0, 0)
				return svc.RunOptimize(ctx, opts)
			}, func(value any, err error) tea.Cmd {
				if err != nil {
					m.setStatusErr("optimize: %v", err)
					return nil
				}
				report, _ := value.(bench.OptimizeReport)
				cmd := m.openModal(newViewerModal("Optimize Report — "+opts.Query, formatOptimizeReport(report), m.width, m.height))
				return tea.Batch(cmd, m.refreshBench())
			})
		},
	}
	return m.openModal(f)
}

// formatOptimizeReport renders the ranked comparison table and the
// recommendation.
func formatOptimizeReport(report bench.OptimizeReport) string {
	var b strings.Builder
	fmt.Fprintf(&b, "goal:      %s\n", report.Goal)
	fmt.Fprintf(&b, "hardware:  %s\n", ShortDigest(report.HardwareFingerprint))
	fmt.Fprintf(&b, "model:     %s\n\n", ShortDigest(report.ModelSetDigest))
	if report.Recommended != nil {
		rec := report.Recommended.Record
		b.WriteString("recommendation:\n")
		fmt.Fprintf(&b, "  %s — %s %s\n", rec.ModelRef, rec.EngineName, rec.EngineVariant)
		fmt.Fprintf(&b, "  profile: %s · score %.3f\n", orDash(rec.ProfileName), report.Recommended.Score)
		fmt.Fprintf(&b, "  %s\n\n", report.Recommended.Reason)
	}
	b.WriteString("ranking:\n")
	for _, r := range report.Ranked {
		rec := r.Record
		fmt.Fprintf(&b, "  #%d %-40s %6.1f gen tok/s · TTFT %7.1f ms · score %.3f\n",
			r.Rank, truncateString(rec.EngineName+"/"+rec.EngineVariant+":"+orDash(rec.ProfileName), 40),
			rec.Metrics.GenTokensPerSec, rec.Metrics.TTFTMs, r.Score)
	}
	if len(report.Failures) > 0 {
		b.WriteString("\nfailures:\n")
		for _, f := range report.Failures {
			fmt.Fprintf(&b, "  %s: %s\n", f.Label, f.Reason)
		}
	}
	return b.String()
}

// truncateString bounds a string to n runes.
func truncateString(s string, n int) string {
	r := []rune(s)
	if len(r) <= n {
		return s
	}
	return string(r[:n-1]) + "…"
}

// openCommunityImportForm imports a signed community benchmark bundle
// (`bench import-community <bundle.json> --sig`).
func (m *Model) openCommunityImportForm() tea.Cmd {
	f := &formModal{
		title: "Import community benchmark bundle",
		fields: []formField{
			newRequiredTextField("bundle", "", "bundle.json path (required)"),
			newTextField("sig", "", "detached Minisign signature (default: <bundle>.minisig)"),
		},
		onSubmit: func(m *Model, values map[string]string, _ map[string]bool, _ map[string]int) tea.Cmd {
			bundle := strings.TrimSpace(values["bundle"])
			if bundle == "" {
				m.setStatusErr("import-community: bundle path is required")
				return nil
			}
			svc := m.svc
			sig := strings.TrimSpace(values["sig"])
			return m.startJob("import-community", func(ctx context.Context, _ jobEmitter) (any, error) {
				return svc.ImportCommunityBench(ctx, bundle, sig)
			}, func(value any, err error) tea.Cmd {
				if err != nil {
					m.setStatusErr("import-community: %v", err)
					return nil
				}
				b, _ := value.(bench.CommunityBundle)
				m.setStatus("imported community bundle: %d submission(s), expires %s",
					len(b.Submissions), b.Expires)
				return nil
			})
		},
	}
	return m.openModal(f)
}

// viewBench renders the benchmark records table.
func (m *Model) viewBench() string {
	header := ""
	if m.bench.filter != "" {
		header = mutedStyle.Render(truncateLine("filter: "+m.bench.filter+"  (/ to edit)", m.paneTableWidth())) + "\n"
	}
	rows := make([][]string, 0, len(m.bench.records))
	for _, rec := range m.bench.records {
		rows = append(rows, []string{
			rec.ModelRef,
			rec.EngineName + "/" + rec.EngineVariant,
			orDash(rec.EngineBackend),
			fmt.Sprintf("%.1f", rec.Metrics.GenTokensPerSec),
			fmt.Sprintf("%.1f", rec.Metrics.PrefillTokensPerSec),
			fmt.Sprintf("%.1f", rec.Metrics.TTFTMs),
			rec.Key.Method,
			orDash(rec.ProfileName),
			rec.MeasuredAt,
		})
	}
	if !m.bench.loaded {
		return pane("Benchmarks", true, header+mutedStyle.Render("  loading…"), m.width, m.bodyBudget())
	}
	return pane("Benchmarks (bench list — b run · o optimize · c import-community)", true, header+renderTable(
		[]string{"model", "engine", "backend", "gen tok/s", "prefill tok/s", "ttft ms", "method", "profile", "measured"},
		rows, m.bench.cursor, m.tableRows(), m.paneTableWidth()), m.width, m.bodyBudget())
}
