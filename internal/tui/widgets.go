package tui

// Shared UI widgets: the compact table renderer, the runtime-option form
// fields (the exact CLI runtime flag surface) and the shared run/pull form
// builders used across tabs.

import (
	"context"
	"errors"
	"fmt"
	"slices"
	"sort"
	"strconv"
	"strings"
	"time"
	"unicode/utf8"

	tea "github.com/charmbracelet/bubbletea"
	"github.com/mavericm1/llm-manager/internal/catalog/aliases"
	"github.com/mavericm1/llm-manager/internal/config"
	"github.com/mavericm1/llm-manager/internal/engines/adapters"
	"github.com/mavericm1/llm-manager/internal/modelstore"
	"github.com/mavericm1/llm-manager/internal/profiles"
	"github.com/mavericm1/llm-manager/internal/store"
)

// kvCacheTypeOptions is the frozen KV-cache vocabulary of the CLI's
// --kv-cache-type-k/-v flags ("default" = engine default).
var kvCacheTypeOptions = []string{"default", "f32", "f16", "bf16", "q8_0", "q5_1", "q5_0", "q4_1", "q4_0", "iq4_nl", "sjkvarn4"}

// backendOptions is the backend filter vocabulary ("(any)" = no filter).
var backendOptions = []string{"(any)", "cpu", "cuda", "vulkan", "sycl", "rocm", "metal"}

// flashAttentionOptions is the tri-state flash-attention vocabulary.
var flashAttentionOptions = []string{"engine default", "on", "off"}

// tableMinColWidth is the hard floor of a shrunken table column; a second,
// lower floor (tableMinColWidthTight) applies when the table is still too
// wide after every column hit the first floor.
const (
	tableMinColWidth      = 6
	tableMinColWidthTight = 4
	spaces64              = "                                                                "
)

func writeSpaces(b *strings.Builder, n int) {
	for n > len(spaces64) {
		b.WriteString(spaces64)
		n -= len(spaces64)
	}
	if n > 0 {
		b.WriteString(spaces64[:n])
	}
}

// renderTable renders a fixed-column table with a selection cursor. Rows
// are rendered with at most maxRows entries (the cursor is always kept
// visible by scrolling the window). Column widths are computed ONCE across
// the header and the visible rows, so every line is aligned; over-long
// cells are ANSI-safe clipped to their column width.
//
// maxWidth is the exact inner-width budget of the enclosing pane (<= 0
// disables clamping): while the total rendered width exceeds maxWidth the
// widest shrinkable column is decremented by one, so EVERY rendered line
// satisfies lipgloss.Width(line) <= maxWidth and NO row ever wraps onto a
// second line inside the pane border.
func renderTable(headers []string, rows [][]string, cursor, maxRows, maxWidth int) string {
	if maxRows <= 0 {
		maxRows = 10
	}
	if len(rows) == 0 {
		return mutedStyle.Render("  (empty)")
	}
	// Scroll window keeps the cursor visible — the SAME helper the mouse
	// row hit-testing uses (mouse.go), so clicks never drift from render.
	start, end := tableScrollWindow(cursor, len(rows), maxRows)
	visible := rows[start:end]

	// Shared column widths (header + visible rows), caching each cell's
	// measured display width so cells are measured once instead of 3x.
	cols := len(headers)
	for _, row := range visible {
		if len(row) > cols {
			cols = len(row)
		}
	}
	widths := make([]int, cols)
	hasHeaders := len(headers) > 0
	rowCount := len(visible)
	if hasHeaders {
		rowCount++
	}
	cellWidths := make([]int, rowCount*cols)
	offset := 0
	if hasHeaders {
		for i, c := range headers {
			l := lipglossWidth(c)
			cellWidths[i] = l
			if l > widths[i] {
				widths[i] = l
			}
		}
		offset = cols
	}
	for r, row := range visible {
		base := offset + r*cols
		for i, c := range row {
			l := lipglossWidth(c)
			cellWidths[base+i] = l
			if l > widths[i] {
				widths[i] = l
			}
		}
	}
	clampColumnWidths(widths, maxWidth)

	writeCells := func(dst *strings.Builder, cells []string, measured []int) {
		for i, colW := range widths {
			cell := ""
			cw := 0
			if i < len(cells) {
				cell, cw = clipCellANSIWidth(cells[i], measured[i], colW)
			}
			dst.WriteString(cell)
			if i < cols-1 {
				if pad := colW - cw; pad > 0 {
					writeSpaces(dst, pad)
				}
				dst.WriteString("  ")
			}
		}
	}

	totalW := tableTotalWidth(widths)
	var b strings.Builder
	b.Grow((rowCount + 1) * (totalW + 16))
	var lineBuf strings.Builder
	lineBuf.Grow(totalW + 32)

	if hasHeaders {
		lineBuf.WriteString("  ")
		writeCells(&lineBuf, headers, cellWidths[:cols])
		b.WriteString(tableHeaderStyle.Render(lineBuf.String()))
		b.WriteByte('\n')
	}
	for i, row := range visible {
		measured := cellWidths[offset+i*cols : offset+(i+1)*cols]
		if start+i == cursor {
			lineBuf.Reset()
			writeCells(&lineBuf, row, measured)
			line := lineBuf.String()
			b.WriteString(selectedRowStyle.Render("› " + strings.TrimPrefix(line, "  ")))
			b.WriteByte('\n')
		} else {
			b.WriteString("  ")
			writeCells(&b, row, measured)
			b.WriteByte('\n')
		}
	}
	if start > 0 || end < len(rows) {
		b.WriteString(mutedStyle.Render(fmt.Sprintf("  %d-%d of %d", start+1, end, len(rows))))
		b.WriteByte('\n')
	}
	return b.String()
}

// tableTotalWidth is the rendered width of one table line: the 2-column
// cursor prefix ("› " / "  ") + every column + the 2-space separators.
func tableTotalWidth(widths []int) int {
	total := 2
	for _, w := range widths {
		total += w
	}
	if len(widths) > 1 {
		total += 2 * (len(widths) - 1)
	}
	return total
}

// clampColumnWidths shrinks the widest shrinkable columns (one decrement
// per pass, always the widest above the floor) until the total rendered
// table width fits maxWidth. maxWidth <= 0 disables clamping.
func clampColumnWidths(widths []int, maxWidth int) {
	if maxWidth <= 0 || len(widths) == 0 {
		return
	}
	total := tableTotalWidth(widths)
	if total <= maxWidth {
		return
	}
	// First pass at the readable floor, then the tight floor.
	floors := [2]int{tableMinColWidth, tableMinColWidthTight}
	for _, floor := range floors {
		for total > maxWidth {
			widest, widestAt := -1, -1
			for i, w := range widths {
				if w > floor && w > widest {
					widest, widestAt = w, i
				}
			}
			if widestAt < 0 {
				break // every column is at the floor: stop shrinking
			}
			widths[widestAt]--
			total--
		}
		if total <= maxWidth {
			return
		}
	}
}

// paneTableWidth returns the exact inner-width budget of a full-width pane
// (rounded border = 2 columns + horizontal padding = 2 columns), clamped
// to a usable minimum so a narrow terminal still renders one table line.
func (m *Model) paneTableWidth() int {
	w := m.width - 4
	if w < 20 {
		w = 20
	}
	return w
}

// clipCellANSI truncates a rendered cell to at most width display columns,
// preserving ANSI SGR escape sequences (lipgloss badges/pills) intact.
// When clipping occurs on a styled cell the truncation ALWAYS resets the
// SGR state ("\x1b[0m" after "…") so the styling never bleeds into the
// adjacent columns.
func clipCellANSI(s string, width int) string {
	clipped, _ := clipCellANSIWidth(s, lipglossWidth(s), width)
	return clipped
}

func clipCellANSIWidth(s string, cellWidth, width int) (string, int) {
	if width <= 0 || cellWidth <= width {
		return s, cellWidth
	}
	if plainASCII(s) {
		if width == 1 {
			return "…", 1
		}
		return s[:width-1] + "…", width
	}
	var b strings.Builder
	b.Grow(len(s))
	col := 0
	styled := strings.Contains(s, "\x1b[")
	for i := 0; i < len(s); {
		if s[i] == 0x1b { // ANSI escape: consume through the terminating byte.
			start := i
			i++
			for i < len(s) {
				c := s[i]
				i++
				if c == 'm' {
					break
				}
			}
			b.WriteString(s[start:i])
			continue
		}
		if col >= width-1 {
			break
		}
		_, size := utf8.DecodeRuneInString(s[i:])
		b.WriteString(s[i : i+size])
		i += size
		col++
	}
	b.WriteString("…")
	if styled {
		b.WriteString("\x1b[0m")
	}
	out := b.String()
	return out, lipglossWidth(out)
}

// parseCSV splits a comma-separated form value into trimmed non-empty
// tokens.
func parseCSV(s string) []string {
	var out []string
	for _, part := range strings.Split(s, ",") {
		if p := strings.TrimSpace(part); p != "" {
			out = append(out, p)
		}
	}
	return out
}

// parseOptInt parses an optional integer form value ("" = 0 = unset).
func parseOptInt(label, s string) (int, error) {
	s = strings.TrimSpace(s)
	if s == "" {
		return 0, nil
	}
	n, err := strconv.Atoi(s)
	if err != nil {
		return 0, fmt.Errorf("%s: invalid integer %q", label, s)
	}
	return n, nil
}

// runtimeFormFields returns the full CLI runtime-option form surface:
// --ctx, --threads, --gpu-layers, --flash-attention, --slots, --batch,
// --kv-cache-type-k, --kv-cache-type-v, --embeddings, --vision and
// --extra-arg, with sensible defaults pre-filled (empty = engine default).
func runtimeFormFields() []formField {
	draft := attachModelPicker(newTextField("draft-model", "", "absolute GGUF path · blank for embedded MTP · Ctrl+L to pick"), pickDraftModel)
	draft.input.CharLimit = 0
	extra := newTextField("extra-arg", "", "additional engine arguments, space-separated (e.g. --temp 1.0 --top-p 0.95)")
	extra.input.CharLimit = 0
	return []formField{
		newTextField("ctx", "", "context window in tokens (empty = engine default)"),
		newTextField("threads", "", "CPU thread count (empty = engine default)"),
		newTextField("gpu-layers", "", "-1 = all layers, 0 = CPU only, N = offload N (empty = engine default)"),
		newChoiceField("flash-attention", flashAttentionOptions, 0),
		newTextField("slots", "", "parallel request slots (empty = engine default)"),
		newTextField("batch", "", "logical batch size (empty = engine default)"),
		newChoiceField("kv-cache-type-k", kvCacheTypeOptions, 0),
		newChoiceField("kv-cache-type-v", kvCacheTypeOptions, 0),
		newBoolField("embeddings", false),
		newBoolField("vision", false),
		newChoiceField("spec-type", profiles.SpecTypes, 0),
		draft,
		extra,
	}
}

// runtimeOptionsFromForm parses the runtime-option form values into the
// normalized runtime options (tri-state pointers preserved exactly like
// the CLI flags).
func runtimeOptionsFromForm(values map[string]string, checks map[string]bool) (adapters.RuntimeOptions, error) {
	var opts adapters.RuntimeOptions
	var err error
	if opts.ContextSize, err = parseOptInt("ctx", values["ctx"]); err != nil {
		return opts, err
	}
	if opts.Threads, err = parseOptInt("threads", values["threads"]); err != nil {
		return opts, err
	}
	if gl := strings.TrimSpace(values["gpu-layers"]); gl != "" {
		n, gerr := strconv.Atoi(gl)
		if gerr != nil {
			return opts, fmt.Errorf("gpu-layers: invalid integer %q", gl)
		}
		opts.GPULayers = &n
	}
	switch strings.TrimSpace(values["flash-attention"]) {
	case "on":
		b := true
		opts.FlashAttention = &b
	case "off":
		b := false
		opts.FlashAttention = &b
	}
	if opts.ParallelSlots, err = parseOptInt("slots", values["slots"]); err != nil {
		return opts, err
	}
	if opts.BatchSize, err = parseOptInt("batch", values["batch"]); err != nil {
		return opts, err
	}
	if k := strings.TrimSpace(values["kv-cache-type-k"]); k != "" && k != "default" {
		opts.KVCacheTypeK = k
	}
	if v := strings.TrimSpace(values["kv-cache-type-v"]); v != "" && v != "default" {
		opts.KVCacheTypeV = v
	}
	opts.Embeddings = checks["embeddings"]
	opts.Vision = checks["vision"]
	opts.ExtraArgs, err = profiles.SpecArgs(parseExtraArgs(values["extra-arg"]), values["spec-type"], strings.TrimSpace(values["draft-model"]))
	return opts, err
}

// parseExtraArgs splits a user-entered extra-arg field into individual argv
// tokens. It accepts standard shell-style whitespace-separated flags (with
// single/double quotes for values containing spaces, preserving commas inside
// values such as "--tensor-split 0.5,0.5") as well as legacy comma-separated
// flag lists (such as "--no-mmap, --mlock" or "--no-mmap,--mlock").
func parseExtraArgs(raw string) []string {
	raw = strings.TrimSpace(raw)
	if raw == "" {
		return nil
	}
	type token struct {
		val    string
		quoted bool
	}
	var tokens []token
	var cur strings.Builder
	inToken := false
	tokenQuoted := false
	var quote byte
	for i := 0; i < len(raw); i++ {
		c := raw[i]
		if quote != 0 {
			if c == '\\' && quote == '"' && i+1 < len(raw) && (raw[i+1] == '"' || raw[i+1] == '\\') {
				i++
				cur.WriteByte(raw[i])
				continue
			}
			if c == quote {
				quote = 0
				continue
			}
			cur.WriteByte(c)
			continue
		}
		switch c {
		case '"', '\'':
			quote = c
			inToken = true
			tokenQuoted = true
		case ' ', '\t', '\r', '\n':
			if inToken {
				tokens = append(tokens, token{val: cur.String(), quoted: tokenQuoted})
				cur.Reset()
				inToken = false
				tokenQuoted = false
			}
		default:
			cur.WriteByte(c)
			inToken = true
		}
	}
	if inToken {
		tokens = append(tokens, token{val: cur.String(), quoted: tokenQuoted})
	}
	out := make([]string, 0, len(tokens))
	for _, tok := range tokens {
		if tok.quoted {
			if tok.val != "" {
				out = append(out, tok.val)
			}
			continue
		}
		v := strings.TrimSuffix(tok.val, ",")
		if v == "" {
			continue
		}
		// Legacy comma-separated flags with no spaces (e.g. "--no-mmap,--mlock").
		// Values like "0.5,0.5" don't start with "-" and stay intact.
		if strings.HasPrefix(v, "-") && strings.Contains(v, ",") {
			for _, part := range strings.Split(v, ",") {
				if p := strings.TrimSpace(part); p != "" {
					out = append(out, p)
				}
			}
			continue
		}
		out = append(out, v)
	}
	if len(out) == 0 {
		return nil
	}
	return out
}

// formatExtraArgs renders persisted argv tokens back into a single editable
// text field, quoting any token that contains whitespace.
func formatExtraArgs(args []string) string {
	if len(args) == 0 {
		return ""
	}
	parts := make([]string, 0, len(args))
	for _, a := range args {
		if strings.ContainsAny(a, " \t\r\n\"'") {
			parts = append(parts, strconv.Quote(a))
		} else {
			parts = append(parts, a)
		}
	}
	return strings.Join(parts, " ")
}

// runtimeIntentPresent reports whether any runtime-option field was
// explicitly set (the catalog persistence rule of the CLI).
func runtimeIntentPresent(values map[string]string, checks map[string]bool) bool {
	for _, label := range []string{"ctx", "threads", "gpu-layers", "slots", "batch", "extra-arg"} {
		if strings.TrimSpace(values[label]) != "" {
			return true
		}
	}
	if v := values["spec-type"]; v != "" && v != "default" {
		return true
	}
	if v := strings.TrimSpace(values["flash-attention"]); v != "" && v != "engine default" {
		return true
	}
	for _, label := range []string{"kv-cache-type-k", "kv-cache-type-v"} {
		if v := strings.TrimSpace(values[label]); v != "" && v != "default" {
			return true
		}
	}
	return checks["embeddings"] || checks["vision"]
}

// ---------------------------------------------------------------------------
// Shared run form (dashboard "n", models "r", aliases "r").
// ---------------------------------------------------------------------------

// openRunForm opens the full run form (every `llmmgr run` flag) pre-filled
// with prefillRef.
func (m *Model) openRunForm(prefillRef string) tea.Cmd {
	refField := attachModelPicker(
		newRequiredTextField("model ref", prefillRef, "alias · hf:/local:/sha256: · Ctrl+L or [Pick] for local models"),
		func(m *Model, fm *formModal) tea.Cmd {
			return m.openRefModelPicker(fm, "Select Local Model (run)", "model ref")
		},
	)
	engineField := attachModelPicker(
		newTextField("engine family", "auto", "auto, family, or external:<name> · Ctrl+L or [Pick]"),
		func(m *Model, fm *formModal) tea.Cmd {
			return m.openRunEnginePicker(fm)
		},
	)
	fields := []formField{
		refField,
		engineField,
		newTextField("variant", "", "explicit variant filter (e.g. cpu-avx2; unused for external:<name>)"),
		newChoiceField("backend", backendOptions, 0),
		newTextField("engine-bin", "", "external engine binary, absolute path (bypasses registry)"),
		newTextField("quant", "", "quantization override for the pull fallback"),
		newTextField("alias", "", "router-facing public model ID (default: derived)"),
		newTextField("profile", "", "named runtime profile (explicit fields override it)"),
		newTextField("startup-timeout", "", "engine startup readiness timeout, e.g. 5m (empty = default 5m)"),
	}
	fields = append(fields, runtimeFormFields()...)
	fields = append(fields,
		newBoolField("pull if missing", true),
		newBoolField("explain only", false),
	)
	f := &formModal{
		title:  "Run model — every llmmgr run flag",
		fields: fields,
		onSubmit: func(m *Model, values map[string]string, checks map[string]bool, _ map[string]int) tea.Cmd {
			return m.submitRunForm(values, checks)
		},
	}
	m.configureDraftChoices(f)
	return m.openModal(f)
}

// openRunEnginePicker opens a filterable picker of selectable run engines:
// "auto", every active non-revoked managed engine, and every enabled external
// engine configured in external-engines.toml ("external:<name>").
func (m *Model) openRunEnginePicker(fm *formModal) tea.Cmd {
	setRunEngine := func(family, variant string) {
		if ef := fm.findField("engine family"); ef != nil {
			ef.input.SetValue(family)
		}
		if vf := fm.findField("variant"); vf != nil {
			vf.input.SetValue(variant)
		}
		if bf := fm.findField("engine-bin"); bf != nil {
			bf.input.SetValue("")
		}
	}

	actions := []paletteAction{
		{
			Title: "auto",
			Hint:  "automatic managed engine selection",
			Run: func(m *Model) tea.Cmd {
				setRunEngine("auto", "")
				m.setStatus("selected engine: auto")
				return m.openModal(fm)
			},
		},
	}

	// Active managed engines.
	views := m.engines.installed
	if m.svc != nil {
		if list, err := m.svc.ListInstalledEngines(context.Background()); err == nil {
			views = list
		}
	}
	seenManaged := map[string]bool{}
	type managedEntry struct {
		title   string
		name    string
		variant string
		hint    string
	}
	var managed []managedEntry
	for _, v := range views {
		if !v.Active || v.Revoked {
			continue
		}
		name := strings.TrimSpace(v.Install.Name)
		variant := strings.TrimSpace(v.Install.Variant)
		if name == "" {
			continue
		}
		key := name + "/" + variant
		if seenManaged[key] {
			continue
		}
		seenManaged[key] = true
		title := name
		if variant != "" {
			title = name + "/" + variant
		}
		hint := formatEngineOrigin(v.Install.Origin) + " · " + orDash(v.Install.Backend) + " · " + orDash(v.Install.Version)
		managed = append(managed, managedEntry{title: title, name: name, variant: variant, hint: hint})
	}
	sort.Slice(managed, func(i, j int) bool { return managed[i].title < managed[j].title })
	for _, entry := range managed {
		e := entry
		actions = append(actions, paletteAction{
			Title: e.title,
			Hint:  e.hint,
			Run: func(m *Model) tea.Cmd {
				setRunEngine(e.name, e.variant)
				m.setStatus("selected engine: %s", e.title)
				return m.openModal(fm)
			},
		})
	}

	// Enabled user-managed external engines from the cached in-memory snapshot
	// (avoiding synchronous disk I/O and executable SHA-256 hashing on the UI
	// thread). Cached status hints from the Engines tab are reused when present.
	seenExt := map[string]bool{}
	cachedStatus := make(map[string]string, len(m.engines.external))
	for _, row := range m.engines.external {
		if row.Policy != "" && row.Status != "" {
			cachedStatus[row.Policy] = row.Status
		}
	}
	type extPickerEntry struct {
		policy  string
		status  string
		backend string
		formats []string
	}
	var extEntries []extPickerEntry
	if m.svc != nil {
		extCfg := m.svc.ExternalEngines()
		for _, name := range extCfg.SortedNames() {
			def := extCfg.Engines[name]
			if !def.IsEnabled() {
				continue
			}
			policy := config.FormatExternalEnginePolicy(name)
			if seenExt[policy] {
				continue
			}
			seenExt[policy] = true
			extEntries = append(extEntries, extPickerEntry{
				policy:  policy,
				status:  cachedStatus[policy],
				backend: def.Backend,
				formats: def.Formats,
			})
		}
	}
	if len(extEntries) == 0 {
		for _, row := range m.engines.external {
			if !row.Enabled || row.Policy == "" || seenExt[row.Policy] {
				continue
			}
			seenExt[row.Policy] = true
			extEntries = append(extEntries, extPickerEntry{
				policy:  row.Policy,
				status:  row.Status,
				backend: row.Backend,
				formats: row.Formats,
			})
		}
		sort.Slice(extEntries, func(i, j int) bool { return extEntries[i].policy < extEntries[j].policy })
	}
	for _, entry := range extEntries {
		e := entry
		hintParts := []string{"external (user-managed)"}
		if e.status != "" {
			hintParts = append(hintParts, e.status)
		}
		if e.backend != "" {
			hintParts = append(hintParts, e.backend)
		}
		if len(e.formats) > 0 {
			hintParts = append(hintParts, strings.Join(e.formats, ","))
		}
		actions = append(actions, paletteAction{
			Title: e.policy,
			Hint:  strings.Join(hintParts, " · "),
			Run: func(m *Model) tea.Cmd {
				setRunEngine(e.policy, "")
				m.setStatus("selected external engine: %s", e.policy)
				return m.openModal(fm)
			},
		})
	}

	pm := newPickerModal("Select Engine (auto · managed · external:<name>)", actions)
	pm.onCancel = func(m *Model) tea.Cmd {
		return m.openModal(fm)
	}
	return m.openModal(pm)
}

// submitRunForm launches the run (or the explain-only preview) as a job.
func (m *Model) submitRunForm(values map[string]string, checks map[string]bool) tea.Cmd {
	opts, err := runtimeOptionsFromForm(values, checks)
	if err != nil {
		m.setStatusErr("%v", err)
		return nil
	}
	backend := values["backend"]
	if backend == "(any)" {
		backend = ""
	}
	var startupTimeout time.Duration
	if v := strings.TrimSpace(values["startup-timeout"]); v != "" {
		d, err := time.ParseDuration(v)
		if err != nil {
			m.setStatusErr("startup-timeout: %v", err)
			return nil
		}
		startupTimeout = d
	}
	runOpts := RunModelOpts{
		Ref:            values["model ref"],
		Quant:          strings.TrimSpace(values["quant"]),
		EngineBin:      strings.TrimSpace(values["engine-bin"]),
		EngineFamily:   strings.TrimSpace(values["engine family"]),
		Variant:        strings.TrimSpace(values["variant"]),
		Backend:        backend,
		ProfileName:    strings.TrimSpace(values["profile"]),
		Options:        opts,
		PublicModelID:  strings.TrimSpace(values["alias"]),
		StartupTimeout: startupTimeout,
		AllowPull:      checks["pull if missing"],
	}
	if runOpts.EngineFamily == "" {
		runOpts.EngineFamily = "auto"
	}
	if config.IsExternalEnginePolicy(runOpts.EngineFamily) && runOpts.EngineBin != "" {
		m.setStatusErr("run: --engine %s cannot be combined with --engine-bin (use the engine's executable in external-engines.toml)", runOpts.EngineFamily)
		return nil
	}
	if checks["explain only"] {
		rt := m.rt
		return m.startJob("explain "+runOpts.Ref, func(ctx context.Context, emit jobEmitter) (any, error) {
			return rt.ExplainRun(ctx, runOpts)
		}, func(value any, err error) tea.Cmd {
			report, _ := value.(string)
			if err != nil {
				m.setStatusErr("explain: %v", err)
				if strings.TrimSpace(report) != "" {
					return m.openModal(newViewerModal("Engine Selection Explain — "+runOpts.Ref, report, m.width, m.height))
				}
				return nil
			}
			return m.openModal(newViewerModal("Engine Selection Explain — "+runOpts.Ref, report, m.width, m.height))
		})
	}
	rt := m.rt
	return m.startJob("run "+runOpts.Ref, func(ctx context.Context, emit jobEmitter) (any, error) {
		info, err := rt.StartModelRun(ctx, runOpts)
		return info, err
	}, func(value any, err error) tea.Cmd {
		if err != nil {
			m.setStatusErr("run: %v", err)
			return nil
		}
		info, _ := value.(InstanceInfo)
		// Activity mutations happen HERE (in Update), never in the job
		// goroutine.
		m.addActivity(fmt.Sprintf("started %s: %s at %s", info.InstanceID, info.ModelLabel, info.Endpoint))
		m.setStatus("running %s — instance %s at %s", info.ModelLabel, info.InstanceID, info.Endpoint)
		return m.refreshInstances()
	})
}

// openRunFormFromCatalog opens the full run form pre-filled from one
// downloadableModels.json entry: model ref = CatalogModelRef(entry),
// engine family = entry.EnginePolicy, alias = entry.ID, quant =
// entry.Quant and every persisted runtime option (ctx, threads,
// gpu-layers, …, extra-arg) via applyPresetToForm. Bound on Tab 5
// (Catalog) "r" and on "catalog" rows in Tab 6.
func (m *Model) openRunFormFromCatalog(entry store.DownloadableModel) tea.Cmd {
	engineFamily, engineVariant := parseEnginePolicy(entry.EnginePolicy)
	refField := attachModelPicker(
		newRequiredTextField("model ref", CatalogModelRef(entry), "alias · hf:/local:/sha256: · Ctrl+L or [Pick] for local models"),
		func(m *Model, fm *formModal) tea.Cmd {
			return m.openRefModelPicker(fm, "Select Local Model (run)", "model ref")
		},
	)
	engineField := attachModelPicker(
		newTextField("engine family", engineFamily, "auto, family, or external:<name> · Ctrl+L or [Pick]"),
		func(m *Model, fm *formModal) tea.Cmd {
			return m.openRunEnginePicker(fm)
		},
	)
	fields := []formField{
		refField,
		engineField,
		newTextField("variant", engineVariant, "explicit variant filter (e.g. cpu-avx2; unused for external:<name>)"),
		newChoiceField("backend", backendOptions, 0),
		newTextField("engine-bin", "", "external engine binary, absolute path (bypasses registry)"),
		newTextField("quant", entry.Quant, "quantization override for the pull fallback"),
		newTextField("alias", entry.ID, "router-facing public model ID (default: derived)"),
		newTextField("profile", "", "named runtime profile (explicit fields override it)"),
		newTextField("startup-timeout", "", "engine startup readiness timeout, e.g. 5m (empty = default 5m)"),
	}
	fields = append(fields, runtimeFormFields()...)
	fields = append(fields,
		newBoolField("pull if missing", true),
		newBoolField("explain only", false),
	)
	if entry.RuntimeOptions != nil {
		if opts, err := profiles.FromMap(entry.RuntimeOptions); err == nil {
			applyPresetToForm(fields, presetOptionsFrom(opts))
		}
	}
	f := &formModal{
		title:  "Run model — catalog entry " + entry.ID,
		fields: fields,
		onSubmit: func(m *Model, values map[string]string, checks map[string]bool, _ map[string]int) tea.Cmd {
			return m.submitRunForm(values, checks)
		},
	}
	m.configureDraftChoices(f)
	return m.openModal(f)
}

// openPullForm opens the full pull form (every `llmmgr pull` flag) with
// live progress rendering in the header.
func (m *Model) openPullForm(prefillRef string) tea.Cmd {
	return m.openPullFormWithProjectors(prefillRef, nil)
}

// openPullFormWithProjectors opens the pull form aware of the repository's
// discovered vision projectors (mmproj files). When multiple projectors are
// known, the mmproj field is a selectable choice (plus an option to open the
// vertical projector list on submit) so the user never has to type a filename.
func (m *Model) openPullFormWithProjectors(prefillRef string, projectors []aliases.ProjectorSummary) tea.Cmd {
	return m.pullForm(prefillRef, projectors, "", "")
}

func (m *Model) pullForm(prefillRef string, projectors []aliases.ProjectorSummary, savedProjector, ggufFile string) tea.Cmd {
	return m.companionPullForm(prefillRef, projectors, savedProjector, ggufFile, nil, PullOpts{})
}

func (m *Model) companionPullForm(prefillRef string, projectors []aliases.ProjectorSummary, savedProjector, ggufFile string, available []aliases.FileSummary, saved PullOpts) tea.Cmd {
	selectedFiles := saved.Companions
	var mmprojField formField
	multiProjector := len(projectors) > 1
	switch {
	case multiProjector:
		opts := make([]string, 0, len(projectors)+1)
		opts = append(opts, "(choose from list on submit)")
		for _, p := range projectors {
			opts = append(opts, fmt.Sprintf("%s (%s)", p.RelativePath, HumanBytes(p.Size)))
		}
		mmprojField = newChoiceField("mmproj", opts, 0)
	case len(projectors) == 1:
		mmprojField = newTextField("mmproj", "", fmt.Sprintf("auto: %s (%s)", projectors[0].Filename, HumanBytes(projectors[0].Size)))
	default:
		mmprojField = newTextField("mmproj", savedProjector, "projector disambiguator (leave blank to pick from list if multiple)")
	}
	companionsChecked := available != nil
	f := &formModal{
		title: "Pull model — every llmmgr pull flag",
		fields: []formField{
			newRequiredTextField("model ref", prefillRef, "alias · hf:<org>/<repo>[:<quant>][@<rev>] · local: · sha256:"),
			newTextField("quant", "", "quantization override (merged with the reference quant)"),
			newTextField("gguf-file", ggufFile, "exact GGUF path within the repository (optional)"),
			newBoolField("include-vision", savedProjector != ""),
			mmprojField,
			newBoolField("companions-only", saved.CompanionsOnly),
			newBoolField("refresh", false),
		},
		onSubmit: func(m *Model, values map[string]string, checks map[string]bool, choices map[string]int) tea.Cmd {
			ref := strings.TrimSpace(values["model ref"])
			if ref == "" {
				m.setStatusErr("pull: model reference is required")
				return nil
			}
			opts := PullOpts{
				Companions:     strings.Fields(values["companions"]),
				CompanionsOnly: checks["companions-only"],
				GGUFFile:       strings.TrimSpace(values["gguf-file"]),
				Quant:          strings.TrimSpace(values["quant"]),
				IncludeVision:  checks["include-vision"],
				Refresh:        checks["refresh"],
				offered:        companionsChecked,
				// The tracker label lets the Downloads tab pause/resume
				// the live member transfer of THIS pull by reference.
				Label: ref,
			}
			if len(available) > 0 {
				opts.Companions = selectedFiles
			}
			if opts.CompanionsOnly {
				opts.GGUFFile = ""
				opts.Quant = ""
				opts.IncludeVision = false
				opts.MMProj = ""
				if parsed, err := aliases.ParseRef(ref); err == nil {
					parsed.Quant = ""
					ref = parsed.String()
					opts.Label = ref
				}
			} else if multiProjector {
				if opts.IncludeVision {
					idx := choices["mmproj"]
					if idx <= 0 || idx > len(projectors) {
						return m.openMMProjPicker(ref, opts, projectors)
					}
					opts.MMProj = projectors[idx-1].RelativePath
				}
			} else if opts.IncludeVision {
				opts.MMProj = strings.TrimSpace(values["mmproj"])
			}
			return m.startPullJob(ref, opts)
		},
	}
	if len(available) > 0 {
		f.title = "Pull model"
		summary := func() string {
			var size int64
			for _, file := range available {
				if slices.Contains(selectedFiles, file.RelativePath) {
					size += file.Size
				}
			}
			return fmt.Sprintf("[ Choose · %d of %d selected · %s ]", len(selectedFiles), len(available), HumanBytes(size))
		}
		action := formField{Kind: fieldAction, Label: "Companion files", pickLabel: summary(), Hint: "Enter to select optional files", onPick: func(m *Model, parent *formModal) tea.Cmd {
			picker := companionChecklist(prefillRef, available, selectedFiles, func(m *Model, paths []string) tea.Cmd {
				selectedFiles = paths
				field := parent.findField("Companion files")
				field.pickLabel = summary()
				field.Error = ""
				return m.openModal(parent)
			})
			picker.onCancel = func(m *Model) tea.Cmd { return m.openModal(parent) }
			return m.openModal(picker)
		}}
		f.fields = slices.Insert(f.fields, 1, action)
		f.validate = func(values map[string]string) map[string]string {
			if f.findField("companions-only").value && len(selectedFiles) == 0 {
				return map[string]string{"Companion files": "Select at least one file for a companions-only pull."}
			}
			ref := strings.TrimSpace(values["model ref"])
			if ref != prefillRef {
				original, err := aliases.ParseRef(prefillRef)
				edited, editErr := aliases.ParseRef(ref)
				if err != nil || editErr != nil || original.Org != edited.Org || original.Repo != edited.Repo || original.Rev != edited.Rev {
					return map[string]string{"model ref": "Reopen Pull for a different repository or revision."}
				}
			}
			return nil
		}
	} else {
		cf := attachModelPicker(newTextField("companions", "", "Ctrl+L to list files, or enter kinds / exact paths"), func(m *Model, parent *formModal) tea.Cmd {
			return pickPullCompanions(m, parent, func() { companionsChecked = true })
		})
		if available != nil {
			f.note = func(*formModal) string { return "No optional companions found · Ctrl+L to check again" }
		}
		cf.input.CharLimit = 0
		cf.input.SetValue(strings.Join(saved.Companions, " "))
		f.fields = slices.Insert(f.fields, 5, cf)
	}
	return m.openModal(f)
}

// pickPullCompanions looks up the current reference, including edits made
// after the pull form opened. Ignore late results if the user moved on.
func pickPullCompanions(m *Model, parent *formModal, onChecked func()) tea.Cmd {
	field := parent.findField("companions")
	model := parent.findField("model ref")
	ref := model.text()
	if ref == "" {
		model.Error = "Enter a model reference to list companions"
		parent.cursor = 0
		return parent.focusInput()
	}
	svc := m.svc
	parent.note = func(*formModal) string { return "Looking up companion files…" }
	return m.startJob("companions "+ref, func(ctx context.Context, _ jobEmitter) (any, error) {
		return svc.repoFiles(ctx, ref)
	}, func(value any, err error) tea.Cmd {
		if m.modal != parent || model.text() != ref {
			return nil
		}
		parent.note = nil
		if err != nil {
			field.Error = truncateLine(err.Error(), 66)
			return parent.focusInput()
		}
		field.Error = ""
		files := value.(aliases.RepoQuantsReport).Companions
		if len(files) == 0 {
			if onChecked != nil {
				onChecked()
			}
			parent.note = func(*formModal) string { return "No optional companions found for this reference" }
			return parent.focusInput()
		}
		picker := companionChecklist(ref, files, strings.Fields(field.text()), func(m *Model, paths []string) tea.Cmd {
			if onChecked != nil {
				onChecked()
			}
			field.input.SetValue(strings.Join(paths, " "))
			return m.openModal(parent)
		})
		picker.onCancel = func(m *Model) tea.Cmd { return m.openModal(parent) }
		return m.openModal(picker)
	})
}

// openMMProjPicker opens a filterable, mouse-clickable list of the
// repository's vision projector (mmproj) files; choosing one starts the pull
// with that exact projector selected.
func (m *Model) openMMProjPicker(ref string, opts PullOpts, projectors []aliases.ProjectorSummary) tea.Cmd {
	actions := make([]paletteAction, 0, len(projectors))
	for _, proj := range projectors {
		p := proj
		actions = append(actions, paletteAction{
			Title: p.RelativePath,
			Hint:  HumanBytes(p.Size),
			Run: func(m *Model) tea.Cmd {
				picked := opts
				picked.IncludeVision = true
				picked.MMProj = p.RelativePath
				return m.startPullJob(ref, picked)
			},
		})
	}
	m.setStatus("select a vision projector (mmproj) for %s", ref)
	return m.openModal(newPickerModal("Select Vision Projector (mmproj)", actions))
}

// Keep the row stable as multiple files report progress in parallel.
func pullProgressEmitter(emit jobEmitter) func(modelstore.PullProgress) {
	return func(p modelstore.PullProgress) {
		detail := p.RelativePath
		if p.MembersTotal > 1 {
			detail = fmt.Sprintf("%d/%d files verified", p.MembersDone, p.MembersTotal)
		}
		percent := downloadPercent(p.SetBytesTransferred, p.SetTotalBytes, p.MembersDone, p.MembersTotal)
		emit(string(p.OverallPhase()), detail, percent, p.SetBytesTransferred, p.SetTotalBytes)
	}
}

// Companion variants often differ only in the quantization suffix.
func companionLabel(name string, width int) string {
	runes := []rune(name)
	if len(runes) <= width {
		return name
	}
	prefix := width / 3
	return string(runes[:prefix]) + "…" + string(runes[len(runes)-(width-prefix-1):])
}

// offerCompanions lets users opt into any combination before transfer.
// No files are selected implicitly, including when there is only one match.
func (m *Model) offerCompanions(ref string, opts PullOpts, files []aliases.FileSummary) tea.Cmd {
	opts.offered = true
	picker := companionChecklist(ref, files, nil, func(m *Model, paths []string) tea.Cmd {
		if opts.CompanionsOnly && len(paths) == 0 {
			m.setStatus("No companions selected")
			return nil
		}
		opts.Companions = paths
		return m.startPullJob(ref, opts)
	})
	return m.openModal(picker)
}

// The master checkbox mirrors the individual files. Submit exact paths so
// resuming a transfer cannot silently expand the selection.
func companionChecklist(ref string, files []aliases.FileSummary, selected []string, submit func(*Model, []string) tea.Cmd) *formModal {
	form := &formModal{title: "Companion files · " + truncateLine(ref, 42)}
	counts := map[string]int{}
	var totalBytes int64
	for _, file := range files {
		counts[aliases.CompanionKind(file.RelativePath)]++
		totalBytes += file.Size
	}
	all := newBoolField("Select all", len(files) > 0)
	all.caption = fmt.Sprintf("%d files · %s", len(files), HumanBytes(totalBytes))
	if len(files) == 1 {
		all.caption = "1 file · " + HumanBytes(totalBytes)
	}
	fields := []formField{all}
	for i, file := range files {
		kind := aliases.CompanionKind(file.RelativePath)
		checked := slices.Contains(selected, "all") || slices.Contains(selected, file.RelativePath) || (counts[kind] == 1 && slices.Contains(selected, kind))
		field := newBoolField(fmt.Sprintf("%d. %s", i+1, kind), checked)
		field.Hint = companionLabel(file.RelativePath, 72)
		field.caption = companionLabel(file.RelativePath, 38) + " · " + HumanBytes(file.Size)
		fields = append(fields, field)
		fields[0].value = fields[0].value && checked
	}
	form.fields = fields
	form.onBoolToggle = func(f *formModal, idx int) {
		group := f.fields
		if idx == 0 {
			for i := 1; i < len(group); i++ {
				group[i].value = group[0].value
			}
		} else {
			group[0].value = !slices.ContainsFunc(group[1:], func(field formField) bool { return !field.value })
		}
	}
	form.note = func(f *formModal) string {
		var total int64
		count := 0
		for i, field := range f.fields[1:] {
			if field.value {
				count++
				total += files[i].Size
			}
		}
		return fmt.Sprintf("%d selected · %s extra · Space toggles · Ctrl+S confirms", count, HumanBytes(total))
	}
	form.onSubmit = func(m *Model, _ map[string]string, checks map[string]bool, _ map[string]int) tea.Cmd {
		var paths []string
		for i, field := range fields[1:] {
			if checks[field.Label] {
				paths = append(paths, files[i].RelativePath)
			}
		}
		return submit(m, paths)
	}
	return form
}

// startPullJob executes a model pull in the background with live progress,
// recent-history recording, and automatic multi-mmproj picker fallback when
// include-vision hits an ambiguous projector repository.
func (m *Model) startPullJob(ref string, opts PullOpts) tea.Cmd {
	svc := m.svc
	if opts.Label == "" {
		opts.Label = ref
	}
	return m.startJob("pull "+ref, func(ctx context.Context, emit jobEmitter) (any, error) {
		defer func() {
			tr := svc.DownloadTracker()
			if _, active := tr.FindByLabel(opts.Label); !active {
				tr.SetLabelPaused(opts.Label, false)
			}
		}()
		if opts.update == nil && !opts.offered && len(opts.Companions) == 0 {
			models, err := svc.ModelManager()
			if err != nil {
				return nil, err
			}
			emit("resolving", "Checking optional files", -1, 0, 0)
			opts.preview, err = models.PreviewPull(ctx, ref, opts.storeOptions(""))
			if err != nil {
				return nil, err
			}
			opts.offered = true
			if opts.preview != nil && len(opts.preview.Companions) > 0 {
				return opts.preview, nil
			}
		}
		opts.OnProgress = pullProgressEmitter(emit)
		return svc.PullModel(ctx, ref, opts)
	}, func(value any, err error) tea.Cmd {
		if errors.Is(err, context.Canceled) {
			m.setStatus("stopped %s — press p to resume", ref)
			if m.tab == TabHub && m.hub.inDownloads {
				return m.refreshDownloads()
			}
			return nil
		}
		if preview, ok := value.(*aliases.PullPreview); ok {
			opts.CompanionsOnly = opts.CompanionsOnly || preview.CompanionsOnly
			return m.offerCompanions(ref, opts, preview.Companions)
		}
		// When include-vision was requested on a repo with multiple mmproj
		// files and no unambiguous selector was given, fetch the projector
		// list and present a picker modal instead of forcing the user to
		// type a filename.
		if err != nil && opts.IncludeVision && errors.Is(err, aliases.ErrAmbiguousMMProj) {
			origErr := err
			return m.startJob("projectors "+ref, func(ctx context.Context, _ jobEmitter) (any, error) {
				return svc.ListRepoQuants(ctx, ref)
			}, func(v any, lerr error) tea.Cmd {
				if lerr == nil {
					if listing, ok := v.(QuantListing); ok && len(listing.Report.Projectors) > 0 {
						return m.openMMProjPicker(ref, opts, listing.Report.Projectors)
					}
				}
				m.recordDownloadHistory(downloadHistory{Ref: ref, Err: origErr.Error(), At: time.Now()})
				m.setStatusErr("pull: %v", origErr)
				return nil
			})
		}
		// Record the terminal outcome in the Downloads tab's
		// bounded recent list (state mutations happen here, in
		// Update — never in the job goroutine).
		entry := downloadHistory{Ref: ref, GGUFFile: opts.GGUFFile, Companions: opts.Companions,
			CompanionsOnly: opts.CompanionsOnly, At: time.Now()}
		if opts.IncludeVision {
			entry.MMProj = opts.MMProj
		}
		if err != nil {
			entry.Err = err.Error()
		} else if set, ok := value.(store.ModelSet); ok {
			entry.Display = ModelDisplayID(set)
		}
		m.recordDownloadHistory(entry)
		if err != nil {
			m.setStatusErr("pull: %v", err)
			if m.tab == TabHub && m.hub.inDownloads {
				return m.refreshDownloads()
			}
			return nil
		}
		set, _ := value.(store.ModelSet)
		if opts.CompanionsOnly {
			m.setStatus("Downloaded companions for %s", ref)
			return m.refreshDownloads()
		}
		m.setStatus("pulled %s", ModelDisplayID(set))
		if opts.update != nil && len(opts.update.Catalog) > 0 {
			return m.finishModelUpdate(*opts.update, set)
		}
		if m.tab == TabModels {
			m.models.filter = ""
		}
		if m.tab == TabHub && m.hub.inDownloads {
			return tea.Batch(m.refreshModels(), m.refreshDownloads())
		}
		return m.refreshModels()
	})
}
