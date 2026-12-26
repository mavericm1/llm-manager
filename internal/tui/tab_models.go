package tui

// Models tab: the local model inventory (`list`, `inspect`, `rm`), model
// acquisition (`pull`, `import`, `import --scan`), per-set aliases
// (modelInventory.json), catalog registration and the per-model actions
// (run, explain, bench, optimize).

import (
	"context"
	"fmt"
	"sort"
	"strings"

	tea "github.com/charmbracelet/bubbletea"
	"github.com/mavericm1/llm-manager/internal/config"
	"github.com/mavericm1/llm-manager/internal/modelstore"
	"github.com/mavericm1/llm-manager/internal/store"
)

// modelsState is the models tab state.
type modelsState struct {
	sets        []store.ModelSet
	cursor      int
	filter      string
	loaded      bool
	loadID      int
	unavailable map[string]string // set digest → file problem

	// catalogIDs maps a model-set digest to the sorted IDs of every
	// downloadableModels.json entry that resolves to that set (the
	// linked catalog IDs shown and searched alongside the set aliases).
	catalogIDs map[string][]string
}

// modelsLoadResult bundles one inventory load with the catalog-ID link map.
type modelsLoadResult struct {
	unavailable map[string]string
	sets        []store.ModelSet
	catalogIDs  map[string][]string
}

// refreshModels reloads the model inventory (filtered) and the linked
// catalog IDs: every downloadableModels.json entry is resolved back to its
// local set (models.Lookup(CatalogModelRef(m))) so the Models tab shows
// AND filters by the catalog IDs pointing at each set.
func (m *Model) refreshModels() tea.Cmd {
	svc := m.svc
	filter := m.models.filter
	m.models.loadID++
	loadID := m.models.loadID
	return m.startJob("models", func(ctx context.Context, _ jobEmitter) (any, error) {
		models, err := svc.ModelManager()
		if err != nil {
			return nil, err
		}
		sets, err := models.List(ctx)
		if err != nil {
			return nil, err
		}
		unavailable := make(map[string]string)
		for _, set := range sets {
			if err := ctx.Err(); err != nil {
				return nil, err
			}
			_, members, err := models.InspectMembers(set)
			if err != nil || len(members) == 0 {
				unavailable[set.SetDigest] = "invalid"
				continue
			}
			for _, member := range members {
				if member.Status != modelstore.InspectStatusOK {
					unavailable[set.SetDigest] = string(member.Status)
					break
				}
			}
		}
		catalogIDs := map[string][]string{}
		if doc, derr := svc.Stores().DownloadableModels().Read(ctx); derr == nil && len(doc.Models) > 0 {
			invDoc := store.ModelInventoryDoc{Sets: make(map[string]store.ModelSet, len(sets))}
			for _, set := range sets {
				invDoc.Sets[set.SetDigest] = set
			}
			for _, id := range sortedCatalogIDs(doc) {
				set, lerr := modelstore.LookupInDoc(invDoc, CatalogModelRef(doc.Models[id]))
				if lerr != nil {
					continue // unresolved catalog entry: not linked
				}
				catalogIDs[set.SetDigest] = append(catalogIDs[set.SetDigest], id)
			}
			for digest := range catalogIDs {
				sort.Strings(catalogIDs[digest])
			}
		}
		if q := strings.ToLower(strings.TrimSpace(filter)); q != "" {
			filtered := make([]store.ModelSet, 0, len(sets))
			for _, s := range sets {
				if strings.Contains(strings.ToLower(ModelDisplayID(s)), q) ||
					strings.Contains(strings.ToLower(strings.Join(s.Aliases, " ")), q) ||
					strings.Contains(strings.ToLower(strings.Join(catalogIDs[s.SetDigest], " ")), q) ||
					strings.Contains(s.SetDigest, q) {
					filtered = append(filtered, s)
				}
			}
			sets = filtered
		}
		return modelsLoadResult{sets: sets, catalogIDs: catalogIDs, unavailable: unavailable}, nil
	}, func(value any, err error) tea.Cmd {
		if loadID != m.models.loadID {
			return nil // a later tab entry, path change or filter superseded this load
		}
		if err != nil {
			m.setStatusErr("models: %v", err)
			return nil
		}
		res, _ := value.(modelsLoadResult)
		if n := len(res.unavailable); n > 0 && n != len(m.models.unavailable) {
			m.addActivity(fmt.Sprintf("%d local model(s) unavailable — open Models and press Enter to inspect files", n))
		}
		m.models.unavailable = res.unavailable
		m.models.sets = res.sets
		m.models.catalogIDs = res.catalogIDs
		m.models.loaded = true
		if m.models.cursor >= len(m.models.sets) {
			m.models.cursor = max(0, len(m.models.sets)-1)
		}
		return nil
	})
}

// sortedCatalogIDs returns the catalog IDs of one document, sorted.
func sortedCatalogIDs(doc *store.DownloadableModelsDoc) []string {
	ids := make([]string, 0, len(doc.Models))
	for id := range doc.Models {
		ids = append(ids, id)
	}
	sort.Strings(ids)
	return ids
}

// catalogIDsFor returns the linked catalog IDs of one model set.
func (st modelsState) catalogIDsFor(set store.ModelSet) []string {
	return st.catalogIDs[set.SetDigest]
}

// selectedModel returns the cursor-selected model set.
func (m *Model) selectedModel() (store.ModelSet, bool) {
	if m.models.cursor >= len(m.models.sets) {
		return store.ModelSet{}, false
	}
	return m.models.sets[m.models.cursor], true
}

// updateModels routes the models tab keys.
func (m *Model) updateModels(key tea.KeyMsg) (tea.Model, tea.Cmd) {
	count := len(m.models.sets)
	switch key.String() {
	case "j", "down":
		if m.models.cursor < count-1 {
			m.models.cursor++
		}
		return m, nil
	case "k", "up":
		if m.models.cursor > 0 {
			m.models.cursor--
		}
		return m, nil
	case "g":
		m.models.cursor = 0
		return m, nil
	case "G":
		if count > 0 {
			m.models.cursor = count - 1
		}
		return m, nil
	}
	set, ok := m.selectedModel()
	// Actions that need no selection stay available with an empty list
	// (pull, import, scan-import, filter).
	if !ok && key.String() != "p" && key.String() != "i" && key.String() != "I" && key.String() != "/" {
		m.setStatusErr("no model selected")
		return m, nil
	}
	if problem := m.models.unavailable[set.SetDigest]; problem != "" {
		switch key.String() {
		case "r", "b", "o":
			m.setStatusErr("Model files %s — Enter inspects paths · restore files and press F5", problem)
			return m, nil
		}
	}
	switch key.String() {
	case "/":
		m.inputMode = "filter models"
		m.input.SetValue(m.models.filter)
		m.input.Focus()
		return m, nil
	case "r": // run
		return m, m.openRunForm(selectedSetRef(set))
	case "e": // explain (no side effects beyond resolver reads)
		return m, m.explainModel(set)
	case "a": // set model-set aliases
		return m, m.openSetAliasesForm(set)
	case "c": // add to catalog
		return m, m.openCatalogForm(catalogPrefillFromSet(set))
	case "i": // import a local file / snapshot dir
		return m, m.openImportForm("")
	case "I": // scan a directory & bulk import (dry-run preview first)
		return m, m.openScanImportForm()
	case "p": // pull a model by reference
		return m, m.openPullForm("")
	case "enter", "s": // inspect
		return m, m.inspectModel(set)
	case "b": // bench
		return m, m.openBenchForm(selectedSetRef(set))
	case "o": // optimize
		return m, m.openOptimizeForm(selectedSetRef(set))
	case "d": // remove
		return m, m.openRemoveConfirm(set)
	}
	return m, nil
}

// explainModel resolves and renders the engine-selection explain report
// for one local set (read-only).
func (m *Model) explainModel(set store.ModelSet) tea.Cmd {
	svc := m.svc
	req := WorkloadRequest{Set: set, EngineFamily: "auto", AllowAcquire: false}
	return m.startJob("explain", func(ctx context.Context, _ jobEmitter) (any, error) {
		return svc.ExplainWorkload(ctx, req)
	}, func(value any, err error) tea.Cmd {
		if err != nil {
			m.setStatusErr("explain: %v", err)
			return nil
		}
		report, _ := value.(string)
		return m.openModal(newViewerModal("Explain — "+ModelDisplayID(set), report, m.width, m.height))
	})
}

// openSetAliasesForm edits the alias list of one model set
// (modelInventory.json, atomic).
func (m *Model) openSetAliasesForm(set store.ModelSet) tea.Cmd {
	f := &formModal{
		title: "Aliases — " + ModelDisplayID(set),
		fields: []formField{
			newTextField("aliases", strings.Join(set.Aliases, ", "), "comma-separated lookup aliases (empty clears)"),
		},
		onSubmit: func(m *Model, values map[string]string, _ map[string]bool, _ map[string]int) tea.Cmd {
			aliases := parseCSV(values["aliases"])
			svc := m.svc
			digest := set.SetDigest
			return m.startJob("set aliases", func(ctx context.Context, _ jobEmitter) (any, error) {
				return svc.SetModelAliases(ctx, digest, aliases)
			}, func(_ any, err error) tea.Cmd {
				if err != nil {
					m.setStatusErr("aliases: %v", err)
					return nil
				}
				m.setStatus("aliases updated")
				if m.tab == TabAliasesProfiles {
					return tea.Batch(m.refreshModels(), m.refreshAliasesProfiles())
				}
				return m.refreshModels()
			})
		},
	}
	return m.openModal(f)
}

// inspectModel renders the full inspection report (members, symlink
// targets, GGUF metadata, active lease).
func (m *Model) inspectModel(set store.ModelSet) tea.Cmd {
	svc := m.svc
	query := set.SetDigest
	return m.startJob("inspect", func(ctx context.Context, _ jobEmitter) (any, error) {
		return svc.InspectModel(ctx, query)
	}, func(value any, err error) tea.Cmd {
		if err != nil {
			m.setStatusErr("inspect: %v", err)
			return nil
		}
		report, _ := value.(modelstore.InspectReport)
		return m.openModal(newViewerModal("Inspect — "+ModelDisplayID(set), formatInspectReport(report, m.models.catalogIDsFor(set)), m.width, m.height))
	})
}

// formatInspectReport renders the full inspection report; catalogIDs lists
// the linked downloadableModels.json IDs ("" = none) of the inspected set.
func formatInspectReport(r modelstore.InspectReport, catalogIDs []string) string {
	var b strings.Builder
	s := r.Set
	fmt.Fprintf(&b, "model:      %s\n", ModelDisplayID(s))
	fmt.Fprintf(&b, "digest:     %s\n", s.SetDigest)
	fmt.Fprintf(&b, "source:     %s\n", s.Source)
	fmt.Fprintf(&b, "origin:     %s (verified: %s)\n", s.Origin, orDash(s.VerifiedOrigin))
	fmt.Fprintf(&b, "base dir:   %s\n", r.BaseDir)
	fmt.Fprintf(&b, "created:    %s\n", s.CreatedAt)
	fmt.Fprintf(&b, "last used:  %s\n", orDash(s.LastUsedAt))
	if len(s.Aliases) > 0 {
		fmt.Fprintf(&b, "aliases:    %s\n", strings.Join(s.Aliases, ", "))
	}
	if len(catalogIDs) > 0 {
		fmt.Fprintf(&b, "catalog ids: %s\n", strings.Join(catalogIDs, ", "))
	}
	fmt.Fprintf(&b, "lease:      %s\n\n", map[bool]string{true: "ACTIVE", false: "none"}[r.ActiveLease])
	meta := s.Metadata
	if meta.Architecture != "" || meta.ContextLength > 0 {
		fmt.Fprintf(&b, "gguf metadata:\n  architecture:  %s\n  context:       %d\n  quant type:    %s\n  layers:        %d\n  kv heads:      %d\n  head dim:      %d\n  file type:     %s\n\n",
			orDash(meta.Architecture), meta.ContextLength, orDash(meta.QuantType), meta.LayerCount, meta.KVHeads, meta.HeadDim, orDash(meta.FileType))
	}
	b.WriteString("members:\n")
	for _, mem := range r.Members {
		fmt.Fprintf(&b, "  [%s] %s\n", mem.Role, mem.RelativePath)
		fmt.Fprintf(&b, "      size: %s · sha256 %s · exists: %v · status: %s\n", HumanBytes(mem.Size), ShortDigest(mem.SHA256), mem.Exists, mem.Status)
		if mem.SymlinkTarget != "" {
			fmt.Fprintf(&b, "      symlink → %s\n", mem.SymlinkTarget)
		}
		if mem.AbsPath != "" {
			fmt.Fprintf(&b, "      abs: %s\n", mem.AbsPath)
		}
	}
	return b.String()
}

// openRemoveConfirm asks the lease-safe removal confirmation.
func (m *Model) openRemoveConfirm(set store.ModelSet) tea.Cmd {
	svc := m.svc
	digest := set.SetDigest
	cmd := m.openModal(&confirmModal{
		title: "Remove model",
		body: fmt.Sprintf("Remove %s (%s)?\nLeased (running) model sets are rejected by the store.",
			ModelDisplayID(set), ShortDigest(digest)),
		onConfirm: func(m *Model) tea.Cmd {
			return m.startJob("remove", func(ctx context.Context, _ jobEmitter) (any, error) {
				return svc.RemoveModel(ctx, digest)
			}, func(value any, err error) tea.Cmd {
				if err != nil {
					m.setStatusErr("remove: %v", err)
					return nil
				}
				res, _ := value.(RemoveResult)
				m.setStatus("removed %s (%d file(s))", ModelDisplayID(set), len(res.RemovedFiles))
				return m.refreshModels()
			})
		},
	})
	return cmd
}

// ---------------------------------------------------------------------------
// Import & scan-import.
// ---------------------------------------------------------------------------

// openImportForm imports one local GGUF file or safetensors snapshot dir
// (every `llmmgr import` flag).
func (m *Model) openImportForm(prefillPath string) tea.Cmd {
	f := &formModal{
		title: "Import local model — every llmmgr import flag",
		fields: []formField{
			newRequiredTextField("path", prefillPath, "GGUF file or safetensors snapshot directory"),
			newTextField("name", "", "display repo name (default: sanitized filename stem)"),
			newTextField("quant", "", "quantization label"),
			newTextField("mmproj", "", "companion vision projector file (GGUF imports only)"),
			newTextField("aliases", "", "comma-separated lookup aliases (optional)"),
			newChoiceField("mode", []string{"symlink (default)", "copy"}, 0),
			newBoolField("catalog", false),
			newTextField("catalog id", "", "catalog entry ID (default: derived <org>/<repo>[:<quant>])"),
		},
		onSubmit: func(m *Model, values map[string]string, checks map[string]bool, choices map[string]int) tea.Cmd {
			src := strings.TrimSpace(values["path"])
			if src == "" {
				m.setStatusErr("import: path is required")
				return nil
			}
			// Expand a leading "~" so paths typed from the shell-style
			// home notation work in the TUI form.
			src = config.ExpandPath(src)
			opts := ImportOpts{
				Name:            strings.TrimSpace(values["name"]),
				Quant:           strings.TrimSpace(values["quant"]),
				MMProjPath:      config.ExpandPath(strings.TrimSpace(values["mmproj"])),
				Copy:            choices["mode"] == 1,
				Aliases:         parseCSV(values["aliases"]),
				RegisterCatalog: checks["catalog"],
				CatalogID:       strings.TrimSpace(values["catalog id"]),
			}
			svc := m.svc
			return m.startJob("import "+src, func(ctx context.Context, _ jobEmitter) (any, error) {
				return svc.ImportModel(ctx, src, opts)
			}, func(value any, err error) tea.Cmd {
				if err != nil {
					m.setStatusErr("import: %v", err)
					return nil
				}
				set, _ := value.(store.ModelSet)
				m.setStatus("imported %s", ModelDisplayID(set))
				return m.refreshModels()
			})
		},
	}
	return m.openModal(f)
}

// openScanImportForm runs the `import --scan --dry-run` preview of a
// directory tree, then confirms the bulk import (copy/symlink + catalog).
func (m *Model) openScanImportForm() tea.Cmd {
	f := &formModal{
		title: "Scan-import a directory (import --scan)",
		fields: []formField{
			newRequiredTextField("directory", "", "directory to scan recursively for GGUF & safetensors models"),
			newChoiceField("mode", []string{"symlink (default)", "copy"}, 0),
			newBoolField("catalog", false),
		},
		onSubmit: func(m *Model, values map[string]string, checks map[string]bool, choices map[string]int) tea.Cmd {
			dir := strings.TrimSpace(values["directory"])
			if dir == "" {
				m.setStatusErr("scan: directory is required")
				return nil
			}
			// Expand a leading "~" so home-relative directories work.
			dir = config.ExpandPath(dir)
			copyMode := choices["mode"] == 1
			register := checks["catalog"]
			svc := m.svc
			// Dry-run preview first: nothing is mutated until confirmed.
			return m.startJob("scan "+dir, func(ctx context.Context, _ jobEmitter) (any, error) {
				scan, err := svc.ScanDirectory(dir)
				if err != nil {
					return nil, err
				}
				return scan, nil
			}, func(value any, err error) tea.Cmd {
				if err != nil {
					m.setStatusErr("scan: %v", err)
					return nil
				}
				scan, _ := value.(modelstore.ScanResult)
				m.openScanPreview(dir, scan, copyMode, register)
				return nil
			})
		},
	}
	return m.openModal(f)
}

// openScanPreview shows the dry-run candidate table and confirms the bulk
// import. A scan with zero candidates opens a plain scrollable viewer
// (report + Close) instead of a pointless "Import all 0 candidate(s)?"
// confirmation.
func (m *Model) openScanPreview(dir string, scan modelstore.ScanResult, copyMode, register bool) {
	if len(scan.Candidates) == 0 {
		m.openModal(newViewerModal("Scan — no importable models", m.formatScanReport(dir, scan), m.width, m.height))
		return
	}
	body := m.formatScanReport(dir, scan)
	body += fmt.Sprintf("\n\nImport all %d candidate(s) as %s%s?",
		len(scan.Candidates),
		map[bool]string{true: "copy", false: "symlink"}[copyMode],
		map[bool]string{true: " and register in the catalog", false: ""}[register])
	m.openModal(&confirmModal{
		title: "Bulk import — " + dir,
		body:  body,
		onConfirm: func(m *Model) tea.Cmd {
			svc := m.svc
			return m.startJob("bulk import", func(ctx context.Context, emit jobEmitter) (any, error) {
				return svc.BulkImportScan(ctx, dir, copyMode, register, func(done, total int, name string) {
					emit("import", fmt.Sprintf("%s (%d/%d)", name, done, total), float64(done)/float64(max(total, 1))*100, 0, 0)
				})
			}, func(value any, err error) tea.Cmd {
				if err != nil {
					m.setStatusErr("bulk import: %v", err)
					return nil
				}
				summary, _ := value.(BulkImportSummary)
				m.setStatus("bulk import: %d imported, %d already-present, %d failed",
					summary.Imported, summary.AlreadyPresent, summary.Failed)
				for _, e := range summary.Errors {
					m.addActivity("import failed: " + e)
				}
				return m.refreshModels()
			})
		},
	})
}

// formatScanReport renders the dry-run scan result: the discovered
// candidates (alias, quant, shards, mmproj, size, primary path) and every
// skipped file with its reason.
func (m *Model) formatScanReport(dir string, scan modelstore.ScanResult) string {
	var b strings.Builder
	fmt.Fprintf(&b, "directory: %s\ndiscovered %d candidate(s), skipped %d file(s)\n\ncandidates:\n",
		dir, len(scan.Candidates), len(scan.Skipped))
	if len(scan.Candidates) == 0 {
		b.WriteString("  (none)\n")
	}
	for _, c := range scan.Candidates {
		mmproj := "-"
		if c.MMProjPath != "" {
			mmproj = c.MMProjPath
		}
		fmt.Fprintf(&b, "  %-24s quant=%-10s shards=%d mmproj=%s size=%s\n  %s\n",
			c.Alias, orDash(c.Quant), len(c.ShardPaths), mmproj, HumanBytes(c.TotalBytes), c.PrimaryPath)
	}
	if len(scan.Skipped) > 0 {
		b.WriteString("\nskipped:\n")
		for _, s := range scan.Skipped {
			fmt.Fprintf(&b, "  %s — %s\n", s.Path, s.Reason)
		}
	}
	return b.String()
}

// orDash renders the empty string as an em dash.
func orDash(s string) string {
	if s == "" {
		return "—"
	}
	return s
}

// unionStrings returns the concatenation of a and b without duplicates
// (order: a first, then the new values of b).
func unionStrings(a, b []string) []string {
	out := make([]string, 0, len(a)+len(b))
	seen := make(map[string]bool, len(a)+len(b))
	for _, list := range [][]string{a, b} {
		for _, v := range list {
			if v == "" || seen[v] {
				continue
			}
			seen[v] = true
			out = append(out, v)
		}
	}
	return out
}

// viewModels renders the models list with per-set metadata. The
// "aliases / catalog" column combines the set's recorded aliases AND the
// linked catalog IDs pointing at the set (compact, width-clamped to one
// line).
func (m *Model) viewModels() string {
	header := ""
	if m.models.filter != "" {
		header = mutedStyle.Render(truncateLine("filter: "+m.models.filter+"  (/ to edit, Esc clears)", m.paneTableWidth())) + "\n"
	}
	loaded := make(map[string]bool)
	for _, inst := range m.instances {
		if inst.State == "ready" && inst.ModelSetDigest != "" {
			loaded[inst.ModelSetDigest] = true
		}
	}
	rows := make([][]string, 0, len(m.models.sets))
	for _, s := range m.models.sets {
		var total int64
		for _, mem := range s.Members {
			total += mem.Size
		}
		aliases := strings.Join(unionStrings(s.Aliases, m.models.catalogIDsFor(s)), ", ")
		name := ModelDisplayID(s)
		if loaded[s.SetDigest] {
			name = badge("ok", "loaded") + " " + name
		}
		if problem := m.models.unavailable[s.SetDigest]; problem != "" {
			name = errStyle.Render(problem) + " " + name
		}
		rows = append(rows, []string{
			name,
			ShortDigest(s.SetDigest),
			orDash(s.Format),
			HumanBytes(total),
			fmt.Sprintf("%d", len(s.Members)),
			orDash(aliases),
			orDash(s.LastUsedAt),
		})
	}
	body := header + renderTable(
		[]string{"model", "digest", "format", "size", "members", "aliases / catalog", "last used"},
		rows, m.models.cursor, m.tableRows(), m.paneTableWidth())
	if !m.models.loaded {
		body += mutedStyle.Render("\nloading…")
	}
	return pane("Local Models (list)", true, body, m.width, m.bodyBudget())
}
