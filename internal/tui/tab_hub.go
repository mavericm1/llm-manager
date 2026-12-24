package tui

// Hub tab: the Hugging Face browser (`search`, `quants`) with the full
// option surface (--format gguf/safetensors/all, --limit 1-100, --sort
// downloads/likes/trending/lastModified) and the INTERACTIVE quant
// browser: Enter on a result loads its pinned-commit quant listing inline
// (host VRAM/RAM evidence, advisory HOST FIT badges, vision projectors),
// then Enter/p pulls the selected quant set, a saves an alias and c
// registers a catalog entry for it; Esc goes back.

import (
	"context"
	"fmt"
	"strings"

	tea "github.com/charmbracelet/bubbletea"
	"github.com/mavericm1/llm-manager/internal/catalog/aliases"
	"github.com/mavericm1/llm-manager/internal/config"
)

// hubState is the hub tab state.
type hubState struct {
	query   string
	format  string // gguf | safetensors | all
	sort    string // downloads | likes | trending | lastModified
	limit   int
	results []aliases.SearchResult
	cursor  int
	loaded  bool

	// Interactive quant browser (inline view; inQuants switches the tab
	// body from the search results to the quant listing).
	inQuants    bool
	quantRef    string
	quants      *QuantListing
	quantCursor int

	// inDownloads switches Hub to the Downloads sub-tab (toggled with 'D';
	// Esc returns to Hub).
	inDownloads bool
}

// refreshHub runs the configured search (no-op before the first query), or
// refreshes the Downloads sub-tab when active.
func (m *Model) refreshHub() tea.Cmd {
	if m.hub.inDownloads {
		return m.refreshDownloads()
	}
	if strings.TrimSpace(m.hub.query) == "" {
		return nil
	}
	return m.runHubSearch()
}

// runHubSearch executes the search as a job.
func (m *Model) runHubSearch() tea.Cmd {
	svc := m.svc
	opts := aliases.SearchOptions{
		Query:  m.hub.query,
		Format: m.hub.format,
		Limit:  m.hub.limit,
		Sort:   m.hub.sort,
	}
	return m.startJob("search "+m.hub.query, func(ctx context.Context, _ jobEmitter) (any, error) {
		return svc.SearchHub(ctx, opts)
	}, func(value any, err error) tea.Cmd {
		if err != nil {
			m.setStatusErr("search: %v", err)
			return nil
		}
		m.hub.results, _ = value.([]aliases.SearchResult)
		m.hub.cursor = 0
		m.hub.loaded = true
		m.hub.inQuants = false
		m.setStatus("search: %d result(s)", len(m.hub.results))
		return nil
	})
}

// loadHubQuants loads one repository's quant listing into the inline
// browser.
func (m *Model) loadHubQuants(ref string) tea.Cmd {
	svc := m.svc
	return m.startJob("quants "+ref, func(ctx context.Context, _ jobEmitter) (any, error) {
		return svc.ListRepoQuants(ctx, ref)
	}, func(value any, err error) tea.Cmd {
		if err != nil {
			m.setStatusErr("quants: %v", err)
			return nil
		}
		listing, _ := value.(QuantListing)
		m.hub.quants = &listing
		m.hub.quantRef = ref
		m.hub.quantCursor = 0
		m.hub.inQuants = true
		m.setStatus("quants: %d set(s) — Enter/p pull · a alias · c catalog · Esc back", len(listing.Report.Quants))
		return nil
	})
}

// openSearchForm opens the search form (every `llmmgr search` flag).
func (m *Model) openSearchForm() tea.Cmd {
	formats := []string{aliases.SearchFormatGGUF, aliases.SearchFormatSafetensors, aliases.SearchFormatAll}
	sorts := []string{aliases.SearchSortDownloads, aliases.SearchSortLikes, aliases.SearchSortTrending, aliases.SearchSortLastModified}
	f := &formModal{
		title: "Search Hugging Face — every llmmgr search flag",
		fields: []formField{
			newRequiredTextField("query", m.hub.query, "search query"),
			newChoiceField("format", formats, formatIndex(formats, m.hub.format)),
			newTextField("limit", fmt.Sprintf("%d", m.hub.limit), "1-100"),
			newChoiceField("sort", sorts, sortIndex(sorts, m.hub.sort)),
		},
		onSubmit: func(m *Model, values map[string]string, _ map[string]bool, choices map[string]int) tea.Cmd {
			m.hub.query = strings.TrimSpace(values["query"])
			m.hub.format = values["format"]
			m.hub.sort = values["sort"]
			if n, err := parseOptInt("limit", values["limit"]); err == nil && n >= 1 && n <= 100 {
				m.hub.limit = n
			}
			if m.hub.limit == 0 {
				m.hub.limit = aliases.SearchDefaultLimit
			}
			if m.hub.query == "" {
				m.setStatusErr("search: query is required")
				return nil
			}
			return m.runHubSearch()
		},
	}
	return m.openModal(f)
}

func formatIndex(options []string, current string) int {
	for i, o := range options {
		if o == current {
			return i
		}
	}
	return 0
}

func sortIndex(options []string, current string) int {
	for i, o := range options {
		if o == current {
			return i
		}
	}
	return 0
}

// selectedHubResult returns the cursor-selected search result.
func (m *Model) selectedHubResult() (aliases.SearchResult, bool) {
	if m.hub.cursor >= len(m.hub.results) {
		return aliases.SearchResult{}, false
	}
	return m.hub.results[m.hub.cursor], true
}

// selectedHubQuant returns the cursor-selected quant set of the inline
// browser.
func (m *Model) selectedHubQuant() (aliases.QuantSummary, bool) {
	l := m.hub.quants
	if l == nil || m.hub.quantCursor >= len(l.Report.Quants) {
		return aliases.QuantSummary{}, false
	}
	return l.Report.Quants[m.hub.quantCursor], true
}

// updateHub routes the hub tab keys.
func (m *Model) updateHub(key tea.KeyMsg) (tea.Model, tea.Cmd) {
	if m.hub.inDownloads {
		return m.updateDownloads(key)
	}
	if m.hub.inQuants {
		return m.updateHubQuants(key)
	}
	count := len(m.hub.results)
	switch key.String() {
	case "D": // open Downloads sub-tab
		m.hub.inDownloads = true
		m.hub.inQuants = false
		return m, m.refreshDownloads()
	case "j", "down":
		if m.hub.cursor < count-1 {
			m.hub.cursor++
		}
		return m, nil
	case "k", "up":
		if m.hub.cursor > 0 {
			m.hub.cursor--
		}
		return m, nil
	case "s", "/":
		return m, m.openSearchForm()
	case "f": // cycle format filter
		formats := []string{aliases.SearchFormatGGUF, aliases.SearchFormatSafetensors, aliases.SearchFormatAll}
		m.hub.format = formats[(formatIndex(formats, m.hub.format)+1)%len(formats)]
		m.setStatus("format: %s", m.hub.format)
		if m.hub.query != "" {
			return m, m.runHubSearch()
		}
		return m, nil
	case "o": // cycle sort
		sorts := []string{aliases.SearchSortDownloads, aliases.SearchSortLikes, aliases.SearchSortTrending, aliases.SearchSortLastModified}
		m.hub.sort = sorts[(sortIndex(sorts, m.hub.sort)+1)%len(sorts)]
		m.setStatus("sort: %s", m.hub.sort)
		if m.hub.query != "" {
			return m, m.runHubSearch()
		}
		return m, nil
	case "q": // quants for any ref or alias
		return m, m.openQuantsForm("")
	case "r": // refresh the search
		if m.hub.query != "" {
			return m, m.runHubSearch()
		}
		return m, nil
	}
	res, ok := m.selectedHubResult()
	if !ok {
		return m, nil
	}
	switch key.String() {
	case "enter": // browse the selected repo's quants (inline)
		return m, m.loadHubQuants(res.CanonicalRef)
	case "p":
		ref := res.CanonicalRef
		svc := m.svc
		return m, m.startJob("files "+ref, func(ctx context.Context, _ jobEmitter) (any, error) {
			return svc.repoFiles(ctx, ref)
		}, func(value any, err error) tea.Cmd {
			if err != nil {
				m.setStatusErr("Could not list files: %v", err)
				return nil
			}
			if m.tab != TabHub || m.modal != nil {
				return nil
			}
			r := value.(aliases.RepoQuantsReport)
			if aliases.IsCommitSHA(r.ResolvedCommit) {
				ref = "hf:" + r.Org + "/" + r.Repo + "@" + r.ResolvedCommit
			}
			companions := r.Companions
			if companions == nil {
				companions = []aliases.FileSummary{}
			}
			return m.companionPullForm(ref, r.Projectors, "", "", companions, PullOpts{CompanionsOnly: len(r.Quants) == 0 && len(r.Companions) > 0})
		})
	case "a": // save as a global alias (safe name; the ref is pre-filled)
		return m, m.openAliasEditForm(safeAliasName(res.ID), "", config.AliasEntry{HFRef: res.CanonicalRef})
	case "c": // add to the catalog (router-exposed with auto policy, the
		// `catalog add` CLI defaults)
		return m, m.openCatalogForm(catalogPrefill{
			ID:            res.ID,
			Ref:           res.CanonicalRef,
			Quant:         "",
			EnginePolicy:  "auto",
			RouterExposed: true,
		})
	}
	return m, nil
}

// updateHubQuants routes the keys of the inline quant browser.
func (m *Model) updateHubQuants(key tea.KeyMsg) (tea.Model, tea.Cmd) {
	l := m.hub.quants
	count := 0
	if l != nil {
		count = len(l.Report.Quants)
	}
	switch key.String() {
	case "esc": // back to the search results
		m.hub.inQuants = false
		return m, nil
	case "D": // open Downloads sub-tab
		m.hub.inDownloads = true
		m.hub.inQuants = false
		return m, m.refreshDownloads()
	case "j", "down":
		if m.hub.quantCursor < count-1 {
			m.hub.quantCursor++
		}
		return m, nil
	case "k", "up":
		if m.hub.quantCursor > 0 {
			m.hub.quantCursor--
		}
		return m, nil
	case "g":
		m.hub.quantCursor = 0
		return m, nil
	case "G":
		if count > 0 {
			m.hub.quantCursor = count - 1
		}
		return m, nil
	case "q", "s": // browse another reference
		return m, m.openQuantsForm("")
	case "r": // reload this listing
		return m, m.loadHubQuants(m.hub.quantRef)
	}
	if l != nil && count == 0 && len(l.Report.Companions) > 0 && (key.String() == "enter" || key.String() == "p") {
		r := l.Report
		return m, m.companionPullForm("hf:"+r.Org+"/"+r.Repo+"@"+r.ResolvedCommit, nil, "", "", r.Companions, PullOpts{CompanionsOnly: true})
	}
	q, ok := m.selectedHubQuant()
	if !ok || l == nil {
		return m, nil
	}
	quant := strings.ToLower(q.Quant)
	switch key.String() {
	case "enter", "p": // pull this exact quant set (with known vision projectors)
		if q.Format == aliases.FormatGGUF && len(q.Files) > 0 {
			ref := q.PullRef
			if aliases.IsCommitSHA(l.Report.ResolvedCommit) {
				ref += "@" + l.Report.ResolvedCommit
			}
			return m, m.companionPullForm(ref, l.Report.Projectors, "", q.Files[0], l.Report.Companions, PullOpts{})
		}
		return m, m.companionPullForm(q.PullRef, l.Report.Projectors, "", "", l.Report.Companions, PullOpts{})
	case "a": // alias for this quant (safe name from the lowercased repo)
		ref := l.Report.CanonicalRef
		name := safeAliasName(l.Report.Org + "/" + l.Report.Repo)
		return m, m.openAliasEditForm(name, "", config.AliasEntry{HFRef: ref, Quant: quant})
	case "c": // catalog entry for this quant (router-exposed, auto policy)
		id := strings.ToLower(l.Report.Org + "/" + l.Report.Repo)
		if quant != "" && quant != aliases.FormatSafetensors {
			id += ":" + quant
		}
		return m, m.openCatalogForm(catalogPrefill{
			ID:            id,
			Ref:           l.Report.CanonicalRef,
			Quant:         quant,
			EnginePolicy:  "auto",
			RouterExposed: true,
		})
	}
	return m, nil
}

// safeAliasName derives an aliases.toml-valid name from a Hub repository
// ID: lowercased, every character outside [a-z0-9._-] collapsed to a
// single "-", no leading/trailing separators.
func safeAliasName(repoID string) string {
	var b strings.Builder
	lastDash := false
	for _, r := range strings.ToLower(repoID) {
		switch {
		case r >= 'a' && r <= 'z', r >= '0' && r <= '9', r == '.', r == '_', r == '-':
			b.WriteRune(r)
			lastDash = r == '-'
		default:
			if b.Len() > 0 && !lastDash {
				b.WriteByte('-')
				lastDash = true
			}
		}
	}
	out := strings.Trim(b.String(), "-")
	if out == "" {
		return "model"
	}
	return out
}

// openQuantsForm inventories one repo's quants (any hf: ref or alias) into
// the inline browser.
func (m *Model) openQuantsForm(prefill string) tea.Cmd {
	f := &formModal{
		title: "Quant browser — any hf: ref or alias",
		fields: []formField{
			newRequiredTextField("reference", prefill, "hf:<org>/<repo>[@<rev>] or a global alias"),
		},
		onSubmit: func(m *Model, values map[string]string, _ map[string]bool, _ map[string]int) tea.Cmd {
			input := strings.TrimSpace(values["reference"])
			if input == "" {
				m.setStatusErr("quants: reference is required")
				return nil
			}
			return m.loadHubQuants(input)
		},
	}
	return m.openModal(f)
}

// fitClass maps a HOST FIT tag onto a badge class.
func fitClass(fit string) string {
	switch fit {
	case HostFitVRAM:
		return "active"
	case HostFitRAM:
		return "ok"
	case HostFitTight:
		return "warn"
	case HostFitNo:
		return "err"
	default:
		return "muted"
	}
}

// humanBytesOrUnknown renders bytes with an unknown fallback.
func humanBytesOrUnknown(n int64) string {
	if n <= 0 {
		return "unknown"
	}
	return HumanBytes(n)
}

// viewHub renders the search results table, the inline quant browser, or the
// Downloads sub-tab.
func (m *Model) viewHub() string {
	if m.hub.inDownloads {
		return m.viewDownloads()
	}
	if m.hub.inQuants {
		return m.viewHubQuants()
	}
	headerText := fmt.Sprintf("format: %s · sort: %s · limit: %d  (s search · f format · o sort · Enter quants · q free ref · D downloads)",
		m.hub.format, m.hub.sort, m.hub.limit)
	header := mutedStyle.Render(truncateLine(headerText, m.paneTableWidth())) + "\n"
	if !m.hub.loaded {
		return pane("Hugging Face Hub", true, header+mutedStyle.Render("  press s to search"), m.width, m.bodyBudget())
	}
	rows := make([][]string, 0, len(m.hub.results))
	for _, r := range m.hub.results {
		gated := ""
		if r.Gated {
			gated = "gated:" + orDash(r.GatedMode)
		}
		rows = append(rows, []string{
			r.ID,
			r.Format,
			fmt.Sprintf("%d", r.Downloads),
			fmt.Sprintf("%d", r.Likes),
			gated,
		})
	}
	return pane("Search Results", true, header+renderTable(
		[]string{"repository", "format", "downloads", "likes", "gating"},
		rows, m.hub.cursor, m.tableRows(), m.paneTableWidth()), m.width, m.bodyBudget())
}

func (m *Model) hubQuantFile() string {
	if q, ok := m.selectedHubQuant(); ok && q.Format == aliases.FormatGGUF && len(q.Files) > 0 {
		return q.Files[0]
	}
	return ""
}

// viewHubQuants renders the interactive quant browser: pinned commit,
// format, host memory evidence, the per-quant table with HOST FIT badges
// and the vision projectors.
func (m *Model) viewHubQuants() string {
	l := m.hub.quants
	if l == nil {
		return pane("Quant Browser", true, mutedStyle.Render("  loading…"), m.width, m.bodyBudget())
	}
	r := l.Report
	innerW := m.paneTableWidth()
	var b strings.Builder
	b.WriteString(truncateLine(fmt.Sprintf("reference:  %s", r.InputSpelling), innerW) + "\n")
	b.WriteString(truncateLine(fmt.Sprintf("canonical:  %s", r.CanonicalRef), innerW) + "\n")
	b.WriteString(truncateLine(fmt.Sprintf("commit:     %s (pinned)", orDash(r.ResolvedCommit)), innerW) + "\n")
	b.WriteString(truncateLine(fmt.Sprintf("format:     %s", r.Format), innerW) + "\n")
	b.WriteString(truncateLine(fmt.Sprintf("host:       GPU VRAM %s · RAM %s",
		humanBytesOrUnknown(int64(l.GPUVRAMBytes)), humanBytesOrUnknown(int64(l.HostRAMBytes))), innerW) + "\n")
	b.WriteString(truncateLine("j/k move · Enter/p pull · a alias · c catalog · q other ref · r reload · Esc back", innerW) + "\n")
	if len(r.Companions) > 0 {
		b.WriteString(truncateLine(fmt.Sprintf("%d optional companions · Enter/p to choose files", len(r.Companions)), innerW) + "\n")
	}
	if len(r.Notes) > 0 {
		b.WriteString(mutedStyle.Render(truncateLine("notes: "+strings.Join(r.Notes, "; "), innerW)) + "\n")
	}
	b.WriteString("\n")
	if file := m.hubQuantFile(); file != "" {
		b.WriteString(truncateLine("file: "+file, innerW) + "\n")
	}
	rows := make([][]string, 0, len(r.Quants))
	for i, q := range r.Quants {
		fit := ""
		if i < len(l.HostFit) {
			fit = l.HostFit[i]
		}
		fitLabel := badge(fitClass(fit), "HOST FIT "+orDash(fit))
		if len(q.Files) == 1 && aliases.IsPLETable(q.Files[0]) {
			fitLabel = badge("warn", "PLE table only")
		}
		rows = append(rows, []string{
			orDash(q.Quant),
			HumanBytes(q.TotalBytes),
			fmt.Sprintf("%d", q.ShardCount),
			fitLabel,
		})
	}
	table := renderTable([]string{"quant", "size", "shards", "fit"}, rows, m.hub.quantCursor, max(1, m.tableRows()-4), innerW)
	if len(r.Projectors) > 0 {
		table += "\n" + mutedStyle.Render("vision projectors (mmproj):") + "\n"
		for _, p := range r.Projectors {
			table += mutedStyle.Render(fmt.Sprintf("  %s (%s)", p.RelativePath, HumanBytes(p.Size))) + "\n"
		}
	}
	return pane("Quant Browser — "+r.Org+"/"+r.Repo, true, b.String()+table, m.width, m.bodyBudget())
}
