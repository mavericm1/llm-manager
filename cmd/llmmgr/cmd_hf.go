package main

import (
	"flag"
	"fmt"

	"github.com/mavericm1/llm-manager/internal/catalog/aliases"
	"github.com/mavericm1/llm-manager/internal/hwdetect"
)

// Hugging Face model search & quant browser (manager-assigned workstream):
//
//   - `llmmgr search <query>` lists Hub model repositories (GGUF /
//     safetensors) with downloads, likes and gating state;
//   - `llmmgr quants <hf-ref-or-alias>` inventories the quants and vision
//     projectors of one pinned repository and tags each set with an
//     advisory HOST FIT label derived from the probed hardware.
//
// Both commands are read-only: they never download and never print secrets.
// The HF_TOKEN rides only inside HubClient's origin-safe request path.

// Advisory HOST FIT labels of the quant browser (cmd-level presentation of
// the ARCHITECTURE.md §8 hardware snapshot; never a scheduling decision).
const (
	hostFitVRAM    = "vram"
	hostFitRAM     = "ram"
	hostFitTight   = "tight"
	hostFitNo      = "no"
	hostFitUnknown = "unknown"
)

// searchCommand implements `llmmgr search <query> [--format ...] [--limit
// ...] [--sort ...] [--json]`: Hub model repository search with the frozen
// HubClient security policy (origin-safe HF_TOKEN, bounded bodies).
func searchCommand(app *App, args []string) int {
	fs := flag.NewFlagSet("search", flag.ContinueOnError)
	fs.SetOutput(app.Stderr)
	format := fs.String("format", aliases.SearchFormatGGUF,
		"format filter: gguf (default), safetensors or all")
	limit := fs.Int("limit", aliases.SearchDefaultLimit,
		fmt.Sprintf("maximum results (1-%d, default %d)", aliases.SearchMaxLimit, aliases.SearchDefaultLimit))
	sortKey := fs.String("sort", aliases.SearchSortDownloads,
		"ordering: downloads (default), likes, trending or lastModified")
	asJSON := fs.Bool("json", false, "print the results as a JSON array")
	fs.Usage = func() {
		// fs.Output() keeps flag errors on stderr and lets the -h /
		// --help path below redirect the usage to stdout (exit 0).
		_, _ = fmt.Fprintf(fs.Output(),
			"usage: llmmgr search [options] <query>\n\n"+
				"  <query> is the free-text Hugging Face model search term.\n"+
				"  Results carry the canonical \"hf:<org>/<repo>\" pull reference.\n\noptions:\n")
		fs.PrintDefaults()
	}
	if helpTokenRequested(args) {
		fs.SetOutput(app.Stdout)
		fs.Usage()
		return 0
	}
	if _, err := parseInterspersed(fs, args); err != nil {
		return flagExitCode(err)
	}
	if fs.NArg() != 1 {
		_, _ = fmt.Fprintln(app.Stderr, "llmmgr search: exactly one search query is required")
		fs.Usage()
		return 2
	}

	ctx, cancel := app.commandContext()
	defer cancel()
	hub, err := app.hfHubClient()
	if err != nil {
		return fail(app, err)
	}
	results, err := hub.SearchModels(ctx, aliases.SearchOptions{
		Query:  fs.Arg(0),
		Format: *format,
		Limit:  *limit,
		Sort:   *sortKey,
	})
	if err != nil {
		return fail(app, err)
	}
	if *asJSON {
		if results == nil {
			results = []aliases.SearchResult{}
		}
		if err := writeJSON(app.Stdout, results); err != nil {
			return fail(app, err)
		}
		return 0
	}
	if len(results) == 0 {
		_, _ = fmt.Fprintf(app.Stdout, "llmmgr search: no models matched %q\n", fs.Arg(0))
		return 0
	}
	_, _ = fmt.Fprintf(app.Stdout, "%-48s %-13s %-11s %-7s %-8s %s\n",
		"REPO", "FORMAT", "DOWNLOADS", "LIKES", "GATED", "PULL / QUANTS REF")
	for _, r := range results {
		_, _ = fmt.Fprintf(app.Stdout, "%-48s %-13s %-11d %-7d %-8s %s\n",
			r.ID, r.Format, r.Downloads, r.Likes, gatedLabel(r), r.CanonicalRef)
	}
	return 0
}

// quantsCommand implements `llmmgr quants <hf-ref-or-alias> [--json]`:
// pinned-repository quant & projector inventory with advisory HOST FIT
// tags from the probed host hardware.
func quantsCommand(app *App, args []string) int {
	fs := flag.NewFlagSet("quants", flag.ContinueOnError)
	fs.SetOutput(app.Stderr)
	asJSON := fs.Bool("json", false, "print the quant report as JSON")
	fs.Usage = func() {
		_, _ = fmt.Fprintf(fs.Output(),
			"usage: llmmgr quants [options] <hf-ref-or-alias>\n\n"+
				"  <hf-ref-or-alias> is an aliases.toml name or\n"+
				"  \"hf:<org>/<repo>[:<quant>][@<rev>]\". An explicit :<quant> still\n"+
				"  lists EVERY quant of the repository (with a note).\n\noptions:\n")
		fs.PrintDefaults()
	}
	if helpTokenRequested(args) {
		fs.SetOutput(app.Stdout)
		fs.Usage()
		return 0
	}
	if _, err := parseInterspersed(fs, args); err != nil {
		return flagExitCode(err)
	}
	if fs.NArg() != 1 {
		_, _ = fmt.Fprintln(app.Stderr, "llmmgr quants: exactly one model reference or alias is required")
		fs.Usage()
		return 2
	}

	ctx, cancel := app.commandContext()
	defer cancel()
	hub, err := app.hfHubClient()
	if err != nil {
		return fail(app, err)
	}
	resolver := aliases.NewResolver(app.Aliases, hub)
	report, err := resolver.ListRepoQuants(ctx, fs.Arg(0))
	if err != nil {
		return fail(app, err)
	}

	// Advisory host fit (ARCHITECTURE.md §8): probe the host once; a probe
	// failure aborts (it only fails on context cancellation), while
	// unknown memory degrades to the "unknown" fit tag — never guessed.
	snap, err := app.Prober().Detect(ctx)
	if err != nil {
		return fail(app, fmt.Errorf("quants: hardware probe: %w", err))
	}
	gpuVRAM := bestGPUVRAMBytes(snap)
	hostRAM := snap.Memory.TotalBytes
	fits := make([]quantsHostFit, 0, len(report.Quants))
	for _, q := range report.Quants {
		fits = append(fits, quantsHostFit{
			Quant:   q.Quant,
			HostFit: hostFitTag(q.TotalBytes, gpuVRAM, hostRAM),
		})
	}

	if *asJSON {
		out := quantsOutput{
			Host: quantsHostInfo{
				GPUVRAMBytes: gpuVRAM,
				HostRAMBytes: hostRAM,
			},
			HostFit:          fits,
			RepoQuantsReport: report,
		}
		if err := writeJSON(app.Stdout, out); err != nil {
			return fail(app, err)
		}
		return 0
	}

	_, _ = fmt.Fprintf(app.Stdout, "repo:    %s/%s\n", report.Org, report.Repo)
	_, _ = fmt.Fprintf(app.Stdout, "ref:     %s\n", report.CanonicalRef)
	_, _ = fmt.Fprintf(app.Stdout, "commit:  %s (pinned)\n", shortCommitSHA(report.ResolvedCommit))
	_, _ = fmt.Fprintf(app.Stdout, "format:  %s\n", report.Format)
	_, _ = fmt.Fprintf(app.Stdout, "host:    GPU VRAM %s, RAM %s\n",
		orUnknownBytes(gpuVRAM), orUnknownBytes(hostRAM))
	_, _ = fmt.Fprintln(app.Stdout)
	if len(report.Notes) > 0 {
		_, _ = fmt.Fprintln(app.Stdout, "notes:")
		for _, n := range report.Notes {
			_, _ = fmt.Fprintf(app.Stdout, "  - %s\n", n)
		}
		_, _ = fmt.Fprintln(app.Stdout)
	}
	if len(report.Companions) > 0 {
		_, _ = fmt.Fprintln(app.Stdout, "OPTIONAL COMPANIONS (--companion KIND or exact path)")
		for _, c := range report.Companions {
			_, _ = fmt.Fprintf(app.Stdout, "  %-10s %-48s %s\n", aliases.CompanionKind(c.RelativePath), c.RelativePath, humanBytes(c.Size))
		}
	}
	if len(report.Quants) == 0 {
		_, _ = fmt.Fprintln(app.Stdout, "llmmgr quants: no quant sets found")
		return 0
	}
	_, _ = fmt.Fprintf(app.Stdout, "%-14s %-7s %-11s %-9s %s\n",
		"QUANT", "SHARDS", "SIZE", "HOST FIT", "REF")
	for i, q := range report.Quants {
		_, _ = fmt.Fprintf(app.Stdout, "%-14s %-7d %-11s %-9s %s\n",
			orDash(q.Quant), q.ShardCount, humanBytes(q.TotalBytes), fits[i].HostFit, q.PullRef)
	}
	if len(report.Projectors) > 0 {
		_, _ = fmt.Fprintln(app.Stdout)
		_, _ = fmt.Fprintln(app.Stdout, "VISION PROJECTORS (mmproj)")
		for _, p := range report.Projectors {
			_, _ = fmt.Fprintf(app.Stdout, "  %-48s %s\n", p.RelativePath, humanBytes(p.Size))
		}
	}
	return 0
}

// hfHubClient builds the Hub client for the search/quants browser: the
// configured HF endpoint plus the resolved HF_TOKEN. The token rides only
// inside HubClient's origin-safe request path and is never printed.
func (a *App) hfHubClient() (*aliases.HubClient, error) {
	hub, err := aliases.NewHubClient(a.Config.Download.HFEndpoint, a.Secrets().HFToken)
	if err != nil {
		return nil, fmt.Errorf("llmmgr: hub client: %w", err)
	}
	return hub, nil
}

// helpTokenRequested reports whether any argument (before a "--" separator)
// is a bare -h / --help token: leaf subcommands with positional arguments
// must answer help at ANY position with exit 0, not only at args[0].
func helpTokenRequested(args []string) bool {
	for _, a := range args {
		if a == "--" {
			return false
		}
		if a == "-h" || a == "--help" {
			return true
		}
	}
	return false
}

// quantsOutput is the --json surface of `llmmgr quants`: the host evidence,
// the per-quant advisory HOST FIT labels and the full repository report
// (RepoQuantsReport fields are promoted to the top level).
type quantsOutput struct {
	Host    quantsHostInfo  `json:"host"`
	HostFit []quantsHostFit `json:"host_fit"`
	aliases.RepoQuantsReport
}

// quantsHostInfo is the probed host memory evidence behind the fit tags.
type quantsHostInfo struct {
	// GPUVRAMBytes is the largest detected NVIDIA GPU VRAM total (0 when
	// no GPU was detected).
	GPUVRAMBytes uint64 `json:"gpu_vram_bytes"`
	// HostRAMBytes is the system MemTotal (0 when unknown).
	HostRAMBytes uint64 `json:"host_ram_bytes"`
}

// quantsHostFit is one advisory HOST FIT label of a quant set.
type quantsHostFit struct {
	Quant   string `json:"quant"`
	HostFit string `json:"host_fit"`
}

// bestGPUVRAMBytes returns the largest total VRAM across the detected
// NVIDIA GPUs (0 when none was detected).
func bestGPUVRAMBytes(snap hwdetect.Snapshot) uint64 {
	var best uint64
	for _, g := range snap.CUDA.GPUs {
		if g.TotalVRAMBytes > best {
			best = g.TotalVRAMBytes
		}
	}
	return best
}

// hostFitTag computes the advisory HOST FIT label of a quant set of
// totalBytes: "vram" when it fits 90% of the best GPU VRAM, "ram" within
// 85% of system RAM, "tight" within system RAM, "no" beyond it, and
// "unknown" when host memory is unknown (ARCHITECTURE.md §8: unknown is
// never fabricated into a verdict).
func hostFitTag(totalBytes int64, gpuVRAM, hostRAM uint64) string {
	if hostRAM == 0 {
		return hostFitUnknown
	}
	size := float64(totalBytes)
	if gpuVRAM > 0 && size <= float64(gpuVRAM)*0.90 {
		return hostFitVRAM
	}
	if size <= float64(hostRAM)*0.85 {
		return hostFitRAM
	}
	if size <= float64(hostRAM) {
		return hostFitTight
	}
	return hostFitNo
}

// gatedLabel renders the GATED column of the search table.
func gatedLabel(r aliases.SearchResult) string {
	switch {
	case !r.Gated:
		return "-"
	case r.GatedMode != "":
		return r.GatedMode
	default:
		return "yes"
	}
}

// shortCommitSHA renders the first 12 characters of a pinned commit SHA.
func shortCommitSHA(sha string) string {
	if len(sha) > 12 {
		return sha[:12]
	}
	return sha
}

// orUnknownBytes renders a byte total, mapping 0 (unknown) to "unknown".
func orUnknownBytes(n uint64) string {
	if n == 0 {
		return "unknown"
	}
	return humanBytes(int64(n))
}

// humanBytes renders a byte count with binary units (KiB/MiB/GiB/TiB),
// one decimal place; exact byte counts below 1 KiB stay integers.
func humanBytes(n int64) string {
	if n < 0 {
		return fmt.Sprintf("%d B", n)
	}
	const unit = 1024.0
	v := float64(n)
	units := []string{"B", "KiB", "MiB", "GiB", "TiB"}
	i := 0
	for v >= unit && i < len(units)-1 {
		v /= unit
		i++
	}
	if i == 0 {
		return fmt.Sprintf("%d B", n)
	}
	return fmt.Sprintf("%.1f %s", v, units[i])
}
