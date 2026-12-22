package main

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"errors"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"strings"
	"time"

	"github.com/mavericm1/llm-manager/internal/bench"
	"github.com/mavericm1/llm-manager/internal/engines/adapters"
	"github.com/mavericm1/llm-manager/internal/engines/adapters/sdcpp"
	"github.com/mavericm1/llm-manager/internal/engines/adapters/seppia"
	"github.com/mavericm1/llm-manager/internal/engines/installer"
	"github.com/mavericm1/llm-manager/internal/engines/resolver"
	"github.com/mavericm1/llm-manager/internal/hwdetect"
	"github.com/mavericm1/llm-manager/internal/profiles"
	"github.com/mavericm1/llm-manager/internal/store"
)

// workloadRequest is one shared workload resolution input (run and serve
// share it; ARCHITECTURE.md §2: run and serve resolve engines through the
// same deterministic selection).
type workloadRequest struct {
	// Set is the resolved model file set the workload runs.
	Set store.ModelSet
	// EngineBin, when non-empty, bypasses registry selection entirely:
	// the binary is identified as external and spawned through the
	// default adapter (llama-server in v1). It must be an absolute path
	// to an executable regular file.
	EngineBin string
	// EngineFamily restricts registry selection: "" or "auto" selects
	// among all candidates; any other name restricts strictly to that
	// family (a user override never silently falls back).
	EngineFamily string
	// Variant is an optional explicit variant filter.
	Variant string
	// Backend is an optional explicit backend filter ("cpu"/"cuda"/"vulkan").
	Backend string
	// Channel is the registry channel; "" defaults to stable.
	Channel string
	// Options is the normalized runtime profile requested by the user.
	Options adapters.RuntimeOptions
	// Explain prints the deterministic resolver report (ARCHITECTURE.md
	// §8) to stdout before acting on the decision.
	Explain bool
	// AllowAcquire authorizes downloading and installing a missing
	// engine. run sets it true; serve sets it false (the router never
	// downloads: unprovisioned entries answer 503).
	AllowAcquire bool
	// PublicModelID is the router-facing model ID for serve catalog
	// entries and run workloads (--alias / derived from the query).
	PublicModelID string
}

// ResolveWorkload resolves a model set plus engine into a spawn-ready,
// validated workload (ARCHITECTURE.md §7/§8):
//
//   - --engine-bin: the binary is identified as external (Origin
//     "external", Linkage "external") and spawned through the default
//     llama-server adapter; the registry is never consulted.
//   - otherwise the deterministic resolver selects among the trusted
//     (revocation-filtered) channel candidates; with AllowAcquire the
//     winning candidate is installed when missing, and the executable is
//     resolved through installer.ResolveExecutable so the archive digest
//     and known revocations are re-enforced at launch time.
func (a *App) ResolveWorkload(ctx context.Context, req workloadRequest) (adapters.Workload, error) {
	models, err := a.ModelManager()
	if err != nil {
		return adapters.Workload{}, err
	}
	members, err := models.ResolveMembers(ctx, req.Set)
	if err != nil {
		return adapters.Workload{}, fmt.Errorf("llmmgr: resolve model members: %w", err)
	}

	engineRef, err := a.resolveEngineRef(ctx, req)
	if err != nil {
		return adapters.Workload{}, err
	}

	w := adapters.Workload{
		ID:            workloadID(req.Set, engineRef),
		ModelSet:      req.Set,
		Members:       members,
		Engine:        engineRef,
		Options:       req.Options,
		PublicModelID: req.PublicModelID,
	}
	if err := w.Validate(); err != nil {
		return adapters.Workload{}, fmt.Errorf("llmmgr: invalid workload: %w", err)
	}
	// Pre-spawn capability check (ARCHITECTURE.md §7: "Reject unsupported
	// requested features before spawn"): run and serve share it, so a
	// profile that requests an unsupported feature fails here with an
	// actionable message instead of an opaque engine crash.
	if err := a.validateWorkloadCapabilities(w); err != nil {
		return adapters.Workload{}, err
	}
	return w, nil
}

// validateWorkloadCapabilities runs the 2A capability check for one
// validated workload against its engine adapter's capabilities and the
// model metadata, failing the resolution on a fatal mismatch and printing
// non-blocking warnings (e.g. context size above the trained length).
func (a *App) validateWorkloadCapabilities(w adapters.Workload) error {
	adapter, err := a.AdapterRegistry().Lookup(w.Engine.Adapter, w.Engine.AdapterVersion)
	if err != nil {
		return fmt.Errorf("llmmgr: %w", err)
	}
	caps := adapter.Capabilities(w.Engine)
	hasMMProj := false
	for _, m := range w.Members {
		if m.Role == adapters.RoleMMProj {
			hasMMProj = true
			break
		}
	}
	check := profiles.ValidateForWorkload(w.Engine.Name, w.Options, caps, w.ModelSet.Metadata, hasMMProj)
	for _, warning := range check.Warnings {
		_, _ = fmt.Fprintf(a.Stdout, "llmmgr: warning: %s\n", warning)
	}
	if check.Err != nil {
		return fmt.Errorf("llmmgr: %w", check.Err)
	}
	return nil
}

// resolveEngineRef produces the engine reference for one workload request:
// the external binary bypass, or the deterministic resolver selection with
// optional installation.
func (a *App) resolveEngineRef(ctx context.Context, req workloadRequest) (adapters.EngineRef, error) {
	if req.EngineBin != "" {
		return externalEngineRef(req.EngineBin)
	}

	channel := req.Channel
	if channel == "" {
		channel = a.ChannelOrDefault()
	}
	// Local-first resolution (ARCHITECTURE.md §6): resolve the trusted-key
	// set and the local engine inventory BEFORE touching the registry, so
	// a local-only user (engines built/ingested via 'llmmgr engine build',
	// no trusted keys) never stalls on a DNS lookup to an unreachable
	// registry. A malformed key set is not swallowed here: IndexClient
	// resolves the same set and rejects it loudly below.
	keys, _ := a.TrustedKeys()
	idx, err := a.IndexClient()
	if err != nil {
		return adapters.EngineRef{}, err
	}
	inventory, err := a.Stores().EngineInventory().Read(ctx)
	if err != nil {
		return adapters.EngineRef{}, fmt.Errorf("llmmgr: read engine inventory: %w", err)
	}

	view, err := idx.Candidates(ctx, channel)
	if err != nil {
		return adapters.EngineRef{}, fmt.Errorf("llmmgr: read registry candidates: %w", err)
	}
	// A cold or stale index cannot authorize anything, but installed
	// engines remain usable offline (ARCHITECTURE.md §6 step 3). With
	// acquisition authorized, trusted keys configured and NO local
	// installs, try one explicit refresh first so a fresh machine can
	// bootstrap from the signed registry; a local-only user without keys
	// never issues a doomed refresh, and a machine that already holds
	// engines keeps resolving them without any network I/O. A failed
	// refresh degrades to the persisted (possibly stale) view instead of
	// failing the command.
	if req.AllowAcquire && len(view.Artifacts) == 0 && len(keys) > 0 && len(inventory.Installs) == 0 {
		if _, rerr := idx.Refresh(ctx, channel); rerr == nil {
			if view, err = idx.Candidates(ctx, channel); err != nil {
				return adapters.EngineRef{}, fmt.Errorf("llmmgr: read registry candidates: %w", err)
			}
		}
	}

	host, err := hwdetect.NewProber().Detect(ctx)
	if err != nil {
		return adapters.EngineRef{}, fmt.Errorf("llmmgr: detect hardware: %w", err)
	}
	revoked := make(map[string]bool, len(view.KnownRevokedSHA256))
	for _, d := range view.KnownRevokedSHA256 {
		revoked[d] = true
	}

	family := req.EngineFamily
	if family == "" {
		family = resolver.EngineFamilyAuto
	}

	// 2D local preference ranking inputs: the host and profile
	// fingerprints plus the cached comparable benchmark records. The
	// resolver only ranks eligible candidates by matching evidence —
	// compatibility, feasibility, pins and revocations always win.
	hwFingerprint := bench.HardwareFingerprint(host)
	profileFingerprint := ""
	if opts, nerr := profiles.NormalizeOptions(req.Options); nerr == nil {
		profileFingerprint = profiles.Fingerprint(opts)
	}
	evidence := a.localBenchmarkEvidence(ctx, req.Set.SetDigest, hwFingerprint)
	// 3H community evidence: the non-expired verified community
	// submissions from the community cache store. The resolver treats
	// them as SECONDARY ranking evidence — they only apply when no
	// candidate carries matching local benchmark evidence (ARCHITECTURE.md
	// §11 Phase 3: "Local measurements outrank comparable trusted
	// community results").
	communityEvidence := a.communityBenchmarkEvidence(ctx)

	decision, resolveErr := resolver.Resolve(resolver.Request{
		EngineFamily:          family,
		Variant:               req.Variant,
		Backend:               req.Backend,
		Channel:               channel,
		Model:                 req.Set,
		Options:               req.Options,
		Host:                  host,
		Candidates:            view.Artifacts,
		AuthorizesNewInstalls: view.AuthorizesNewInstalls,
		Revoked:               revoked,
		Inventory:             *inventory,
		AllowUpdate:           false, // an index refresh never silently replaces a working engine
		HostFingerprint:       hwFingerprint,
		ProfileFingerprint:    profileFingerprint,
		OptimizeGoal:          resolver.OptimizeGoalBalanced,
		LocalBenchmarks:       evidence,
		CommunityBenchmarks:   communityEvidence,
	})
	if req.Explain {
		_, _ = fmt.Fprintln(a.Stdout, resolver.FormatExplain(decision))
	}
	if decision.Selected == nil {
		// Cold-start AUTO-INSTALL of a matching embedded prebuilt-upstream
		// recipe (prebuilt-first policy, ARCHITECTURE.md §1/§4). This is the
		// LAST resort and is strictly gated:
		//   - only `run` acquires (serve's AllowAcquire is false → never
		//     downloads),
		//   - a signed registry (view.Artifacts) or an installed engine keeps
		//     resolver precedence (len(view.Artifacts) == 0 here, and
		//     decision.Selected == nil means no engine fit),
		//   - a trust-policy rejection (revoked digest / pinned variant) is
		//     never bypassed,
		//   - App.DisableEmbeddedAutoInstall turns it off entirely.
		if req.AllowAcquire && !a.DisableEmbeddedAutoInstall && len(view.Artifacts) == 0 && !embeddedAutoInstallPolicyBlocked(decision) {
			return a.autoInstallEmbeddedPrebuilt(ctx, req, host, decision)
		}
		if resolveErr != nil {
			return adapters.EngineRef{}, resolveErr
		}
		return adapters.EngineRef{}, errors.New("llmmgr: " + (&resolver.NoFitError{Rejections: decision.Rejections, Remedies: decision.Remedies}).Error())
	}
	sel := decision.Selected

	if sel.NeedsInstall {
		if !req.AllowAcquire {
			return adapters.EngineRef{}, fmt.Errorf(
				"llmmgr: engine %s/%s (%s) is not installed; install it with 'llmmgr engine install %s/%s --channel %s' or pass --engine-bin",
				sel.Artifact.Name, sel.Artifact.Variant, sel.Artifact.UpstreamVersion,
				sel.Artifact.Name, sel.Artifact.Variant, channel)
		}
		if _, ierr := a.installSelected(ctx, sel, channel); ierr != nil {
			return adapters.EngineRef{}, ierr
		}
	}

	// ResolveExecutable re-verifies the on-disk install against the
	// signed digest and rejects known revocations at launch time
	// (ARCHITECTURE.md §6 step 3: revocations apply even to installed
	// and pinned engines).
	inst, err := a.Installer()
	if err != nil {
		return adapters.EngineRef{}, err
	}
	engineRef, err := inst.ResolveExecutable(ctx, sel.Artifact.SHA256)
	if err != nil {
		return adapters.EngineRef{}, fmt.Errorf("llmmgr: resolve engine executable: %w", err)
	}
	return engineRef, nil
}

// localBenchmarkEvidence loads the cached 2C benchmark records for this
// model set and host from the benchmark cache store and converts them into
// resolver stage-3 evidence (workstream 2D). It is best-effort: a store
// failure warns and yields no evidence, so the v1 static heuristic keeps
// applying instead of failing the resolution.
func (a *App) localBenchmarkEvidence(ctx context.Context, modelSetDigest, hwFingerprint string) []resolver.BenchmarkEvidence {
	st := bench.NewStore(a.Paths)
	records, err := st.List(ctx, bench.QueryFilter{
		ModelSetDigest:      modelSetDigest,
		HardwareFingerprint: hwFingerprint,
	})
	if err != nil {
		_, _ = fmt.Fprintf(a.Stderr, "llmmgr: warning: read benchmark cache: %v\n", err)
		return nil
	}
	if len(records) == 0 {
		return nil
	}
	out := make([]resolver.BenchmarkEvidence, 0, len(records))
	for _, rec := range records {
		out = append(out, resolver.BenchmarkEvidence{
			EngineDigest:        rec.Key.EngineDigest,
			ExecutableSHA256:    rec.Key.ExecutableSHA256,
			ModelSetDigest:      rec.Key.ModelSetDigest,
			HardwareFingerprint: rec.Key.HardwareFingerprint,
			ProfileFingerprint:  rec.Key.ProfileFingerprint,
			GenTokensPerSec:     rec.Metrics.GenTokensPerSec,
			PrefillTokensPerSec: rec.Metrics.PrefillTokensPerSec,
			TTFTMs:              rec.Metrics.TTFTMs,
			EndToEndMs:          rec.Metrics.EndToEndMs,
			PeakRSSBytes:        rec.Metrics.PeakRSSBytes,
			MeasuredAt:          rec.MeasuredAt,
		})
	}
	return out
}

// communityBenchmarkEvidence loads the non-expired verified community
// submissions from the community cache store and converts them into
// resolver stage-3 evidence (workstream 3H). It is best-effort: a store
// failure warns and yields no evidence, so local benchmarks and the v1
// static heuristic keep applying instead of failing the resolution.
func (a *App) communityBenchmarkEvidence(ctx context.Context) []resolver.BenchmarkEvidence {
	cs := bench.NewCommunityStore(a.Paths)
	subs, err := cs.ListValid(ctx, time.Now())
	if err != nil {
		_, _ = fmt.Fprintf(a.Stderr, "llmmgr: warning: read community benchmark cache: %v\n", err)
		return nil
	}
	return communityEvidenceFromSubmissions(subs)
}

// communityEvidenceFromSubmissions converts verified community submissions
// into resolver benchmark evidence. The conversion lives in CLI composition
// so internal/bench never depends on internal/engines/resolver (no import
// cycle) while the resolver keeps its zero-dependency evidence contract.
func communityEvidenceFromSubmissions(subs []bench.CommunitySubmission) []resolver.BenchmarkEvidence {
	if len(subs) == 0 {
		return nil
	}
	out := make([]resolver.BenchmarkEvidence, 0, len(subs))
	for _, sub := range subs {
		out = append(out, resolver.BenchmarkEvidence{
			EngineDigest:        sub.EngineDigest,
			ExecutableSHA256:    sub.ExecutableSHA256,
			ModelSetDigest:      sub.ModelSetDigest,
			HardwareFingerprint: sub.HardwareFingerprint,
			ProfileFingerprint:  sub.ProfileFingerprint,
			GenTokensPerSec:     sub.Metrics.GenTokensPerSec,
			PrefillTokensPerSec: sub.Metrics.PrefillTokensPerSec,
			TTFTMs:              sub.Metrics.TTFTMs,
			EndToEndMs:          sub.Metrics.EndToEndMs,
			PeakRSSBytes:        sub.Metrics.PeakRSSBytes,
			MeasuredAt:          sub.VerifiedAt,
			SourceLabel:         sub.SourceLabel,
		})
	}
	return out
}

// installSelected installs the resolver-selected artifact and returns the
// immutable install record.
func (a *App) installSelected(ctx context.Context, sel *resolver.SelectedCandidate, channel string) (store.EngineInstall, error) {
	inst, err := a.Installer()
	if err != nil {
		return store.EngineInstall{}, err
	}
	install, err := inst.Install(ctx, sel.Artifact, installer.InstallOptions{
		Channel:  channel,
		Activate: true,
	})
	if err != nil {
		return store.EngineInstall{}, fmt.Errorf("llmmgr: install engine %s/%s: %w",
			sel.Artifact.Name, sel.Artifact.Variant, err)
	}
	_, _ = fmt.Fprintf(a.Stdout, "llmmgr: installed %s %s %s (%s)\n",
		install.Name, install.Variant, install.Version, shortDigest(install.Digest))
	return install, nil
}

// externalEngineRef validates an --engine-bin path and identifies the
// binary as an external engine (ARCHITECTURE.md §2: "--engine-bin <path>
// bypasses registry selection, identifies the binary as external and uses
// the selected adapter (default: llama-server in v1)"). The path must be
// absolute and an executable regular file; the content digest identifies
// the binary.
func externalEngineRef(bin string) (adapters.EngineRef, error) {
	if !filepath.IsAbs(bin) {
		return adapters.EngineRef{}, fmt.Errorf("llmmgr: --engine-bin %q must be an absolute path", bin)
	}
	st, err := os.Stat(bin)
	if err != nil {
		return adapters.EngineRef{}, fmt.Errorf("llmmgr: --engine-bin %q: %w", bin, err)
	}
	if !st.Mode().IsRegular() {
		return adapters.EngineRef{}, fmt.Errorf("llmmgr: --engine-bin %q is not a regular file", bin)
	}
	if st.Mode().Perm()&0111 == 0 {
		return adapters.EngineRef{}, fmt.Errorf("llmmgr: --engine-bin %q is not executable", bin)
	}
	digest, err := hashFile(bin)
	if err != nil {
		return adapters.EngineRef{}, err
	}
	return adapters.EngineRef{
		Digest:           digest,
		ExecutableSHA256: digest,
		ExecutablePath:   bin,
		Name:             "external",
		Version:          "external",
		Adapter:          externalAdapterName(bin),
		AdapterVersion:   1,
		Linkage:          adapters.LinkageExternal,
		Origin:           adapters.OriginExternal,
		// Features and SupportedArchitectures stay nil: an external
		// binary reports no registry-tested compatibility (unknown, not
		// negative evidence).
	}, nil
}

// externalAdapterName maps an external engine binary onto the adapter
// that can drive it. Without a registry artifact the binary name is the
// only signal available: stable-diffusion.cpp's sd-server gets its own
// adapter (image generation/editing argv, health and error contract);
// every other binary keeps the v1 default llama-server adapter
// (ARCHITECTURE.md §2: "--engine-bin ... uses the selected adapter
// (default: llama-server in v1)").
func externalAdapterName(bin string) string {
	base := filepath.Base(bin)
	if strings.EqualFold(base, sdcpp.AdapterName) {
		return sdcpp.AdapterName
	}
	if strings.EqualFold(base, seppia.AdapterName) {
		return seppia.AdapterName
	}
	return "llama-server"
}

// hashFile returns the SHA-256 of the file content as 64-char lowercase
// hex.
func hashFile(path string) (string, error) {
	f, err := os.Open(path)
	if err != nil {
		return "", fmt.Errorf("llmmgr: open %s: %w", path, err)
	}
	defer func() { _ = f.Close() }()
	h := sha256.New()
	if _, err := io.Copy(h, f); err != nil {
		return "", fmt.Errorf("llmmgr: hash %s: %w", path, err)
	}
	return hex.EncodeToString(h.Sum(nil)), nil
}

// workloadID derives the deterministic workload instance identity from the
// model set digest and the engine digest (12 hex characters each). The
// supervisor appends the per-process "-N" suffix.
func workloadID(set store.ModelSet, engine adapters.EngineRef) string {
	setPart := shortDigest(set.SetDigest)
	enginePart := shortDigest(engine.Digest)
	if setPart == "" {
		setPart = "model"
	}
	if enginePart == "" {
		enginePart = "engine"
	}
	return setPart + "-" + enginePart
}

// shortDigest renders the first 12 hex characters of a digest for compact
// CLI output; shorter or empty values pass through unchanged.
func shortDigest(d string) string {
	if len(d) <= 12 {
		return d
	}
	return d[:12]
}
