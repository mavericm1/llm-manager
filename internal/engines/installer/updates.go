package installer

import (
	"context"
	"fmt"
	"regexp"
	"strings"
	"time"

	"github.com/mavericm1/llm-manager/internal/hwdetect"
	"github.com/mavericm1/llm-manager/internal/store"
)

// FamilyUpdate describes one installed name/variant. Target is nil unless
// the registry offers a release newer than every local copy, including staged ones.
type FamilyUpdate struct {
	Key          string
	PinnedDigest string
	Target       *store.RegistryArtifact
}

// PlanUpdates takes List and the non-revoked artifacts from a current
// CandidateView. Empty filters include all installed families, in List order.
func PlanUpdates(installed []InstalledView, artifacts []store.RegistryArtifact, name, variant string) []FamilyUpdate {
	bySeries := make(map[string][]InstalledView)
	byKey := make(map[string]int)
	var plans []FamilyUpdate
	for _, v := range installed {
		in := v.Install
		series := releaseSeries(in.Name, in.Variant, in.UpstreamVersion)
		bySeries[series] = append(bySeries[series], v)
		if (name != "" && name != in.Name) || (variant != "" && variant != in.Variant) {
			continue
		}
		key := in.Name + "/" + in.Variant
		i, ok := byKey[key]
		if !ok {
			i = len(plans)
			byKey[key] = i
			plans = append(plans, FamilyUpdate{Key: key})
		}
		if v.Pinned {
			plans[i].PinnedDigest = in.Digest
		}
	}
	for j := range artifacts {
		a := &artifacts[j]
		series := releaseSeries(a.Name, a.Variant, a.UpstreamVersion)
		local := bySeries[series]
		if len(local) == 0 || !upgradeForAll(a, local) {
			continue
		}
		for _, v := range local {
			key := v.Install.Name + "/" + v.Install.Variant
			i, ok := byKey[key]
			if !ok || (v.Install.Variant != a.Variant && a.Mode != store.ModePrebuilt) {
				continue
			}
			best := plans[i].Target
			if best == nil || newerRelease(a, best.UpstreamVersion, best.RecipeRevision) ||
				(a.UpstreamVersion == best.UpstreamVersion && a.RecipeRevision == best.RecipeRevision && a.SHA256 > best.SHA256) {
				plans[i].Target = a
			}
		}
	}
	return plans
}

// Catalog tags include b13581, v0.9.2, tqp-v0.4.0 and master-1281-b76a6c3.
// Compare the numeric part within a series. A commit hash has no time ordering.
var releaseTag = regexp.MustCompile(`^([^0-9]*)([0-9]+(?:\.[0-9]+)*)(?:-[a-fA-F0-9]{7,40})?$`)

func newerRelease(a *store.RegistryArtifact, version string, revision int) bool {
	if a.UpstreamVersion == version {
		return a.RecipeRevision > revision
	}
	next, current := releaseTag.FindStringSubmatch(a.UpstreamVersion), releaseTag.FindStringSubmatch(version)
	if next == nil || current == nil || next[1] != current[1] {
		return false
	}
	order, err := hwdetect.CompareVersion(next[2], current[2])
	return err == nil && order > 0
}

// Retained prebuilt recipes append the upstream tag to the variant. Older
// Prism and SD recipes use shortened tags. Strip only a matching release
// suffix, keeping architecture, CUDA version and SM restrictions intact.
func releaseSeries(name, variant, version string) string {
	key := name + "/" + variant
	if !strings.HasPrefix(variant, "prebuilt-") || version == "" {
		return key
	}
	tag := strings.ToLower(version)
	if base, ok := strings.CutSuffix(key, "-"+tag); ok {
		return base
	}
	switch name {
	case "prism-llama.cpp":
		tag = strings.TrimPrefix(tag, "prism-")
	case "stable-diffusion.cpp":
	default:
		return key
	}
	if i := strings.LastIndexByte(tag, '-'); i > 0 && releaseTag.MatchString(tag) {
		return strings.TrimSuffix(key, "-"+tag[:i])
	}
	return key
}

func upgradeForAll(a *store.RegistryArtifact, local []InstalledView) bool {
	for _, v := range local {
		in := v.Install
		if a.SHA256 == in.Digest || !newerRelease(a, in.UpstreamVersion, in.RecipeRevision) {
			return false
		}
	}
	return true
}

// ApplyUpdate activates a planned release and moves explicit catalog
// references if the signed registry uses a different retained variant name.
func (in *Installer) ApplyUpdate(ctx context.Context, plan FamilyUpdate, opts InstallOptions) (store.EngineInstall, error) {
	if plan.Target == nil {
		return store.EngineInstall{}, fmt.Errorf("installer: no update for %s", plan.Key)
	}
	key := plan.Target.Name + "/" + plan.Target.Variant
	if plan.Key != key && plan.PinnedDigest != "" {
		return store.EngineInstall{}, fmt.Errorf("unpin %s before switching to %s", plan.Key, key)
	}
	opts.Activate = true
	install, err := in.Install(ctx, *plan.Target, opts)
	if err != nil || plan.Key == key {
		return install, err
	}
	return install, in.moveCatalogPolicy(ctx, plan.Key, key)
}

func (in *Installer) moveCatalogPolicy(ctx context.Context, from, to string) error {
	now := in.nowUTC().Format(time.RFC3339)
	err := in.Stores.DownloadableModels().Update(ctx, func(doc *store.DownloadableModelsDoc) error {
		for id, m := range doc.Models {
			if strings.TrimSpace(m.EnginePolicy) == from {
				m.EnginePolicy = to
				m.UpdatedAt = now
				doc.Models[id] = m
			}
		}
		return nil
	})
	if err != nil {
		return fmt.Errorf("engine changed but catalog migration from %s to %s failed: %w", from, to, err)
	}
	return nil
}

// If a retained variant was removed, use another active release of the
// same engine and hardware variant. Never fall back to an unrelated backend.
func (in *Installer) reconcileRemovedVariant(ctx context.Context, removed store.EngineInstall) error {
	if !strings.HasPrefix(removed.Variant, "prebuilt-") {
		return nil
	}
	views, err := in.List(ctx)
	if err != nil {
		return err
	}
	series := releaseSeries(removed.Name, removed.Variant, removed.UpstreamVersion)
	var best *store.EngineInstall
	for i, v := range views {
		a := &views[i].Install
		if v.Revoked || releaseSeries(a.Name, a.Variant, a.UpstreamVersion) != series {
			continue
		}
		if a.Variant == removed.Variant {
			return nil
		}
		if !v.Active {
			continue
		}
		if best == nil || newerRelease(&store.RegistryArtifact{UpstreamVersion: a.UpstreamVersion, RecipeRevision: a.RecipeRevision}, best.UpstreamVersion, best.RecipeRevision) {
			best = a
		}
	}
	if best == nil {
		return nil
	}
	return in.moveCatalogPolicy(ctx, removed.Name+"/"+removed.Variant, best.Name+"/"+best.Variant)
}
