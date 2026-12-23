// Package release identifies prebuilt engine variants across catalog rotations.
package release

import (
	"regexp"
	"strings"

	"github.com/mavericm1/llm-manager/internal/hwdetect"
	"github.com/mavericm1/llm-manager/internal/store"
)

// Catalog tags include b13581, v0.9.2, tqp-v0.4.0 and master-1281-b76a6c3.
// Compare the numeric part within a series. A commit hash has no time ordering.
var releaseTag = regexp.MustCompile(`^([^0-9]*)([0-9]+(?:\.[0-9]+)*)(?:-[a-fA-F0-9]{7,40})?$`)

// Newer compares revisions within a tag and build numbers across tags.
func Newer(a *store.RegistryArtifact, version string, revision int) bool {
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

// Series returns the engine and hardware variant without a release suffix.
// Retained prebuilt recipes append the upstream tag to the variant. Older
// Prism and SD recipes use shortened tags. Strip only a matching release
// suffix, keeping architecture, CUDA version and SM restrictions intact.
func Series(name, variant, version string) string {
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

// Retained reports whether a registry archive has moved to a versioned
// variant of the same installed release. Never alias other hardware variants.
func Retained(a store.RegistryArtifact, in store.EngineInstall) bool {
	return a.Mode == store.ModePrebuilt && in.Origin == store.OriginRegistry &&
		a.Variant != in.Variant && a.Name == in.Name && a.Backend == in.Backend &&
		a.SHA256 == in.Digest && a.UpstreamVersion == in.UpstreamVersion && a.Commit == in.Commit &&
		Series(a.Name, a.Variant, a.UpstreamVersion) == Series(in.Name, in.Variant, in.UpstreamVersion)
}
