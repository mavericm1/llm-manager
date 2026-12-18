package resolver

import (
	"fmt"
	"sort"
	"strings"

	"github.com/llm-manager/llm-manager/internal/store"
)

// rankBest sorts the feasible candidates by the v1 static preference order
// (ARCHITECTURE.md §8 step 3, §12: a static heuristic, NEVER a speed
// claim) and returns the sorted list:
//
//  1. Backend order: cuda (3) > vulkan (2) > cpu (1).
//  2. Fit quality: FitFull (3) > FitUncertain (2) > FitPartialOffload (1).
//  3. Within cpu: validated avx2 over generic, then more verified required
//     ISA features.
//  4. Installed active/pinned preference within the same (name, variant)
//     when !AllowUpdate: a working installed active digest is never
//     silently replaced by a newer unpromoted digest.
//  5. Stable deterministic tie-breaks: Name asc → Variant asc →
//     RecipeRevision desc → SHA256 asc.
func rankBest(list []feasible, req Request) []feasible {
	sorted := make([]feasible, len(list))
	copy(sorted, list)
	sort.SliceStable(sorted, func(i, j int) bool {
		return lessFeasible(sorted[i], sorted[j], req)
	})
	return sorted
}

// lessFeasible is the deterministic stage-3 comparator.
func lessFeasible(a, b feasible, req Request) bool {
	// 1. Backend order.
	if sa, sb := backendScore(a.artifact.Backend), backendScore(b.artifact.Backend); sa != sb {
		return sa > sb
	}
	// 2. Fit quality.
	if fa, fb := fitScore(a.fit), fitScore(b.fit); fa != fb {
		return fa > fb
	}
	// 3. Within cpu: validated avx2 over generic, then more verified
	//    required ISA features.
	if a.artifact.Backend == "cpu" && b.artifact.Backend == "cpu" {
		if ia, ib := isaScore(a.artifact), isaScore(b.artifact); ia != ib {
			return ia > ib
		}
		if len(a.artifact.CPUFeatures) != len(b.artifact.CPUFeatures) {
			return len(a.artifact.CPUFeatures) > len(b.artifact.CPUFeatures)
		}
	}
	// 4. Installed active/pinned preference within the same (name,
	//    variant) when updates are not authorized.
	if !req.AllowUpdate && a.artifact.Name == b.artifact.Name && a.artifact.Variant == b.artifact.Variant {
		if sa, sb := installedScore(a, req), installedScore(b, req); sa != sb {
			return sa > sb
		}
	}
	// 5. Stable deterministic tie-breaks.
	if a.artifact.Name != b.artifact.Name {
		return a.artifact.Name < b.artifact.Name
	}
	if a.artifact.Variant != b.artifact.Variant {
		return a.artifact.Variant < b.artifact.Variant
	}
	if a.artifact.RecipeRevision != b.artifact.RecipeRevision {
		return a.artifact.RecipeRevision > b.artifact.RecipeRevision
	}
	return a.artifact.SHA256 < b.artifact.SHA256
}

// backendScore maps a backend onto the conservative v1 preference order
// CUDA → Vulkan → CPU (ARCHITECTURE.md §8).
func backendScore(backend string) int {
	switch backend {
	case "cuda":
		return 3
	case "vulkan":
		return 2
	case "cpu":
		return 1
	default:
		return 0
	}
}

// fitScore maps a fit verdict onto its preference rank.
func fitScore(fit FitClass) int {
	switch fit {
	case FitFull:
		return 3
	case FitUncertain:
		return 2
	case FitPartialOffload:
		return 1
	default:
		return 0
	}
}

// isaScore ranks CPU candidates by validated required ISA features: a
// validated avx2 build beats a build with other verified features, which
// beats the generic baseline (ARCHITECTURE.md §8: "Prefer validated AVX2
// over generic where supported").
func isaScore(a store.RegistryArtifact) int {
	if containsString(a.CPUFeatures, "avx2") {
		return 3
	}
	if len(a.CPUFeatures) > 0 {
		return 2
	}
	return 1
}

// installedScore ranks locally installed engines within one (name, variant)
// when AllowUpdate is false: the active pointer digest wins, then any
// installed digest, then registry-only candidates.
func installedScore(f feasible, req Request) int {
	if f.install == nil {
		return 0
	}
	if ptr, ok := req.Inventory.Pointers[f.artifact.Name+"/"+f.artifact.Variant]; ok && ptr.ActiveDigest == f.artifact.SHA256 {
		return 2
	}
	return 1
}

// rankReason explains the winner deterministically, always stating that
// the order is the v1 static preference heuristic and never a speed claim
// (ARCHITECTURE.md §12).
func rankReason(sorted []feasible, req Request) string {
	const heuristic = "v1 static preference heuristic (ARCHITECTURE.md §12: a static preference order, never a speed claim): backend cuda > vulkan > cpu, then fit full > uncertain > partial-offload, then validated AVX2 over generic, installed/pinned preference when updates are not authorized, then stable tie-breaks (name asc, variant asc, recipe revision desc, digest asc)."
	top := sorted[0]
	id := func(f feasible) string {
		return fmt.Sprintf("%s/%s@%s", f.artifact.Name, f.artifact.Variant, shortDigest(f.artifact.SHA256))
	}
	if len(sorted) == 1 {
		return fmt.Sprintf("%s %s was the only compatible and feasible candidate.", heuristic, id(top))
	}
	second := sorted[1]
	var decisive string
	switch {
	case backendScore(top.artifact.Backend) != backendScore(second.artifact.Backend):
		decisive = fmt.Sprintf("%s outranks %s/%s on backend order (%s scores %d vs %d)",
			id(top), second.artifact.Name, second.artifact.Variant, top.artifact.Backend,
			backendScore(top.artifact.Backend), backendScore(second.artifact.Backend))
	case fitScore(top.fit) != fitScore(second.fit):
		decisive = fmt.Sprintf("%s outranks %s/%s on fit quality (%s vs %s)",
			id(top), second.artifact.Name, second.artifact.Variant, top.fit, second.fit)
	case top.artifact.Backend == "cpu" && top.artifact.Backend == second.artifact.Backend &&
		isaScore(top.artifact) != isaScore(second.artifact):
		decisive = fmt.Sprintf("%s outranks %s/%s on validated CPU ISA features",
			id(top), second.artifact.Name, second.artifact.Variant)
	case !req.AllowUpdate && top.artifact.Name == second.artifact.Name && top.artifact.Variant == second.artifact.Variant &&
		installedScore(top, req) != installedScore(second, req):
		decisive = fmt.Sprintf("%s is preferred over %s because the installed active digest of the same (name, variant) is never silently replaced when AllowUpdate=false",
			id(top), id(second))
	default:
		decisive = fmt.Sprintf("%s and %s tie on every preference key and are ordered by the stable tie-breaks (name, variant, recipe revision, digest)",
			id(top), id(second))
	}
	return fmt.Sprintf("%s Selected %s over %s: %s.", heuristic, id(top), id(second), decisive)
}

// sortRejections orders rejections deterministically for the Decision and
// the explain output: stage order (compatibility, feasibility, policy),
// then name, variant, digest and reason.
func sortRejections(rejs []Rejection) {
	sort.SliceStable(rejs, func(i, j int) bool {
		si, sj := stageOrder(rejs[i].Stage), stageOrder(rejs[j].Stage)
		if si != sj {
			return si < sj
		}
		if rejs[i].Name != rejs[j].Name {
			return rejs[i].Name < rejs[j].Name
		}
		if rejs[i].Variant != rejs[j].Variant {
			return rejs[i].Variant < rejs[j].Variant
		}
		if rejs[i].Digest != rejs[j].Digest {
			return rejs[i].Digest < rejs[j].Digest
		}
		return rejs[i].Reason < rejs[j].Reason
	})
}

// stageOrder maps a stage onto its explain-output group order.
func stageOrder(s Stage) int {
	switch s {
	case StageCompatibility:
		return 0
	case StageFeasibility:
		return 1
	case StagePolicy:
		return 2
	default:
		return 3
	}
}

// dedupeStrings returns the input with duplicates removed, preserving the
// first occurrence order.
func dedupeStrings(in []string) []string {
	var out []string
	seen := make(map[string]bool, len(in))
	for _, s := range in {
		if seen[s] {
			continue
		}
		seen[s] = true
		out = append(out, s)
	}
	return out
}

// joinNotes concatenates note lists, dropping empties.
func joinNotes(lists ...[]string) []string {
	var out []string
	for _, l := range lists {
		for _, s := range l {
			if strings.TrimSpace(s) != "" {
				out = append(out, s)
			}
		}
	}
	return out
}
