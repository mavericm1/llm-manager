package installer

import (
	"errors"
	"testing"

	"github.com/mavericm1/llm-manager/internal/store"
)

func TestPlanUpdates(t *testing.T) {
	artifact := func(version string, revision int, digest string) store.RegistryArtifact {
		return store.RegistryArtifact{Name: "engine", Variant: "cpu", UpstreamVersion: version, RecipeRevision: revision, SHA256: digest}
	}
	for _, tc := range []struct {
		name, local string
		offers      []store.RegistryArtifact
		want        string
	}{
		{"latest already installed", "b10", []store.RegistryArtifact{artifact("b10", 1, "local"), artifact("b9", 1, "old")}, ""},
		{"repacked same version", "b10", []store.RegistryArtifact{artifact("b10", 1, "other")}, ""},
		{"same archive relabeled", "b10", []store.RegistryArtifact{artifact("b11", 1, "local")}, ""},
		{"numeric builds", "b8", []store.RegistryArtifact{artifact("b10", 1, "new"), artifact("b9", 3, "old")}, "new"},
		{"numeric tags", "v0.9.1", []store.RegistryArtifact{artifact("v0.10.0", 1, "new")}, "new"},
		{"tag with commit", "master-999-abcdef0", []store.RegistryArtifact{artifact("master-1000-b76a6c3", 1, "new")}, "new"},
		{"unorderable commits", "main-abcd123", []store.RegistryArtifact{artifact("main-def4567", 1, "other")}, ""},
		{"recipe revision", "b10", []store.RegistryArtifact{artifact("b10", 2, "new"), artifact("b10", 1, "other")}, "new"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			local := InstalledView{Install: store.EngineInstall{Name: "engine", Variant: "cpu", UpstreamVersion: tc.local, RecipeRevision: 1, Digest: "local"}}
			plan := PlanUpdates([]InstalledView{local}, tc.offers, "", "")
			if len(plan) != 1 {
				t.Fatalf("plans = %v", plan)
			}
			got := ""
			if plan[0].Target != nil {
				got = plan[0].Target.SHA256
			}
			if got != tc.want {
				t.Fatalf("target digest = %q, want %q", got, tc.want)
			}
		})
	}
}

func TestPlanUpdatesIncludesStagedAndPreservesPins(t *testing.T) {
	local := []InstalledView{
		{Install: store.EngineInstall{Name: "engine", Variant: "cpu", UpstreamVersion: "b9", Digest: "old"}, Active: true, Pinned: true},
		{Install: store.EngineInstall{Name: "engine", Variant: "cpu", UpstreamVersion: "b11", Digest: "staged"}},
		{Install: store.EngineInstall{Name: "engine", Variant: "gpu", UpstreamVersion: "b9", Digest: "gpu"}},
	}
	offers := []store.RegistryArtifact{
		{Name: "engine", Variant: "cpu", UpstreamVersion: "b10", SHA256: "middle"},
		{Name: "engine", Variant: "cpu", UpstreamVersion: "b11", SHA256: "staged"},
		{Name: "engine", Variant: "gpu", UpstreamVersion: "b11", SHA256: "new"},
	}
	got := PlanUpdates(local, offers, "engine", "cpu")
	if len(got) != 1 || got[0].PinnedDigest != "old" || got[0].Target != nil {
		t.Fatalf("selected = %+v", got)
	}
	all := PlanUpdates(local, offers, "", "")
	if len(all) != 2 || all[1].Target != &offers[2] {
		t.Fatalf("all = %+v", all)
	}
}

func TestUpdateCanMovePinWithActivation(t *testing.T) {
	ctx := t.Context()
	inst, _ := testInstaller(t)
	old, _, _ := installVersion(t, ctx, inst, "b10", 1, true)
	if err := inst.Pin(ctx, old.Name, old.Variant, old.SHA256); err != nil {
		t.Fatal(err)
	}
	next, _, _ := installVersion(t, ctx, inst, "b11", 1, false, old)
	if _, err := inst.Install(ctx, next, InstallOptions{Activate: true, Force: true, MovePin: true}); err != nil {
		t.Fatal(err)
	}
	doc, err := inst.Stores.EngineInventory().Read(ctx)
	if err != nil {
		t.Fatal(err)
	}
	ptr := doc.Pointers[old.Name+"/"+old.Variant]
	if ptr.ActiveDigest != next.SHA256 || ptr.PinnedDigest != next.SHA256 || ptr.LastKnownGoodDigest != old.SHA256 {
		t.Fatalf("pointers after update: %+v", ptr)
	}
}

func TestUpdateAcrossRetainedVariantNames(t *testing.T) {
	local := []InstalledView{{Install: store.EngineInstall{Name: "llama.cpp", Variant: "prebuilt-cuda12", UpstreamVersion: "b13494", Digest: "current"}}}
	offers := []store.RegistryArtifact{
		{Name: "llama.cpp", Variant: "prebuilt-cuda12-b13581", UpstreamVersion: "b13581", SHA256: "next", Mode: store.ModePrebuilt},
		{Name: "llama.cpp", Variant: "prebuilt-cuda12-aarch64-b13582", UpstreamVersion: "b13582", SHA256: "other", Mode: store.ModePrebuilt},
	}
	got := PlanUpdates(local, offers, "llama.cpp", "prebuilt-cuda12")
	if len(got) != 1 || got[0].Target != &offers[0] {
		t.Fatalf("wrong or missing retained release: %+v", got)
	}
	local = append(local, InstalledView{Install: store.EngineInstall{Name: "llama.cpp", Variant: "prebuilt-cuda12-b13581", UpstreamVersion: "b13581", Digest: "next"}})
	for _, p := range PlanUpdates(local, offers, "", "") {
		if p.Target != nil {
			t.Fatalf("re-offered installed release: %+v", p)
		}
	}
}

func TestRetainedReleaseCatalogLifecycle(t *testing.T) {
	ctx := t.Context()
	inst, _ := testInstaller(t)
	fixture := func(variant, version string) store.RegistryArtifact {
		body := []byte("fake engine " + version)
		data := buildTarZst(t, []tarEntry{{name: "llama-server", body: body, mode: 0755}})
		srv := newArchiveServer(t, data, 200)
		a := makeArtifact(data, sha256Hex(body), []string{srv.mirrorU}, version, 1, FormatTarZst, "llama-server")
		a.Variant = variant
		return a
	}
	old := fixture("prebuilt-cpu", "b10")
	next := fixture("prebuilt-cpu-b11", "b11")
	seedStableChannel(ctx, t, inst.Stores, nil, old, next)
	if _, err := inst.Install(ctx, old, InstallOptions{Activate: true}); err != nil {
		t.Fatal(err)
	}
	const policy = "llama.cpp/prebuilt-cpu"
	policies := map[string]string{"chat": policy, "embed": policy, "auto": "auto", "other": "llama.cpp/prebuilt-cuda12"}
	if err := inst.Stores.DownloadableModels().Update(ctx, func(doc *store.DownloadableModelsDoc) error {
		for id, key := range policies {
			doc.Models[id] = store.DownloadableModel{ID: id, HFRef: "hf:org/repo", EnginePolicy: key, RuntimeOptions: map[string]any{"threads": 4}}
		}
		return nil
	}); err != nil {
		t.Fatal(err)
	}
	check := func(want string) {
		t.Helper()
		doc, err := inst.Stores.DownloadableModels().Read(ctx)
		if err != nil {
			t.Fatal(err)
		}
		for id, key := range policies {
			if key == policy {
				key = want
			}
			m := doc.Models[id]
			if m.EnginePolicy != key || m.RuntimeOptions["threads"] != float64(4) {
				t.Fatalf("model %s: %+v, want %s", id, m, key)
			}
		}
	}
	views, err := inst.List(ctx)
	if err != nil {
		t.Fatal(err)
	}
	plan := PlanUpdates(views, []store.RegistryArtifact{old, next}, "", "")[0]
	if _, err := inst.ApplyUpdate(ctx, plan, InstallOptions{}); err != nil {
		t.Fatal(err)
	}
	check(policy + "-b11")
	if _, err := inst.Remove(ctx, next.SHA256, true); err != nil {
		t.Fatal(err)
	}
	check(policy)
	if _, err := inst.Remove(ctx, old.SHA256, true); err != nil {
		t.Fatal(err)
	}
	check(policy)
}

func TestReactivateRetainedArchiveUsesInstalledPointers(t *testing.T) {
	ctx := t.Context()
	inst, _ := testInstaller(t)
	install := func(tag string) store.RegistryArtifact {
		t.Helper()
		body := []byte("fake " + tag)
		data := buildTarZst(t, []tarEntry{{name: "llama-server", body: body, mode: 0755}})
		srv := newArchiveServer(t, data, 200)
		a := makeArtifact(data, sha256Hex(body), []string{srv.mirrorU}, tag, 1, FormatTarZst, "llama-server")
		a.Variant = "prebuilt-cpu"
		seedStableChannel(ctx, t, inst.Stores, nil, a)
		if _, err := inst.Install(ctx, a, InstallOptions{Activate: true}); err != nil {
			t.Fatal(err)
		}
		return a
	}
	old := install("b10")
	next := install("b11")
	retained := old
	retained.Variant += "-b10"
	seedStableChannel(ctx, t, inst.Stores, nil, retained, next)
	if err := inst.Pin(ctx, next.Name, next.Variant, next.SHA256); err != nil {
		t.Fatal(err)
	}
	if _, err := inst.Install(ctx, retained, InstallOptions{Activate: true}); !errors.Is(err, ErrPinnedConflict) {
		t.Fatalf("expected short-name pin conflict, got %v", err)
	}
	if err := inst.Unpin(ctx, next.Name, next.Variant); err != nil {
		t.Fatal(err)
	}
	got, err := inst.Install(ctx, retained, InstallOptions{Activate: true})
	if err != nil {
		t.Fatal(err)
	}
	doc, err := inst.Stores.EngineInventory().Read(ctx)
	if err != nil {
		t.Fatal(err)
	}
	ptr := doc.Pointers[old.Name+"/"+old.Variant]
	if got.Variant != old.Variant || len(doc.Pointers) != 1 || ptr.ActiveDigest != old.SHA256 || ptr.LastKnownGoodDigest != next.SHA256 {
		t.Fatalf("reused variant %q, pointers %+v", got.Variant, doc.Pointers)
	}
}
