package app

import (
	"errors"
	"strings"
	"testing"

	"github.com/mavericm1/llm-manager/internal/engines/adapters"
	"github.com/mavericm1/llm-manager/internal/engines/installer"
	"github.com/mavericm1/llm-manager/internal/engines/resolver"
	"github.com/mavericm1/llm-manager/internal/hwdetect"
	"github.com/mavericm1/llm-manager/internal/store"
)

func TestReviewedPrebuiltRevocationsAcrossChannels(t *testing.T) {
	// The signed archive, direct recipe install and patched executable all
	// have different identities. Exercise the real reviewed b13710 mapping
	// without needing to install or run the binary.
	const (
		archive  = "6ba5cdcfdaba4168a839c376a87619314eaa0fa2722d8e2653572556d8387c1c"
		direct   = "14c306c750c68d000deaa140371b23a38d2a2a25d25e1cb0f44a136ea349e2af"
		upstream = "3e55051c1d6539f06faafa62a947056a7c7198e4cde6d1ae99651a01d86fb50f"
		patched  = "ae73401397f559171ad0b9b247d5268c5ae9e7d855428067f28f6a634217f2e7"
	)
	for _, tc := range []struct {
		name, origin, digest, executable, revoked string
	}{
		{"direct archive", store.OriginPrebuiltUpstream, direct, upstream, archive},
		{"patched direct executable", store.OriginPrebuiltUpstream, direct, patched, upstream},
		{"patched registry executable", store.OriginRegistry, archive, patched, upstream},
	} {
		t.Run(tc.name, func(t *testing.T) {
			svc, b, set := newTestExternalService(t)
			ctx := t.Context()
			idx, err := b.IndexClient()
			if err != nil {
				t.Fatal(err)
			}
			inst := &installer.Installer{Stores: b.stores, Index: idx}
			in := store.EngineInstall{
				Name: "llama.cpp", Variant: "prebuilt-cpu", Digest: tc.digest, Version: "b13710-r1", UpstreamVersion: "b13710",
				Commit: "5090ef2882aa8c665218b633b840ef48afd186c0", RecipeRevision: 1, Adapter: "llama-server", AdapterVersion: 1, Executable: "llama-server",
				ExecutableSHA256: tc.executable, InstallDir: t.TempDir(), Origin: tc.origin, Backend: "cpu", Linkage: store.LinkagePrebuiltUpstream,
				Compatibility: &store.CompatibilitySummary{OS: "linux", Arch: "x86_64", Backend: "cpu", Linkage: store.LinkagePrebuiltUpstream, Formats: []string{"gguf"}},
			}
			if err := b.stores.EngineInventory().Update(ctx, func(doc *store.EngineInventoryDoc) error {
				doc.Installs[in.Digest] = in
				doc.Pointers[in.Name+"/"+in.Variant] = store.EnginePointer{ActiveDigest: in.Digest, PinnedDigest: in.Digest}
				return nil
			}); err != nil {
				t.Fatal(err)
			}
			selectEngine := func(embeddings bool) resolver.Decision {
				t.Helper()
				batch := svc.withBatch()
				batch.batch.host = &hwdetect.Snapshot{OS: "linux", Arch: "x86_64"}
				req := Request{Set: set, EngineFamily: in.Name, Variant: in.Variant}
				req.Options.Embeddings = embeddings
				plan, err := batch.selectEngine(ctx, req, true)
				if err != nil {
					t.Fatal(err)
				}
				return plan.decision
			}
			decision := selectEngine(true)
			if decision.Selected == nil || decision.Selected.Artifact.SHA256 != in.Digest {
				t.Fatalf("expected reviewed install before revocation, got %+v", decision.Rejections)
			}
			// No stable snapshot. Even a channel with only prior revocations
			// must prevent reuse after an earlier successful selection.
			if err := b.stores.EngineList().Update(ctx, func(doc *store.EngineListDoc) error {
				doc.Channels[store.ChannelExperimental] = store.ChannelState{KnownRevokedSHA256: []string{tc.revoked}}
				return nil
			}); err != nil {
				t.Fatal(err)
			}
			if _, err := inst.ResolveExecutable(ctx, decision.Selected.Artifact.SHA256); !errors.Is(err, installer.ErrArtifactRevoked) {
				t.Errorf("resolution: wanted revocation before accessing executable, got %v", err)
			}
			cached := adapters.EngineRef{Digest: in.Digest, ExecutableSHA256: in.ExecutableSHA256, Origin: in.Origin, Linkage: in.Linkage}
			if err := installer.CheckLaunchRevocations(ctx, b.stores, cached); !errors.Is(err, installer.ErrArtifactRevoked) {
				t.Errorf("launch recheck: expected revocation for cached reference, got %v", err)
			}
			if list, err := inst.List(ctx); err != nil || len(list) != 1 || !list[0].Revoked {
				t.Errorf("installed engine not marked revoked: %+v, %v", list, err)
			}
			for _, embeddings := range []bool{true, false} {
				got := selectEngine(embeddings)
				if got.Selected != nil || len(got.Rejections) != 1 || got.Rejections[0].Stage != resolver.StagePolicy || !strings.Contains(got.Rejections[0].Reason, "revoked") {
					t.Errorf("embeddings=%v: expected policy rejection, got selection=%v, rejections=%+v", embeddings, got.Selected != nil, got.Rejections)
				}
			}
		})
	}
}
