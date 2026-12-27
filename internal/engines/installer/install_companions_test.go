package installer

import (
	"archive/tar"
	"context"
	"errors"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/mavericm1/llm-manager/internal/store"
)

// ---------------------------------------------------------------------------
// Owner-approved Option 1 amendment: companion archives on the REGISTRY
// install path (Install downloads + verifies every companion before any
// staging) and the offline companion-count gate (an artifact declaring
// companions never installs incompletely through the bundle path).
// ---------------------------------------------------------------------------

// companionServer serves the main archive and the companion archive.
type companionServer struct {
	main      []byte
	companion []byte
	server    *httptest.Server
}

func newCompanionServer(t *testing.T, main, companion []byte) *companionServer {
	t.Helper()
	s := &companionServer{main: main, companion: companion}
	mux := http.NewServeMux()
	mux.HandleFunc("/main", func(w http.ResponseWriter, _ *http.Request) {
		w.Header().Set("Content-Type", "application/octet-stream")
		_, _ = w.Write(s.main)
	})
	mux.HandleFunc("/companion", func(w http.ResponseWriter, _ *http.Request) {
		w.Header().Set("Content-Type", "application/octet-stream")
		_, _ = w.Write(s.companion)
	})
	s.server = httptest.NewServer(mux)
	t.Cleanup(s.server.Close)
	return s
}

func TestInstallRegistryCompanionIntegration(t *testing.T) {
	ctx := context.Background()
	mainArchive := buildTarZst(t, []tarEntry{
		{name: "llama-server", body: fakeExecutable, mode: 0o755},
	})
	compArchive := buildTarGz(t, []tarEntry{
		{name: "libcudart.so.12", body: []byte("ELF-ish cudart"), mode: 0o644},
	})
	srv := newCompanionServer(t, mainArchive, compArchive)

	artifact := makeArtifact(mainArchive, sha256Hex(fakeExecutable), []string{srv.server.URL + "/main"}, "b13449", 1, FormatTarZst, "llama-server")
	artifact.Linkage = store.LinkagePrebuiltUpstream
	artifact.GlibcMin = "2.35"
	artifact.Companions = []store.CompanionArchive{{
		URLs:          []string{srv.server.URL + "/companion"},
		SHA256:        sha256Hex(compArchive),
		Size:          int64(len(compArchive)),
		ArchiveFormat: FormatTarGz,
	}}

	inst, paths := testInstaller(t)
	seedStableChannel(ctx, t, inst.Stores, nil, artifact)

	rec, err := inst.Install(ctx, artifact, InstallOptions{Channel: store.ChannelStable, SkipNixOSPatch: true})
	if err != nil {
		t.Fatalf("Install with companion: %v", err)
	}
	// The companion library landed BESIDE the executable.
	compPath := filepath.Join(rec.InstallDir, "libcudart.so.12")
	got, err := os.ReadFile(compPath)
	if err != nil || string(got) != "ELF-ish cudart" {
		t.Fatalf("companion content: %q, %v", got, err)
	}
	// No companion download left behind in the cache.
	matches, _ := filepath.Glob(filepath.Join(paths.DownloadsCacheDir(), "engine-companion-*"))
	if len(matches) > 0 {
		t.Fatalf("companion download left behind: %v", matches)
	}
	if left := stagingDirsLeft(t, paths); len(left) > 0 {
		t.Fatalf("staging dirs left: %v", left)
	}

	ref, err := inst.ResolveExecutable(ctx, rec.Digest)
	if err != nil {
		t.Fatal(err)
	}
	setRevocation := func(digest string) {
		t.Helper()
		if err := inst.Stores.EngineList().Update(ctx, func(doc *store.EngineListDoc) error {
			doc.Channels[store.ChannelExperimental] = store.ChannelState{KnownRevokedSHA256: []string{digest}}
			return nil
		}); err != nil {
			t.Fatal(err)
		}
	}
	setRevocation(sha256Hex([]byte("unrelated")))
	if err := CheckLaunchRevocations(ctx, inst.Stores, ref); err != nil {
		t.Fatalf("unrelated revocation: %v", err)
	}
	setRevocation(artifact.Companions[0].SHA256)
	checkRejected := func(scenario string) {
		t.Helper()
		if _, err := inst.ResolveExecutable(ctx, rec.Digest); !errors.Is(err, ErrArtifactRevoked) {
			t.Errorf("%s: resolve after companion revocation = %v", scenario, err)
		}
		if err := CheckLaunchRevocations(ctx, inst.Stores, ref); !errors.Is(err, ErrArtifactRevoked) {
			t.Errorf("%s: launch after companion revocation = %v", scenario, err)
		}
		if list, err := inst.List(ctx); err != nil || len(list) != 1 || !list[0].Revoked {
			t.Errorf("%s: installed package not flagged as revoked: %v", scenario, err)
		}
	}
	checkRejected("still listed")
	seedStableChannel(ctx, t, inst.Stores, nil)
	checkRejected("retired from the index")
	replacement := artifact
	replacement.Companions = nil
	seedStableChannel(ctx, t, inst.Stores, nil, replacement)
	if _, err := inst.Install(ctx, replacement, InstallOptions{Activate: true}); !errors.Is(err, ErrArtifactRevoked) {
		t.Errorf("reused existing package with revoked companion: %v", err)
	}
	// Legacy installs only have the signed listing to identify companions.
	seedStableChannel(ctx, t, inst.Stores, nil, artifact)
	if err := os.Remove(filepath.Join(rec.InstallDir, RegistryCompanionsName)); err != nil {
		t.Fatal(err)
	}
	checkRejected("legacy install")
}

// TestInstallRegistryCompanionWrapperDirFlattened covers the
// owner-approved Option 1 amendment (2026-12-18): a companion archive
// whose payload sits in a SINGLE top-level wrapper directory (the shape
// of llama.cpp's cudart release asset) is flattened so every library
// lands beside the executable — $ORIGIN-relative loading resolves flat
// siblings only, never a nested wrapper dir.
func TestInstallRegistryCompanionWrapperDirFlattened(t *testing.T) {
	ctx := context.Background()
	mainArchive := buildTarZst(t, []tarEntry{
		{name: "llama-server", body: fakeExecutable, mode: 0o755},
	})
	compArchive := buildTarGz(t, []tarEntry{
		{name: "cudart-wrapper/", typeflag: tar.TypeDir, mode: 0o755},
		{name: "cudart-wrapper/libcudart.so.12", body: []byte("ELF-ish cudart"), mode: 0o644},
		{name: "cudart-wrapper/libcublas.so.12", body: []byte("ELF-ish cublas"), mode: 0o644},
	})
	srv := newCompanionServer(t, mainArchive, compArchive)

	artifact := makeArtifact(mainArchive, sha256Hex(fakeExecutable), []string{srv.server.URL + "/main"}, "b13465", 1, FormatTarZst, "llama-server")
	artifact.Linkage = store.LinkagePrebuiltUpstream
	artifact.GlibcMin = "2.35"
	artifact.Companions = []store.CompanionArchive{{
		URLs:          []string{srv.server.URL + "/companion"},
		SHA256:        sha256Hex(compArchive),
		Size:          int64(len(compArchive)),
		ArchiveFormat: FormatTarGz,
	}}

	inst, _ := testInstaller(t)
	seedStableChannel(ctx, t, inst.Stores, nil, artifact)

	rec, err := inst.Install(ctx, artifact, InstallOptions{Channel: store.ChannelStable, SkipNixOSPatch: true})
	if err != nil {
		t.Fatalf("Install with wrapped companion: %v", err)
	}
	for name, want := range map[string]string{
		"libcudart.so.12": "ELF-ish cudart",
		"libcublas.so.12": "ELF-ish cublas",
	} {
		got, rerr := os.ReadFile(filepath.Join(rec.InstallDir, name))
		if rerr != nil || string(got) != want {
			t.Fatalf("flattened companion %s: %q, %v", name, got, rerr)
		}
	}
	// The wrapper directory itself must NOT survive beside the exe.
	if _, err := os.Lstat(filepath.Join(rec.InstallDir, "cudart-wrapper")); err == nil {
		t.Fatalf("wrapper dir survived the flattening")
	}
}

func TestInstallRegistryCompanionDigestMismatch(t *testing.T) {
	ctx := context.Background()
	mainArchive := buildTarZst(t, []tarEntry{
		{name: "llama-server", body: fakeExecutable, mode: 0o755},
	})
	// The companion URL serves bytes that do NOT hash to the pin.
	srv := newCompanionServer(t, mainArchive, []byte("wrong companion bytes"))

	artifact := makeArtifact(mainArchive, sha256Hex(fakeExecutable), []string{srv.server.URL + "/main"}, "b13449", 1, FormatTarZst, "llama-server")
	artifact.Linkage = store.LinkagePrebuiltUpstream
	artifact.GlibcMin = "2.35"
	artifact.Companions = []store.CompanionArchive{{
		URLs:          []string{srv.server.URL + "/companion"},
		SHA256:        sha256Hex([]byte("the REAL companion")),
		Size:          17,
		ArchiveFormat: FormatTarGz,
	}}

	inst, _ := testInstaller(t)
	seedStableChannel(ctx, t, inst.Stores, nil, artifact)
	_, err := inst.Install(ctx, artifact, InstallOptions{Channel: store.ChannelStable})
	if err == nil || !strings.Contains(err.Error(), "companion") {
		t.Fatalf("mismatched companion = %v, want the companion failure", err)
	}
}

func TestInstallVerifiedArchiveCompanionCountGate(t *testing.T) {
	// The OFFLINE path (ImportBundle calls installVerifiedArchive with no
	// companions): an artifact declaring companions fails loudly instead
	// of silently installing an incomplete engine.
	mainArchive := buildTarZst(t, []tarEntry{
		{name: "llama-server", body: fakeExecutable, mode: 0o755},
	})
	artifact := makeArtifact(mainArchive, sha256Hex(fakeExecutable), []string{"https://example.invalid/main.tar.zst"}, "b13449", 1, FormatTarZst, "llama-server")
	artifact.Companions = []store.CompanionArchive{{
		URLs:          []string{"https://example.invalid/cudart.tar.gz"},
		SHA256:        strings.Repeat("ab", 32),
		Size:          1,
		ArchiveFormat: FormatTarGz,
	}}
	inst, _ := testInstaller(t)
	archivePath := filepath.Join(t.TempDir(), "main.tar.zst")
	if err := os.WriteFile(archivePath, mainArchive, 0o644); err != nil {
		t.Fatal(err)
	}
	release, err := acquireInstallLock(context.Background(), inst.Paths.LocksDir(), artifact.Name, artifact.Variant)
	if err != nil {
		t.Fatal(err)
	}
	defer release()
	_, err = inst.installVerifiedArchive(context.Background(), artifact, archivePath, InstallOptions{})
	if err == nil || !strings.Contains(err.Error(), "declares 1 companion archive(s) but 0 were provided") {
		t.Fatalf("offline companion gate = %v, want the loud count failure", err)
	}
}

func TestRegistryCompanionRevocationOnRefresh(t *testing.T) {
	for _, tt := range []struct {
		name, linkage string
		legacy        bool
	}{
		{"current-prebuilt", store.LinkagePrebuiltUpstream, false},
		{"legacy-prebuilt", store.LinkagePrebuiltUpstream, true},
		{"current-driver", store.LinkageDriverDependent, false},
		{"current-static", store.LinkageFullyStatic, false},
	} {
		t.Run(tt.name, func(t *testing.T) {
			ctx := t.Context()
			key := newBundleTestKey(t)
			in, _ := bundleInstaller(t, key, true)
			a, main := newBundleArtifact(t, "b13449", 1, fakeExecutable)
			a.Linkage = tt.linkage
			if tt.linkage != store.LinkageFullyStatic {
				a.GlibcMin = "2.35"
			}
			comp := buildTarGz(t, []tarEntry{{name: "libcudart.so.12", body: []byte("test runtime"), mode: 0644}})
			a.Companions = []store.CompanionArchive{{
				URLs:   []string{"https://example.invalid/test-runtime.tar.gz"},
				SHA256: sha256Hex(comp), Size: int64(len(comp)), ArchiveFormat: FormatTarGz,
			}}
			now := time.Now()
			refresh := func(n int, revoked []string, listings ...store.RegistryArtifact) {
				t.Helper()
				raw, sig := buildSignedSnapshot(t, key, store.ChannelStable, n, now.Add(-time.Hour), now.Add(time.Hour), revoked, listings...)
				if _, err := in.Index.VerifyAndCommit(ctx, store.ChannelStable, raw, sig); err != nil {
					t.Fatal(err)
				}
			}
			refresh(1, nil, a)
			srv := newCompanionServer(t, main, comp)
			fixture := a
			fixture.URLs = []string{srv.server.URL + "/main"}
			fixture.Companions = append([]store.CompanionArchive{}, a.Companions...)
			fixture.Companions[0].URLs = []string{srv.server.URL + "/companion"}
			rec, err := in.Install(ctx, fixture, InstallOptions{SkipNixOSPatch: true})
			if err != nil {
				t.Fatal(err)
			}
			if tt.legacy {
				if err := os.Remove(filepath.Join(rec.InstallDir, RegistryCompanionsName)); err != nil {
					t.Fatal(err)
				}
			}
			ref, err := in.ResolveExecutable(ctx, rec.Digest)
			if err != nil {
				t.Fatal(err)
			}
			checkRevoked := func() {
				t.Helper()
				view, err := in.Index.Candidates(ctx, store.ChannelStable)
				if err != nil || len(view.Artifacts) != 0 || view.Revocations.Digests[a.SHA256] {
					t.Errorf("unexpected candidate view after companion revocation: %+v, %v", view, err)
				}
				if _, err := in.ResolveExecutable(ctx, rec.Digest); !errors.Is(err, ErrArtifactRevoked) {
					t.Errorf("resolution failed to reject package: %v", err)
				}
				if err := CheckLaunchRevocations(ctx, in.Stores, ref); !errors.Is(err, ErrArtifactRevoked) {
					t.Errorf("cached launch check failed to reject package: %v", err)
				}
				if list, err := in.List(ctx); err != nil || len(list) != 1 || !list[0].Revoked {
					t.Errorf("list failed to flag package: %v", err)
				}
			}
			refresh(2, []string{a.Companions[0].SHA256}, a)
			checkRevoked()
			refresh(3, nil) // the next snapshot retires the package
			checkRevoked()

			// A new package of the same archive without that companion
			// has its own unambiguous input list.
			a.Companions = nil
			refresh(4, nil, a)
			if _, err := in.Remove(ctx, rec.Digest, true); err != nil {
				t.Fatal(err)
			}
			fixture.Companions = nil
			if _, err := in.Install(ctx, fixture, InstallOptions{SkipNixOSPatch: true}); err != nil {
				t.Fatal(err)
			}
			if _, err := in.ResolveExecutable(ctx, rec.Digest); err != nil {
				t.Errorf("standalone package inherited an old companion revocation: %v", err)
			}
		})
	}
}
