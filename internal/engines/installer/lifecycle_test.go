package installer

import (
	"context"
	"errors"
	"net/http"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/mavericm1/llm-manager/internal/engines/adapters"
	"github.com/mavericm1/llm-manager/internal/store"
)

// installVersion installs a tar.zst artifact for the given version string
// and returns (artifact, server, install record). It re-seeds the stable
// channel with the prior artifacts plus the new one, preserving the
// current known revocations.
func installVersion(t *testing.T, ctx context.Context, inst *Installer, version string, revision int, activate bool, prior ...store.RegistryArtifact) (store.RegistryArtifact, *archiveServer, store.EngineInstall) {
	t.Helper()
	body := []byte("#!/bin/sh\n# fake engine " + version + "\nexit 0\n")
	archive := buildTarZst(t, []tarEntry{{name: "llama-server", body: body, mode: 0o755}})
	srv := newArchiveServer(t, archive, http.StatusOK)
	artifact := makeArtifact(archive, sha256Hex(body), []string{srv.mirrorU}, version, revision, FormatTarZst, "llama-server")
	seedStableChannel(ctx, t, inst.Stores, currentRevoked(t, inst), append(prior, artifact)...)
	rec, err := inst.Install(ctx, artifact, InstallOptions{Channel: store.ChannelStable, Activate: activate})
	if err != nil {
		t.Fatalf("Install %s: %v", version, err)
	}
	return artifact, srv, rec
}

// currentRevoked reads the stable channel's known revocations.
func currentRevoked(t *testing.T, inst *Installer) []string {
	t.Helper()
	doc, err := inst.Stores.EngineList().Read(context.Background())
	if err != nil {
		t.Fatal(err)
	}
	return doc.Channels[store.ChannelStable].KnownRevokedSHA256
}

// addRevoked persists an additional known revocation for the stable channel.
func addRevoked(t *testing.T, ctx context.Context, inst *Installer, digest string) {
	t.Helper()
	err := inst.Stores.EngineList().Update(ctx, func(doc *store.EngineListDoc) error {
		ch := doc.Channels[store.ChannelStable]
		ch.KnownRevokedSHA256 = append(ch.KnownRevokedSHA256, digest)
		doc.Channels[store.ChannelStable] = ch
		return nil
	})
	if err != nil {
		t.Fatalf("add revoked: %v", err)
	}
}

func TestUpdateStagesWithoutOverwritingActive(t *testing.T) {
	ctx := context.Background()
	inst, _ := testInstaller(t)

	v1, _, rec1 := installVersion(t, ctx, inst, "b13449", 1, false)
	// First install activates automatically.
	doc, _ := inst.Stores.EngineInventory().Read(ctx)
	if doc.Pointers["llama.cpp/cpu-generic"].ActiveDigest != v1.SHA256 {
		t.Fatalf("first install must activate: %+v", doc.Pointers)
	}

	// Second install stages alongside the active engine (no Activate).
	v2, _, rec2 := installVersion(t, ctx, inst, "b13450", 1, false, v1)
	doc, _ = inst.Stores.EngineInventory().Read(ctx)
	ptr := doc.Pointers["llama.cpp/cpu-generic"]
	if ptr.ActiveDigest != v1.SHA256 {
		t.Fatalf("staged install must NOT overwrite active: %+v", ptr)
	}
	if _, ok := doc.Installs[v2.SHA256]; !ok {
		t.Fatal("staged install missing from inventory")
	}
	if rec1.Digest == rec2.Digest {
		t.Fatal("expected distinct digests")
	}
	// Both install dirs exist side by side.
	for _, rec := range []store.EngineInstall{rec1, rec2} {
		if _, err := os.Stat(filepath.Join(rec.InstallDir, "llama-server")); err != nil {
			t.Fatalf("install dir %s: %v", rec.InstallDir, err)
		}
	}
}

func TestPromoteShiftsActiveToLastKnownGood(t *testing.T) {
	ctx := context.Background()
	inst, _ := testInstaller(t)
	v1, _, _ := installVersion(t, ctx, inst, "b13449", 1, false)
	v2, _, _ := installVersion(t, ctx, inst, "b13450", 1, false, v1)

	if err := inst.Promote(ctx, v2.SHA256); err != nil {
		t.Fatalf("Promote: %v", err)
	}
	doc, _ := inst.Stores.EngineInventory().Read(ctx)
	ptr := doc.Pointers["llama.cpp/cpu-generic"]
	if ptr.ActiveDigest != v2.SHA256 {
		t.Fatalf("active = %s, want %s", ptr.ActiveDigest, v2.SHA256)
	}
	if ptr.LastKnownGoodDigest != v1.SHA256 {
		t.Fatalf("LKG = %s, want %s", ptr.LastKnownGoodDigest, v1.SHA256)
	}
}

func TestPromoteRefusesRevokedAndMissing(t *testing.T) {
	ctx := context.Background()
	inst, _ := testInstaller(t)
	v1, _, _ := installVersion(t, ctx, inst, "b13449", 1, false)

	if err := inst.Promote(ctx, strings.Repeat("ee", 32)); !errors.Is(err, ErrNotInstalled) {
		t.Fatalf("expected ErrNotInstalled, got %v", err)
	}
	addRevoked(t, ctx, inst, v1.ExecutableSHA256)
	if err := inst.Promote(ctx, v1.SHA256); !errors.Is(err, ErrArtifactRevoked) {
		t.Fatalf("expected ErrArtifactRevoked, got %v", err)
	}
}

func TestPromoteRefusesTamperedOnDiskExecutable(t *testing.T) {
	ctx := context.Background()
	inst, _ := testInstaller(t)
	v1, _, rec := installVersion(t, ctx, inst, "b13449", 1, false)
	// Tamper with the on-disk executable.
	if err := os.WriteFile(filepath.Join(rec.InstallDir, "llama-server"), []byte("tampered"), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := inst.Promote(ctx, v1.SHA256); !errors.Is(err, ErrExecutableDigestMismatch) {
		t.Fatalf("expected ErrExecutableDigestMismatch, got %v", err)
	}
}

func TestRollbackRestoresLastKnownGood(t *testing.T) {
	ctx := context.Background()
	inst, _ := testInstaller(t)
	v1, _, _ := installVersion(t, ctx, inst, "b13449", 1, false)
	v2, _, _ := installVersion(t, ctx, inst, "b13450", 1, false, v1)
	if err := inst.Promote(ctx, v2.SHA256); err != nil {
		t.Fatal(err)
	}

	got, err := inst.Rollback(ctx, "llama.cpp", "cpu-generic")
	if err != nil {
		t.Fatalf("Rollback: %v", err)
	}
	if got != v1.SHA256 {
		t.Fatalf("rollback returned %s, want %s", got, v1.SHA256)
	}
	doc, _ := inst.Stores.EngineInventory().Read(ctx)
	ptr := doc.Pointers["llama.cpp/cpu-generic"]
	if ptr.ActiveDigest != v1.SHA256 || ptr.LastKnownGoodDigest != v2.SHA256 {
		t.Fatalf("pointer after rollback: %+v", ptr)
	}

	// Rolling back with no LKG history fails cleanly.
	if _, err := inst.Rollback(ctx, "other", "variant"); err == nil {
		t.Fatal("expected error for family without LKG")
	}
}

func TestRollbackRefusesRevokedLastKnownGood(t *testing.T) {
	ctx := context.Background()
	inst, _ := testInstaller(t)
	v1, _, _ := installVersion(t, ctx, inst, "b13449", 1, false)
	v2, _, _ := installVersion(t, ctx, inst, "b13450", 1, false, v1)
	if err := inst.Promote(ctx, v2.SHA256); err != nil {
		t.Fatal(err)
	}
	// Revoke the LKG digest (v1) AFTER promotion.
	addRevoked(t, ctx, inst, v1.SHA256)
	if _, err := inst.Rollback(ctx, "llama.cpp", "cpu-generic"); !errors.Is(err, ErrArtifactRevoked) {
		t.Fatalf("expected ErrArtifactRevoked, got %v", err)
	}
}

func TestPinBlocksUnforcedActivationAndProtectsFromPrune(t *testing.T) {
	ctx := context.Background()
	inst, _ := testInstaller(t)
	v1, _, _ := installVersion(t, ctx, inst, "b13449", 1, false)
	v2, _, rec2 := installVersion(t, ctx, inst, "b13450", 1, false, v1)

	if err := inst.Pin(ctx, "llama.cpp", "cpu-generic", v1.SHA256); err != nil {
		t.Fatalf("Pin: %v", err)
	}
	// Pinning a missing or revoked digest is refused.
	if err := inst.Pin(ctx, "llama.cpp", "cpu-generic", strings.Repeat("ff", 32)); !errors.Is(err, ErrNotInstalled) {
		t.Fatalf("expected ErrNotInstalled, got %v", err)
	}
	addRevoked(t, ctx, inst, v2.SHA256)
	if err := inst.Pin(ctx, "llama.cpp", "cpu-generic", v2.SHA256); !errors.Is(err, ErrArtifactRevoked) {
		t.Fatalf("expected ErrArtifactRevoked, got %v", err)
	}

	// A third install with Activate is blocked by the pin ...
	v3archive := buildTarZst(t, []tarEntry{{name: "llama-server", body: []byte("v3"), mode: 0o755}})
	srv3 := newArchiveServer(t, v3archive, http.StatusOK)
	v3 := makeArtifact(v3archive, sha256Hex([]byte("v3")), []string{srv3.mirrorU}, "b13451", 1, FormatTarZst, "llama-server")
	seedStableChannel(ctx, t, inst.Stores, currentRevoked(t, inst), v1, v2, v3) // refresh channel with all three
	_, err := inst.Install(ctx, v3, InstallOptions{Channel: store.ChannelStable, Activate: true})
	if !errors.Is(err, ErrPinnedConflict) {
		t.Fatalf("expected ErrPinnedConflict, got %v", err)
	}
	// ... unless forced.
	if _, err := inst.Install(ctx, v3, InstallOptions{Channel: store.ChannelStable, Activate: true, Force: true}); err != nil {
		t.Fatalf("forced install: %v", err)
	}
	// Force overrode the pin: active moved to v3 and v1 (old active) to LKG.
	doc, _ := inst.Stores.EngineInventory().Read(ctx)
	ptr := doc.Pointers["llama.cpp/cpu-generic"]
	if ptr.ActiveDigest != v3.SHA256 {
		t.Fatalf("forced activate did not move active: %+v", ptr)
	}
	if ptr.LastKnownGoodDigest != v1.SHA256 {
		t.Fatalf("forced activate LKG: %+v", ptr)
	}

	// Prune: v2 is unprotected → removed; v1 (pinned), v3 (active) kept.
	res, err := inst.Prune(ctx)
	if err != nil {
		t.Fatalf("Prune: %v", err)
	}
	if len(res.Removed) != 1 || res.Removed[0] != v2.SHA256 {
		t.Fatalf("prune removed %v, want [%s]", res.Removed, v2.SHA256)
	}
	if _, err := os.Stat(filepath.Join(rec2.InstallDir)); !os.IsNotExist(err) {
		t.Fatalf("pruned install dir still exists: %v", err)
	}
	doc, _ = inst.Stores.EngineInventory().Read(ctx)
	if _, ok := doc.Installs[v1.SHA256]; !ok {
		t.Fatal("pinned install must survive prune")
	}
	if _, ok := doc.Installs[v3.SHA256]; !ok {
		t.Fatal("active install must survive prune")
	}
}

func TestPruneKeepsLiveLeaseAndRemovesDeadLeaseInstall(t *testing.T) {
	ctx := context.Background()
	inst, _ := testInstaller(t)
	v1, _, _ := installVersion(t, ctx, inst, "b13449", 1, false)         // active
	v2, _, rec2 := installVersion(t, ctx, inst, "b13450", 1, false, v1)  // live-leased
	v3, _, _ := installVersion(t, ctx, inst, "b13451", 1, false, v1, v2) // dead-leased

	// A live lease on the CURRENT process (PID + real start identity).
	selfStart, err := store.ReadProcStartTime(os.Getpid())
	if err != nil {
		t.Fatal(err)
	}
	// A dead PID: scan above the default pid_max until one is free.
	deadPID := 4194304
	for store.ProcessAlive(deadPID) {
		deadPID++
	}

	err = inst.Stores.EngineInventory().Update(ctx, func(doc *store.EngineInventoryDoc) error {
		doc.Leases = []store.ProcessLease{
			{LeaseID: "live", WorkloadID: "w1", ModelSetDigest: strings.Repeat(testDigestHex, 32), EngineDigest: v2.SHA256, PID: os.Getpid(), ProcStartTime: selfStart, State: "ready"},
			{LeaseID: "dead", WorkloadID: "w2", ModelSetDigest: strings.Repeat(testDigestHex, 32), EngineDigest: v3.SHA256, PID: deadPID, ProcStartTime: 12345, State: "ready"},
		}
		return nil
	})
	if err != nil {
		t.Fatal(err)
	}

	res, err := inst.Prune(ctx)
	if err != nil {
		t.Fatalf("Prune: %v", err)
	}
	if res.LeasesReconciled != 1 {
		t.Fatalf("leases reconciled = %d, want 1", res.LeasesReconciled)
	}
	wantRemoved := map[string]bool{v3.SHA256: true}
	if len(res.Removed) != 1 || !wantRemoved[res.Removed[0]] {
		t.Fatalf("prune removed %v, want only %s", res.Removed, v3.SHA256)
	}
	// The live-leased install dir (v2 = rec2) survives; the pruned
	// install's directory is gone.
	if _, err := os.Stat(filepath.Join(rec2.InstallDir)); err != nil {
		t.Fatalf("live-leased install dir must survive prune: %v", err)
	}
	if len(res.RemovedDirs) == 1 {
		if _, err := os.Stat(res.RemovedDirs[0]); !os.IsNotExist(err) {
			t.Fatalf("pruned install dir still exists: %v", err)
		}
	}
	doc, _ := inst.Stores.EngineInventory().Read(ctx)
	if _, ok := doc.Installs[v2.SHA256]; !ok {
		t.Fatal("live-leased install must survive prune")
	}
	if _, ok := doc.Installs[v1.SHA256]; !ok {
		t.Fatal("active install must survive prune")
	}
	if len(doc.Leases) != 1 || doc.Leases[0].LeaseID != "live" {
		t.Fatalf("stale lease must be reconciled away: %+v", doc.Leases)
	}
}

func TestListReportsLifecycleStatus(t *testing.T) {
	ctx := context.Background()
	inst, _ := testInstaller(t)
	v1, _, _ := installVersion(t, ctx, inst, "b13449", 1, false)
	v2, _, _ := installVersion(t, ctx, inst, "b13450", 1, false, v1)
	if err := inst.Pin(ctx, "llama.cpp", "cpu-generic", v2.SHA256); err != nil {
		t.Fatal(err)
	}
	if err := inst.Promote(ctx, v2.SHA256); err != nil {
		t.Fatal(err)
	}
	addRevoked(t, ctx, inst, v1.ExecutableSHA256)

	views, err := inst.List(ctx)
	if err != nil {
		t.Fatalf("List: %v", err)
	}
	if len(views) != 2 {
		t.Fatalf("expected 2 views, got %d", len(views))
	}
	byDigest := map[string]InstalledView{}
	for _, v := range views {
		byDigest[v.Install.Digest] = v
	}
	v1v := byDigest[v1.SHA256]
	if !v1v.Revoked {
		t.Fatal("v1 must report revoked")
	}
	if !v1v.LastKnownGood {
		t.Fatal("v1 must report LKG after promote")
	}
	v2v := byDigest[v2.SHA256]
	if !v2v.Active || !v2v.Pinned {
		t.Fatalf("v2 must report active+pinned: %+v", v2v)
	}
}

func TestResolveExecutableCleanInstall(t *testing.T) {
	ctx := context.Background()
	inst, _ := testInstaller(t)
	v1, _, rec := installVersion(t, ctx, inst, "b13449", 1, false)

	ref, err := inst.ResolveExecutable(ctx, v1.SHA256)
	if err != nil {
		t.Fatalf("ResolveExecutable: %v", err)
	}
	if ref.Digest != v1.SHA256 || ref.ExecutableSHA256 != v1.ExecutableSHA256 {
		t.Fatalf("unexpected ref: %+v", ref)
	}
	if ref.ExecutablePath != filepath.Join(rec.InstallDir, "llama-server") {
		t.Fatalf("executable path = %q", ref.ExecutablePath)
	}
	if _, err := os.Stat(ref.ExecutablePath); err != nil {
		t.Fatalf("resolved executable missing: %v", err)
	}
	if ref.Name != "llama.cpp" || ref.Variant != "cpu-generic" || ref.Version != "b13449-r1" {
		t.Fatalf("unexpected identity: %+v", ref)
	}
	if ref.Adapter != "llama-server" || ref.AdapterVersion != 1 || ref.Origin != "registry" || ref.Linkage != "fully-static" || ref.Backend != "cpu" {
		t.Fatalf("unexpected fields: %+v", ref)
	}
	if ref.SupportedArchitectures != nil {
		t.Fatal("SupportedArchitectures must stay nil (UNKNOWN), not empty")
	}
}

func TestResolveExecutableRefusesRevokedPinnedInstall(t *testing.T) {
	ctx := context.Background()
	inst, _ := testInstaller(t)
	v1, _, _ := installVersion(t, ctx, inst, "b13449", 1, false)
	if err := inst.Pin(ctx, "llama.cpp", "cpu-generic", v1.SHA256); err != nil {
		t.Fatal(err)
	}
	// Revocation applies EVEN to pinned installs (ARCHITECTURE.md §6
	// step 3).
	addRevoked(t, ctx, inst, v1.SHA256)
	if _, err := inst.ResolveExecutable(ctx, v1.SHA256); !errors.Is(err, ErrArtifactRevoked) {
		t.Fatalf("expected ErrArtifactRevoked, got %v", err)
	}
}

func TestCheckLaunchRevocationsCachedReference(t *testing.T) {
	ctx := t.Context()
	inst, _ := testInstaller(t)
	artifact, _, _ := installVersion(t, ctx, inst, "b13449", 1, true)
	ref, err := inst.ResolveExecutable(ctx, artifact.SHA256)
	if err != nil {
		t.Fatal(err)
	}
	if err := CheckLaunchRevocations(ctx, inst.Stores, ref); err != nil {
		t.Fatalf("freshly resolved workload: %v", err)
	}
	addRevoked(t, ctx, inst, ref.ExecutableSHA256)
	if err := CheckLaunchRevocations(ctx, inst.Stores, ref); !errors.Is(err, ErrArtifactRevoked) {
		t.Fatalf("cached workload: expected revoked executable, got %v", err)
	}
	if err := CheckLaunchRevocations(ctx, nil, ref); err != nil {
		t.Fatalf("in-memory supervisor: %v", err)
	}
	ref.Origin = adapters.OriginExternal
	if err := CheckLaunchRevocations(ctx, inst.Stores, ref); err != nil {
		t.Fatalf("external binary: %v", err)
	}
	ref.Origin = store.OriginLocalBuild
	ref.Digest, ref.ExecutableSHA256 = sha256Hex([]byte("other archive")), sha256Hex([]byte("other executable"))
	if err := CheckLaunchRevocations(ctx, inst.Stores, ref); err != nil {
		t.Fatalf("unrelated local build: %v", err)
	}
	ref.Origin = adapters.OriginRegistry
	if err := CheckLaunchRevocations(ctx, inst.Stores, ref); !errors.Is(err, ErrNotInstalled) {
		t.Fatalf("missing inventory record for registry inputs: %v", err)
	}
	ref.Linkage = store.LinkageManagedPython
	if err := CheckLaunchRevocations(ctx, inst.Stores, ref); !errors.Is(err, ErrNotInstalled) {
		t.Fatalf("missing inventory record for Python bootstrap inputs: %v", err)
	}
}

func TestUnpin(t *testing.T) {
	ctx := context.Background()
	inst, _ := testInstaller(t)
	v1, _, _ := installVersion(t, ctx, inst, "b13449", 1, false)
	if err := inst.Pin(ctx, "llama.cpp", "cpu-generic", v1.SHA256); err != nil {
		t.Fatal(err)
	}
	if err := inst.Unpin(ctx, "llama.cpp", "cpu-generic"); err != nil {
		t.Fatalf("Unpin: %v", err)
	}
	doc, _ := inst.Stores.EngineInventory().Read(ctx)
	if doc.Pointers["llama.cpp/cpu-generic"].PinnedDigest != "" {
		t.Fatalf("pin not cleared: %+v", doc.Pointers)
	}
	// Unpinning an unknown family is a no-op.
	if err := inst.Unpin(ctx, "nope", "nope"); err != nil {
		t.Fatalf("Unpin unknown: %v", err)
	}
}

func TestAcquireInstallLockBlocksAndHonorsContext(t *testing.T) {
	ctx := context.Background()
	dir := t.TempDir()
	// Hold the family lock: a second acquisition must block...
	release, err := acquireInstallLock(ctx, dir, "llama.cpp", "cpu-generic")
	if err != nil {
		t.Fatal(err)
	}
	// ...and a context with a deadline must fail while it is held.
	cctx, cancel := context.WithTimeout(ctx, 50*time.Millisecond)
	defer cancel()
	if _, err := acquireInstallLock(cctx, dir, "llama.cpp", "cpu-generic"); err == nil {
		t.Fatal("expected contention error while the install lock is held")
	}
	// After release, acquisition succeeds again.
	release()
	release2, err := acquireInstallLock(ctx, dir, "llama.cpp", "cpu-generic")
	if err != nil {
		t.Fatalf("acquire after release: %v", err)
	}
	release2()
	// A cancelled context fails immediately.
	cctx2, cancel2 := context.WithCancel(ctx)
	cancel2()
	if _, err := acquireInstallLock(cctx2, dir, "llama.cpp", "cpu-generic"); err == nil {
		t.Fatal("expected error for cancelled context")
	}
}
