package bench

import (
	"context"
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/mavericm1/llm-manager/internal/config"
)

// sampleRecord builds a deterministic, valid benchmark record.
func sampleRecord(t *testing.T, modelDigest, hwFP, profileFP, method string, measuredAt time.Time) Record {
	t.Helper()
	key := BenchmarkKey{
		ModelSetDigest:      modelDigest,
		EngineDigest:        strings.Repeat("b", 64),
		ExecutableSHA256:    strings.Repeat("c", 64),
		ProfileFingerprint:  profileFP,
		HardwareFingerprint: hwFP,
		DriverVersion:       "570.124.04",
		PromptTokens:        64,
		GenTokens:           32,
		BatchSize:           0,
		ProtocolVersion:     ProtocolVersion,
		Method:              method,
	}
	metrics := Metrics{GenTokensPerSec: 10}
	if method == MethodServerAPI {
		key.ProtocolVersion = ServerProtocolVersion
		metrics.TTFTMs = 1
	}
	return Record{
		Schema:     SchemaVersion,
		KeyHash:    key.KeyHash(),
		Key:        key,
		EngineName: "llama.cpp",
		ModelRef:   "testorg/benchmodel:f32",
		Runs:       3,
		Metrics:    metrics,
		Samples:    []Metrics{metrics},
		MeasuredAt: measuredAt.Format(time.RFC3339),
	}
}

func TestStoreNewStoreUsesCacheDir(t *testing.T) {
	paths := config.PathsFromRoot("/tmp/xdg-root")
	st := NewStore(paths)
	if st.Dir() != filepath.Join(paths.CacheHome(), "benchmarks") {
		t.Errorf("store dir = %q, want %q", st.Dir(), filepath.Join(paths.CacheHome(), "benchmarks"))
	}
	// The benchmark store must NEVER live under the state directory
	// (ARCHITECTURE.md §3: the five JSON state files are the only state).
	if strings.HasPrefix(st.Dir(), paths.StateHome()) {
		t.Error("benchmark store lives under the state directory; records are regenerable cache data")
	}
	if st.RecordsPath() != filepath.Join(st.Dir(), "records.json") {
		t.Errorf("records path = %q", st.RecordsPath())
	}
	if st.lockPath() != filepath.Join(st.Dir(), "records.lock") {
		t.Errorf("lock path = %q", st.lockPath())
	}
}

func TestStoreSaveListRoundTrip(t *testing.T) {
	dir := t.TempDir()
	st := NewStoreAt(dir)
	ctx := context.Background()

	// An empty store lists nothing and errors nowhere.
	records, err := st.List(ctx, QueryFilter{})
	if err != nil {
		t.Fatalf("List on empty store: %v", err)
	}
	if len(records) != 0 {
		t.Errorf("List on empty store = %d records, want 0", len(records))
	}

	base := time.Date(2026, 12, 18, 12, 0, 0, 0, time.UTC)
	rec1 := sampleRecord(t, strings.Repeat("a", 64), strings.Repeat("e", 64), strings.Repeat("d", 64), MethodServerAPI, base)
	rec2 := sampleRecord(t, strings.Repeat("f", 64), strings.Repeat("e", 64), strings.Repeat("d", 64), MethodLlamaBench, base.Add(time.Hour))
	for _, rec := range []Record{rec1, rec2} {
		if err := st.Save(ctx, rec); err != nil {
			t.Fatalf("Save: %v", err)
		}
	}

	records, err = st.List(ctx, QueryFilter{})
	if err != nil {
		t.Fatalf("List: %v", err)
	}
	if len(records) != 2 {
		t.Fatalf("List = %d records, want 2", len(records))
	}
	// Newest first.
	if records[0].KeyHash != rec2.KeyHash {
		t.Errorf("newest record = %s, want %s", records[0].KeyHash, rec2.KeyHash)
	}
	// Round-trip fidelity.
	got := records[1]
	if got.KeyHash != rec1.KeyHash || got.ModelRef != rec1.ModelRef || got.MeasuredAt != rec1.MeasuredAt {
		t.Errorf("round-trip mismatch: %+v", got)
	}

	// The persisted document is schema-versioned.
	data, err := os.ReadFile(st.RecordsPath())
	if err != nil {
		t.Fatalf("read records.json: %v", err)
	}
	var doc Document
	if err := json.Unmarshal(data, &doc); err != nil {
		t.Fatalf("parse records.json: %v", err)
	}
	if doc.Schema != SchemaVersion {
		t.Errorf("document schema = %d, want %d", doc.Schema, SchemaVersion)
	}
	if len(doc.Records) != 2 {
		t.Errorf("document records = %d, want 2", len(doc.Records))
	}
	// No stray temp files survive the atomic write.
	entries, err := os.ReadDir(dir)
	if err != nil {
		t.Fatalf("read dir: %v", err)
	}
	for _, e := range entries {
		if strings.Contains(e.Name(), ".tmp") {
			t.Errorf("stray temp file %q survived the atomic write", e.Name())
		}
	}
}

func TestStoreSameSecondPrefersLastMeasurement(t *testing.T) {
	st := NewStoreAt(t.TempDir())
	first := sampleRecord(t, strings.Repeat("a", 64), strings.Repeat("e", 64), strings.Repeat("d", 64), MethodServerAPI, time.Unix(100, 0))
	second := first
	second.Metrics.GenTokensPerSec = 20
	for _, rec := range []Record{first, second} {
		if err := st.Save(t.Context(), rec); err != nil {
			t.Fatal(err)
		}
	}
	key := first.Key
	got, ok, err := st.LatestMatching(t.Context(), key.ModelSetDigest, key.HardwareFingerprint, key.ProfileFingerprint)
	if err != nil || !ok || got.Metrics.GenTokensPerSec != second.Metrics.GenTokensPerSec {
		t.Fatalf("wanted latest measurement, got %g tokens/s, found=%t, err=%v", got.Metrics.GenTokensPerSec, ok, err)
	}
}

func TestStoreListFilters(t *testing.T) {
	st := NewStoreAt(t.TempDir())
	ctx := context.Background()
	base := time.Date(2026, 12, 18, 12, 0, 0, 0, time.UTC)

	modelA := strings.Repeat("a", 64)
	modelB := strings.Repeat("f", 64)
	hw := strings.Repeat("e", 64)
	prof := strings.Repeat("d", 64)

	mustSave := func(rec Record) {
		t.Helper()
		if err := st.Save(ctx, rec); err != nil {
			t.Fatalf("Save: %v", err)
		}
	}
	mustSave(sampleRecord(t, modelA, hw, prof, MethodServerAPI, base))
	mustSave(sampleRecord(t, modelB, hw, prof, MethodLlamaBench, base.Add(time.Minute)))
	mustSave(sampleRecord(t, modelA, strings.Repeat("9", 64), prof, MethodServerAPI, base.Add(2*time.Minute)))
	mustSave(sampleRecord(t, modelA, hw, strings.Repeat("7", 64), MethodServerAPI, base.Add(3*time.Minute)))

	cases := []struct {
		name   string
		filter QueryFilter
		want   int
	}{
		{"no filter", QueryFilter{}, 4},
		{"model digest", QueryFilter{ModelSetDigest: modelA}, 3},
		{"hardware fingerprint", QueryFilter{HardwareFingerprint: hw}, 3},
		{"profile fingerprint", QueryFilter{ProfileFingerprint: prof}, 3},
		{"method server-api", QueryFilter{Method: MethodServerAPI}, 3},
		{"method llama-bench", QueryFilter{Method: MethodLlamaBench}, 1},
		{"combined", QueryFilter{ModelSetDigest: modelA, HardwareFingerprint: hw, ProfileFingerprint: prof}, 1},
		{"no match", QueryFilter{ModelSetDigest: strings.Repeat("0", 64)}, 0},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			records, err := st.List(ctx, c.filter)
			if err != nil {
				t.Fatalf("List: %v", err)
			}
			if len(records) != c.want {
				t.Errorf("List(%+v) = %d records, want %d", c.filter, len(records), c.want)
			}
		})
	}
}

func TestStoreLatestMatching(t *testing.T) {
	st := NewStoreAt(t.TempDir())
	ctx := context.Background()
	base := time.Date(2026, 12, 18, 12, 0, 0, 0, time.UTC)

	model := strings.Repeat("a", 64)
	hw := strings.Repeat("e", 64)
	prof := strings.Repeat("d", 64)

	// No records: not found.
	if _, found, err := st.LatestMatching(ctx, model, hw, prof); err != nil || found {
		t.Fatalf("LatestMatching on empty store = found %v, err %v", found, err)
	}

	older := sampleRecord(t, model, hw, prof, MethodServerAPI, base)
	newer := sampleRecord(t, model, hw, prof, MethodServerAPI, base.Add(2*time.Hour))
	otherModel := sampleRecord(t, model, hw, prof, MethodServerAPI, base.Add(time.Hour))
	otherModel.Key.ModelSetDigest = strings.Repeat("f", 64)
	otherModel.KeyHash = otherModel.Key.KeyHash()

	for _, rec := range []Record{older, otherModel, newer} {
		if err := st.Save(ctx, rec); err != nil {
			t.Fatalf("Save: %v", err)
		}
	}
	got, found, err := st.LatestMatching(ctx, model, hw, prof)
	if err != nil {
		t.Fatalf("LatestMatching: %v", err)
	}
	if !found {
		t.Fatal("LatestMatching did not find the matching record")
	}
	if got.KeyHash != newer.KeyHash {
		t.Errorf("LatestMatching = %s, want the newest matching record %s", got.KeyHash, newer.KeyHash)
	}
}

func TestStoreUnknownSchemaRejected(t *testing.T) {
	dir := t.TempDir()
	st := NewStoreAt(dir)
	ctx := context.Background()

	// A document with an unknown schema version fails loudly on read.
	doc := Document{Schema: 99, Records: []Record{}}
	data, err := json.Marshal(doc)
	if err != nil {
		t.Fatalf("marshal: %v", err)
	}
	if err := os.WriteFile(st.RecordsPath(), data, 0o644); err != nil {
		t.Fatalf("write records.json: %v", err)
	}
	if _, err := st.List(ctx, QueryFilter{}); err == nil {
		t.Error("List accepted an unknown schema version")
	} else if !strings.Contains(err.Error(), "schema") {
		t.Errorf("List error = %v, want a schema rejection", err)
	}
	rec := sampleRecord(t, strings.Repeat("a", 64), strings.Repeat("e", 64), strings.Repeat("d", 64), MethodServerAPI, time.Now())
	if err := st.Save(ctx, rec); err == nil {
		t.Error("Save accepted an existing unknown-schema document")
	}

	// Corrupt JSON fails loudly too.
	if err := os.WriteFile(st.RecordsPath(), []byte("{not json"), 0o644); err != nil {
		t.Fatalf("write records.json: %v", err)
	}
	if _, err := st.List(ctx, QueryFilter{}); err == nil {
		t.Error("List accepted a corrupt document")
	}
}

func TestStoreSaveValidation(t *testing.T) {
	st := NewStoreAt(t.TempDir())
	ctx := context.Background()

	badSchema := sampleRecord(t, strings.Repeat("a", 64), strings.Repeat("e", 64), strings.Repeat("d", 64), MethodServerAPI, time.Now())
	badSchema.Schema = 2
	if err := st.Save(ctx, badSchema); err == nil {
		t.Error("Save accepted schema 2")
	}
	noKeyHash := sampleRecord(t, strings.Repeat("a", 64), strings.Repeat("e", 64), strings.Repeat("d", 64), MethodServerAPI, time.Now())
	noKeyHash.KeyHash = ""
	if err := st.Save(ctx, noKeyHash); err == nil {
		t.Error("Save accepted an empty key hash")
	}
	badKey := sampleRecord(t, strings.Repeat("a", 64), strings.Repeat("e", 64), strings.Repeat("d", 64), MethodServerAPI, time.Now())
	badKey.Key.Method = "carrier-pigeon"
	if err := st.Save(ctx, badKey); err == nil {
		t.Error("Save accepted an invalid key method")
	}
}

func TestStoreSaveContextCancellation(t *testing.T) {
	st := NewStoreAt(t.TempDir())
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	rec := sampleRecord(t, strings.Repeat("a", 64), strings.Repeat("e", 64), strings.Repeat("d", 64), MethodServerAPI, time.Now())
	if err := st.Save(ctx, rec); err == nil {
		t.Error("Save succeeded on a canceled context")
	}
	if _, err := st.List(ctx, QueryFilter{}); err == nil {
		// The records file does not exist yet, so List short-circuits
		// before locking; that is legitimate. Only a lock-holding path
		// must honor cancellation.
		t.Log("List short-circuited on a missing store (acceptable)")
	}
}

func TestLatestMatchingIgnoresUnusableServerRuns(t *testing.T) {
	st := NewStoreAt(t.TempDir())
	model, hw, profile := strings.Repeat("a", 64), strings.Repeat("e", 64), strings.Repeat("d", 64)
	sample := func(sec int64) Record { return sampleRecord(t, model, hw, profile, MethodServerAPI, time.Unix(sec, 0)) }
	good, legacy, empty := sample(100), sample(101), sample(102)
	legacy.Key.ProtocolVersion = 1
	legacy.KeyHash = legacy.Key.KeyHash()
	empty.Metrics.TTFTMs = 0
	empty.Key.GenTokens++
	empty.KeyHash = empty.Key.KeyHash()
	for _, record := range []Record{good, legacy, empty} {
		if err := st.Save(t.Context(), record); err != nil {
			t.Fatal(err)
		}
	}
	history, err := st.List(t.Context(), QueryFilter{})
	if err != nil || len(history) != 3 {
		t.Fatalf("history=%d err=%v", len(history), err)
	}
	got, ok, err := st.LatestMatching(t.Context(), model, hw, profile)
	if err != nil || !ok || got.KeyHash != good.KeyHash {
		t.Fatalf("wanted older eligible server run, got %v, ok=%t err=%v", got.Key, ok, err)
	}
}
