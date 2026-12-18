package index

import (
	"encoding/json"
	"strings"
	"testing"

	"github.com/llm-manager/llm-manager/internal/store"
)

// ---------------------------------------------------------------------------
// Owner-approved Option 1 amendment (registry-schema.md §4.2/§4.4/§5):
// prebuilt-upstream linkage, companion archives and the optional
// provenance.sbom_sha256 for prebuilt artifacts. These tests drive
// validateArtifacts directly (the same gate VerifySnapshot runs inside the
// signed snapshot), so no Minisign fixture is needed.
// ---------------------------------------------------------------------------

// prebuiltArtifactJSON builds a schema-valid prebuilt-upstream vulkan
// artifact JSON object; mutate adjusts individual keys per test case.
func prebuiltArtifactJSON(t *testing.T, mutate func(map[string]any)) json.RawMessage {
	t.Helper()
	m := map[string]any{
		"name":              "llama.cpp",
		"variant":           "prebuilt-upstream-llama-vulkan",
		"upstream_version":  "b13449",
		"commit":            "0e66caddc718cfabf35b7c04c4097a8cfa26eb4e",
		"recipe_revision":   1,
		"mode":              "prebuilt",
		"adapter":           "llama-server",
		"adapter_version":   1,
		"executable":        "llama-server",
		"os":                "linux",
		"arch":              "x86_64",
		"backend":           "vulkan",
		"linkage":           "prebuilt-upstream",
		"cpu_features":      []string{},
		"formats":           []string{"gguf"},
		"features":          []string{"chat"},
		"glibc_min":         "2.35",
		"vulkan":            map[string]any{"min_api_version": "1.2.0", "loader_discovery": "linked"},
		"archive_format":    "tar.gz",
		"executable_path":   "llama-b13449/bin/llama-server",
		"sha256":            strings.Repeat("a", 64),
		"size":              123,
		"executable_sha256": strings.Repeat("b", 64),
		"urls":              []string{"https://example.invalid/llama.tar.gz"},
		// provenance: recipe_sha256 only — sbom_sha256 is OPTIONAL for
		// prebuilt (owner-approved Option 1 amendment).
		"provenance": map[string]any{"recipe_sha256": strings.Repeat("c", 64)},
	}
	if mutate != nil {
		mutate(m)
	}
	data, err := json.Marshal(m)
	if err != nil {
		t.Fatalf("marshal artifact: %v", err)
	}
	return data
}

func validateOne(t *testing.T, raw json.RawMessage) ([]store.RegistryArtifact, error) {
	t.Helper()
	return validateArtifacts([]json.RawMessage{raw})
}

func TestPrebuiltUpstreamLinkageValid(t *testing.T) {
	artifacts, err := validateOne(t, prebuiltArtifactJSON(t, nil))
	if err != nil {
		t.Fatalf("validateArtifacts: %v", err)
	}
	if len(artifacts) != 1 || artifacts[0].Linkage != "prebuilt-upstream" {
		t.Fatalf("artifacts = %+v", artifacts)
	}
	// The optional sbom stays empty when omitted.
	if artifacts[0].Provenance.SBOMSHA256 != "" {
		t.Errorf("sbom = %q, want empty", artifacts[0].Provenance.SBOMSHA256)
	}
}

func TestPrebuiltUpstreamLinkageRejectsBuildMode(t *testing.T) {
	_, err := validateOne(t, prebuiltArtifactJSON(t, func(m map[string]any) {
		m["mode"] = "build"
		m["provenance"] = map[string]any{
			"recipe_sha256":     strings.Repeat("c", 64),
			"flake_lock_sha256": strings.Repeat("d", 64),
			"sbom_sha256":       strings.Repeat("e", 64),
		}
	}))
	if err == nil || !strings.Contains(err.Error(), "prebuilt-upstream") {
		t.Errorf("err = %v, want the prebuilt-upstream mode gate", err)
	}
}

func TestPrebuiltUpstreamRequiresGlibcMin(t *testing.T) {
	_, err := validateOne(t, prebuiltArtifactJSON(t, func(m map[string]any) {
		delete(m, "glibc_min")
	}))
	if err == nil || !strings.Contains(err.Error(), "glibc_min") {
		t.Errorf("err = %v, want the glibc_min requirement", err)
	}
	// glibc_min on fully-static stays rejected.
	_, err = validateOne(t, prebuiltArtifactJSON(t, func(m map[string]any) {
		m["linkage"] = "fully-static"
		delete(m, "vulkan")
		m["backend"] = "cpu"
	}))
	if err == nil || !strings.Contains(err.Error(), "glibc_min") {
		t.Errorf("err = %v, want the fully-static glibc_min rejection", err)
	}
}

func TestCompanionsValidOnPrebuilt(t *testing.T) {
	artifacts, err := validateOne(t, prebuiltArtifactJSON(t, func(m map[string]any) {
		m["companions"] = []any{
			map[string]any{
				"urls":           []string{"https://example.invalid/cudart.tar.gz"},
				"sha256":         strings.Repeat("d", 64),
				"size":           456,
				"archive_format": "tar.gz",
			},
		}
	}))
	if err != nil {
		t.Fatalf("validateArtifacts: %v", err)
	}
	if len(artifacts[0].Companions) != 1 || artifacts[0].Companions[0].ArchiveFormat != "tar.gz" {
		t.Fatalf("companions = %+v", artifacts[0].Companions)
	}
}

// TestUncompressedTarArchiveFormatAccepted verifies the uncompressed "tar"
// archive format (Step A) is accepted for both the primary asset and a
// companion archive.
func TestUncompressedTarArchiveFormatAccepted(t *testing.T) {
	artifacts, err := validateOne(t, prebuiltArtifactJSON(t, func(m map[string]any) {
		m["archive_format"] = "tar"
		m["companions"] = []any{
			map[string]any{
				"urls":           []string{"https://example.invalid/cudart.tar"},
				"sha256":         strings.Repeat("d", 64),
				"size":           456,
				"archive_format": "tar",
			},
		}
	}))
	if err != nil {
		t.Fatalf("validateArtifacts: %v", err)
	}
	if len(artifacts) != 1 || artifacts[0].ArchiveFormat != "tar" {
		t.Fatalf("artifacts = %+v, want archive_format tar", artifacts)
	}
	if len(artifacts[0].Companions) != 1 || artifacts[0].Companions[0].ArchiveFormat != "tar" {
		t.Fatalf("companions = %+v, want one tar companion", artifacts[0].Companions)
	}
}

func TestCompanionsRejectedShapes(t *testing.T) {
	cases := []struct {
		name    string
		comp    map[string]any
		wantSub string
	}{
		{"raw format", map[string]any{
			"urls": []string{"https://example.invalid/c"}, "sha256": strings.Repeat("d", 64),
			"size": 1, "archive_format": "raw",
		}, "never a raw executable"},
		{"size zero", map[string]any{
			"urls": []string{"https://example.invalid/c"}, "sha256": strings.Repeat("d", 64),
			"size": 0, "archive_format": "tar.gz",
		}, "size"},
		{"bad sha", map[string]any{
			"urls": []string{"https://example.invalid/c"}, "sha256": "nope",
			"size": 1, "archive_format": "tar.gz",
		}, "sha256"},
		{"http url", map[string]any{
			"urls": []string{"http://example.invalid/c"}, "sha256": strings.Repeat("d", 64),
			"size": 1, "archive_format": "tar.gz",
		}, "https"},
		{"empty urls", map[string]any{
			"urls": []string{}, "sha256": strings.Repeat("d", 64),
			"size": 1, "archive_format": "tar.gz",
		}, "urls"},
		{"unknown key", map[string]any{
			"urls": []string{"https://example.invalid/c"}, "sha256": strings.Repeat("d", 64),
			"size": 1, "archive_format": "tar.gz", "extra": true,
		}, "invalid artifact object"},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			_, err := validateOne(t, prebuiltArtifactJSON(t, func(m map[string]any) {
				m["companions"] = []any{tc.comp}
			}))
			if err == nil || !strings.Contains(err.Error(), tc.wantSub) {
				t.Errorf("err = %v, want it to contain %q", err, tc.wantSub)
			}
		})
	}
	// companions are prebuilt-only (use driver-dependent linkage so the
	// linkage/mode gate passes and the companions gate is what fires).
	_, err := validateOne(t, prebuiltArtifactJSON(t, func(m map[string]any) {
		m["mode"] = "build"
		m["linkage"] = "driver-dependent"
		m["provenance"] = map[string]any{
			"recipe_sha256":     strings.Repeat("c", 64),
			"flake_lock_sha256": strings.Repeat("d", 64),
			"sbom_sha256":       strings.Repeat("e", 64),
		}
		m["companions"] = []any{map[string]any{
			"urls": []string{"https://example.invalid/c"}, "sha256": strings.Repeat("d", 64),
			"size": 1, "archive_format": "tar.gz",
		}}
	}))
	if err == nil || !strings.Contains(err.Error(), "companions") {
		t.Errorf("build-mode companions: err = %v, want rejection", err)
	}
	// An explicit null is not a valid companions array.
	_, err = validateOne(t, json.RawMessage(artifactBaseJSON(t)+`,"companions":null}`))
	if err == nil || !strings.Contains(err.Error(), "companions") {
		t.Errorf("null companions: err = %v, want rejection", err)
	}
}

// artifactBaseJSON returns the base artifact object WITHOUT the trailing
// brace, for splicing extra keys in strict-JSON tests.
func artifactBaseJSON(t *testing.T) string {
	t.Helper()
	raw := prebuiltArtifactJSON(t, nil)
	s := string(raw)
	return strings.TrimSuffix(s, "}")
}

func TestSbomOptionalForPrebuiltRequiredForBuild(t *testing.T) {
	// prebuilt + omitted sbom: valid (covered above); prebuilt + explicit
	// null: valid; prebuilt + empty string: rejected.
	if _, err := validateOne(t, prebuiltArtifactJSON(t, func(m map[string]any) {
		m["provenance"] = map[string]any{"recipe_sha256": strings.Repeat("c", 64), "sbom_sha256": nil}
	})); err != nil {
		t.Errorf("prebuilt with null sbom: %v", err)
	}
	if _, err := validateOne(t, prebuiltArtifactJSON(t, func(m map[string]any) {
		m["provenance"] = map[string]any{"recipe_sha256": strings.Repeat("c", 64), "sbom_sha256": ""}
	})); err == nil {
		t.Errorf("prebuilt with empty-string sbom: err = nil, want rejection")
	}
	// build + omitted sbom: rejected.
	_, err := validateOne(t, prebuiltArtifactJSON(t, func(m map[string]any) {
		m["mode"] = "build"
		m["linkage"] = "driver-dependent"
		m["backend"] = "cuda"
		delete(m, "vulkan")
		m["cuda"] = map[string]any{
			"toolkit_version": "12.8.1", "min_driver_version": "525.60.13",
			"sm_targets": []string{"86"}, "ptx_targets": []string{"86"},
		}
		m["provenance"] = map[string]any{
			"recipe_sha256":     strings.Repeat("c", 64),
			"flake_lock_sha256": strings.Repeat("d", 64),
		}
	}))
	if err == nil || !strings.Contains(err.Error(), "sbom_sha256") {
		t.Errorf("build without sbom: err = %v, want rejection", err)
	}
}
