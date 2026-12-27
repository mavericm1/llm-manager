package config

import (
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"
)

func TestDefaultPathsXDGEnv(t *testing.T) {
	t.Setenv("HOME", "/home/tester")
	t.Setenv("XDG_CONFIG_HOME", "/xdg/config")
	t.Setenv("XDG_DATA_HOME", "/xdg/data")
	t.Setenv("XDG_CACHE_HOME", "/xdg/cache")
	t.Setenv("XDG_STATE_HOME", "/xdg/state")

	p := DefaultPaths()
	if got, want := p.ConfigFile(), "/xdg/config/llm-manager/config.toml"; got != want {
		t.Errorf("ConfigFile() = %q, want %q", got, want)
	}
	if got, want := p.AliasesFile(), "/xdg/config/llm-manager/aliases.toml"; got != want {
		t.Errorf("AliasesFile() = %q, want %q", got, want)
	}
	if got, want := p.ModelsDir(), "/xdg/data/llm-manager/models"; got != want {
		t.Errorf("ModelsDir() = %q, want %q", got, want)
	}
	if got, want := p.EnginesDir(), "/xdg/data/llm-manager/engines"; got != want {
		t.Errorf("EnginesDir() = %q, want %q", got, want)
	}
	if got, want := p.DownloadsCacheDir(), "/xdg/cache/llm-manager/downloads"; got != want {
		t.Errorf("DownloadsCacheDir() = %q, want %q", got, want)
	}
	if got, want := p.IndexesCacheDir(), "/xdg/cache/llm-manager/indexes"; got != want {
		t.Errorf("IndexesCacheDir() = %q, want %q", got, want)
	}
	if got, want := p.LogsDir(), "/xdg/state/llm-manager/logs"; got != want {
		t.Errorf("LogsDir() = %q, want %q", got, want)
	}
	if got, want := p.LocksDir(), "/xdg/state/llm-manager/locks"; got != want {
		t.Errorf("LocksDir() = %q, want %q", got, want)
	}
	if got, want := p.KnownRecipesPath(), "/xdg/state/llm-manager/knownRecipes.json"; got != want {
		t.Errorf("KnownRecipesPath() = %q, want %q", got, want)
	}
	if got, want := p.DownloadableModelsPath(), "/xdg/state/llm-manager/downloadableModels.json"; got != want {
		t.Errorf("DownloadableModelsPath() = %q, want %q", got, want)
	}
	if got, want := p.ModelInventoryPath(), "/xdg/state/llm-manager/modelInventory.json"; got != want {
		t.Errorf("ModelInventoryPath() = %q, want %q", got, want)
	}
	if got, want := p.EngineListPath(), "/xdg/state/llm-manager/engineList.json"; got != want {
		t.Errorf("EngineListPath() = %q, want %q", got, want)
	}
	if got, want := p.EngineInventoryPath(), "/xdg/state/llm-manager/engineInventory.json"; got != want {
		t.Errorf("EngineInventoryPath() = %q, want %q", got, want)
	}
}

func TestDefaultPathsFallbacks(t *testing.T) {
	t.Setenv("HOME", "/home/tester")
	for _, key := range []string{"XDG_CONFIG_HOME", "XDG_DATA_HOME", "XDG_CACHE_HOME", "XDG_STATE_HOME"} {
		t.Setenv(key, "")
	}
	p := DefaultPaths()
	wantConfig := filepath.Join("/home/tester", ".config", "llm-manager")
	wantData := filepath.Join("/home/tester", ".local", "share", "llm-manager")
	wantCache := filepath.Join("/home/tester", ".cache", "llm-manager")
	wantState := filepath.Join("/home/tester", ".local", "state", "llm-manager")
	if p.ConfigFile() != filepath.Join(wantConfig, "config.toml") {
		t.Errorf("config home fallback wrong: %q", p.ConfigFile())
	}
	if p.ModelsDir() != filepath.Join(wantData, "models") {
		t.Errorf("data home fallback wrong: %q", p.ModelsDir())
	}
	if p.DownloadsCacheDir() != filepath.Join(wantCache, "downloads") {
		t.Errorf("cache home fallback wrong: %q", p.DownloadsCacheDir())
	}
	if p.KnownRecipesPath() != filepath.Join(wantState, "knownRecipes.json") {
		t.Errorf("state home fallback wrong: %q", p.KnownRecipesPath())
	}
}

func TestPathsFromRoot(t *testing.T) {
	p := PathsFromRoot("/tmp/iso")
	if p.ConfigFile() != "/tmp/iso/config/config.toml" {
		t.Errorf("ConfigFile() = %q", p.ConfigFile())
	}
	if p.LocksDir() != "/tmp/iso/state/locks" {
		t.Errorf("LocksDir() = %q", p.LocksDir())
	}
	if p.EngineInventoryPath() != "/tmp/iso/state/engineInventory.json" {
		t.Errorf("EngineInventoryPath() = %q", p.EngineInventoryPath())
	}
}

func TestModelDirAndEngineInstallDir(t *testing.T) {
	p := PathsFromRoot("/tmp/iso")
	got, err := p.ModelDir("Qwen", "Qwen3-8B-GGUF", "0e66caa")
	if err != nil {
		t.Fatalf("ModelDir: %v", err)
	}
	if want := "/tmp/iso/data/models/Qwen/Qwen3-8B-GGUF/0e66caa"; got != want {
		t.Errorf("ModelDir() = %q, want %q", got, want)
	}
	got, err = p.EngineInstallDir("llama.cpp", "cpu-generic", "b13449-r1", "ab12")
	if err != nil {
		t.Fatalf("EngineInstallDir: %v", err)
	}
	if want := "/tmp/iso/data/engines/llama.cpp/cpu-generic/b13449-r1/ab12"; got != want {
		t.Errorf("EngineInstallDir() = %q, want %q", got, want)
	}
	// Traversal in any segment is rejected.
	for _, bad := range [][3]string{
		{"../etc", "repo", "rev"},
		{"Qwen", "../../x", "rev"},
		{"Qwen", "repo", "/abs"},
		{"", "repo", "rev"},
		{"Qwen", "re po", "rev"},
	} {
		if _, err := p.ModelDir(bad[0], bad[1], bad[2]); err == nil {
			t.Errorf("ModelDir(%q, %q, %q) accepted a dangerous segment", bad[0], bad[1], bad[2])
		}
	}
}

func TestValidateSegment(t *testing.T) {
	valid := []string{"llama.cpp", "cpu-generic", "Qwen3-8B-GGUF", "b13449-r1", "abc123"}
	for _, s := range valid {
		if err := ValidateSegment(s); err != nil {
			t.Errorf("ValidateSegment(%q) = %v, want nil", s, err)
		}
	}
	invalid := []string{
		"",
		".",
		"..",
		"/abs",
		"rel/path",
		`back\slash`,
		"nul\x00byte",
		"with space",
		"with\ttab",
		"bell\x7f",
	}
	for _, s := range invalid {
		if err := ValidateSegment(s); err == nil {
			t.Errorf("ValidateSegment(%q) = nil, want error", s)
		}
	}
}

func TestSafeJoinRejectsTraversal(t *testing.T) {
	root := "/tmp/iso/data/models"
	if _, err := SafeJoin(root, "Qwen", "..", "etc"); err == nil {
		t.Error("SafeJoin accepted a .. segment")
	}
	if _, err := SafeJoin(root, "Qwen", "/etc/passwd"); err == nil {
		t.Error("SafeJoin accepted an absolute segment")
	}
	got, err := SafeJoin(root, "Qwen", "repo")
	if err != nil {
		t.Fatalf("SafeJoin: %v", err)
	}
	if got != root+"/Qwen/repo" {
		t.Errorf("SafeJoin() = %q", got)
	}
}

func TestEnsureWithinRootSymlinkEscape(t *testing.T) {
	base := t.TempDir()
	root := filepath.Join(base, "root")
	outside := filepath.Join(base, "outside")
	if err := os.MkdirAll(filepath.Join(root, "models"), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.MkdirAll(outside, 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(outside, "secret.gguf"), []byte("x"), 0o644); err != nil {
		t.Fatal(err)
	}
	// Symlink inside root pointing outside root.
	if err := os.Symlink(outside, filepath.Join(root, "models", "escape")); err != nil {
		t.Fatal(err)
	}
	escaped := filepath.Join(root, "models", "escape", "secret.gguf")
	if _, err := EnsureWithinRoot(root, escaped); err == nil {
		t.Error("EnsureWithinRoot accepted a symlink escaping the root")
	} else if !strings.Contains(err.Error(), ErrPathEscape.Error()) {
		t.Errorf("error is not ErrPathEscape: %v", err)
	}
	// A plain path inside root is fine.
	inside := filepath.Join(root, "models", "Qwen", "repo")
	if _, err := EnsureWithinRoot(root, inside); err != nil {
		t.Errorf("EnsureWithinRoot rejected an inside path: %v", err)
	}
	// Lexical escape without any symlink is rejected too.
	if _, err := EnsureWithinRoot(root, filepath.Join(root, "..", "outside")); err == nil {
		t.Error("EnsureWithinRoot accepted a lexical escape")
	}
}

func TestEnsureWithinRootConcurrentCreation(t *testing.T) {
	dir := t.TempDir()
	link := filepath.Join(dir, "link")
	if err := os.Symlink(dir, link); err != nil {
		t.Fatal(err)
	}
	// Like macOS /var -> /private/var, the parent has two spellings.
	// Another pull may create the root while we resolve a missing child.
	for range 20 {
		root := filepath.Join(link, "models")
		child := filepath.Join(root, "org", "repo", "revision", "model")
		done := make(chan error, 1)
		go func() {
			_, err := EnsureWithinRoot(root, child)
			done <- err
		}()
		time.Sleep(25 * time.Microsecond)
		if err := os.Mkdir(root, 0700); err != nil {
			t.Fatal(err)
		}
		if err := <-done; err != nil {
			t.Fatal(err)
		}
		if err := os.Remove(root); err != nil {
			t.Fatal(err)
		}
	}
}
