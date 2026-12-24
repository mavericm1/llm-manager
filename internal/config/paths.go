// Package config resolves the llm-manager XDG directory layout and loads
// the TOML configuration files (config.toml, aliases.toml).
//
// Secrets (HF_TOKEN, router bearer API key) are resolved separately from
// the environment or explicit flags (Secrets) and are NEVER part of the
// serializable Config/Aliases documents, the JSON state stores, or logs.
package config

import (
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"strings"
)

// AppDirName is the per-application directory name under each XDG base.
const AppDirName = "llm-manager"

// Paths is the resolved XDG directory layout for llm-manager.
//
// Defaults (ARCHITECTURE.md §3):
//
//	config:  $XDG_CONFIG_HOME or ~/.config  + /llm-manager
//	data:    $XDG_DATA_HOME   or ~/.local/share + /llm-manager
//	cache:   $XDG_CACHE_HOME  or ~/.cache   + /llm-manager
//	state:   $XDG_STATE_HOME  or ~/.local/state + /llm-manager
//
// The optional config.toml [paths] overrides (see ApplyOverrides) replace
// the data/cache/state homes and the models/engines/logs directories
// individually; the config home ALWAYS stays the XDG config directory so
// config.toml itself remains locatable.
type Paths struct {
	configHome string
	dataHome   string
	cacheHome  string
	stateHome  string

	// Explicit per-directory overrides (empty = derived from the XDG
	// base homes). Set only by ApplyOverrides.
	modelsDir  string
	enginesDir string
	logsDir    string
}

// envBase returns the XDG base directory for key, falling back to def when
// the environment variable is unset, empty or not an absolute path.
func envBase(key, def string) string {
	if v := os.Getenv(key); v != "" && filepath.IsAbs(v) {
		return v
	}
	return def
}

// DefaultPaths resolves the XDG layout from the environment, applying the
// documented defaults for unset or invalid XDG variables.
func DefaultPaths() Paths {
	home, err := os.UserHomeDir()
	if err != nil {
		// Unlikely on Linux; keep llmmgr usable with an explicit
		// XDG override rather than failing at startup.
		home = "/"
	}
	return Paths{
		configHome: filepath.Join(envBase("XDG_CONFIG_HOME", filepath.Join(home, ".config")), AppDirName),
		dataHome:   filepath.Join(envBase("XDG_DATA_HOME", filepath.Join(home, ".local", "share")), AppDirName),
		cacheHome:  filepath.Join(envBase("XDG_CACHE_HOME", filepath.Join(home, ".cache")), AppDirName),
		stateHome:  filepath.Join(envBase("XDG_STATE_HOME", filepath.Join(home, ".local", "state")), AppDirName),
	}
}

// PathsFromRoot builds an isolated layout rooted at a single directory:
//
//	<root>/config  <root>/data  <root>/cache  <root>/state
//
// It exists so tests (and future --root overrides) can exercise the full
// layout without touching the real XDG directories.
func PathsFromRoot(root string) Paths {
	root = filepath.Clean(root)
	return Paths{
		configHome: filepath.Join(root, "config"),
		dataHome:   filepath.Join(root, "data"),
		cacheHome:  filepath.Join(root, "cache"),
		stateHome:  filepath.Join(root, "state"),
	}
}

// ExpandPath expands a leading "~" or "~/" to the user's home directory
// and cleans the result. Empty input yields empty; a value without a
// leading "~" is returned cleaned unchanged. When the home directory
// cannot be resolved, a "~" value is returned unchanged.
func ExpandPath(p string) string {
	if p == "" {
		return ""
	}
	if p == "~" || strings.HasPrefix(p, "~/") {
		if home, err := os.UserHomeDir(); err == nil {
			p = filepath.Join(home, strings.TrimPrefix(strings.TrimPrefix(p, "~"), "/"))
		}
	}
	return filepath.Clean(p)
}

// ApplyOverrides returns a copy of p with the config.toml [paths] storage
// overrides applied (see PathsConfig). Empty override fields keep the
// XDG-derived default, so applying an empty PathsConfig restores the
// plain XDG layout exactly. Leading "~" is expanded to the home
// directory. The config home ALWAYS stays the XDG config directory so
// config.toml itself remains locatable regardless of overrides.
func (p Paths) ApplyOverrides(o PathsConfig) Paths {
	out := p
	if v := ExpandPath(o.StateDir); v != "" {
		out.stateHome = v
	}
	if v := ExpandPath(o.DataDir); v != "" {
		out.dataHome = v
	}
	if v := ExpandPath(o.CacheDir); v != "" {
		out.cacheHome = v
	}
	// Per-directory overrides replace the derived default wholesale.
	out.modelsDir = ExpandPath(o.ModelsDir)
	out.enginesDir = ExpandPath(o.EnginesDir)
	out.logsDir = ExpandPath(o.LogsDir)
	return out
}

// ConfigHome is the llm-manager config directory.
func (p Paths) ConfigHome() string { return p.configHome }

// DataHome is the llm-manager data directory.
func (p Paths) DataHome() string { return p.dataHome }

// CacheHome is the llm-manager cache directory.
func (p Paths) CacheHome() string { return p.cacheHome }

// StateHome is the llm-manager state directory.
func (p Paths) StateHome() string { return p.stateHome }

// ConfigFile is <config>/config.toml.
func (p Paths) ConfigFile() string { return filepath.Join(p.configHome, "config.toml") }

// AliasesFile is <config>/aliases.toml.
func (p Paths) AliasesFile() string { return filepath.Join(p.configHome, "aliases.toml") }

// ExternalEnginesFile is <config>/external-engines.toml.
func (p Paths) ExternalEnginesFile() string {
	return filepath.Join(p.configHome, "external-engines.toml")
}

// ModelsDir is <data>/models, or the configured models_dir override when
// set (an override is independent of data_dir and may live anywhere).
func (p Paths) ModelsDir() string {
	if p.modelsDir != "" {
		return p.modelsDir
	}
	return filepath.Join(p.dataHome, "models")
}

// ModelDir is <data>/models/<org>/<repo>/<rev> with every segment validated
// against path traversal and symlink escape.
func (p Paths) ModelDir(org, repo, rev string) (string, error) {
	return SafeJoin(p.ModelsDir(), org, repo, rev)
}

// EnginesDir is <data>/engines, or the configured engines_dir override
// when set (an override is independent of data_dir and may live anywhere).
func (p Paths) EnginesDir() string {
	if p.enginesDir != "" {
		return p.enginesDir
	}
	return filepath.Join(p.dataHome, "engines")
}

// EngineInstallDir is
// <data>/engines/<name>/<variant>/<version>/<sha> with every segment
// validated against path traversal and symlink escape.
func (p Paths) EngineInstallDir(name, variant, version, sha string) (string, error) {
	return SafeJoin(p.EnginesDir(), name, variant, version, sha)
}

// DownloadsCacheDir is <cache>/downloads.
func (p Paths) DownloadsCacheDir() string { return filepath.Join(p.cacheHome, "downloads") }

// IndexesCacheDir is <cache>/indexes (disposable registry index cache;
// persisted channel history lives in the state directory instead).
func (p Paths) IndexesCacheDir() string { return filepath.Join(p.cacheHome, "indexes") }

// LogsDir is <state>/logs, or the configured logs_dir override when set
// (an override is independent of state_dir and may live anywhere).
func (p Paths) LogsDir() string {
	if p.logsDir != "" {
		return p.logsDir
	}
	return filepath.Join(p.stateHome, "logs")
}

// LocksDir is <state>/locks (per-file flock lock files, <name>.lock).
func (p Paths) LocksDir() string { return filepath.Join(p.stateHome, "locks") }

// KnownRecipesPath is <state>/knownRecipes.json.
func (p Paths) KnownRecipesPath() string { return filepath.Join(p.stateHome, "knownRecipes.json") }

// DownloadableModelsPath is <state>/downloadableModels.json.
func (p Paths) DownloadableModelsPath() string { return filepath.Join(p.stateHome, "downloadableModels.json") }

// ModelInventoryPath is <state>/modelInventory.json.
func (p Paths) ModelInventoryPath() string { return filepath.Join(p.stateHome, "modelInventory.json") }

// EngineListPath is <state>/engineList.json.
func (p Paths) EngineListPath() string { return filepath.Join(p.stateHome, "engineList.json") }

// EngineInventoryPath is <state>/engineInventory.json.
func (p Paths) EngineInventoryPath() string { return filepath.Join(p.stateHome, "engineInventory.json") }

var (
	// ErrInvalidSegment marks a path segment that is empty or contains
	// traversal, absolute paths, NUL bytes, backslashes, whitespace or
	// control characters.
	ErrInvalidSegment = errors.New("config: invalid path segment")
	// ErrPathEscape marks a resolved path that escapes its root, including
	// via a symlink pointing outside the root.
	ErrPathEscape = errors.New("config: path escapes root")
)

// ValidateSegment reports whether s is a single safe path component:
// non-empty, not "." or "..", and free of "/", "\", NUL bytes, whitespace
// and control characters. Leading "/" is rejected because it cannot occur
// in a joined segment without being an absolute path.
func ValidateSegment(s string) error {
	if s == "" {
		return fmt.Errorf("%w: empty segment", ErrInvalidSegment)
	}
	if s == "." || s == ".." {
		return fmt.Errorf("%w: %q", ErrInvalidSegment, s)
	}
	if strings.Contains(s, "/") || strings.Contains(s, `\`) {
		return fmt.Errorf("%w: %q contains a path separator", ErrInvalidSegment, s)
	}
	if strings.Contains(s, "\x00") {
		return fmt.Errorf("%w: %q contains a NUL byte", ErrInvalidSegment, s)
	}
	if strings.ContainsFunc(s, func(r rune) bool {
		return r <= ' ' || r == 0x7f
	}) {
		return fmt.Errorf("%w: %q contains whitespace or control characters", ErrInvalidSegment, s)
	}
	return nil
}

// SafeJoin joins root with validated segments and guarantees the result is
// within root (lexically and after symlink resolution).
func SafeJoin(root string, segments ...string) (string, error) {
	// root may legitimately be absolute; only the joined segments are
	// validated component-wise.
	p := filepath.Clean(root)
	for _, seg := range segments {
		if err := ValidateSegment(seg); err != nil {
			return "", err
		}
		p = filepath.Join(p, seg)
	}
	return EnsureWithinRoot(root, p)
}

// EnsureWithinRoot verifies that p is root itself or lies within root, both
// lexically and after resolving symlinks of the deepest existing ancestor.
// A symlink anywhere on the path that resolves outside root is rejected.
func EnsureWithinRoot(root, p string) (string, error) {
	cleanRoot := filepath.Clean(root)
	cleanP := filepath.Clean(p)
	if !within(cleanRoot, cleanP) {
		return "", fmt.Errorf("%w: %q is not within %q", ErrPathEscape, cleanP, cleanRoot)
	}
	// Resolve symlinks: find the deepest existing ancestor of cleanP and
	// make sure its resolved form stays within the resolved root. A root
	// that does not exist yet cannot contain escaping symlinks; the
	// lexical check above then fully applies.
	resolvedRoot, rootErr := filepath.EvalSymlinks(cleanRoot)
	if rootErr != nil && !errors.Is(rootErr, os.ErrNotExist) {
		return "", fmt.Errorf("config: resolve root %q: %w", cleanRoot, rootErr)
	}
	if rootErr != nil {
		resolvedRoot = cleanRoot
	}
	prefix := cleanP
	for {
		resolved, err := filepath.EvalSymlinks(prefix)
		if err == nil {
			if !within(resolvedRoot, resolved) {
				return "", fmt.Errorf("%w: %q resolves to %q outside %q", ErrPathEscape, cleanP, resolved, cleanRoot)
			}
			break
		}
		if !errors.Is(err, os.ErrNotExist) {
			return "", fmt.Errorf("config: resolve %q: %w", prefix, err)
		}
		if prefix == cleanRoot {
			// Nothing exists below root; the lexical check above holds.
			break
		}
		parent := filepath.Dir(prefix)
		if parent == prefix {
			break
		}
		prefix = parent
	}
	return cleanP, nil
}

// within reports whether candidate is base or nested under base.
func within(base, candidate string) bool {
	return candidate == base || strings.HasPrefix(candidate, base+string(os.PathSeparator))
}
