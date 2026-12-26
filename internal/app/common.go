package app

import (
	"context"
	"fmt"
	"io/fs"
	"os"
	"sort"
	"strings"
	"time"

	llmmanager "github.com/mavericm1/llm-manager"
	"github.com/mavericm1/llm-manager/internal/config"
	"github.com/mavericm1/llm-manager/internal/engines/adapters"
	"github.com/mavericm1/llm-manager/internal/engines/adapters/external"
	"github.com/mavericm1/llm-manager/internal/engines/adapters/ikllama"
	"github.com/mavericm1/llm-manager/internal/engines/adapters/llama"
	"github.com/mavericm1/llm-manager/internal/engines/adapters/mistralrs"
	"github.com/mavericm1/llm-manager/internal/engines/adapters/sdcpp"
	"github.com/mavericm1/llm-manager/internal/engines/adapters/seppia"
	"github.com/mavericm1/llm-manager/internal/engines/adapters/vllm"
	"github.com/mavericm1/llm-manager/internal/engines/index"
	"github.com/mavericm1/llm-manager/internal/engines/supervisor"
	"github.com/mavericm1/llm-manager/internal/router"
	"github.com/mavericm1/llm-manager/internal/store"
)

// ServeStartupTimeout keeps the managed engine alive for the router's
// cold-load wait. Only an explicitly configured longer wait can extend an
// explicit startup deadline. Zero lets the supervisor use its own default.
func ServeStartupTimeout(load, startup time.Duration) time.Duration {
	if startup > 0 {
		return max(startup, load)
	}
	if load <= 0 {
		load = router.DefaultLoadTimeout
	}
	if load > supervisor.DefaultStartupTimeout {
		return load
	}
	return 0
}

// EmbeddedTrustedKeysPattern selects every trusted Minisign Ed25519 public
// key embedded in llmmanager.EmbeddedRegistryKeys.
const EmbeddedTrustedKeysPattern = "registry/keys/*.pub"

// ParseEmbeddedTrustedKeys parses every Minisign Ed25519 public key file
// matching pattern inside fsys in deterministic lexical path order.
func ParseEmbeddedTrustedKeys(fsys fs.FS, pattern string) ([]index.PublicKey, error) {
	matches, err := fs.Glob(fsys, pattern)
	if err != nil {
		return nil, fmt.Errorf("llmmgr: glob embedded public keys (%s): %w", pattern, err)
	}
	if len(matches) == 0 {
		return nil, nil
	}
	sort.Strings(matches)
	keys := make([]index.PublicKey, 0, len(matches))
	for _, path := range matches {
		data, rerr := fs.ReadFile(fsys, path)
		if rerr != nil {
			return nil, fmt.Errorf("llmmgr: read embedded public key %s: %w", path, rerr)
		}
		k, perr := index.ParsePublicKey(data)
		if perr != nil {
			return nil, fmt.Errorf("llmmgr: parse embedded public key %s: %w", path, perr)
		}
		keys = append(keys, k)
	}
	return keys, nil
}

// EmbeddedTrustedKeys returns the production trusted Minisign public keys
// embedded in the binary from registry/keys/*.pub.
func EmbeddedTrustedKeys() []index.PublicKey {
	keys, err := ParseEmbeddedTrustedKeys(llmmanager.EmbeddedRegistryKeys, EmbeddedTrustedKeysPattern)
	if err != nil {
		panic(err.Error())
	}
	return keys
}

// ResolveTrustedKeys resolves the trusted Minisign public key set in
// precedence order: explicit pubkeys, LLMMGR_TRUSTED_PUBKEY, then embedded
// production keys (unless disableEmbedded is set for hermetic tests).
func ResolveTrustedKeys(pubkeys []string, disableEmbedded bool) ([]index.PublicKey, error) {
	var keys []index.PublicKey
	appendKey := func(raw string) error {
		raw = strings.TrimSpace(raw)
		if raw == "" {
			return nil
		}
		data := []byte(raw)
		if st, err := os.Stat(raw); err == nil && !st.IsDir() {
			b, rerr := os.ReadFile(raw)
			if rerr != nil {
				return fmt.Errorf("llmmgr: read public key file %s: %w", raw, rerr)
			}
			data = b
		}
		k, err := index.ParsePublicKey(data)
		if err != nil {
			return fmt.Errorf("llmmgr: parse public key: %w", err)
		}
		keys = append(keys, k)
		return nil
	}
	for _, p := range pubkeys {
		if err := appendKey(p); err != nil {
			return nil, err
		}
	}
	if env := strings.TrimSpace(os.Getenv("LLMMGR_TRUSTED_PUBKEY")); env != "" {
		if err := appendKey(env); err != nil {
			return nil, err
		}
	}
	if !disableEmbedded {
		keys = append(keys, EmbeddedTrustedKeys()...)
	}
	return keys, nil
}

// DefaultAdapterRegistry builds the compiled-in adapter registry shared by
// both the CLI and TUI.
func DefaultAdapterRegistry() *adapters.Registry {
	reg := adapters.NewRegistry()
	for _, a := range []adapters.Adapter{
		llama.NewAdapter(nil),
		ikllama.NewAdapter(nil),
		mistralrs.NewAdapter(nil),
		sdcpp.NewAdapter(nil),
		vllm.Adapter{},
		seppia.NewAdapter(nil),
	} {
		if err := reg.Register(a); err != nil {
			panic(fmt.Sprintf("llmmgr: register %s adapter: %v", a.Name(), err))
		}
	}
	return reg
}

// AdapterRegistryWithExternal builds the compiled-in adapter registry and
// registers an immutable *external.Adapter for every enabled, valid entry in
// ext in deterministic sorted name order.
func AdapterRegistryWithExternal(ext config.ExternalEnginesConfig) *adapters.Registry {
	reg := DefaultAdapterRegistry()
	for _, name := range ext.SortedNames() {
		def := ext.Engines[name]
		if !def.IsEnabled() {
			continue
		}
		a, err := external.NewAdapter(name, def, nil)
		if err != nil {
			continue
		}
		_ = reg.Register(a)
	}
	return reg
}

// RecipeCatalogFS resolves the recipe catalog filesystem and root prefix:
// an explicit directory override when set, otherwise the embedded catalog.
func RecipeCatalogFS(recipesDir string) (fs.FS, string, error) {
	if dir := strings.TrimSpace(recipesDir); dir != "" {
		st, err := os.Stat(dir)
		if err != nil {
			return nil, "", fmt.Errorf("recipes directory %s: %w", dir, err)
		}
		if !st.IsDir() {
			return nil, "", fmt.Errorf("recipes path %s is not a directory", dir)
		}
		return os.DirFS(dir), ".", nil
	}
	return llmmanager.EmbeddedRecipes, "recipes", nil
}

// PickFamilyArtifact resolves the channel artifact to install for one family,
// bootstrapping the channel on cold state when keys and registry URL exist.
func PickFamilyArtifact(ctx context.Context, idx *index.Client, ch, name, variant, digest string) (store.RegistryArtifact, error) {
	view, err := idx.Candidates(ctx, ch)
	if err != nil {
		return store.RegistryArtifact{}, err
	}
	cold := view.LastSnapshot == 0 && view.LastSHA256 == ""
	canRefresh := len(idx.TrustedKeys) > 0 && strings.TrimSpace(idx.RegistryURL) != ""
	if len(view.Artifacts) == 0 && (view.AuthorizesNewInstalls || (cold && canRefresh)) {
		if _, rerr := idx.Refresh(ctx, ch); rerr == nil {
			if view, err = idx.Candidates(ctx, ch); err != nil {
				return store.RegistryArtifact{}, err
			}
		}
	}
	var matches []store.RegistryArtifact
	var available []string
	for _, a := range view.Artifacts {
		available = append(available, a.Name+"/"+a.Variant+"@"+ShortDigest(a.SHA256))
		if a.Name == name && a.Variant == variant {
			matches = append(matches, a)
		}
	}
	if digest != "" {
		for _, a := range matches {
			if a.SHA256 == digest {
				return a, nil
			}
		}
		return store.RegistryArtifact{}, fmt.Errorf("digest %s does not match any %s/%s artifact in channel %s",
			ShortDigest(digest), name, variant, ch)
	}
	switch len(matches) {
	case 0:
		if len(available) == 0 {
			return store.RegistryArtifact{}, fmt.Errorf("channel %s lists no artifacts (is the index bootstrapped? use --registry-url/--pubkey or 'llmmgr engine update')", ch)
		}
		return store.RegistryArtifact{}, fmt.Errorf("no %s/%s artifact in channel %s; available: %s",
			name, variant, ch, strings.Join(available, ", "))
	case 1:
		return matches[0], nil
	default:
		digests := make([]string, 0, len(matches))
		for _, a := range matches {
			digests = append(digests, a.UpstreamVersion+"@"+ShortDigest(a.SHA256))
		}
		return store.RegistryArtifact{}, fmt.Errorf("channel %s lists %d %s artifacts (%s); pass --digest <sha256> to choose one",
			ch, len(matches), name+"/"+variant, strings.Join(digests, ", "))
	}
}
