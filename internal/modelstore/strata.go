package modelstore

import (
	"context"
	"encoding/json"
	"fmt"
	"io"
	"os"
	"path/filepath"

	"github.com/mavericm1/llm-manager/internal/catalog/aliases"
	"github.com/mavericm1/llm-manager/internal/gguf"
	"github.com/mavericm1/llm-manager/internal/store"
)

// importStrata accepts the canonical full pack made by strata_pack.py plus
// pack_index.py, a tokenizer and the PLE GGUF. Never import a launch config
// from the pack: upstream configurations can specify arbitrary executables.
func (m *Manager) importStrata(ctx context.Context, dir string, opts ImportOptions) (store.ModelSet, error) {
	root, err := filepath.EvalSymlinks(dir)
	if err != nil {
		return store.ModelSet{}, err
	}
	names := []string{
		"experts.bin", "dense.bin", "embd.bin", "index.txt", "manifest.json", "ple.gguf",
		"tokenizer/vocab.json", "tokenizer/merges.txt", "tokenizer/token_type.json", "tokenizer/tokenizer.json",
	}
	// Check the layout before hashing potentially hundreds of gigabytes.
	for _, rel := range names {
		path := filepath.Join(root, rel)
		canon, err := canonicalRegularFile(path)
		if err != nil {
			return store.ModelSet{}, fmt.Errorf("modelstore: Strata pack requires %s: %w", rel, err)
		}
		if canon != path {
			return store.ModelSet{}, fmt.Errorf("modelstore: Strata member %s must be inside the pack without symlinks", rel)
		}
	}
	if _, err := gguf.ParseFile(filepath.Join(root, "ple.gguf")); err != nil {
		return store.ModelSet{}, fmt.Errorf("modelstore: Strata PLE GGUF: %w", err)
	}
	f, err := os.Open(filepath.Join(root, "manifest.json"))
	if err != nil {
		return store.ModelSet{}, fmt.Errorf("modelstore: Strata manifest: %w", err)
	}
	defer func() { _ = f.Close() }()
	var manifest struct {
		Files map[string]int64 `json:"files"`
	}
	if err := json.NewDecoder(io.LimitReader(f, 16<<20)).Decode(&manifest); err != nil {
		return store.ModelSet{}, fmt.Errorf("modelstore: Strata manifest: %w", err)
	}
	origin := store.OriginImportSymlink
	if opts.Copy {
		origin = store.OriginImportCopy
	}
	var members []store.FileMember
	var sources []string
	for _, rel := range names {
		if err := ctx.Err(); err != nil {
			return store.ModelSet{}, err
		}
		path := filepath.Join(root, rel)
		role := aliases.RoleConfig
		if rel == "experts.bin" {
			role = aliases.RoleModel
		} else if filepath.Dir(rel) == "tokenizer" {
			role = aliases.RoleTokenizer
		}
		mem := store.FileMember{RelativePath: rel, Role: role}
		mem.SHA256, mem.Size, err = hashFile(path)
		if err != nil {
			return store.ModelSet{}, err
		}
		if mem.Size == 0 || (filepath.Ext(rel) == ".bin" && manifest.Files[rel] != mem.Size) {
			return store.ModelSet{}, fmt.Errorf("modelstore: Strata member %s empty or inconsistent with manifest", rel)
		}
		if !opts.Copy {
			mem.SymlinkTarget = path
		}
		members = append(members, mem)
		sources = append(sources, path)
	}
	return m.publishDirectory(ctx, dir, opts, "strata", store.GGUFMetadata{}, members, sources, origin)
}
