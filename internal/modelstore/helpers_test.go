package modelstore

import (
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/binary"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/llm-manager/llm-manager/internal/catalog/aliases"
	"github.com/llm-manager/llm-manager/internal/config"
	"github.com/llm-manager/llm-manager/internal/download"
	"github.com/llm-manager/llm-manager/internal/store"
)

// ---------------------------------------------------------------------------
// Synthetic GGUF v3 builder (test-local; mirrors the 1E test helper shape).
// ---------------------------------------------------------------------------

type ggufBuilder struct {
	buf           bytes.Buffer
	kvCount       uint64
	kvCountOffset int
}

// newGGUFBuilder starts a synthetic GGUF v3 file. The kv_count field is
// patched with the real count by bytes(), so callers may add any number of
// KV pairs.
func newGGUFBuilder(t *testing.T, tensorCount uint64) *ggufBuilder {
	t.Helper()
	b := &ggufBuilder{}
	b.writeString("GGUF")
	putU32(b, 3) // GGUF v3
	putU64(b, tensorCount)
	b.kvCountOffset = b.buf.Len()
	putU64(b, 0) // placeholder, patched in bytes()
	return b
}

func (b *ggufBuilder) bytes() []byte {
	var x [8]byte
	binary.LittleEndian.PutUint64(x[:], b.kvCount)
	copy(b.buf.Bytes()[b.kvCountOffset:], x[:])
	return b.buf.Bytes()
}

func (b *ggufBuilder) writeString(s string) { _, _ = b.buf.WriteString(s) }

func putU32(b *ggufBuilder, v uint32) {
	var x [4]byte
	binary.LittleEndian.PutUint32(x[:], v)
	_, _ = b.buf.Write(x[:])
}

func putU64(b *ggufBuilder, v uint64) {
	var x [8]byte
	binary.LittleEndian.PutUint64(x[:], v)
	_, _ = b.buf.Write(x[:])
}

func (b *ggufBuilder) kvHead(key string, vt uint32) {
	putU64(b, uint64(len(key)))
	b.writeString(key)
	putU32(b, vt)
}

func (b *ggufBuilder) kvString(key, val string) {
	b.kvHead(key, 8) // gguf type string
	putU64(b, uint64(len(val)))
	b.writeString(val)
	b.kvCount++
}

func (b *ggufBuilder) kvUint(key string, vt uint32, v uint64) {
	b.kvHead(key, vt)
	switch vt {
	case 4, 5: // uint32 / int32
		putU32(b, uint32(v))
	case 10, 11: // uint64 / int64
		putU64(b, v)
	default:
		panic("gguf test builder: unsupported uint type")
	}
	b.kvCount++
}

// buildSyntheticGGUF builds a minimal valid GGUF v3 file.
func buildSyntheticGGUF(t *testing.T, arch string, tensors uint64, extra func(*ggufBuilder)) []byte {
	t.Helper()
	b := newGGUFBuilder(t, tensors)
	if arch != "" {
		b.kvString("general.architecture", arch)
	}
	if extra != nil {
		extra(b)
	}
	return b.bytes()
}

// buildShardGGUF builds one split-GGUF shard declaring split.no/split.count.
func buildShardGGUF(t *testing.T, splitNo, splitCount uint32, tensors uint64) []byte {
	t.Helper()
	return buildSyntheticGGUF(t, "llama", tensors, func(b *ggufBuilder) {
		b.kvUint("split.no", 4, uint64(splitNo))
		b.kvUint("split.count", 4, uint64(splitCount))
		b.kvUint("split.tensors.count", 10, 0)
		b.kvUint("llama.block_count", 4, 2)
	})
}

// buildMMProjGGUF builds a minimal clip projector GGUF.
func buildMMProjGGUF(t *testing.T) []byte {
	t.Helper()
	return buildSyntheticGGUF(t, "clip", 6, func(b *ggufBuilder) {
		b.kvString("general.name", "mmproj-test")
	})
}

func sha256Hex(data []byte) string {
	sum := sha256.Sum256(data)
	return hex.EncodeToString(sum[:])
}

// gitOID derives a deterministic 40-hex Git-object-ID stand-in from a path.
func gitOID(path string) string {
	sum := sha256.Sum256([]byte("git-oid:" + path))
	return hex.EncodeToString(sum[:])[:40]
}

// ---------------------------------------------------------------------------
// Mock Hugging Face Hub (httptest): revision pinning, tree listing and
// /resolve/<commit>/<path> content serving with download counting.
// ---------------------------------------------------------------------------

type mockTreeEntry struct {
	path   string
	size   int64
	lfsOID string // "" = not LFS-backed
	// plain marks a per-file plain Git blob: the tree reports only the 40-hex
	// Git OID AND the resolve endpoint serves a generic ETag for THIS file
	// only (no global noLFS flag). Workstream 3A safetensors pulls need
	// mixed LFS/plain files (weights LFS, config/tokenizer plain).
	plain bool
}

type mockHub struct {
	mu        sync.Mutex
	commit    string
	entries   []mockTreeEntry
	files     map[string][]byte
	noLFS     bool // serve without LFS metadata; generic ETag only
	downloads int  // GET content downloads
	heads     int  // HEAD metadata probes
	apiCalls  int  // revision + tree API calls
	getPaths  []string
}

func newMockHub(t *testing.T) (*mockHub, *httptest.Server) {
	h := &mockHub{
		commit: "0123456789abcdef0123456789abcdef01234567",
		files:  map[string][]byte{},
	}
	srv := httptest.NewServer(h)
	t.Cleanup(srv.Close)
	return h, srv
}

func (h *mockHub) addFile(path string, content []byte) {
	h.mu.Lock()
	defer h.mu.Unlock()
	h.files[path] = content
	h.entries = append(h.entries, mockTreeEntry{path: path, size: int64(len(content)), lfsOID: sha256Hex(content)})
}

// addFileNoLFS registers a file WITHOUT LFS metadata: the tree reports only
// a 40-hex Git OID and the resolve endpoint a generic ETag — no trusted
// SHA-256 is available anywhere.
func (h *mockHub) addFileNoLFS(path string, content []byte) {
	h.mu.Lock()
	defer h.mu.Unlock()
	h.files[path] = content
	h.noLFS = true
	h.entries = append(h.entries, mockTreeEntry{path: path, size: int64(len(content))})
}

// addPlainFile registers ONE plain Git blob file without flipping the global
// noLFS flag: this file only is served without any trusted SHA-256 while
// every other file keeps its LFS metadata. Workstream 3A safetensors pulls
// rely on this to mix LFS-backed weights with plain config/tokenizer files.
func (h *mockHub) addPlainFile(path string, content []byte) {
	h.mu.Lock()
	defer h.mu.Unlock()
	h.files[path] = content
	h.entries = append(h.entries, mockTreeEntry{path: path, size: int64(len(content)), plain: true})
}

func (h *mockHub) counts() (downloads, heads, apiCalls int) {
	h.mu.Lock()
	defer h.mu.Unlock()
	return h.downloads, h.heads, h.apiCalls
}

// snapshotGetPaths returns the current number of resolve GETs.
func (h *mockHub) snapshotGetPaths() int {
	h.mu.Lock()
	defer h.mu.Unlock()
	return len(h.getPaths)
}

// getPathsAfter returns the resolve GET paths recorded since index.
func (h *mockHub) getPathsAfter(index int) []string {
	h.mu.Lock()
	defer h.mu.Unlock()
	if index > len(h.getPaths) {
		return nil
	}
	return append([]string(nil), h.getPaths[index:]...)
}

type wireTreeEntry struct {
	Type string       `json:"type"`
	OID  string       `json:"oid"`
	Size int64        `json:"size"`
	Path string       `json:"path"`
	LFS  *wireTreeLFS `json:"lfs,omitempty"`
}

type wireTreeLFS struct {
	OID  string `json:"oid"`
	Size int64  `json:"size"`
}

func (h *mockHub) ServeHTTP(w http.ResponseWriter, r *http.Request) {
	parts := strings.Split(strings.TrimPrefix(r.URL.Path, "/"), "/")
	if len(parts) >= 5 && parts[0] == "api" && parts[1] == "models" {
		h.mu.Lock()
		h.apiCalls++
		commit := h.commit
		entries := append([]mockTreeEntry(nil), h.entries...)
		h.mu.Unlock()
		w.Header().Set("Content-Type", "application/json")
		switch parts[4] {
		case "revision":
			_ = json.NewEncoder(w).Encode(map[string]string{"sha": commit})
			return
		case "tree":
			out := make([]wireTreeEntry, 0, len(entries))
			for _, e := range entries {
				te := wireTreeEntry{Type: "file", OID: gitOID(e.path), Size: e.size, Path: e.path}
				if e.lfsOID != "" {
					te.LFS = &wireTreeLFS{OID: e.lfsOID, Size: e.size}
				}
				out = append(out, te)
			}
			_ = json.NewEncoder(w).Encode(out)
			return
		}
	}
	if len(parts) >= 4 && parts[2] == "resolve" {
		path := strings.Join(parts[4:], "/")
		h.mu.Lock()
		content, ok := h.files[path]
		noLFS := h.noLFS
		entryPlain := false
		for _, e := range h.entries {
			if e.path == path {
				entryPlain = e.plain
				break
			}
		}
		switch r.Method {
		case http.MethodGet:
			h.downloads++
			h.getPaths = append(h.getPaths, path)
		case http.MethodHead:
			h.heads++
		}
		h.mu.Unlock()
		if !ok {
			http.NotFound(w, r)
			return
		}
		if noLFS || entryPlain {
			// A generic ETag is NOT a SHA-256 (ARCHITECTURE.md §3).
			w.Header().Set("ETag", `"deadbeefcafe"`)
		} else {
			sum := sha256Hex(content)
			w.Header().Set("X-Linked-Etag", fmt.Sprintf("%q", sum))
			w.Header().Set("X-Linked-Size", fmt.Sprintf("%d", len(content)))
		}
		w.Header().Set("Content-Length", fmt.Sprintf("%d", len(content)))
		_, _ = w.Write(content)
		return
	}
	http.NotFound(w, r)
}

// ---------------------------------------------------------------------------
// Test manager wiring.
// ---------------------------------------------------------------------------

func newTestManager(t *testing.T, hubURL string, al *config.Aliases) (*Manager, config.Paths) {
	t.Helper()
	paths := config.PathsFromRoot(t.TempDir())
	hub, err := aliases.NewHubClient(hubURL, "")
	if err != nil {
		t.Fatalf("NewHubClient: %v", err)
	}
	resolver := aliases.NewResolver(al, hub)
	dl := &download.Client{
		AllowInsecureLoopback: true,
		MaxRetries:            1,
		BaseBackoff:           time.Millisecond,
		MaxBackoff:            5 * time.Millisecond,
	}
	return NewManager(paths, store.NewManager(paths), resolver, dl), paths
}

func readFixture(t *testing.T) []byte {
	t.Helper()
	data, err := os.ReadFile(filepath.Join("..", "..", "testdata", "models", "stories260K-f32.gguf"))
	if err != nil {
		t.Fatalf("read fixture: %v", err)
	}
	return data
}

func mustPull(t *testing.T, m *Manager, input string, opts PullOptions) store.ModelSet {
	t.Helper()
	set, err := m.Pull(context.Background(), input, opts)
	if err != nil {
		t.Fatalf("Pull(%q): %v", input, err)
	}
	return set
}
