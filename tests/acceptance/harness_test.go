// Package acceptance is the workstream 1O Phase-1 end-to-end acceptance
// suite: nine scenarios driving the REAL compiled llmmgr binary (built by
// the test from cmd/llmmgr) against an in-test HTTPS mock Hub and a
// Minisign-signed mock registry, over isolated XDG state roots.
//
// The engine under test is the real Phase-0 llama-server when present under
// build/out/llama.cpp/*/b13449-r1/ (gitignored; absent inside the Nix check
// sandbox) and the hermetic tests/acceptance/fakellama helper otherwise.
//
// Every mock server is HTTPS with an in-test CA and the llmmgr subprocess
// trusts it via SSL_CERT_FILE: the compiled binary never enables
// AllowInsecureLoopback and the frozen config schema rejects non-https
// registry/HF endpoints.
package acceptance

import (
	"archive/tar"
	"bytes"
	"context"
	"crypto/ed25519"
	"crypto/rand"
	"crypto/rsa"
	"crypto/sha256"
	"crypto/tls"
	"crypto/x509"
	"crypto/x509/pkix"
	"encoding/base64"
	"encoding/json"
	"encoding/pem"
	"errors"
	"fmt"
	"io"
	"math/big"
	"net"
	"net/http"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/klauspost/compress/zstd"

	"github.com/mavericm1/llm-manager/internal/config"
	"github.com/mavericm1/llm-manager/internal/store"
)

// ---------------------------------------------------------------------------
// Binary builds (TestMain).
// ---------------------------------------------------------------------------

var (
	binDir       string
	llmmgrBin    string
	fakellamaBin string
	repoRoot     string
)

func TestMain(m *testing.M) {
	tmp, err := os.MkdirTemp("", "llmmgr-acceptance-bins-")
	if err != nil {
		fmt.Fprintf(os.Stderr, "acceptance: mkdir temp: %v\n", err)
		os.Exit(1)
	}
	binDir = tmp
	// The test binary always runs with its working directory set to the
	// package source directory (go test guarantee), so the repository root
	// is two levels up. runtime.Caller is NOT usable here: inside the Nix
	// check sandbox the recorded compile path can be module-relative.
	wd, err := os.Getwd()
	if err != nil {
		fmt.Fprintf(os.Stderr, "acceptance: getwd: %v\n", err)
		os.Exit(1)
	}
	repoRoot = filepath.Clean(filepath.Join(wd, "..", ".."))
	if _, err := os.Stat(filepath.Join(repoRoot, "go.mod")); err != nil {
		fmt.Fprintf(os.Stderr, "acceptance: no go.mod at %q: %v\n", repoRoot, err)
		os.Exit(1)
	}

	code := 1
	if llmmgrBin, err = buildBinary(tmp, "llmmgr", "./cmd/llmmgr"); err == nil {
		if fakellamaBin, err = buildBinary(tmp, "fakellama", "./tests/acceptance/fakellama"); err == nil {
			code = m.Run()
		}
	}
	if err != nil {
		fmt.Fprintf(os.Stderr, "acceptance: build failed: %v\n", err)
	}
	_ = os.RemoveAll(tmp)
	os.Exit(code)
}

// buildBinary compiles one package into binDir with the given name.
func buildBinary(dir, name, pkg string) (string, error) {
	out := filepath.Join(dir, name)
	cmd := exec.Command("go", "build", "-o", out, pkg)
	cmd.Dir = repoRoot
	var stderr bytes.Buffer
	cmd.Stderr = &stderr
	cmd.Stdout = os.Stderr
	if err := cmd.Run(); err != nil {
		return "", fmt.Errorf("go build %s: %w\n%s", pkg, err, stderr.String())
	}
	return out, nil
}

// buildFakellamaVariant compiles the fakellama helper with behaviour knobs
// baked in via -ldflags (the supervisor sanitizes the engine child env to
// HOME/TMPDIR only, so knobs cannot travel as environment variables).
func buildFakellamaVariant(t *testing.T, ldflags string) string {
	t.Helper()
	out := filepath.Join(t.TempDir(), "fakellama")
	args := []string{"build"}
	if ldflags != "" {
		args = append(args, "-ldflags", ldflags)
	}
	args = append(args, "-o", out, "./tests/acceptance/fakellama")
	cmd := exec.Command("go", args...)
	cmd.Dir = repoRoot
	var stderr bytes.Buffer
	cmd.Stderr = &stderr
	if err := cmd.Run(); err != nil {
		t.Fatalf("go build fakellama (%s): %v\n%s", ldflags, err, stderr.String())
	}
	return out
}

// findRealLlamaServer returns the real Phase-0 engine binary when present
// (gitignored build output; absent inside the Nix check sandbox).
func findRealLlamaServer() string {
	for _, variant := range []string{"cpu-avx2", "cpu-generic"} {
		p := filepath.Join(repoRoot, "build", "out", "llama.cpp", variant, "b13449-r1", "llama-server")
		if st, err := os.Stat(p); err == nil && !st.IsDir() && st.Mode()&0o111 != 0 {
			return p
		}
	}
	return ""
}

// modelFixture returns the tracked test GGUF (1.18 MiB, valid header).
func modelFixture(t *testing.T) string {
	t.Helper()
	p := filepath.Join(repoRoot, "testdata", "models", "stories260K-f32.gguf")
	if _, err := os.Stat(p); err != nil {
		t.Fatalf("model fixture missing: %v", err)
	}
	return p
}

// ---------------------------------------------------------------------------
// Isolated CLI environment.
// ---------------------------------------------------------------------------

// cliEnv is one isolated llmmgr state root with the subprocess environment.
type cliEnv struct {
	root    string
	paths   config.Paths
	env     []string
	caFile  string
	hubURL  string
	regURL  string
	pubkeyF string // path to the trusted Minisign public key file
}

// newCLIEnv builds an isolated XDG root under root and the minimal
// subprocess environment (PATH, HOME, SSL_CERT_FILE, the four XDG bases).
//
// The XDG bases point at <root>/{config,data,cache,state}; the CLI appends
// its app directory (llm-manager) under each base, so the harness resolves
// its OWN paths through config.DefaultPaths() after exporting the same
// bases — the test process and the subprocess see the identical layout.
func newCLIEnv(t *testing.T, root string) *cliEnv {
	t.Helper()
	for key, dir := range map[string]string{
		"XDG_CONFIG_HOME": filepath.Join(root, "config"),
		"XDG_DATA_HOME":   filepath.Join(root, "data"),
		"XDG_CACHE_HOME":  filepath.Join(root, "cache"),
		"XDG_STATE_HOME":  filepath.Join(root, "state"),
	} {
		if err := os.MkdirAll(dir, 0o755); err != nil {
			t.Fatalf("mkdir %s: %v", dir, err)
		}
		t.Setenv(key, dir)
	}
	if err := os.MkdirAll(filepath.Join(root, "home"), 0o755); err != nil {
		t.Fatalf("mkdir home: %v", err)
	}
	e := &cliEnv{root: root, paths: config.DefaultPaths()}
	e.env = []string{
		"PATH=" + os.Getenv("PATH"),
		"HOME=" + filepath.Join(root, "home"),
		"XDG_CONFIG_HOME=" + filepath.Join(root, "config"),
		"XDG_DATA_HOME=" + filepath.Join(root, "data"),
		"XDG_CACHE_HOME=" + filepath.Join(root, "cache"),
		"XDG_STATE_HOME=" + filepath.Join(root, "state"),
	}
	return e
}

// setCA records the CA PEM path exported to subprocesses as SSL_CERT_FILE.
func (e *cliEnv) setCA(caFile string) {
	e.caFile = caFile
	e.env = append(e.env, "SSL_CERT_FILE="+caFile)
}

// writeConfig writes the isolated config.toml pointing the registry and HF
// endpoint at the mock servers (both must be https per the frozen schema).
func (e *cliEnv) writeConfig(t *testing.T) {
	t.Helper()
	dir := e.paths.ConfigHome()
	if err := os.MkdirAll(dir, 0o755); err != nil {
		t.Fatalf("mkdir config home: %v", err)
	}
	toml := fmt.Sprintf(`schema = 1

[router]
bind = "127.0.0.1:8080"
max_loaded = 1
idle_ttl_seconds = 300
api_key_env = "LLMGR_ROUTER_API_KEY"

[engine]
channel = "stable"
registry_url = %q

[download]
hf_endpoint = %q
token_env = "HF_TOKEN"
concurrent = 4
`, e.regURL, e.hubURL)
	if err := os.WriteFile(e.paths.ConfigFile(), []byte(toml), 0o644); err != nil {
		t.Fatalf("write config.toml: %v", err)
	}
}

// runCLI runs one llmmgr invocation to completion.
func (e *cliEnv) runCLI(t *testing.T, timeout time.Duration, args ...string) cliResult {
	t.Helper()
	p := e.startCLI(args...)
	select {
	case code := <-p.done:
		return cliResult{code: code, stdout: p.stdout.String(), stderr: p.stderr.String()}
	case <-time.After(timeout):
		_ = p.cmd.Process.Kill()
		<-p.done
		t.Fatalf("llmmgr %v did not finish within %s", args, timeout)
		return cliResult{}
	}
}

// cliResult is one completed llmmgr invocation.
type cliResult struct {
	code   int
	stdout string
	stderr string
}

// cliProc is one running llmmgr invocation.
type cliProc struct {
	cmd    *exec.Cmd
	stdout *safeBuf
	stderr *safeBuf
	done   chan int
}

// startCLI launches llmmgr in the background.
func (e *cliEnv) startCLI(args ...string) *cliProc {
	return e.startCLIWithEnv(nil, args...)
}

// startCLIWithEnv launches llmmgr in the background with extra env vars.
func (e *cliEnv) startCLIWithEnv(extraEnv []string, args ...string) *cliProc {
	cmd := exec.Command(llmmgrBin, args...)
	cmd.Dir = e.root
	cmd.Env = append(append([]string{}, e.env...), extraEnv...)
	p := &cliProc{cmd: cmd, stdout: &safeBuf{}, stderr: &safeBuf{}, done: make(chan int, 1)}
	cmd.Stdout = p.stdout
	cmd.Stderr = p.stderr
	if err := cmd.Start(); err != nil {
		panic(fmt.Sprintf("acceptance: start llmmgr %v: %v", args, err))
	}
	go func() {
		err := cmd.Wait()
		code := 0
		if err != nil {
			var ee *exec.ExitError
			if errors.As(err, &ee) {
				code = ee.ExitCode()
			} else {
				code = -1
			}
		}
		p.done <- code
	}()
	return p
}

// wait blocks for the process to finish, returning its exit code.
func (p *cliProc) wait(timeout time.Duration) (int, bool) {
	select {
	case code := <-p.done:
		return code, true
	case <-time.After(timeout):
		return -1, false
	}
}

// safeBuf is a goroutine-safe bytes.Buffer for captured subprocess output.
type safeBuf struct {
	mu  sync.Mutex
	buf bytes.Buffer
}

func (b *safeBuf) Write(p []byte) (int, error) {
	b.mu.Lock()
	defer b.mu.Unlock()
	return b.buf.Write(p)
}

func (b *safeBuf) String() string {
	b.mu.Lock()
	defer b.mu.Unlock()
	return b.buf.String()
}

// waitFor polls the captured stdout until needle appears, returning the
// remainder of the line after it (or the whole line when untilNewline is
// false). It fails the test on timeout.
func (e *cliEnv) waitFor(t *testing.T, p *cliProc, needle string, timeout time.Duration) string {
	t.Helper()
	deadline := time.Now().Add(timeout)
	for time.Now().Before(deadline) {
		out := p.stdout.String()
		if i := strings.Index(out, needle); i >= 0 {
			return out[i:]
		}
		time.Sleep(25 * time.Millisecond)
	}
	t.Fatalf("timeout waiting for %q in stdout:\n%s\nstderr:\n%s", needle, p.stdout.String(), p.stderr.String())
	return ""
}

// ---------------------------------------------------------------------------
// Test CA + HTTPS servers.
// ---------------------------------------------------------------------------

// testCA is the in-test certificate authority for the mock servers.
type testCA struct {
	cert *x509.Certificate
	key  ed25519.PrivateKey
	pool *x509.CertPool
	pem  []byte // CA certificate PEM (SSL_CERT_FILE target)
}

func newTestCA(t *testing.T) *testCA {
	t.Helper()
	pub, priv, err := ed25519.GenerateKey(rand.Reader)
	if err != nil {
		t.Fatalf("generate CA key: %v", err)
	}
	tmpl := &x509.Certificate{
		SerialNumber:          big.NewInt(1),
		Subject:               pkix.Name{CommonName: "llm-manager acceptance test CA"},
		NotBefore:             time.Now().Add(-time.Hour),
		NotAfter:              time.Now().Add(24 * time.Hour),
		IsCA:                  true,
		KeyUsage:              x509.KeyUsageCertSign | x509.KeyUsageDigitalSignature,
		BasicConstraintsValid: true,
	}
	der, err := x509.CreateCertificate(rand.Reader, tmpl, tmpl, pub, priv)
	if err != nil {
		t.Fatalf("create CA certificate: %v", err)
	}
	cert, err := x509.ParseCertificate(der)
	if err != nil {
		t.Fatalf("parse CA certificate: %v", err)
	}
	ca := &testCA{cert: cert, key: priv, pem: pem.EncodeToMemory(&pem.Block{Type: "CERTIFICATE", Bytes: der})}
	ca.pool = x509.NewCertPool()
	ca.pool.AddCert(cert)
	return ca
}

// caFile writes the CA PEM to a temp file and returns its path.
func (ca *testCA) caFile(t *testing.T) string {
	t.Helper()
	p := filepath.Join(t.TempDir(), "ca.pem")
	if err := os.WriteFile(p, ca.pem, 0o644); err != nil {
		t.Fatalf("write CA file: %v", err)
	}
	return p
}

// client returns an HTTP client trusting the test CA.
func (ca *testCA) client() *http.Client {
	return &http.Client{
		Timeout: 30 * time.Second,
		Transport: &http.Transport{
			TLSClientConfig: &tls.Config{RootCAs: ca.pool},
		},
	}
}

// leafCert issues a server certificate for 127.0.0.1/localhost signed by
// the CA.
func (ca *testCA) leafCert(t *testing.T) tls.Certificate {
	t.Helper()
	key, err := rsa.GenerateKey(rand.Reader, 2048)
	if err != nil {
		t.Fatalf("generate leaf key: %v", err)
	}
	tmpl := &x509.Certificate{
		SerialNumber: big.NewInt(2),
		Subject:      pkix.Name{CommonName: "acceptance mock"},
		NotBefore:    time.Now().Add(-time.Hour),
		NotAfter:     time.Now().Add(24 * time.Hour),
		KeyUsage:     x509.KeyUsageDigitalSignature,
		ExtKeyUsage:  []x509.ExtKeyUsage{x509.ExtKeyUsageServerAuth},
		DNSNames:     []string{"localhost"},
		IPAddresses:  []net.IP{net.ParseIP("127.0.0.1")},
	}
	der, err := x509.CreateCertificate(rand.Reader, tmpl, ca.cert, key.Public(), ca.key)
	if err != nil {
		t.Fatalf("create leaf certificate: %v", err)
	}
	return tls.Certificate{Certificate: [][]byte{der}, PrivateKey: key}
}

// httpsSrv is one loopback HTTPS mock server with per-path hit counters.
type httpsSrv struct {
	srv    *http.Server
	url    string
	hits   *serverHits
	mu     sync.Mutex
	closed bool
}

// serverHits counts requests per registered path pattern (thread-safe).
type serverHits struct {
	mu     sync.Mutex
	byPath map[string]*atomic.Int64
	total  atomic.Int64
}

func newServerHits() *serverHits {
	return &serverHits{byPath: map[string]*atomic.Int64{}}
}

func (h *serverHits) record(path string) {
	h.mu.Lock()
	c, ok := h.byPath[path]
	if !ok {
		c = &atomic.Int64{}
		h.byPath[path] = c
	}
	h.mu.Unlock()
	c.Add(1)
	h.total.Add(1)
}

func (h *serverHits) totalHits() int64 { return h.total.Load() }

// newHTTPSSrv starts an HTTPS server on an ephemeral loopback port.
func newHTTPSSrv(t *testing.T, ca *testCA, handler http.Handler) *httpsSrv {
	t.Helper()
	ln, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatalf("listen: %v", err)
	}
	s := &httpsSrv{
		srv:  &http.Server{Handler: handler, ReadHeaderTimeout: 10 * time.Second},
		url:  "https://" + ln.Addr().String(),
		hits: newServerHits(),
	}
	tlsLn := tls.NewListener(ln, &tls.Config{Certificates: []tls.Certificate{ca.leafCert(t)}, MinVersion: tls.VersionTLS12})
	go func() { _ = s.srv.Serve(tlsLn) }()
	t.Cleanup(s.Close)
	return s
}

// Close shuts the server down.
func (s *httpsSrv) Close() {
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.closed {
		return
	}
	s.closed = true
	ctx, cancel := context.WithTimeout(context.Background(), 2*time.Second)
	defer cancel()
	_ = s.srv.Shutdown(ctx)
}

// ---------------------------------------------------------------------------
// Minisign signing (in-test ephemeral key; never committed).
// ---------------------------------------------------------------------------

// minisignKey is one ephemeral Ed25519 Minisign signing key.
type minisignKey struct {
	priv  ed25519.PrivateKey
	pub   ed25519.PublicKey
	keyID [8]byte
}

func newMinisignKey(t *testing.T) *minisignKey {
	t.Helper()
	pub, priv, err := ed25519.GenerateKey(rand.Reader)
	if err != nil {
		t.Fatalf("generate minisign key: %v", err)
	}
	k := &minisignKey{priv: priv, pub: pub}
	sum := sha256Sum(pub)
	copy(k.keyID[:], sum[:8])
	return k
}

// publicKeyFile renders the 2-line Minisign public key file.
func (k *minisignKey) publicKeyFile() []byte {
	payload := append([]byte("Ed"), k.keyID[:]...)
	payload = append(payload, k.pub...)
	return []byte(fmt.Sprintf("untrusted comment: minisign public key %s\n%s\n",
		hexEncode(k.keyID[:]), base64.StdEncoding.EncodeToString(payload)))
}

// sign produces the 4-line detached Minisign signature (legacy "Ed" direct
// algorithm) over message.
func (k *minisignKey) sign(message []byte) []byte {
	sig := ed25519.Sign(k.priv, message)
	block := append([]byte("Ed"), k.keyID[:]...)
	block = append(block, sig...)
	trusted := "acceptance test snapshot signature"
	payload := append(append([]byte{}, sig...), []byte(trusted)...)
	global := ed25519.Sign(k.priv, payload)
	return []byte(fmt.Sprintf(
		"untrusted comment: signature from acceptance test key\n%s\ntrusted comment: %s\n%s\n",
		base64.StdEncoding.EncodeToString(block),
		trusted,
		base64.StdEncoding.EncodeToString(global)))
}

// ---------------------------------------------------------------------------
// Mock Hub.
// ---------------------------------------------------------------------------

// hubFile is one repository file served by the mock Hub.
type hubFile struct {
	Path    string
	Content []byte
}

// hubModel is one mock Hub repository.
type hubModel struct {
	commit string
	files  []hubFile
}

// mockHub is the in-test Hugging Face Hub mock (HTTPS, test CA).
type mockHub struct {
	srv      *httpsSrv
	models   map[string]*hubModel // key "org/repo"
	mu       sync.Mutex
	attempts map[string][]string // resolve path → observed Range headers
	truncate map[string]int64    // resolve path → fail the first attempt after N bytes
}

func newMockHub(t *testing.T, ca *testCA) *mockHub {
	h := &mockHub{
		models:   map[string]*hubModel{},
		attempts: map[string][]string{},
		truncate: map[string]int64{},
	}
	mux := http.NewServeMux()
	mux.HandleFunc("/", h.handle)
	h.srv = newHTTPSSrv(t, ca, mux)
	return h
}

// addModel registers one repository. The commit is derived from the content
// (deterministic across runs, always 40 lowercase hex).
func (h *mockHub) addModel(org, repo string, files ...hubFile) *hubModel {
	h.mu.Lock()
	defer h.mu.Unlock()
	var acc []byte
	for _, f := range files {
		acc = append(acc, f.Content...)
	}
	m := &hubModel{commit: hexEncode(sha256Sum(acc))[:40], files: files}
	h.models[org+"/"+repo] = m
	return m
}

// setTruncate makes the first (Range-less) attempt for resolvePath fail
// after n bytes: the server declares the full Content-Length, writes n
// bytes and drops the connection, forcing the client to resume from its
// .partial file.
func (h *mockHub) setTruncate(resolvePath string, n int64) {
	h.mu.Lock()
	defer h.mu.Unlock()
	h.truncate[resolvePath] = n
}

// rangeAttempts returns the Range headers observed for one resolve path.
func (h *mockHub) rangeAttempts(resolvePath string) []string {
	h.mu.Lock()
	defer h.mu.Unlock()
	return append([]string{}, h.attempts[resolvePath]...)
}

func (h *mockHub) handle(w http.ResponseWriter, r *http.Request) {
	h.srv.hits.record(r.URL.Path)
	path := strings.TrimPrefix(r.URL.Path, "/")
	parts := strings.Split(path, "/")
	switch {
	case len(parts) >= 6 && parts[0] == "api" && parts[1] == "models" && parts[4] == "revision":
		h.handleRevision(w, r, parts[2], parts[3])
	case len(parts) >= 6 && parts[0] == "api" && parts[1] == "models" && parts[4] == "tree":
		h.handleTree(w, r, parts[2], parts[3])
	case len(parts) >= 5 && parts[2] == "resolve":
		h.handleResolve(w, r, parts[0], parts[1], parts[3], parts[4:])
	default:
		http.NotFound(w, r)
	}
}

func (h *mockHub) handleRevision(w http.ResponseWriter, r *http.Request, org, repo string) {
	h.mu.Lock()
	m, ok := h.models[org+"/"+repo]
	h.mu.Unlock()
	if !ok {
		http.NotFound(w, r)
		return
	}
	w.Header().Set("Content-Type", "application/json")
	_ = json.NewEncoder(w).Encode(map[string]string{"sha": m.commit})
}

func (h *mockHub) handleTree(w http.ResponseWriter, r *http.Request, org, repo string) {
	h.mu.Lock()
	m, ok := h.models[org+"/"+repo]
	h.mu.Unlock()
	if !ok {
		http.NotFound(w, r)
		return
	}
	type lfsBlock struct {
		OID  string `json:"oid"`
		Size int64  `json:"size"`
	}
	type entry struct {
		Type string    `json:"type"`
		OID  string    `json:"oid"`
		Size int64     `json:"size"`
		Path string    `json:"path"`
		LFS  *lfsBlock `json:"lfs"`
	}
	entries := make([]entry, 0, len(m.files))
	for _, f := range m.files {
		sum := sha256Sum(f.Content)
		entries = append(entries, entry{
			Type: "file",
			OID:  hexEncode(sum)[:40],
			Size: int64(len(f.Content)),
			Path: f.Path,
			LFS:  &lfsBlock{OID: hexEncode(sum), Size: int64(len(f.Content))},
		})
	}
	w.Header().Set("Content-Type", "application/json")
	_ = json.NewEncoder(w).Encode(entries)
}

func (h *mockHub) handleResolve(w http.ResponseWriter, r *http.Request, org, repo, commit string, rest []string) {
	filePath := strings.Join(rest, "/")
	h.mu.Lock()
	m, ok := h.models[org+"/"+repo]
	truncateAfter, truncating := h.truncate[filePath]
	if truncating {
		delete(h.truncate, filePath) // only the FIRST attempt truncates
	}
	h.mu.Unlock()
	if !ok {
		http.NotFound(w, r)
		return
	}
	var content []byte
	for _, f := range m.files {
		if f.Path == filePath {
			content = f.Content
			break
		}
	}
	if content == nil {
		http.NotFound(w, r)
		return
	}

	// Record the attempt (Range header or "" for a fresh full request).
	rng := r.Header.Get("Range")
	h.mu.Lock()
	h.attempts[filePath] = append(h.attempts[filePath], rng)
	h.mu.Unlock()

	if truncating && rng == "" {
		// Declare the full length, write a truncated prefix, drop the
		// connection: the client must resume from its .partial file.
		w.Header().Set("Content-Length", strconv.FormatInt(int64(len(content)), 10))
		w.WriteHeader(http.StatusOK)
		_, _ = w.Write(content[:truncateAfter])
		if f, ok := w.(http.Flusher); ok {
			f.Flush()
		}
		return
	}

	if rng != "" {
		start, ok := parseRangeStart(rng)
		if !ok || start >= int64(len(content)) {
			w.Header().Set("Content-Range", fmt.Sprintf("bytes */%d", len(content)))
			w.WriteHeader(http.StatusRequestedRangeNotSatisfiable)
			return
		}
		w.Header().Set("Content-Range", fmt.Sprintf("bytes %d-%d/%d", start, int64(len(content))-1, len(content)))
		w.Header().Set("Content-Length", strconv.Itoa(len(content)-int(start)))
		w.WriteHeader(http.StatusPartialContent)
		_, _ = w.Write(content[start:])
		return
	}
	w.Header().Set("Content-Length", strconv.Itoa(len(content)))
	w.WriteHeader(http.StatusOK)
	_, _ = w.Write(content)
}

func parseRangeStart(rng string) (int64, bool) {
	if !strings.HasPrefix(rng, "bytes=") {
		return 0, false
	}
	rest := strings.TrimPrefix(rng, "bytes=")
	end := strings.IndexByte(rest, '-')
	if end < 0 {
		return 0, false
	}
	start, err := strconv.ParseInt(rest[:end], 10, 64)
	if err != nil || start < 0 {
		return 0, false
	}
	return start, true
}

// ---------------------------------------------------------------------------
// Mock registry.
// ---------------------------------------------------------------------------

// mockRegistry is the in-test Minisign-signed registry mock (HTTPS).
type mockRegistry struct {
	srv      *httpsSrv
	key      *minisignKey
	mu       sync.Mutex
	rawIndex []byte
	rawSig   []byte
	archives map[string][]byte // served path → bytes
	tampered map[string][]byte // path → tamper transformation
}

func newMockRegistry(t *testing.T, ca *testCA) *mockRegistry {
	r := &mockRegistry{
		key:      newMinisignKey(t),
		archives: map[string][]byte{},
		tampered: map[string][]byte{},
	}
	mux := http.NewServeMux()
	mux.HandleFunc("/", r.handle)
	r.srv = newHTTPSSrv(t, ca, mux)
	return r
}

// publishSnapshot signs and serves one snapshot document.
func (r *mockRegistry) publishSnapshot(t *testing.T, snapshotNum int, artifacts []store.RegistryArtifact, revoked []string) {
	t.Helper()
	if revoked == nil {
		revoked = []string{}
	}
	doc := map[string]any{
		"schema":         1,
		"channel":        "stable",
		"snapshot":       snapshotNum,
		"published_at":   time.Now().UTC().Add(-time.Hour).Format(time.RFC3339),
		"expires":        time.Now().UTC().Add(24 * time.Hour).Format(time.RFC3339),
		"revoked_sha256": revoked,
		"artifacts":      artifacts,
	}
	raw, err := json.Marshal(doc)
	if err != nil {
		t.Fatalf("marshal snapshot: %v", err)
	}
	sig := r.key.sign(raw)
	r.mu.Lock()
	r.rawIndex = raw
	r.rawSig = sig
	r.mu.Unlock()
}

// setArchive registers the served bytes for one archive path.
func (r *mockRegistry) setArchive(path string, data []byte) {
	r.mu.Lock()
	defer r.mu.Unlock()
	r.archives[path] = data
}

// tamperArchive flips one byte of the served archive at path (the snapshot
// still declares the original digest: the download must fail verification).
func (r *mockRegistry) tamperArchive(path string) {
	r.mu.Lock()
	defer r.mu.Unlock()
	data := append([]byte{}, r.archives[path]...)
	if len(data) > 100 {
		data[len(data)/2] ^= 0xFF
	}
	r.archives[path] = data
}

// tamperSnapshot appends one byte to the served snapshot JSON (the detached
// signature still covers the ORIGINAL bytes: verification fails with the
// signature-invalid class before any parse).
func (r *mockRegistry) tamperSnapshot() {
	r.mu.Lock()
	defer r.mu.Unlock()
	r.rawIndex = append(append([]byte{}, r.rawIndex...), ' ')
}

func (r *mockRegistry) handle(w http.ResponseWriter, req *http.Request) {
	r.srv.hits.record(req.URL.Path)
	r.mu.Lock()
	rawIndex, rawSig := r.rawIndex, r.rawSig
	archives := make(map[string][]byte, len(r.archives))
	for k, v := range r.archives {
		archives[k] = v
	}
	r.mu.Unlock()
	switch req.URL.Path {
	case "/stable/snapshot.json":
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write(rawIndex)
	case "/stable/snapshot.json.minisig":
		w.Header().Set("Content-Type", "text/plain")
		_, _ = w.Write(rawSig)
	default:
		if data, ok := archives[req.URL.Path]; ok {
			w.Header().Set("Content-Type", "application/octet-stream")
			_, _ = w.Write(data)
			return
		}
		http.NotFound(w, req)
	}
}

// pubkeyFile writes the trusted public key file and returns its path.
func (r *mockRegistry) pubkeyFile(t *testing.T) string {
	t.Helper()
	p := filepath.Join(t.TempDir(), "registry.pub")
	if err := os.WriteFile(p, r.key.publicKeyFile(), 0o644); err != nil {
		t.Fatalf("write pubkey file: %v", err)
	}
	return p
}

// buildEngineArchive packs the engine binary into a tar.zst archive with a
// variant marker (so per-variant archives have distinct digests).
func buildEngineArchive(t *testing.T, engineBin []byte, variant string) []byte {
	t.Helper()
	var tarBuf bytes.Buffer
	tw := tar.NewWriter(&tarBuf)
	for _, entry := range []struct {
		name string
		body []byte
		mode int64
	}{
		{"llama-server", engineBin, 0o755},
		{"variant.txt", []byte(variant + "\n"), 0o644},
	} {
		hdr := &tar.Header{Name: entry.name, Mode: entry.mode, Typeflag: tar.TypeReg, Size: int64(len(entry.body))}
		if err := tw.WriteHeader(hdr); err != nil {
			t.Fatalf("tar WriteHeader: %v", err)
		}
		if _, err := tw.Write(entry.body); err != nil {
			t.Fatalf("tar Write: %v", err)
		}
	}
	if err := tw.Close(); err != nil {
		t.Fatalf("tar Close: %v", err)
	}
	var zBuf bytes.Buffer
	zw, err := zstd.NewWriter(&zBuf)
	if err != nil {
		t.Fatalf("zstd NewWriter: %v", err)
	}
	if _, err := zw.Write(tarBuf.Bytes()); err != nil {
		t.Fatalf("zstd Write: %v", err)
	}
	if err := zw.Close(); err != nil {
		t.Fatalf("zstd Close: %v", err)
	}
	return zBuf.Bytes()
}

// testHostArch returns the running test host's normalized architecture
// ("aarch64" on arm64, else "x86_64"), matching hwdetect's normalization so
// registry artifacts fit the live host probe on every CI runner.
func testHostArch() string {
	if runtime.GOARCH == "arm64" {
		return "aarch64"
	}
	return "x86_64"
}

// makeRegistryArtifact builds one schema-valid artifact record for the
// archive bytes and engine binary, served from the mock registry. The
// artifact targets the CURRENT test host (the resolver rejects artifacts
// whose os/arch differ from the host probe), so the scenarios pass on both
// linux/x86_64 and darwin/arm64 runners.
func makeRegistryArtifact(variant string, cpuFeatures []string, archiveBytes, engineBin []byte, archivePath string, regURL string) store.RegistryArtifact {
	if cpuFeatures == nil {
		// The strict snapshot schema requires the cpu_features key; an
		// empty array is valid (no ISA requirements).
		cpuFeatures = []string{}
	}
	return store.RegistryArtifact{
		Name:             "llama.cpp",
		Variant:          variant,
		UpstreamVersion:  "b13449",
		Commit:           "0123456789abcdef0123456789abcdef01234567",
		RecipeRevision:   1,
		Mode:             store.ModeBuild,
		Adapter:          "llama-server",
		AdapterVersion:   1,
		Executable:       "llama-server",
		OS:               runtime.GOOS,
		Arch:             testHostArch(),
		Backend:          "cpu",
		Linkage:          "fully-static",
		CPUFeatures:      cpuFeatures,
		Formats:          []string{"gguf"},
		Features:         []string{"chat", "completions"},
		ArchiveFormat:    "tar.zst",
		ExecutablePath:   "llama-server",
		SHA256:           hexEncode(sha256Sum(archiveBytes)),
		Size:             int64(len(archiveBytes)),
		ExecutableSHA256: hexEncode(sha256Sum(engineBin)),
		URLs:             []string{regURL + archivePath},
		Provenance: store.ArtifactProvenance{
			RecipeSHA256:    strings.Repeat("a", 64),
			FlakeLockSHA256: strings.Repeat("b", 64),
			SBOMSHA256:      strings.Repeat("c", 64),
		},
	}
}

// ---------------------------------------------------------------------------
// State seeding (through the frozen internal store packages).
// ---------------------------------------------------------------------------

// seedEngineInstall records an installed engine for binPath directly in
// engineInventory.json (the same layout the verified installer produces):
// ResolveExecutable re-verifies the on-disk digest, so serve/run select it
// without any registry.
func seedEngineInstall(t *testing.T, e *cliEnv, binPath string) store.EngineInstall {
	t.Helper()
	execDigest := hexEncode(sha256File(t, binPath))
	digest := hexEncode(sha256Sum([]byte("acceptance-engine-digest")))
	installDir, err := e.paths.EngineInstallDir("llama.cpp", "cpu-generic", "b13449-r1", digest)
	if err != nil {
		t.Fatalf("engine install dir: %v", err)
	}
	if err := os.MkdirAll(installDir, 0o755); err != nil {
		t.Fatalf("mkdir install dir: %v", err)
	}
	data, err := os.ReadFile(binPath)
	if err != nil {
		t.Fatalf("read engine binary: %v", err)
	}
	if err := os.WriteFile(filepath.Join(installDir, "llama-server"), data, 0o755); err != nil {
		t.Fatalf("write engine binary: %v", err)
	}
	install := store.EngineInstall{
		Digest:           digest,
		ExecutableSHA256: execDigest,
		Name:             "llama.cpp",
		Variant:          "cpu-generic",
		Version:          "b13449-r1",
		UpstreamVersion:  "b13449",
		Commit:           "0123456789abcdef0123456789abcdef01234567",
		RecipeRevision:   1,
		Adapter:          "llama-server",
		AdapterVersion:   1,
		Executable:       "llama-server",
		InstallDir:       installDir,
		Origin:           store.OriginRegistry,
		Linkage:          "fully-static",
		Backend:          "cpu",
		InstalledAt:      time.Now().UTC().Format(time.RFC3339),
	}
	mgr := store.NewManager(e.paths)
	err = mgr.EngineInventory().Update(context.Background(), func(doc *store.EngineInventoryDoc) error {
		doc.Installs[digest] = install
		if doc.Pointers == nil {
			doc.Pointers = map[string]store.EnginePointer{}
		}
		doc.Pointers["llama.cpp/cpu-generic"] = store.EnginePointer{
			ActiveDigest:        digest,
			LastKnownGoodDigest: digest,
		}
		return nil
	})
	if err != nil {
		t.Fatalf("seed engineInventory: %v", err)
	}
	return install
}

// seedHubModelSet publishes a hub-origin model set whose member points at a
// copy of ggufSrc, so catalog entries and hf: references resolve locally.
func seedHubModelSet(t *testing.T, e *cliEnv, org, repo, rev, quant, ggufSrc string) store.ModelSet {
	t.Helper()
	data, err := os.ReadFile(ggufSrc)
	if err != nil {
		t.Fatalf("read model fixture: %v", err)
	}
	baseRel := filepath.Join("models", org, repo, rev)
	baseAbs := filepath.Join(e.paths.DataHome(), baseRel)
	if err := os.MkdirAll(baseAbs, 0o755); err != nil {
		t.Fatalf("mkdir model base: %v", err)
	}
	basename := filepath.Base(ggufSrc)
	if err := os.WriteFile(filepath.Join(baseAbs, basename), data, 0o644); err != nil {
		t.Fatalf("write model copy: %v", err)
	}
	members := []store.FileMember{{
		Role:         "model",
		RelativePath: basename,
		Size:         int64(len(data)),
		SHA256:       hexEncode(sha256Sum(data)),
	}}
	setDigest, err := store.ComputeSetDigest(members)
	if err != nil {
		t.Fatalf("compute set digest: %v", err)
	}
	set := store.ModelSet{
		SetDigest: setDigest,
		Source:    "hf:" + org + "/" + repo,
		Org:       org,
		Repo:      repo,
		Revision:  rev,
		Quant:     quant,
		Format:    "gguf",
		Origin:    store.OriginHub,
		BaseDir:   baseRel,
		Members:   members,
		Metadata: store.GGUFMetadata{
			Architecture:  "llama",
			QuantType:     "F32",
			ContextLength: 512,
		},
		CreatedAt: time.Now().UTC().Format(time.RFC3339),
	}
	mgr := store.NewManager(e.paths)
	err = mgr.ModelInventory().Update(context.Background(), func(doc *store.ModelInventoryDoc) error {
		doc.Sets[set.SetDigest] = set
		return nil
	})
	if err != nil {
		t.Fatalf("seed modelInventory: %v", err)
	}
	return set
}

// seedCorruptModelSet publishes a model set whose member file has a corrupt
// GGUF header. The inventory is written directly (Import would reject the
// corrupt header); ResolveMembers only stats non-symlink members, so the
// corrupt file reaches the engine exactly as the scenario requires.
func seedCorruptModelSet(t *testing.T, e *cliEnv, org, repo, rev string) store.ModelSet {
	t.Helper()
	data := []byte("XXXX not a gguf at all — corrupt acceptance fixture payload")
	baseRel := filepath.Join("models", org, repo, rev)
	baseAbs := filepath.Join(e.paths.DataHome(), baseRel)
	if err := os.MkdirAll(baseAbs, 0o755); err != nil {
		t.Fatalf("mkdir model base: %v", err)
	}
	basename := "corrupt.gguf"
	if err := os.WriteFile(filepath.Join(baseAbs, basename), data, 0o644); err != nil {
		t.Fatalf("write corrupt model: %v", err)
	}
	members := []store.FileMember{{
		Role:         "model",
		RelativePath: basename,
		Size:         int64(len(data)),
		SHA256:       hexEncode(sha256Sum(data)),
	}}
	setDigest, err := store.ComputeSetDigest(members)
	if err != nil {
		t.Fatalf("compute set digest: %v", err)
	}
	set := store.ModelSet{
		SetDigest: setDigest,
		Source:    "hf:" + org + "/" + repo,
		Org:       org,
		Repo:      repo,
		Revision:  rev,
		Format:    "gguf",
		Origin:    store.OriginHub,
		BaseDir:   baseRel,
		Members:   members,
		CreatedAt: time.Now().UTC().Format(time.RFC3339),
	}
	mgr := store.NewManager(e.paths)
	err = mgr.ModelInventory().Update(context.Background(), func(doc *store.ModelInventoryDoc) error {
		doc.Sets[set.SetDigest] = set
		return nil
	})
	if err != nil {
		t.Fatalf("seed corrupt modelInventory: %v", err)
	}
	return set
}

// addCatalogEntry registers one downloadable-model catalog entry.
func addCatalogEntry(t *testing.T, e *cliEnv, id, hfRef, quant string) {
	t.Helper()
	mgr := store.NewManager(e.paths)
	err := mgr.DownloadableModels().Update(context.Background(), func(d *store.DownloadableModelsDoc) error {
		d.Models[id] = store.DownloadableModel{
			ID:            id,
			HFRef:         hfRef,
			Quant:         quant,
			Revision:      "",
			EnginePolicy:  "auto",
			Capabilities:  []string{"chat", "completions"},
			RouterExposed: true,
			UpdatedAt:     time.Now().UTC().Format(time.RFC3339),
		}
		return nil
	})
	if err != nil {
		t.Fatalf("catalog add %s: %v", id, err)
	}
}

// ---------------------------------------------------------------------------
// Hashing helpers.
// ---------------------------------------------------------------------------

func sha256Sum(data []byte) []byte {
	sum := sha256.Sum256(data)
	return sum[:]
}

func sha256File(t *testing.T, path string) []byte {
	t.Helper()
	f, err := os.Open(path)
	if err != nil {
		t.Fatalf("open %s: %v", path, err)
	}
	defer func() { _ = f.Close() }()
	h := sha256.New()
	if _, err := io.Copy(h, f); err != nil {
		t.Fatalf("hash %s: %v", path, err)
	}
	return h.Sum(nil)
}

func hexEncode(b []byte) string {
	const digits = "0123456789abcdef"
	out := make([]byte, len(b)*2)
	for i, v := range b {
		out[2*i] = digits[v>>4]
		out[2*i+1] = digits[v&0x0f]
	}
	return string(out)
}

// ---------------------------------------------------------------------------
// Scenario wiring.
// ---------------------------------------------------------------------------

// scenarioEnv bundles the full mock infrastructure for one scenario: the
// isolated CLI env, the test CA, the mock Hub and the signed mock registry.
type scenarioEnv struct {
	env *cliEnv
	ca  *testCA
	hub *mockHub
	reg *mockRegistry
}

// newScenarioEnv builds one fully wired scenario environment.
func newScenarioEnv(t *testing.T) *scenarioEnv {
	t.Helper()
	root := t.TempDir()
	ca := newTestCA(t)
	e := newCLIEnv(t, root)
	e.setCA(ca.caFile(t))
	hub := newMockHub(t, ca)
	reg := newMockRegistry(t, ca)
	e.hubURL = hub.srv.url
	e.regURL = reg.srv.url
	e.pubkeyF = reg.pubkeyFile(t)
	e.writeConfig(t)
	return &scenarioEnv{env: e, ca: ca, hub: hub, reg: reg}
}

// engineBinary returns the engine under test: the real Phase-0 llama-server
// when present, otherwise the hermetic fakellama helper.
func engineBinary() string {
	if p := findRealLlamaServer(); p != "" {
		return p
	}
	return fakellamaBin
}

// waitForEndpoint polls a running `llmmgr run` process for its endpoint line
// and returns the engine base URL.
func waitForEndpoint(t *testing.T, e *cliEnv, p *cliProc, timeout time.Duration) string {
	t.Helper()
	tail := e.waitFor(t, p, "endpoint:", timeout)
	rest := strings.TrimSpace(strings.TrimPrefix(tail, "endpoint:"))
	if i := strings.IndexAny(rest, " \n"); i >= 0 {
		rest = rest[:i]
	}
	if !strings.HasPrefix(rest, "http://") {
		t.Fatalf("run did not print an http endpoint; got %q", rest)
	}
	return rest
}

// waitForServeURL polls a running `llmmgr serve` process for its listening
// address and returns the router base URL.
func waitForServeURL(t *testing.T, e *cliEnv, p *cliProc, timeout time.Duration) string {
	t.Helper()
	tail := e.waitFor(t, p, "on http://", timeout)
	rest := strings.TrimSpace(strings.TrimPrefix(tail, "on http://"))
	if i := strings.IndexAny(rest, " \n"); i >= 0 {
		rest = rest[:i]
	}
	if rest == "" {
		t.Fatalf("serve did not print a listening address; got %q", rest)
	}
	return "http://" + rest
}

// waitURLHealthy polls a URL until it answers 200.
func waitURLHealthy(t *testing.T, client *http.Client, url string, timeout time.Duration) error {
	t.Helper()
	deadline := time.Now().Add(timeout)
	var lastErr error
	for time.Now().Before(deadline) {
		resp, err := client.Get(url)
		if err == nil {
			_ = resp.Body.Close()
			if resp.StatusCode == http.StatusOK {
				return nil
			}
			lastErr = fmt.Errorf("status %d", resp.StatusCode)
		} else {
			lastErr = err
		}
		time.Sleep(100 * time.Millisecond)
	}
	return lastErr
}

// driveCompletion drives a non-streaming chat completion against an engine
// or router endpoint and asserts a well-formed 200.
func driveCompletion(t *testing.T, client *http.Client, baseURL, modelID string) {
	t.Helper()
	payload := fmt.Sprintf(
		`{"model":%q,"messages":[{"role":"user","content":"Once upon a time"}],"max_tokens":8,"stream":false}`,
		modelID)
	resp, err := client.Post(baseURL+"/v1/chat/completions", "application/json", strings.NewReader(payload))
	if err != nil {
		t.Fatalf("POST %s/v1/chat/completions: %v", baseURL, err)
	}
	defer func() { _ = resp.Body.Close() }()
	body, _ := io.ReadAll(io.LimitReader(resp.Body, 1<<20))
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("completion = %d, want 200: %s", resp.StatusCode, tailString(string(body), 600))
	}
	var chat struct {
		Choices []struct {
			Message struct {
				Content string `json:"content"`
			} `json:"message"`
		} `json:"choices"`
	}
	if err := json.Unmarshal(body, &chat); err != nil {
		t.Fatalf("parse completion: %v\nbody: %s", err, tailString(string(body), 600))
	}
	if len(chat.Choices) == 0 {
		t.Fatalf("completion returned no choices: %s", tailString(string(body), 600))
	}
}

// engineModelID returns the first model ID the engine serves on /v1/models.
func engineModelID(t *testing.T, client *http.Client, endpoint string) string {
	t.Helper()
	resp, err := client.Get(endpoint + "/v1/models")
	if err != nil {
		t.Fatalf("GET engine /v1/models: %v", err)
	}
	defer func() { _ = resp.Body.Close() }()
	body, _ := io.ReadAll(io.LimitReader(resp.Body, 1<<20))
	var models struct {
		Data []struct {
			ID string `json:"id"`
		} `json:"data"`
	}
	if err := json.Unmarshal(body, &models); err != nil {
		t.Fatalf("parse engine /v1/models: %v\nbody: %s", err, tailString(string(body), 400))
	}
	if len(models.Data) == 0 || models.Data[0].ID == "" {
		t.Fatalf("engine /v1/models lists no models: %s", tailString(string(body), 400))
	}
	return models.Data[0].ID
}

// tailString returns the last max bytes of s with a truncation marker.
func tailString(s string, max int) string {
	if len(s) <= max {
		return s
	}
	return "...[truncated]\n" + s[len(s)-max:]
}

// readStateFile reads one JSON state document from the state directory.
func readStateFile(t *testing.T, e *cliEnv, name string) []byte {
	t.Helper()
	data, err := os.ReadFile(filepath.Join(e.paths.StateHome(), name))
	if err != nil {
		t.Fatalf("read state file %s: %v", name, err)
	}
	return data
}

// listSets parses `llmmgr list --json` output.
func listSets(t *testing.T, e *cliEnv) []store.ModelSet {
	t.Helper()
	res := e.runCLI(t, 30*time.Second, "list", "--json")
	if res.code != 0 {
		t.Fatalf("list --json = %d\nstderr: %s", res.code, res.stderr)
	}
	var sets []store.ModelSet
	if err := json.Unmarshal([]byte(res.stdout), &sets); err != nil {
		t.Fatalf("parse list --json: %v\noutput: %s", err, res.stdout)
	}
	return sets
}

// readCommittedMember reads the on-disk bytes of a set's first member.
func readCommittedMember(t *testing.T, e *cliEnv, set store.ModelSet) []byte {
	t.Helper()
	if len(set.Members) == 0 {
		t.Fatalf("set %s has no members", set.SetDigest)
	}
	path := filepath.Join(e.paths.DataHome(), set.BaseDir, set.Members[0].RelativePath)
	data, err := os.ReadFile(path)
	if err != nil {
		t.Fatalf("read committed member %s: %v", path, err)
	}
	return data
}
