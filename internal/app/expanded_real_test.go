package app

import (
	"bytes"
	"context"
	"crypto/rand"
	"crypto/sha256"
	"encoding/binary"
	"encoding/hex"
	"encoding/json"
	"io"
	"mime/multipart"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/mavericm1/llm-manager/internal/config"
	"github.com/mavericm1/llm-manager/internal/engines/adapters"
	"github.com/mavericm1/llm-manager/internal/engines/adapters/llama"
	"github.com/mavericm1/llm-manager/internal/engines/supervisor"
	"github.com/mavericm1/llm-manager/internal/gguf"
	"github.com/mavericm1/llm-manager/internal/router"
	"github.com/mavericm1/llm-manager/internal/store"
)

// Optional local CPU fixtures, never fetched by tests. See docs/evidence.
func TestExpandedReal(t *testing.T) {
	for _, mode := range []string{"rank", "audio", "fim"} {
		t.Run(mode, func(t *testing.T) {
			model := os.Getenv("LLMMGR_TEST_" + strings.ToUpper(mode) + "_GGUF")
			if model == "" {
				t.Skip("optional GGUF fixture unavailable")
			}
			bin, err := filepath.Abs("../../build/out/llama.cpp/cpu-avx2/b13449-r1/llama-server")
			if err != nil {
				t.Fatal(err)
			}
			info, err := gguf.ParseFile(model)
			if err != nil {
				t.Fatal(err)
			}
			a := llama.NewAdapter(nil)
			w := adapters.Workload{ID: mode, PublicModelID: mode,
				ModelSet: store.ModelSet{Format: "gguf", Origin: store.OriginImportCopy, BaseDir: filepath.Dir(model), Metadata: store.GGUFMetadata{Architecture: info.Architecture}},
				Engine:   adapters.EngineRef{ExecutablePath: bin, Name: "llama.cpp", Version: "b13449-r1", Backend: "cpu", Variant: "cpu-avx2", Adapter: a.Name(), AdapterVersion: 1, Linkage: adapters.LinkageFullyStatic, Origin: adapters.OriginLocalBuild, Digest: strings.Repeat("b", 64)},
				Options:  adapters.RuntimeOptions{Threads: 2, ParallelSlots: 1, ContextSize: 1024, BatchSize: 512}}
			add := func(role, path string) {
				f, err := os.Open(path)
				if err != nil {
					t.Fatal(err)
				}
				defer func() { _ = f.Close() }()
				h := sha256.New()
				n, err := io.Copy(h, f)
				if err != nil {
					t.Fatal(err)
				}
				w.Members = append(w.Members, adapters.ResolvedMember{Role: role, RelativePath: filepath.Base(path), AbsPath: path, Size: n, SHA256: hex.EncodeToString(h.Sum(nil))})
			}
			add(adapters.RoleWeights, model)
			w.ModelSet.SetDigest = w.Members[0].SHA256
			timeout := 45 * time.Second
			switch mode {
			case "rank":
				w.Options.ExtraArgs = []string{"--reranking"}
			case "audio":
				add(adapters.RoleMMProj, os.Getenv("LLMMGR_TEST_AUDIO_PROJECTOR"))
			case "fim":
				timeout = 5 * time.Minute // large code models, cold CPU loads
			}
			e := router.CatalogEntry{PublicID: mode, Workload: w, Adapter: a, Provisioned: true, Capabilities: a.Capabilities(w.Engine), NativeAPIs: nativeAPIs(a, w)}
			resolveAdditionalAPIs(&e, gguf.ParseFile)
			t.Log(e.InferenceEndpoints(), e.Operations())
			alias := e
			alias.PublicID, alias.Workload.PublicModelID = "alternate", "alternate"
			catalog, err := router.NewCatalog(e, alias)
			if err != nil {
				t.Fatal(err)
			}
			registry := adapters.NewRegistry()
			if err := registry.Register(a); err != nil {
				t.Fatal(err)
			}
			sup, err := supervisor.NewSupervisor(supervisor.Config{Paths: config.PathsFromRoot(t.TempDir()), Registry: registry, StartupTimeout: timeout})
			if err != nil {
				t.Fatal(err)
			}
			rt, err := router.NewRouter(router.Config{Host: "127.0.0.1", LoadTimeout: timeout}, catalog, sup)
			if err != nil {
				t.Fatal(err)
			}
			defer func() {
				ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
				defer cancel()
				if err := rt.Close(ctx); err != nil {
					t.Error(err)
				}
			}()
			srv := httptest.NewServer(rt.Handler())
			defer srv.Close()
			client := &http.Client{Timeout: timeout}
			post := func(path, media string, body io.Reader, marker string) []byte {
				t.Helper()
				resp, err := client.Post(srv.URL+path, media, body)
				if err != nil {
					t.Fatal(err)
				}
				defer func() { _ = resp.Body.Close() }()
				data, err := io.ReadAll(io.LimitReader(resp.Body, 8<<20))
				if err != nil || resp.StatusCode != 200 || !bytes.Contains(data, []byte(marker)) {
					t.Errorf("%s status %d err %v body %.300q", path, resp.StatusCode, err, data)
				}
				return data
			}
			switch mode {
			case "fim":
				post("/completion", "application/json", strings.NewReader(`{"model":"fim","prompt":"Once upon a time","n_predict":4}`), `"model":"fim"`)
				post("/infill?autoload=false", "application/json", strings.NewReader(`{"model":"fim","input_prefix":"def double(x):\n    return","input_suffix":"\n","n_predict":4}`), `"stop":true`)
				post("/infill", "application/json", strings.NewReader(`{"model":"fim","input_prefix":"def double(x):\n    return","input_suffix":"\n","n_predict":4,"stream":true}`), `data: {`)
			case "rank":
				for _, path := range []string{"/v1/rerank", "/rerank", "/reranking", "/v1/reranking"} {
					post(path, "application/json", strings.NewReader(`{"model":"rank","query":"What is the capital of France?","documents":["Trains are fast.","Paris is the capital of France.","Berlin is the capital of Germany."],"top_n":1,"return_documents":true}`), `"text":"Paris is the capital of France."`)
				}
				// The pinned response formatter echoes the request's model even if
				// another catalog ID started the resident.
				post("/v1/rerank", "application/json", strings.NewReader(`{"model":"alternate","query":"France","documents":["Paris","London"]}`), `"model":"alternate"`)
			case "audio":
				var form bytes.Buffer
				mw := multipart.NewWriter(&form)
				_ = mw.WriteField("model", mode)
				part, err := mw.CreateFormFile("file", "silence.wav")
				if err != nil {
					t.Fatal(err)
				}
				// One second of silent PCM, mono 16 kHz.
				_, _ = io.WriteString(part, "RIFF\x24\x7d\x00\x00WAVEfmt \x10\x00\x00\x00\x01\x00\x01\x00\x80\x3e\x00\x00\x00\x7d\x00\x00\x02\x00\x10\x00data\x00\x7d\x00\x00")
				_, _ = part.Write(make([]byte, 32000))
				_ = mw.Close()
				post("/v1/audio/transcriptions", mw.FormDataContentType(), &form, `"text"`)
				// The pinned llama-server emits a 44-byte PCM header. A saved
				// file must have final sizes, unlike a live audio stream.
				wav := post("/v1/audio/speech", "application/json", strings.NewReader(`{"model":"audio","input":"Test.","voice":"female","response_format":"wav"}`), "RIFF")
				if len(wav) <= 44 || string(wav[:4]) != "RIFF" || string(wav[8:12]) != "WAVE" || string(wav[36:40]) != "data" ||
					int(binary.LittleEndian.Uint32(wav[4:8])) != len(wav)-8 || int(binary.LittleEndian.Uint32(wav[40:44])) != len(wav)-44 {
					t.Errorf("speech response has an invalid WAV header or length (%d bytes)", len(wav))
				}
				ctx, cancel := context.WithTimeout(t.Context(), 10*time.Second)
				defer cancel()
				req, _ := http.NewRequestWithContext(ctx, "GET", srv.URL+"/v1/realtime?model=audio", nil)
				req.Header.Set("Connection", "Upgrade")
				req.Header.Set("Upgrade", "websocket")
				req.Header.Set("Sec-WebSocket-Version", "13")
				req.Header.Set("Sec-WebSocket-Key", "dGhlIHNhbXBsZSBub25jZQ==")
				resp, err := srv.Client().Do(req)
				if err != nil {
					t.Fatal(err)
				}
				defer func() { _ = resp.Body.Close() }()
				if resp.StatusCode != 101 {
					t.Fatalf("realtime upgrade: %d", resp.StatusCode)
				}
				socket := resp.Body.(io.ReadWriter)
				verifyEvent(t, socket, "session.created")
				// Send a short masked text frame and verify a complete reply, including
				// when the header and payload arrive in separate TCP reads.
				update := []byte(`{"type":"session.update","session":{"type":"realtime","output_modalities":["text"]}}`)
				var mask [4]byte
				_, _ = rand.Read(mask[:])
				for i := range update {
					update[i] ^= mask[i%4]
				}
				frame := append([]byte{0x81, 0x80 | byte(len(update))}, mask[:]...)
				if _, err := socket.Write(append(frame, update...)); err != nil {
					t.Fatal(err)
				}
				verifyEvent(t, socket, "session.updated")
			}
			if rt.MetricsSnapshot().ColdLoadsTotal != 1 {
				t.Error("expected one engine load")
			}
		})
	}
}

// The fixture sends unfragmented, unmasked JSON with a short or 16-bit length.
func verifyEvent(t *testing.T, r io.Reader, want string) {
	t.Helper()
	var header [2]byte
	if _, err := io.ReadFull(r, header[:]); err != nil || header[0] != 0x81 || header[1] > 126 {
		t.Fatalf("unexpected frame %v: %v", header, err)
	}
	n := uint16(header[1])
	if n == 126 {
		if err := binary.Read(r, binary.BigEndian, &n); err != nil {
			t.Fatal(err)
		}
	}
	data := make([]byte, n)
	if _, err := io.ReadFull(r, data); err != nil {
		t.Fatal(err)
	}
	var event struct{ Type string }
	if json.Unmarshal(data, &event) != nil || event.Type != want {
		t.Fatalf("expected %s, got %.300q", want, data)
	}
}
