package router

import (
	"io"
	"net/http"
	"net/http/httptest"
	"slices"
	"strings"
	"testing"

	"github.com/mavericm1/llm-manager/internal/engines/adapters/fake"
)

const sdTestPNG = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII="

func TestSDNativeRequest(t *testing.T) {
	const base = `{"model":"image/sd","prompt":"snow"`
	const edit = base + `,"init_images":["` + sdTestPNG + `"]`
	for _, tc := range []struct {
		name, body  string
		edit, valid bool
	}{
		{"simple", base + `}`, false, true},
		{"controls", base + `,"negative_prompt":"cloud","width":512,"height":720,"steps":20,"cfg_scale":6.75,"batch_size":1,"seed":-1,"clip_skip":1,"sampler_name":"Euler"}`, false, true},
		{"edit", edit + `,"denoising_strength":0.2}`, true, true},
		{"data URL", strings.Replace(edit, sdTestPNG, "data:image/png;base64,"+sdTestPNG, 1) + `}`, true, true},
		{"incorrect MIME", strings.Replace(edit, sdTestPNG, "data:image/jpeg;base64,"+sdTestPNG, 1) + `}`, true, false},
		{"missing initial image", base + `}`, true, false},
		{"wrong operation", edit + `}`, false, false},
		{"multiple images silently ignored", base + `,"init_images":["` + sdTestPNG + `","` + sdTestPNG + `"]}`, true, false},
		{"external file", base + `,"init_images":["file:///etc/passwd"]}`, true, false},
		{"URL", base + `,"init_images":["https://localhost/image"]}`, true, false},
		{"bad base64", base + `,"init_images":["` + sdTestPNG + `!"]}`, true, false},
		{"non-image", base + `,"init_images":["ZGF0YQ=="]}`, true, false},
		{"missing model", `{"prompt":"snow"}`, false, false},
		{"duplicate selector", base + `,"mo\u0064el":"other"}`, false, false},
		{"wrong case", `{"model":"a","Prompt":"snow"}`, false, false},
		{"duplicate prompt", base + `,"prompt":"second"}`, false, false},
		{"empty prompt", `{"model":"a","prompt":""}`, false, false},
		{"embedded arguments", `{"model":"a","prompt":"\u003csd_cpp_extra_args\u003e{}\u003c/sd_cpp_extra_args>"}`, false, false},
		{"scripts", base + `,"alwayson_scripts":{}}`, false, false},
		{"checkpoint", base + `,"override_settings":{"sd_model_checkpoint":"other"}}`, false, false},
		{"lora", base + `,"lora":[{"path":"file"}]}`, false, false},
		{"trailing input", base + `}{}`, false, false},
		{"bad number", base + `,"steps":1.5}`, false, false},
		{"unbounded", base + `,"width":65536}`, false, false},
		{"invalid type", base + `,"height":null}`, false, false},
		{"invalid strength", edit + `,"denoising_strength":2}`, true, false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			r := httptest.NewRequest("POST", "/", nil)
			r.Header.Set("Content-Type", "application/json; charset=utf-8")
			err := validateSDRequest(r, []byte(tc.body), tc.edit)
			if (err == nil) != tc.valid {
				t.Fatalf("valid=%v, err=%v", tc.valid, err)
			}
		})
	}
	for _, url := range []string{"/", "/?model=other"} {
		r := httptest.NewRequest("POST", url, nil)
		if url != "/" {
			r.Header.Set("Content-Type", "application/json")
		}
		if validateSDRequest(r, []byte(base+`}`), false) == nil {
			t.Errorf("accepted %s", url)
		}
	}
}

func TestSDNativeRouting(t *testing.T) {
	const txtPath, editPath = "/sdapi/v1/txt2img", "/sdapi/v1/img2img"
	const base = `{"model":"sd","prompt":"winter"`
	const response = `{"images":["` + sdTestPNG + `"],"parameters":{"model":"sd","prompt":"winter"},"info":"{}"}`
	requests := map[string]string{
		txtPath:  base + `}`,
		editPath: base + `,"init_images":["` + sdTestPNG + `"]}`,
	}
	upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		data, err := io.ReadAll(r.Body)
		if err != nil || r.Method != "POST" || requests[r.URL.Path] != string(data) || r.Header.Get("Authorization") != "" {
			t.Error("changed SD request or leaked credentials")
		}
		w.Header().Set("Content-Type", "application/json")
		_, _ = io.WriteString(w, strings.Replace(response, `"info":"{}"`, `"info":"{\"generation_info\":[\"/private/model\"]}"`, 1))
	}))
	defer upstream.Close()
	loader, _ := newRecordingLoader(t, fake.LoaderConfig{})
	entry := nativeEntry(t, "sd", Txt2Img|Img2Img)
	_, srv := testRouter(t, Config{APIKey: "local"}, nativeLoader{loader, upstream.URL}, entry, nativeEntry(t, "other", Responses))
	auth := http.Header{"Authorization": {"Bearer local"}}
	for path, body := range requests {
		if !slices.Contains(entry.InferenceEndpoints(), path) {
			t.Errorf("missing discovery for %s", path)
		}
		if status, _ := nativePost(t, srv, path, body, nil); status != 401 {
			t.Errorf("unauthenticated %s: %d", path, status)
		}
		for _, bad := range []string{strings.Replace(body, "winter", "<sd_cpp_extra_args>{}</sd_cpp_extra_args>", 1), strings.Replace(body, `"sd"`, `"other"`, 1)} {
			if status, _ := nativePost(t, srv, path, bad, auth); status != 400 {
				t.Errorf("invalid request %s: %d", path, status)
			}
		}
	}
	if loader.startCount() != 0 {
		t.Fatal("invalid requests started a model")
	}
	for path, body := range requests {
		if status, got := nativePost(t, srv, path, body, auth); status != 200 || got != response {
			t.Errorf("SD response %s: %d %s", path, status, got)
		}
	}
	if loader.startCount() != 1 {
		t.Error("expected one resident image model")
	}
}
