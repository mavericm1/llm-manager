package router

import (
	"bytes"
	"encoding/base64"
	"encoding/json"
	"image"
	_ "image/jpeg"
	_ "image/png"
	"io"
	"net/http"
	"strings"
)

// sd-server echoes the original request as parameters. Only admit fields
// with synchronous, single-model semantics. In particular the upstream
// parser accepts extra JSON controls inside prompt and paths inside lora.
func validateSDRequest(r *http.Request, body []byte, img2img bool) error {
	if !jsonRequest(r) {
		return errInvalidFields
	}
	fields, err := requestFields(body)
	if err != nil || fields["model"] == nil || fields["prompt"] == nil || (fields["init_images"] != nil) != img2img {
		return errInvalidFields
	}
	for name, raw := range fields {
		if bytes.Equal(raw, []byte("null")) {
			return errInvalidFields
		}
		switch name {
		case "model", "prompt", "negative_prompt", "sampler_name", "scheduler":
			var text string
			if len(raw) > 64<<10 || json.Unmarshal(raw, &text) != nil ||
				(name != "negative_prompt" && strings.TrimSpace(text) == "") || strings.Contains(text, "<sd_cpp_extra_args>") {
				return errInvalidFields
			}
		case "steps", "width", "height", "clip_skip", "batch_size", "seed":
			var n int64
			if json.Unmarshal(raw, &n) != nil {
				return errInvalidFields
			}
			switch name {
			case "seed":
				if n < -1 {
					return errInvalidFields
				}
			case "width", "height":
				if n < 1 || n > 4096 {
					return errInvalidFields
				}
			case "batch_size":
				if n < 1 || n > 4 {
					return errInvalidFields
				}
			default:
				if n < 1 || n > 200 {
					return errInvalidFields
				}
			}
		case "cfg_scale", "denoising_strength":
			var n float64
			if json.Unmarshal(raw, &n) != nil || n < 0 || n > 100 || (name == "denoising_strength" && (!img2img || n > 1)) {
				return errInvalidFields
			}
		case "init_images":
			// The engine only reads the first image. Do not silently discard others.
			if !sdInitialImage(raw) {
				return errInvalidFields
			}
		default:
			return errInvalidFields
		}
	}
	return nil
}

// The full object has already passed JSON validation. Inspect a singleton
// array of literal base64 without decoding the image into a second buffer.
func sdInitialImage(raw []byte) bool {
	if len(raw) < 4 || raw[0] != '[' {
		return false
	}
	quoted := bytes.TrimSpace(raw[1 : len(raw)-1])
	if len(quoted) < 2 || quoted[0] != '"' || quoted[len(quoted)-1] != '"' {
		return false
	}
	data := quoted[1 : len(quoted)-1]
	var expected string
	if bytes.HasPrefix(data, []byte("data:")) {
		header, payload, _ := bytes.Cut(data, []byte(","))
		switch string(header) {
		case "data:image/png;base64":
			expected = "png"
		case "data:image/jpeg;base64":
			expected = "jpeg"
		default:
			return false
		}
		data = payload
	}
	if bytes.Contains(data, []byte(`\/`)) {
		data = bytes.ReplaceAll(data, []byte(`\/`), []byte("/"))
	}
	if len(data)%4 != 0 || bytes.ContainsAny(data, "\"\\,") {
		return false
	}
	decoded := base64.NewDecoder(base64.StdEncoding.Strict(), bytes.NewReader(data))
	cfg, format, err := image.DecodeConfig(decoded)
	if err != nil || (format != "png" && format != "jpeg") || (expected != "" && format != expected) ||
		cfg.Width < 1 || cfg.Width > 4096 || cfg.Height < 1 || cfg.Height > 4096 {
		return false
	}
	_, err = io.Copy(io.Discard, decoded)
	return err == nil
}
