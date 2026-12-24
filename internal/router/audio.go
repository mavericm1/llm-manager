package router

import (
	"bytes"
	"encoding/json"
	"io"
	"mime"
	"mime/multipart"
	"net/http"
	"strings"
	"unicode"
	"unicode/utf8"
)

func safeAudioName(name string) bool {
	return name != "" && len(name) <= 255 && name != "." && name != ".." && !strings.ContainsAny(name, "/\\:") && strings.IndexFunc(name, unicode.IsControl) == -1
}

func validateSpeech(r *http.Request, body []byte) error {
	if !jsonRequest(r) {
		return errInvalidFields
	}
	fields, err := requestFields(body)
	if err != nil {
		return err
	}
	for name, raw := range fields {
		var v string
		if json.Unmarshal(raw, &v) != nil || v == "" {
			return errInvalidFields
		}
		switch name {
		case "input", "model":
		case "voice":
			if !safeAudioName(v) {
				return errInvalidFields
			}
		case "response_format":
			if v != "wav" && v != "pcm" {
				return errInvalidFields
			}
		case "stream_format":
			if v != "audio" {
				return errInvalidFields
			}
		default:
			return errInvalidFields
		}
	}
	if fields["input"] == nil || fields["voice"] == nil {
		return errInvalidFields
	}
	return nil
}

// Parse the complete envelope before admission. Never write uploads to disk
// or treat a supplied filename as a path. Forward the original bytes.
func transcriptionModel(r *http.Request, body []byte) (string, error) {
	t, p, err := mime.ParseMediaType(r.Header.Get("Content-Type"))
	if err != nil || t != "multipart/form-data" || p["boundary"] == "" || len(r.Header.Values("Content-Type")) != 1 || len(r.Header.Values("Content-Encoding")) != 0 || r.URL.RawQuery != "" {
		return "", ErrModelMissing
	}
	boundary := []byte("--" + p["boundary"])
	// Keep both multipart parsers on the same envelope. No preamble, second
	// envelope after a closing boundary, or alternate disposition encoding.
	if len(p["boundary"]) > 70 || !bytes.HasPrefix(body, append(boundary, '\r', '\n')) {
		return "", ErrModelMissing
	}
	end := bytes.TrimSuffix(body, []byte("\r\n"))
	closeLine := []byte("\r\n--" + p["boundary"] + "--")
	if !bytes.HasSuffix(end, closeLine) || bytes.Count(end, closeLine) != 1 {
		return "", ErrModelMissing
	}
	reader := multipart.NewReader(bytes.NewReader(body), p["boundary"])
	seen := map[string]bool{}
	var id string
	for {
		part, err := reader.NextRawPart()
		if err == io.EOF {
			break
		}
		if err != nil {
			return "", ErrModelMissing
		}
		disposition := part.Header.Get("Content-Disposition")
		kind, params, err := mime.ParseMediaType(disposition)
		if err != nil || kind != "form-data" || strings.Contains(disposition, "*") || len(part.Header.Values("Content-Encoding")) != 0 {
			return "", ErrModelMissing
		}
		name := params["name"]
		if seen[name] || len(part.Header.Values("Content-Disposition")) != 1 || len(part.Header.Values("Content-Transfer-Encoding")) != 0 {
			return "", ErrModelMissing
		}
		seen[name] = true
		if name == "file" {
			if len(params) != 2 || !safeAudioName(params["filename"]) {
				return "", ErrModelMissing
			}
			if n, err := io.Copy(io.Discard, part); err != nil || n == 0 {
				return "", ErrModelMissing
			}
			continue
		}
		if len(params) != 1 {
			return "", ErrModelMissing
		}
		data, err := io.ReadAll(io.LimitReader(part, maxMultipartModelValueBytes+1))
		if err != nil || len(data) == 0 || len(data) > maxMultipartModelValueBytes || !utf8.Valid(data) {
			return "", ErrModelMissing
		}
		v := string(data)
		switch name {
		case "model":
			id = v
		case "language", "prompt":
		case "response_format":
			if v != "json" {
				return "", ErrModelMissing
			}
		case "stream":
			if v != "true" && v != "false" {
				return "", ErrModelMissing
			}
		default:
			return "", ErrModelMissing
		}
	}
	if !seen["file"] || id == "" {
		return "", ErrModelMissing
	}
	return id, nil
}
