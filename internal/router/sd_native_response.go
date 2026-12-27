package router

import (
	"bytes"
	"encoding/base64"
	"encoding/binary"
	"encoding/json"
	"io"
	"net/http"
	"strconv"
)

// Enforce the batch limit while decoding, even on a malformed response
// containing millions of empty image strings.
type sdImages []string

func (images *sdImages) UnmarshalJSON(data []byte) error {
	d := json.NewDecoder(bytes.NewReader(data))
	if token, err := d.Token(); err != nil || token != json.Delim('[') {
		return errInvalidFields
	}
	for d.More() {
		var image string
		if len(*images) >= 4 || d.Decode(&image) != nil || image == "" {
			return errInvalidFields
		}
		*images = append(*images, image)
	}
	return nil
}

// sd-server includes the executed DGL program (with local file paths) both
// in its JSON info field and in PNG text chunks. These two synchronous
// WebUI routes return a bounded JSON document, never SSE or raw frames.
func scrubSDResponse(resp *http.Response) error {
	original := resp.Body
	defer func() { _ = original.Close() }()
	data := []byte(`{"error":"image generation failed"}`)
	if resp.StatusCode != 200 && (resp.StatusCode < 400 || resp.StatusCode >= 600) {
		return errInvalidFields
	}
	if resp.StatusCode == http.StatusOK {
		const maxReply = 64 << 20
		if resp.ContentLength > maxReply || len(resp.Header.Values("Content-Encoding")) != 0 {
			return errInvalidFields
		}
		reader := &io.LimitedReader{R: original, N: maxReply + 1}
		var raw struct {
			Images     sdImages
			Parameters json.RawMessage
			Info       string
		}
		if err := json.NewDecoder(reader).Decode(&raw); err != nil {
			return err
		}
		if reader.N == 0 || len(raw.Images) == 0 || len(raw.Info) > 2<<20 ||
			len(raw.Parameters) == 0 || raw.Parameters[0] != '{' {
			return errInvalidFields
		}
		reply := struct {
			Images     [][]byte        `json:"images"`
			Parameters json.RawMessage `json:"parameters"`
			Info       string          `json:"info"`
		}{Parameters: raw.Parameters}
		for _, s := range raw.Images {
			png, err := base64.StdEncoding.DecodeString(s)
			if err != nil {
				return errInvalidFields
			}
			clean := stripPNGMetadata(png)
			if clean == nil {
				return errInvalidFields
			}
			reply.Images = append(reply.Images, clean)
		}
		info, err := requestFields([]byte(raw.Info))
		if err != nil {
			return errInvalidFields
		}
		for key := range info {
			switch key {
			case "prompt", "negative_prompt", "seed", "cfg_scale", "width", "height", "steps", "sampler_name", "clip_skip", "denoising_strength", "extra_generation_params", "version", "all_prompts", "all_negative_prompts", "all_seeds":
			default:
				delete(info, key)
			}
		}
		clean, err := json.Marshal(info)
		if err != nil {
			return err
		}
		reply.Info = string(clean)
		data, err = json.Marshal(reply)
		if err != nil {
			return err
		}
	}
	resp.Body = io.NopCloser(bytes.NewReader(data))
	resp.ContentLength = int64(len(data))
	resp.Header.Set("Content-Length", strconv.Itoa(len(data)))
	resp.Header.Set("Content-Type", "application/json")
	resp.Header.Del("Content-Encoding")
	return nil
}

// Retain the required PNG chunks and transparency in place, without
// inflating or re-encoding any pixel data. Each chunk carries its own CRC.
func stripPNGMetadata(png []byte) []byte {
	if !bytes.HasPrefix(png, []byte("\x89PNG\r\n\x1a\n")) {
		return nil
	}
	out, rest := png[:8], png[8:]
	seenData := false
	for len(rest) >= 12 {
		size := binary.BigEndian.Uint32(rest)
		if uint64(size) > uint64(len(rest)-12) {
			return nil
		}
		chunk := rest[:int(size)+12]
		kind := string(chunk[4:8])
		if len(out) == 8 && kind != "IHDR" {
			return nil
		}
		switch kind {
		case "IHDR", "PLTE", "tRNS", "IDAT":
			seenData = seenData || kind == "IDAT"
			out = append(out, chunk...)
		case "IEND":
			if !seenData || size != 0 || len(rest) != 12 {
				return nil
			}
			return append(out, chunk...)
		}
		rest = rest[len(chunk):]
	}
	return nil
}
