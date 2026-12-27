package router

import (
	"bytes"
	"encoding/json"
	"io"
	"mime"
	"net/http"
	"strconv"
)

func jsonRequest(r *http.Request) bool {
	t, _, err := mime.ParseMediaType(r.Header.Get("Content-Type"))
	return err == nil && t == "application/json" && len(r.Header.Values("Content-Type")) == 1 && len(r.Header.Values("Content-Encoding")) == 0 && r.URL.RawQuery == ""
}

type rankRequest struct {
	documents       []string
	returnDocuments bool
	limit           int
}

// llama.cpp also accepts TEI and multimodal inputs on these paths. Accept
// only the text contract, so a document cannot trigger remote media loading.
func parseRankRequest(r *http.Request, body []byte) (*rankRequest, error) {
	if !jsonRequest(r) {
		return nil, errInvalidFields
	}
	fields, err := requestFields(body)
	if err != nil {
		return nil, err
	}
	req := new(rankRequest)
	var query string
	for name, v := range fields {
		switch name {
		case "model":
		case "query":
			if json.Unmarshal(v, &query) != nil {
				return nil, errInvalidFields
			}
		case "documents":
			d := json.NewDecoder(bytes.NewReader(v))
			if token, err := d.Token(); err != nil || token != json.Delim('[') {
				return nil, errInvalidFields
			}
			for d.More() {
				var doc string
				if len(req.documents) >= 1000 || d.Decode(&doc) != nil || doc == "" {
					return nil, errInvalidFields
				}
				req.documents = append(req.documents, doc)
			}
		case "top_n":
			if json.Unmarshal(v, &req.limit) != nil || req.limit <= 0 || req.limit > 1<<31-1 {
				return nil, errInvalidFields
			}
		case "return_documents":
			if string(v) == "null" || json.Unmarshal(v, &req.returnDocuments) != nil {
				return nil, errInvalidFields
			}
		default:
			return nil, errInvalidFields
		}
	}
	if query == "" || len(req.documents) == 0 {
		return nil, errInvalidFields
	}
	if req.limit == 0 || req.limit > len(req.documents) {
		req.limit = len(req.documents)
	}
	if !req.returnDocuments {
		req.documents = nil
	}
	return req, nil
}

// The native result contains indices, not documents. Only buffer an opted-in
// JSON response, with a fixed cap independent of the upstream Content-Length.
func (req *rankRequest) attachDocuments(resp *http.Response) error {
	const maxReply = 1 << 20
	original := resp.Body
	defer func() { _ = original.Close() }()
	media, _, err := mime.ParseMediaType(resp.Header.Get("Content-Type"))
	if err != nil || media != "application/json" || len(resp.Header.Values("Content-Type")) != 1 || len(resp.Header.Values("Content-Encoding")) != 0 {
		return errInvalidFields
	}
	b, err := io.ReadAll(io.LimitReader(resp.Body, maxReply+1))
	if err != nil {
		return err
	}
	if len(b) > maxReply {
		return errInvalidFields
	}
	out, err := requestFields(b)
	if err != nil {
		return errInvalidFields
	}
	var results []struct {
		Index    *int     `json:"index"`
		Score    *float64 `json:"relevance_score"`
		Document struct {
			Text string `json:"text"`
		} `json:"document"`
	}
	if json.Unmarshal(out["results"], &results) != nil || len(results) != req.limit {
		return errInvalidFields
	}
	used := make([]bool, len(req.documents))
	for i := range results {
		item := &results[i]
		if item.Index == nil || item.Score == nil || *item.Index < 0 || *item.Index >= len(used) || used[*item.Index] {
			return errInvalidFields
		}
		used[*item.Index] = true
		item.Document.Text = req.documents[*item.Index]
	}
	out["results"], err = json.Marshal(results)
	if err != nil {
		return err
	}
	b, err = json.Marshal(out)
	if err != nil {
		return err
	}
	resp.Body = io.NopCloser(bytes.NewReader(b))
	resp.ContentLength = int64(len(b))
	resp.Header.Set("Content-Length", strconv.Itoa(len(b)))
	return nil
}
