package router

import (
	"encoding/json"
	"net/http"
)

// OpenAI error envelope type names (ARCHITECTURE.md §9: "Use the same error
// envelope with message, type, param and code for validation, capability,
// capacity and startup errors").
const (
	// errTypeInvalidRequest marks client-side validation and capability
	// errors (HTTP 400/404/413).
	errTypeInvalidRequest = "invalid_request_error"
	// errTypeAuth marks bearer authentication failures (HTTP 401).
	errTypeAuth = "authentication_error"
	// errTypeServer marks capacity, startup, timeout and upstream errors
	// (HTTP 429/502/503/504).
	errTypeServer = "server_error"
)

// openAIErrorDetail is the "error" object of the OpenAI error envelope.
// Param and Code are pointers so an absent value marshals as JSON null,
// matching the OpenAI-shaped envelopes used across the contract.
type openAIErrorDetail struct {
	Message string  `json:"message"`
	Type    string  `json:"type"`
	Param   *string `json:"param"`
	Code    *string `json:"code"`
}

// openAIErrorEnvelope is the exact {"error":{...}} response shape.
type openAIErrorEnvelope struct {
	Error openAIErrorDetail `json:"error"`
}

// WriteOpenAIError writes the OpenAI error envelope
// {"error":{"message":...,"type":...,"param":...,"code":...}} with the given
// HTTP status. Empty param/code values marshal as null.
func WriteOpenAIError(w http.ResponseWriter, status int, errType, code, param, message string) {
	var paramPtr, codePtr *string
	if param != "" {
		paramPtr = &param
	}
	if code != "" {
		codePtr = &code
	}
	buf, err := json.Marshal(openAIErrorEnvelope{
		Error: openAIErrorDetail{
			Message: message,
			Type:    errType,
			Param:   paramPtr,
			Code:    codePtr,
		},
	})
	if err != nil {
		// Unreachable for string-only payloads; fail with a bare 500.
		http.Error(w, `{"error":{"message":"internal encoding failure","type":"server_error"}}`,
			http.StatusInternalServerError)
		return
	}
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(status)
	_, _ = w.Write(buf)
}

// ProvisionError can contain private paths and process details. Only refer
// to the public catalog ID in the client response.
func (route inferenceRoute) writeUnprovisioned(w http.ResponseWriter, entry CatalogEntry) {
	check := "Run llmmgr catalog check " + entry.PublicID + " on the serving host for details."
	detail := check + " For missing weights, use llmmgr pull " + entry.PublicID + " for a matching Hub alias or llmmgr import for local files."
	if entry.ModelMismatch {
		detail = "The model is incompatible with its engine or runtime settings. " + check
	}
	route.writeError(w, http.StatusServiceUnavailable, errTypeServer, "model_unavailable", "model", detail)
}

func (route inferenceRoute) writeError(w http.ResponseWriter, status int, kind, code, param, message string) {
	if !route.anthropic() {
		WriteOpenAIError(w, status, kind, code, param, message)
		return
	}
	switch status {
	case http.StatusNotFound:
		kind = "not_found_error"
	case http.StatusRequestEntityTooLarge:
		kind = "request_too_large"
	case http.StatusTooManyRequests:
		kind = "rate_limit_error"
	case http.StatusServiceUnavailable:
		kind = "overloaded_error"
	case http.StatusBadGateway, http.StatusGatewayTimeout:
		kind = "api_error"
	}
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(status)
	_ = json.NewEncoder(w).Encode(map[string]any{"type": "error", "error": map[string]string{"type": kind, "message": message}})
}
