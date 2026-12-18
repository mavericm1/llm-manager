package safetensors

import (
	"encoding/json"
	"fmt"
	"io"
	"os"

	"github.com/llm-manager/llm-manager/internal/store"
)

// ConfigInfo is the parsed, bounded view of a Hugging Face config.json
// relevant to model selection, VRAM/KV memory estimation and set identity.
// Zero values mean "not present in the file".
type ConfigInfo struct {
	// ModelType is config.json "model_type" (e.g. "llama", "qwen3").
	ModelType string
	// Architectures is config.json "architectures" (e.g.
	// ["LlamaForCausalLM"]), preserved in file order.
	Architectures []string
	// MaxPositionEmbeddings is config.json "max_position_embeddings".
	MaxPositionEmbeddings int64
	// NumHiddenLayers is config.json "num_hidden_layers".
	NumHiddenLayers int
	// NumAttentionHeads is config.json "num_attention_heads".
	NumAttentionHeads int
	// NumKeyValueHeads is config.json "num_key_value_heads", defaulting to
	// NumAttentionHeads when absent or non-positive (grouped-query attention
	// aware, mirroring the 1E GGUF reader).
	NumKeyValueHeads int
	// HiddenSize is config.json "hidden_size".
	HiddenSize int
	// HeadDim is config.json "head_dim" when present, else derived as
	// HiddenSize / NumAttentionHeads when both are positive and divisible;
	// 0 when neither applies.
	HeadDim int
	// TorchDtype is config.json "torch_dtype" (e.g. "bfloat16").
	TorchDtype string
	// QuantMethod is the optional "quantization_config.quant_method"
	// (e.g. "gptq", "bitsandbytes"); "" when the config declares no
	// quantization.
	QuantMethod string
}

// rawConfig is the wire shape of the config.json fields consumed here.
// Unknown fields are ignored (the external schema evolves); the consumed
// fields are type-validated strictly by encoding/json.
type rawConfig struct {
	ModelType             string   `json:"model_type"`
	Architectures         []string `json:"architectures"`
	MaxPositionEmbeddings int64    `json:"max_position_embeddings"`
	NumHiddenLayers       int      `json:"num_hidden_layers"`
	NumAttentionHeads     int      `json:"num_attention_heads"`
	NumKeyValueHeads      int      `json:"num_key_value_heads"`
	HiddenSize            int      `json:"hidden_size"`
	HeadDim               int      `json:"head_dim"`
	TorchDtype            string   `json:"torch_dtype"`
	QuantizationConfig    *struct {
		QuantMethod string `json:"quant_method"`
	} `json:"quantization_config"`
}

// ParseConfigJSON parses a Hugging Face config.json from r with a bounded
// read (MaxConfigBytes). Malformed JSON, wrong-typed fields and negative
// dimension values fail with ErrInvalidConfig.
//
// NumKeyValueHeads defaults to NumAttentionHeads when absent; HeadDim
// defaults to HiddenSize / NumAttentionHeads when "head_dim" is absent and
// both values are positive and divisible.
func ParseConfigJSON(r io.Reader) (ConfigInfo, error) {
	body, err := readBounded(r, MaxConfigBytes, "config.json", ErrInvalidConfig)
	if err != nil {
		return ConfigInfo{}, err
	}
	var raw rawConfig
	if err := json.Unmarshal(body, &raw); err != nil {
		return ConfigInfo{}, fmt.Errorf("%w: %w", ErrInvalidConfig, err)
	}
	// Negative dimension values are malformed: reject loudly instead of
	// silently treating them as "unknown".
	for _, f := range []struct {
		name  string
		value int64
	}{
		{"max_position_embeddings", raw.MaxPositionEmbeddings},
		{"num_hidden_layers", int64(raw.NumHiddenLayers)},
		{"num_attention_heads", int64(raw.NumAttentionHeads)},
		{"num_key_value_heads", int64(raw.NumKeyValueHeads)},
		{"hidden_size", int64(raw.HiddenSize)},
		{"head_dim", int64(raw.HeadDim)},
	} {
		if f.value < 0 {
			return ConfigInfo{}, fmt.Errorf("%w: field %q is negative (%d)", ErrInvalidConfig, f.name, f.value)
		}
	}

	info := ConfigInfo{
		ModelType:             raw.ModelType,
		MaxPositionEmbeddings: raw.MaxPositionEmbeddings,
		NumHiddenLayers:       raw.NumHiddenLayers,
		NumAttentionHeads:     raw.NumAttentionHeads,
		NumKeyValueHeads:      raw.NumKeyValueHeads,
		HiddenSize:            raw.HiddenSize,
		HeadDim:               raw.HeadDim,
		TorchDtype:            raw.TorchDtype,
	}
	if len(raw.Architectures) > 0 {
		info.Architectures = append([]string(nil), raw.Architectures...)
	}
	if raw.QuantizationConfig != nil {
		info.QuantMethod = raw.QuantizationConfig.QuantMethod
	}
	// Default KV heads to attention heads (grouped-query attention aware).
	if info.NumKeyValueHeads <= 0 {
		info.NumKeyValueHeads = info.NumAttentionHeads
	}
	// Derive head_dim = hidden_size / attention_heads when divisible and
	// "head_dim" is absent.
	if info.HeadDim <= 0 && info.HiddenSize > 0 && info.NumAttentionHeads > 0 &&
		info.HiddenSize%info.NumAttentionHeads == 0 {
		info.HeadDim = info.HiddenSize / info.NumAttentionHeads
	}
	return info, nil
}

// ParseConfigFile reads and parses a config.json from the file at path with
// the same bounds and rules as ParseConfigJSON.
func ParseConfigFile(path string) (ConfigInfo, error) {
	f, err := os.Open(path)
	if err != nil {
		return ConfigInfo{}, fmt.Errorf("safetensors: open %s: %w", path, err)
	}
	defer func() { _ = f.Close() }()
	info, perr := ParseConfigJSON(f)
	if perr != nil {
		return ConfigInfo{}, fmt.Errorf("safetensors: %s: %w", path, perr)
	}
	return info, nil
}

// ToStoreMetadata converts ConfigInfo to the frozen 1A store.GGUFMetadata
// shape (docs/contracts/store-layout.md §3.3) so the existing VRAM/KV memory
// estimation (internal/hwdetect) works seamlessly for safetensors models:
//
//   - Architecture  ← model_type
//   - ContextLength ← max_position_embeddings
//   - QuantType     ← quantization_config.quant_method, else torch_dtype,
//     else "" (unknown — safetensors has no GGUF file_type)
//   - LayerCount    ← num_hidden_layers
//   - KVHeads       ← num_key_value_heads (defaulted to attention heads)
//   - HeadDim       ← head_dim (explicit or derived)
//   - FileType      ← "" (not a GGUF file)
func (c ConfigInfo) ToStoreMetadata() store.GGUFMetadata {
	quant := c.TorchDtype
	if c.QuantMethod != "" {
		quant = c.QuantMethod
	}
	return store.GGUFMetadata{
		Architecture:  c.ModelType,
		ContextLength: c.MaxPositionEmbeddings,
		QuantType:     quant,
		LayerCount:    c.NumHiddenLayers,
		KVHeads:       c.NumKeyValueHeads,
		HeadDim:       c.HeadDim,
		FileType:      "",
	}
}

// readBounded reads at most limit+1 bytes from r so an oversized stream is
// detected (and rejected) instead of silently truncated.
func readBounded(r io.Reader, limit int64, what string, errClass error) ([]byte, error) {
	body, err := io.ReadAll(io.LimitReader(r, limit+1))
	if err != nil {
		return nil, fmt.Errorf("safetensors: read %s: %w", what, err)
	}
	if int64(len(body)) > limit {
		return nil, fmt.Errorf("%w: %s exceeds the %d byte limit", errClass, what, limit)
	}
	return body, nil
}
