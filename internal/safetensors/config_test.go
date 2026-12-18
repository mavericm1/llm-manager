package safetensors

import (
	"errors"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func TestParseConfigJSONLlamaGQA(t *testing.T) {
	t.Parallel()
	// Llama-style config with grouped-query attention: fewer KV heads than
	// attention heads.
	doc := `{
	  "model_type": "llama",
	  "architectures": ["LlamaForCausalLM"],
	  "max_position_embeddings": 8192,
	  "num_hidden_layers": 32,
	  "num_attention_heads": 32,
	  "num_key_value_heads": 8,
	  "hidden_size": 4096,
	  "torch_dtype": "bfloat16"
	}`
	info, err := ParseConfigJSON(strings.NewReader(doc))
	if err != nil {
		t.Fatalf("ParseConfigJSON: %v", err)
	}
	if info.ModelType != "llama" {
		t.Errorf("ModelType = %q, want llama", info.ModelType)
	}
	if len(info.Architectures) != 1 || info.Architectures[0] != "LlamaForCausalLM" {
		t.Errorf("Architectures = %v", info.Architectures)
	}
	if info.NumKeyValueHeads != 8 {
		t.Errorf("NumKeyValueHeads = %d, want 8 (explicit GQA)", info.NumKeyValueHeads)
	}
	if info.NumAttentionHeads != 32 || info.HiddenSize != 4096 {
		t.Errorf("attention heads/hidden = %d/%d", info.NumAttentionHeads, info.HiddenSize)
	}
	// head_dim derived: 4096 / 32 = 128.
	if info.HeadDim != 128 {
		t.Errorf("HeadDim = %d, want derived 128", info.HeadDim)
	}
	if info.MaxPositionEmbeddings != 8192 || info.NumHiddenLayers != 32 {
		t.Errorf("context/layers = %d/%d", info.MaxPositionEmbeddings, info.NumHiddenLayers)
	}
	if info.TorchDtype != "bfloat16" {
		t.Errorf("TorchDtype = %q", info.TorchDtype)
	}
	if info.QuantMethod != "" {
		t.Errorf("QuantMethod = %q, want empty", info.QuantMethod)
	}
}

func TestParseConfigJSONQwenKVHeadsDefault(t *testing.T) {
	t.Parallel()
	// Qwen-style config WITHOUT num_key_value_heads: KV heads default to the
	// attention heads.
	doc := `{
	  "model_type": "qwen3",
	  "max_position_embeddings": 40960,
	  "num_hidden_layers": 36,
	  "num_attention_heads": 32,
	  "hidden_size": 4096
	}`
	info, err := ParseConfigJSON(strings.NewReader(doc))
	if err != nil {
		t.Fatalf("ParseConfigJSON: %v", err)
	}
	if info.NumKeyValueHeads != info.NumAttentionHeads {
		t.Errorf("NumKeyValueHeads = %d, want default %d (== attention heads)", info.NumKeyValueHeads, info.NumAttentionHeads)
	}
	if info.HeadDim != 128 {
		t.Errorf("HeadDim = %d, want derived 128", info.HeadDim)
	}
}

func TestParseConfigJSONExplicitHeadDim(t *testing.T) {
	t.Parallel()
	doc := `{
	  "model_type": "mistral",
	  "num_hidden_layers": 32,
	  "num_attention_heads": 8,
	  "num_key_value_heads": 1,
	  "hidden_size": 4096,
	  "head_dim": 128
	}`
	info, err := ParseConfigJSON(strings.NewReader(doc))
	if err != nil {
		t.Fatalf("ParseConfigJSON: %v", err)
	}
	if info.HeadDim != 128 {
		t.Errorf("HeadDim = %d, want explicit 128", info.HeadDim)
	}
	if info.NumKeyValueHeads != 1 {
		t.Errorf("NumKeyValueHeads = %d, want 1", info.NumKeyValueHeads)
	}
}

func TestParseConfigJSONHeadDimNotDivisible(t *testing.T) {
	t.Parallel()
	// hidden_size not divisible by attention heads and no head_dim: HeadDim
	// stays 0 (unknown) instead of guessing.
	doc := `{"model_type": "odd", "num_attention_heads": 3, "hidden_size": 100}`
	info, err := ParseConfigJSON(strings.NewReader(doc))
	if err != nil {
		t.Fatalf("ParseConfigJSON: %v", err)
	}
	if info.HeadDim != 0 {
		t.Errorf("HeadDim = %d, want 0 (not divisible)", info.HeadDim)
	}
}

func TestParseConfigJSONQuantMethod(t *testing.T) {
	t.Parallel()
	doc := `{
	  "model_type": "llama",
	  "quantization_config": {"quant_method": "gptq", "bits": 4}
	}`
	info, err := ParseConfigJSON(strings.NewReader(doc))
	if err != nil {
		t.Fatalf("ParseConfigJSON: %v", err)
	}
	if info.QuantMethod != "gptq" {
		t.Errorf("QuantMethod = %q, want gptq", info.QuantMethod)
	}
}

func TestParseConfigJSONMalformedRejected(t *testing.T) {
	t.Parallel()
	for name, doc := range map[string]string{
		"not json":        `{{{`,
		"json array":      `[1, 2, 3]`,
		"trailing data":   `{} extra`,
		"wrong type":      `{"model_type": 42}`,
		"negative heads":  `{"num_attention_heads": -1}`,
		"negative layers": `{"num_hidden_layers": -5}`,
		"negative dim":    `{"hidden_size": -100}`,
	} {
		if _, err := ParseConfigJSON(strings.NewReader(doc)); !errors.Is(err, ErrInvalidConfig) {
			t.Errorf("ParseConfigJSON(%s) = %v, want ErrInvalidConfig", name, err)
		}
	}
}

func TestParseConfigJSONOversizedRejected(t *testing.T) {
	t.Parallel()
	// One byte over the 4 MiB bound must be rejected, not truncated.
	huge := `{"model_type": "x", "pad": "` + strings.Repeat("a", MaxConfigBytes) + `"}`
	if _, err := ParseConfigJSON(strings.NewReader(huge)); !errors.Is(err, ErrInvalidConfig) {
		t.Fatalf("ParseConfigJSON(oversized) = %v, want ErrInvalidConfig", err)
	}
}

func TestParseConfigFile(t *testing.T) {
	t.Parallel()
	dir := t.TempDir()
	path := filepath.Join(dir, "config.json")
	doc := `{"model_type": "llama", "num_hidden_layers": 2, "num_attention_heads": 2, "hidden_size": 256}`
	if err := os.WriteFile(path, []byte(doc), 0o644); err != nil {
		t.Fatalf("write: %v", err)
	}
	info, err := ParseConfigFile(path)
	if err != nil {
		t.Fatalf("ParseConfigFile: %v", err)
	}
	if info.HeadDim != 128 {
		t.Errorf("HeadDim = %d, want 128", info.HeadDim)
	}
	if _, err := ParseConfigFile(filepath.Join(dir, "missing.json")); err == nil {
		t.Error("ParseConfigFile(missing) succeeded, want error")
	}
}

func TestConfigInfoToStoreMetadata(t *testing.T) {
	t.Parallel()
	doc := `{
	  "model_type": "qwen3",
	  "max_position_embeddings": 40960,
	  "num_hidden_layers": 36,
	  "num_attention_heads": 32,
	  "num_key_value_heads": 8,
	  "hidden_size": 4096,
	  "torch_dtype": "bfloat16"
	}`
	info, err := ParseConfigJSON(strings.NewReader(doc))
	if err != nil {
		t.Fatalf("ParseConfigJSON: %v", err)
	}
	md := info.ToStoreMetadata()
	if md.Architecture != "qwen3" {
		t.Errorf("Architecture = %q, want qwen3", md.Architecture)
	}
	if md.ContextLength != 40960 {
		t.Errorf("ContextLength = %d, want 40960", md.ContextLength)
	}
	if md.LayerCount != 36 || md.KVHeads != 8 || md.HeadDim != 128 {
		t.Errorf("layers/kv/head_dim = %d/%d/%d, want 36/8/128", md.LayerCount, md.KVHeads, md.HeadDim)
	}
	if md.QuantType != "bfloat16" {
		t.Errorf("QuantType = %q, want torch dtype bfloat16", md.QuantType)
	}
	if md.FileType != "" {
		t.Errorf("FileType = %q, want empty (not a GGUF)", md.FileType)
	}
	// Quant method wins over torch dtype when present.
	info.QuantMethod = "gptq"
	if got := info.ToStoreMetadata().QuantType; got != "gptq" {
		t.Errorf("QuantType = %q, want gptq", got)
	}
}
