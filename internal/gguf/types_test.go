package gguf

import (
	"math"
	"testing"
)

func TestFileTypeName(t *testing.T) {
	tests := []struct {
		id   uint32
		want string
	}{
		{0, "F32"},
		{1, "F16"},
		{2, "Q4_0"},
		{3, "Q4_1"},
		{7, "Q8_0"},
		{8, "Q5_0"},
		{9, "Q5_1"},
		{10, "Q2_K"},
		{11, "Q3_K_S"},
		{12, "Q3_K_M"},
		{13, "Q3_K_L"},
		{14, "Q4_K_S"},
		{15, "Q4_K_M"},
		{16, "Q5_K_S"},
		{17, "Q5_K_M"},
		{18, "Q6_K"},
		{19, "IQ2_XXS"},
		{20, "IQ2_XS"},
		{21, "Q2_K_S"},
		{22, "IQ3_XS"},
		{23, "IQ3_XXS"},
		{24, "IQ1_S"},
		{25, "IQ4_NL"},
		{26, "IQ3_S"},
		{27, "IQ3_M"},
		{28, "IQ2_S"},
		{29, "IQ2_M"},
		{30, "IQ4_XS"},
		{31, "IQ1_M"},
		{32, "BF16"},
		{36, "TQ1_0"},
		{37, "TQ2_0"},
		{38, "MXFP4_MOE"},
		{39, "NVFP4"},
		{40, "Q1_0"},
		{41, "Q2_0"},
		{42, "F8_E4M3"},
		{143, "PTQ1_0"},
		{43, "FT_43"},
		{99, "FT_99"},
		{4294967295, "FT_4294967295"},
	}
	for _, tc := range tests {
		if got := FileTypeName(tc.id); got != tc.want {
			t.Errorf("FileTypeName(%d) = %q, want %q", tc.id, got, tc.want)
		}
	}
}

func TestToStoreMetadataClampsHugeCounts(t *testing.T) {
	info := Info{
		Architecture:  "llama",
		ContextLength: math.MaxUint64,
		QuantType:     "F32",
		LayerCount:    math.MaxUint64,
		KVHeads:       4,
		HeadDim:       8,
		FileType:      0,
	}
	got := info.ToStoreMetadata()
	if got.ContextLength != math.MaxInt64 {
		t.Errorf("ContextLength = %d, want clamped %d", got.ContextLength, math.MaxInt64)
	}
	if int64(got.LayerCount) != math.MaxInt64 {
		t.Errorf("LayerCount = %d, want clamped %d", got.LayerCount, math.MaxInt64)
	}
	if got.FileType != "0" {
		t.Errorf("FileType = %q, want \"0\"", got.FileType)
	}
}