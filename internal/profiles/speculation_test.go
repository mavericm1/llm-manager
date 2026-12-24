package profiles

import (
	"strings"
	"testing"

	"github.com/mavericm1/llm-manager/internal/engines/adapters"
)

func TestSpecArgs(t *testing.T) {
	args, err := SpecArgs([]string{"--temp", "0.5"}, "draft-mtp", "")
	if err != nil || strings.Join(args, " ") != "--temp 0.5 --spec-type draft-mtp" {
		t.Fatalf("embedded MTP: %v %v", args, err)
	}
	mode, file, rest := SplitSpecArgs([]string{"--spec-type=draft-dflash", "--model-draft", "/a path/f.gguf", "--temp", "0.7"})
	if mode != "draft-dflash" || file != "/a path/f.gguf" || strings.Join(rest, " ") != "--temp 0.7" {
		t.Fatalf("split: %s %s %v", mode, file, rest)
	}
	for _, tc := range [][2]string{{"draft-dflash", ""}, {"none", "/draft.gguf"}, {"draft-mtp", "relative.gguf"}, {"unknown", ""}} {
		if _, err := SpecArgs(nil, tc[0], tc[1]); err == nil {
			t.Errorf("accepted %v", tc)
		}
	}
}

func TestOverrideSpeculation(t *testing.T) {
	base := adapters.RuntimeOptions{ExtraArgs: []string{"--temp", "1", "--spec-type", "draft-dflash", "--spec-draft-model", "/draft.gguf"}}
	override := adapters.RuntimeOptions{ExtraArgs: []string{"--spec-type", "draft-mtp"}}
	if got := strings.Join(MergeOptions(base, override).ExtraArgs, " "); got != "--temp 1 --spec-type draft-mtp" {
		t.Fatal(got)
	}
	// Standalone --model-draft and custom --spec-type must also be stripped on override.
	standalone := adapters.RuntimeOptions{ExtraArgs: []string{"--temp", "1", "--model-draft", "/old.gguf"}}
	if got := strings.Join(MergeOptions(standalone, override).ExtraArgs, " "); got != "--temp 1 --spec-type draft-mtp" {
		t.Fatal(got)
	}
	custom := adapters.RuntimeOptions{ExtraArgs: []string{"--spec-type", "custom-exp", "--spec-draft-model", "/old.gguf", "--ctx-size", "4096"}}
	disable := adapters.RuntimeOptions{ExtraArgs: []string{"--spec-type", "none"}}
	if got := strings.Join(MergeOptions(custom, disable).ExtraArgs, " "); got != "--ctx-size 4096 --spec-type none" {
		t.Fatal(got)
	}
	// SpecArgs must not mutate caller backing array.
	backing := []string{"--temp", "0.5", "SENTINEL"}
	prefix := backing[:2]
	if _, err := SpecArgs(prefix, "draft-mtp", ""); err != nil {
		t.Fatal(err)
	}
	if backing[2] != "SENTINEL" {
		t.Fatalf("SpecArgs mutated caller backing array: %v", backing)
	}
}
