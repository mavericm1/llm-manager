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
}
