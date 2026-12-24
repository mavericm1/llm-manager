package profiles

import (
	"fmt"
	"path/filepath"
	"slices"
	"strings"
)

// SpecTypes are the llama.cpp strategies exposed by the runtime forms.
var SpecTypes = []string{"default", "none", "draft-mtp", "draft-dflash", "draft-dflash2", "draft-simple", "draft-eagle3"}

// SplitSpecArgs preserves custom strategies and malformed or repeated flags
// verbatim so editing an existing catalog entry never loses user arguments.
func SplitSpecArgs(args []string) (mode, file string, rest []string) {
	for i := 0; i < len(args); i++ {
		flag, v, inline := strings.Cut(args[i], "=")
		switch flag {
		case "--spec-type", "--spec-draft-model", "--model-draft", "-md":
			if !inline {
				i++
				if i >= len(args) {
					return "", "", args
				}
				v = args[i]
			}
			if v == "" || strings.HasPrefix(v, "-") {
				return "", "", args
			}
			if flag == "--spec-type" {
				if mode != "" || !slices.Contains(SpecTypes[1:], v) {
					return "", "", args
				}
				mode = v
			} else {
				if file != "" || !filepath.IsAbs(v) {
					return "", "", args
				}
				file = v
			}
		default:
			rest = append(rest, args[i])
		}
	}
	if mode == "" || (mode == "none" && file != "") || (mode != "none" && mode != "draft-mtp" && file == "") {
		return "", "", args
	}
	return
}

// StripSpecArgs removes any speculative-decoding flags (including standalone
// --model-draft/-md or custom --spec-type values) when a higher config layer
// overrides speculation.
func StripSpecArgs(args []string) []string {
	if len(args) == 0 {
		return nil
	}
	var rest []string
	for i := 0; i < len(args); i++ {
		flag, _, inline := strings.Cut(args[i], "=")
		switch flag {
		case "--spec-type", "--spec-draft-model", "--model-draft", "-md":
			if !inline && i+1 < len(args) && !strings.HasPrefix(args[i+1], "-") {
				i++
			}
		default:
			rest = append(rest, args[i])
		}
	}
	return rest
}

// SpecArgs stores the selection in the existing profile argv representation.
func SpecArgs(args []string, mode, file string) ([]string, error) {
	if mode == "" || mode == "default" {
		if file != "" {
			return nil, fmt.Errorf("choose a spec-type for the draft model")
		}
		return args, nil
	}
	if !slices.Contains(SpecTypes, mode) {
		return nil, fmt.Errorf("unknown spec-type %q (choose %s)", mode, strings.Join(SpecTypes, ", "))
	}
	if file != "" && (mode == "none" || !filepath.IsAbs(file)) {
		return nil, fmt.Errorf("draft-model needs an absolute path and an active spec-type")
	}
	if file == "" && mode != "none" && mode != "draft-mtp" {
		return nil, fmt.Errorf("%s requires a draft-model file", mode)
	}
	for _, arg := range args {
		flag, _, _ := strings.Cut(arg, "=")
		switch flag {
		case "--spec-type", "--spec-draft-model", "--model-draft", "-md":
			return nil, fmt.Errorf("remove conflicting %s from extra-arg", flag)
		}
	}
	out := append(slices.Clip(args), "--spec-type", mode)
	if file != "" {
		out = append(out, "--spec-draft-model", file)
	}
	return out, nil
}
