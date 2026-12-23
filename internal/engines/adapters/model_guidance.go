package adapters

import (
	"fmt"
	"strings"
)

// ModelMismatchError reports a known format or architecture mismatch.
type ModelMismatchError struct{ Reason string }

func (e *ModelMismatchError) Error() string { return e.Reason }

// ModelFileHint describes the files this build expects. Keep the guidance
// independent of private paths, launch arguments and worker output.
func ModelFileHint(engine string, formats []string) string {
	switch engine {
	case "strata":
		return "Use 'llmmgr import' on a full Strata pack directory containing ple.gguf and tokenizer/."
	case "basalt":
		return "Import a single Basalt v2 .basalt file with 'llmmgr import'."
	}
	if len(formats) == 0 {
		return "Check the model requirements for this engine build."
	}
	labels := make([]string, len(formats))
	for i, format := range formats {
		switch format {
		case "gguf":
			labels[i] = "GGUF"
		case "safetensors":
			labels[i] = "Safetensors"
		default:
			labels[i] = format
		}
	}
	kind := "model"
	if engine == "stable-diffusion.cpp" {
		kind = "image generation model"
	}
	return fmt.Sprintf("Choose a compatible %s %s for %s.", strings.Join(labels, " or "), kind, engine)
}

// ModelFormatMismatch is shared by recipe selection and installed engines.
func ModelFormatMismatch(engine, format, arch string, formats []string) string {
	reason := fmt.Sprintf("Engine %q does not support model format %q. ", engine, format)
	if engine == "strata" && format == "gguf" && arch == "qwen4exp" {
		reason += "This Qwen4 GGUF requires preprocessing and the separate strata-q4-lite worker. The installed Strata integration only handles full packs. "
	}
	return reason + ModelFileHint(engine, formats) + " To keep this model, select a compatible engine."
}

// modelArchitectureMismatch is only for an explicit tested list. A nil list
// means support is unknown, so callers must not reject on that basis.
func modelArchitectureMismatch(engine, arch string, tested []string) string {
	if len(tested) == 0 {
		return fmt.Sprintf("Engine %q has tested zero supported model architectures. Choose a build verified for %q.", engine, arch)
	}
	return fmt.Sprintf("Engine %q does not support model architecture %q. Choose a model with a tested architecture (%s) or an engine that supports %q.", engine, arch, strings.Join(tested, ", "), arch)
}
