package hwdetect

import (
	"context"
	"errors"
	"fmt"
	"os/exec"
	"regexp"
)

// glibcVersionPattern extracts the first "major.minor" version token from
// ldd / dynamic-loader output, e.g. "2.39" from
// "ldd (Ubuntu GLIBC 2.39-0ubuntu8.3) 2.39".
var glibcVersionPattern = regexp.MustCompile(`[0-9]+\.[0-9]+`)

// glibcLoaderCandidates are the dynamic-loader binaries tried when ldd is
// unavailable, in order. Running the loader with --version prints the GNU
// C Library release directly.
var glibcLoaderCandidates = []string{
	"/lib64/ld-linux-x86-64.so.2",
	"/lib/ld-linux-aarch64.so.1",
}

// ProbeGlibc determines the host glibc version through the pluggable
// CommandRunner: first "ldd --version", then the dynamic loader's
// --version. Every probe runs under the caller's context (the production
// ExecRunner adds the strict per-probe deadline).
//
// When neither probe yields a version — tool missing, deadline exceeded, or
// an environment such as the Nix build sandbox without a usable ldd — the
// result is ConfidenceUnknown with an explanatory note. The probe never
// guesses a version (ARCHITECTURE.md §8).
func ProbeGlibc(ctx context.Context, runner CommandRunner) GlibcInfo {
	info := GlibcInfo{Confidence: ConfidenceUnknown}
	if err := ctx.Err(); err != nil {
		info.Notes = append(info.Notes, fmt.Sprintf("glibc probe skipped: %v", err))
		return info
	}
	if runner == nil {
		info.Notes = append(info.Notes, "glibc probe skipped: no command runner configured")
		return info
	}

	// Attempt 1: ldd --version (present on essentially every glibc distro).
	stdout, _, err := runner.Run(ctx, "ldd", "--version")
	if err == nil {
		if v := extractGlibcVersion(string(stdout)); v != "" {
			info.Version = v
			info.Confidence = ConfidenceVerified
			return info
		}
		info.Notes = append(info.Notes, "ldd --version output contained no version")
	} else if errors.Is(err, exec.ErrNotFound) {
		info.Notes = append(info.Notes, "ldd not found; trying the dynamic loader")
	} else if errors.Is(err, context.DeadlineExceeded) || errors.Is(err, context.Canceled) || ctx.Err() != nil {
		info.Notes = append(info.Notes, fmt.Sprintf("ldd --version probe deadline exceeded: %v", err))
		return info
	} else {
		info.Notes = append(info.Notes, fmt.Sprintf("ldd --version failed: %v", err))
	}

	// Attempt 2: run the dynamic loader directly.
	for _, loader := range glibcLoaderCandidates {
		stdout, _, err := runner.Run(ctx, loader, "--version")
		if err != nil {
			if !errors.Is(err, exec.ErrNotFound) {
				info.Notes = append(info.Notes, fmt.Sprintf("%s --version failed: %v", loader, err))
			}
			continue
		}
		if v := extractGlibcVersion(string(stdout)); v != "" {
			info.Version = v
			info.Confidence = ConfidenceVerified
			info.Notes = append(info.Notes, "version read from the dynamic loader (ldd unavailable)")
			return info
		}
		info.Notes = append(info.Notes, fmt.Sprintf("%s --version output contained no version", loader))
	}
	info.Notes = append(info.Notes, "glibc version could not be determined (no usable ldd or dynamic loader); glibc capability is unknown, not absent")
	return info
}

// extractGlibcVersion returns the first "major.minor" token of output, or
// the empty string when there is none.
func extractGlibcVersion(output string) string {
	if m := glibcVersionPattern.FindString(output); m != "" {
		return m
	}
	return ""
}
