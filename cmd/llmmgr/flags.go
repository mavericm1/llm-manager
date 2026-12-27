package main

import (
	"encoding/json"
	"flag"
	"fmt"
	"io"
	"strings"
)

// flagExitCode maps a flag parsing error after the flag set has printed usage.
// Help is a successful early exit. Invalid arguments retain status 2.
func flagExitCode(err error) int {
	if err == flag.ErrHelp {
		return 0
	}
	return 2
}

// Let the flag parser distinguish help from a flag value or positional.
// Delay usage until the parser has selected the correct output stream.
func parseInterspersedWithHelp(fs *flag.FlagSet, args []string, stdout io.Writer) error {
	usage := fs.Usage
	fs.Usage = func() {}
	_, err := parseInterspersed(fs, args)
	fs.Usage = usage
	if err == flag.ErrHelp {
		fs.SetOutput(stdout)
	}
	if err != nil {
		fs.Usage()
	}
	return err
}

// boolFlag mirrors the flag package's internal interface for boolean flags:
// a flag value implementing IsBoolFlag() bool true is a bool flag that never
// consumes the following argument (flag package semantics).
type boolFlag interface{ IsBoolFlag() bool }

// parseInterspersed parses args with flags allowed BEFORE OR AFTER positional
// arguments (ARCHITECTURE.md §2 CLI examples such as
// "llmmgr import ./local.gguf --copy" and
// "llmmgr run qwen3:8b --quant q4_k_m --engine auto --ctx 8192 --explain"),
// then parses the reordered argv with fs.
//
// Rules:
//
//   - A token is a flag when it starts with "-" (one or two dashes) and is
//     not bare "-"; "--" ends flag processing (every later token is
//     positional, so "llmmgr run -- --weird-ref" works).
//   - Bool flags (flag.IsBoolFlag) consume only themselves; value flags
//     consume "-flag value" or "-flag=value" (the next token is consumed
//     verbatim, even when it starts with "-", matching flag.Parse).
//   - fs.Lookup decides bool vs value semantics; the lazily defined -h/-help
//     flag is passed through so fs.Parse prints usage and returns ErrHelp.
//   - Unknown flags and value flags missing their argument are rejected
//     loudly (error printed to fs output plus usage, mirroring flag.Parse).
//
// It returns the positional arguments (equivalent to fs.Args() after the
// parse) and the parse error, if any.
func parseInterspersed(fs *flag.FlagSet, args []string) ([]string, error) {
	fail := func(format string, a ...any) ([]string, error) {
		err := fmt.Errorf(format, a...)
		_, _ = fmt.Fprintln(fs.Output(), err)
		fs.Usage()
		return nil, err
	}

	var flags, positional []string
	endOfFlags := false
	for i := 0; i < len(args); i++ {
		arg := args[i]
		if endOfFlags {
			positional = append(positional, arg)
			continue
		}
		if arg == "--" {
			endOfFlags = true
			continue
		}
		if len(arg) < 2 || arg[0] != '-' {
			positional = append(positional, arg)
			continue
		}
		name := strings.TrimPrefix(strings.TrimPrefix(arg, "-"), "-")
		hasValue := false
		if j := strings.IndexByte(name, '='); j >= 0 {
			name, hasValue = name[:j], true
		}
		if name == "" {
			return fail("bad flag syntax: %s", arg)
		}
		f := fs.Lookup(name)
		if f == nil {
			if name == "h" || name == "help" {
				// The flag package defines -h/-help lazily at parse
				// time; pass the token through so fs.Parse prints the
				// command usage and returns flag.ErrHelp.
				flags = append(flags, arg)
				continue
			}
			return fail("flag provided but not defined: -%s", name)
		}
		if !hasValue {
			if bf, ok := f.Value.(boolFlag); ok && bf.IsBoolFlag() {
				// Bool flags never consume the next token.
				flags = append(flags, arg)
				continue
			}
			if i+1 >= len(args) {
				return fail("flag needs an argument: -%s", name)
			}
			i++
			flags = append(flags, arg, args[i])
			continue
		}
		flags = append(flags, arg) // "-flag=value"
	}
	// Reorder flags-then-positionals with an explicit "--" separator so
	// dash-prefixed positionals (e.g. after the original "--") survive
	// fs.Parse: the flag package consumes "--" and keeps everything after
	// it as positional arguments.
	reordered := flags
	if len(positional) > 0 {
		reordered = append(reordered, "--")
		reordered = append(reordered, positional...)
	}
	if err := fs.Parse(reordered); err != nil {
		return nil, err
	}
	return fs.Args(), nil
}

// flagExplicitlySet reports whether the named flag was explicitly passed on
// the command line during fs.Parse.
func flagExplicitlySet(fs *flag.FlagSet, name string) bool {
	found := false
	fs.Visit(func(f *flag.Flag) {
		if f.Name == name {
			found = true
		}
	})
	return found
}

// writeJSON writes v to w as indented JSON with a trailing newline: the
// machine-readable surface of the --json output flags.
func writeJSON(w io.Writer, v any) error {
	enc := json.NewEncoder(w)
	enc.SetIndent("", "  ")
	return enc.Encode(v)
}
