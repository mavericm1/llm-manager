package adapters

import (
	"errors"
	"fmt"
	"os"
)

// ValidateHost rejects empty hosts, whitespace and control characters so a
// host can safely become a single validated argv element (never a shell
// string; ARCHITECTURE.md §7 step 3).
func ValidateHost(host string) error {
	if host == "" {
		return errors.New("host is empty")
	}
	for i := 0; i < len(host); i++ {
		if host[i] <= 0x20 || host[i] == 0x7f {
			return fmt.Errorf("host %q contains whitespace or control characters", host)
		}
	}
	return nil
}

// SanitizedEnv builds the explicit minimal environment for an engine child
// process (ARCHITECTURE.md §7 step 3: "Sanitize inherited environment,
// especially loader overrides and tokens"). Only extra caller-supplied
// KEY=VALUE pairs plus HOME and TMPDIR (when set and non-empty) are included;
// LD_*, HF_TOKEN, bearer keys and all other inherited variables never leak.
func SanitizedEnv(extra ...string) []string {
	env := make([]string, 0, len(extra)+2)
	env = append(env, extra...)
	for _, key := range []string{"HOME", "TMPDIR"} {
		if v, ok := os.LookupEnv(key); ok && v != "" {
			env = append(env, key+"="+v)
		}
	}
	return env
}
