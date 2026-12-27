package acceptance

import (
	"encoding/json"
	"errors"
	"os"
	"strconv"
	"strings"
	"syscall"
	"testing"
	"time"
)

// errNoPIDLine marks a run summary without a pid line.
var errNoPIDLine = errors.New("no pid line in run output")

// TestAcceptanceS9SigKillNoOrphans proves the Pdeathsig supervision
// guarantee: SIGKILL to the manager leaves ZERO orphan engine processes —
// the kernel delivers the parent-death signal within 3 seconds — and
// `ps --json` reconciles the stale lease to an empty array.
func TestAcceptanceS9SigKillNoOrphans(t *testing.T) {
	s := newScenarioEnv(t)

	seedHubModelSet(t, s.env, "testorg", "tiny", "0123456789abcdef0123456789abcdef01234567", "f32", modelFixture(t))
	sets := listSets(t, s.env)
	if len(sets) != 1 {
		t.Fatalf("seeded %d sets, want 1", len(sets))
	}

	run := s.env.startCLI("run", sets[0].SetDigest, "--engine-bin", engineBinary(), "--ctx", "256")
	out := s.env.waitFor(t, run, "endpoint:", 180*time.Second)

	// The engine child PID from the run summary.
	enginePID, err := parsePIDLine(out)
	if err != nil {
		t.Fatalf("parse engine pid: %v\nstdout: %s", err, out)
	}
	if enginePID <= 0 {
		t.Fatalf("nonsensical engine pid %d", enginePID)
	}

	// One lease is live while the manager runs.
	leases := psLeases(t, s.env)
	if len(leases) != 1 {
		t.Fatalf("ps --json before SIGKILL = %d leases, want 1", len(leases))
	}

	// SIGKILL the manager: no cleanup handler can run.
	if err := run.cmd.Process.Signal(syscall.SIGKILL); err != nil {
		t.Fatalf("SIGKILL manager: %v", err)
	}
	_, _ = run.wait(30 * time.Second)

	// The kernel must deliver Pdeathsig: the engine is gone within 3s.
	deadline := time.Now().Add(3 * time.Second)
	alive := true
	pidText := strconv.Itoa(enginePID)
	for time.Now().Before(deadline) {
		if _, err := os.Stat("/proc/" + pidText); os.IsNotExist(err) {
			alive = false
			break
		}
		// An unreaped leader is dead once no worker threads remain.
		// The leader can reach zombie state before the last worker exits.
		if data, rerr := os.ReadFile("/proc/" + pidText + "/stat"); rerr == nil {
			line := string(data)
			fields := strings.Fields(line[strings.LastIndexByte(line, ')')+1:])
			if len(fields) > 17 && fields[0] == "Z" && (fields[17] == "0" || fields[17] == "1") {
				alive = false
				break
			}
		}
		time.Sleep(50 * time.Millisecond)
	}
	if alive {
		t.Errorf("engine pid %d survived a SIGKILLed manager by >3s (Pdeathsig failed; zero-orphan violated)", enginePID)
	}

	// ps reconciles the stale lease: PID+start-time no longer matches a
	// live engine, so the lease list is empty.
	res := s.env.runCLI(t, 30*time.Second, "ps", "--json")
	if res.code != 0 {
		t.Fatalf("ps --json after SIGKILL = %d\nstderr: %s", res.code, res.stderr)
	}
	var reconciled []json.RawMessage
	if err := json.Unmarshal([]byte(res.stdout), &reconciled); err != nil {
		t.Fatalf("parse ps --json: %v\noutput: %s", err, res.stdout)
	}
	if strings.TrimSpace(res.stdout) != "[]" || len(reconciled) != 0 {
		t.Errorf("ps --json after SIGKILL = %q, want []", res.stdout)
	}
}

// parsePIDLine extracts the engine PID from the run startup summary.
func parsePIDLine(out string) (int, error) {
	i := strings.Index(out, "pid:")
	if i < 0 {
		return 0, errNoPIDLine
	}
	rest := strings.TrimSpace(out[i+len("pid:"):])
	if j := strings.IndexAny(rest, " \n"); j >= 0 {
		rest = rest[:j]
	}
	return strconv.Atoi(rest)
}
