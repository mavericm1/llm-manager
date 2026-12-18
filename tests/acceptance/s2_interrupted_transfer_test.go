package acceptance

import (
	"bytes"
	"strconv"
	"testing"
	"time"
)

// TestAcceptanceS2InterruptedTransferResume proves the transfer layer
// survives a mid-stream connection drop: the mock Hub declares the full
// Content-Length, writes exactly 50% of the model and drops the connection.
// The client must persist a .partial file at exactly that offset, resume
// with a Range request (answered 206), re-hash the full content and commit
// the set — leaving no .partial or bookkeeping behind.
func TestAcceptanceS2InterruptedTransferResume(t *testing.T) {
	s := newScenarioEnv(t)
	data := readFixture(t, modelFixture(t))
	half := int64(len(data) / 2)

	s.hub.addModel("testorg", "tiny", hubFile{Path: "stories260K-f32.gguf", Content: data})
	// The FIRST Range-less attempt truncates after exactly 50% of the
	// bytes; every later attempt serves normally (including Range).
	s.hub.setTruncate("stories260K-f32.gguf", half)

	res := s.env.runCLI(t, 120*time.Second, "pull", "hf:testorg/tiny")
	if res.code != 0 {
		t.Fatalf("pull = %d, want 0\nstdout: %s\nstderr: %s", res.code, res.stdout, res.stderr)
	}

	// The Hub observed exactly two attempts for the file: the truncated
	// full request, then the resume from the .partial offset.
	attempts := s.hub.rangeAttempts("stories260K-f32.gguf")
	if len(attempts) != 2 {
		t.Fatalf("hub saw %d resolve attempts (%q), want 2", len(attempts), attempts)
	}
	if attempts[0] != "" {
		t.Errorf("first attempt carried Range %q, want none (fresh full request)", attempts[0])
	}
	wantResume := "bytes=" + strconv.FormatInt(half, 10) + "-"
	if attempts[1] != wantResume {
		t.Errorf("resume attempt Range = %q, want %q (proves the .partial sat at exactly 50%%)", attempts[1], wantResume)
	}

	// No .partial or bookkeeping leftovers anywhere.
	assertNoPartialFiles(t, s.env)

	// The committed content is byte-identical to the fixture (full
	// re-hash happened: a corrupt resume would have failed the pull).
	sets := listSets(t, s.env)
	if len(sets) != 1 {
		t.Fatalf("list --json shows %d sets, want 1", len(sets))
	}
	member := sets[0].Members[0]
	committed := readCommittedMember(t, s.env, sets[0])
	if len(committed) != len(data) {
		t.Fatalf("committed member size = %d, want %d", len(committed), len(data))
	}
	if !bytes.Equal(committed, data) {
		t.Fatal("committed member differs from the fixture bytes")
	}
	if member.Size != int64(len(data)) {
		t.Errorf("member record size = %d, want %d", member.Size, len(data))
	}
}
