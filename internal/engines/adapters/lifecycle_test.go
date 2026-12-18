package adapters

import "testing"

func TestValidTransition(t *testing.T) {
	valid := []struct{ from, to InstanceState }{
		{StatePulling, StateStarting},
		{StateStarting, StateReady},
		{StateStarting, StateStopping},
		{StateStarting, StateCrashed},
		{StateReady, StateStopping},
		{StateReady, StateCrashed},
		{StateStopping, StateStopped},
		{StateStopping, StateCrashed},
	}
	for _, tc := range valid {
		if !ValidTransition(tc.from, tc.to) {
			t.Errorf("transition %s → %s should be valid", tc.from, tc.to)
		}
	}

	invalid := []struct{ from, to InstanceState }{
		{StatePulling, StateReady},
		{StatePulling, StateCrashed},
		{StateStarting, StatePulling},
		{StateStarting, StateStopped},
		{StateReady, StateStarting},
		{StateReady, StateStopped}, // must go through stopping
		{StateStopping, StateReady},
		{StateStopping, StateStarting},
		{StateStopped, StateStarting},
		{StateStopped, StateCrashed},
		{StateCrashed, StateStopped},
		{StateCrashed, StateReady},
		{InstanceState("bogus"), StateReady},
		{StateReady, InstanceState("bogus")},
	}
	for _, tc := range invalid {
		if ValidTransition(tc.from, tc.to) {
			t.Errorf("transition %s → %s should be invalid", tc.from, tc.to)
		}
	}
}
