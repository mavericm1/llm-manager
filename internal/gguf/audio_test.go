package gguf

import (
	"bytes"
	"testing"
)

func TestAudioProjector(t *testing.T) {
	b := newBuilder(Version3, 1, 5)
	b.kvString("general.architecture", "clip")
	b.kvBool("clip.has_audio_encoder", 1)
	b.kvString("clip.audio.projector_type", "lfm3a")
	b.kvBool("clip.has_gen_audio_encoder", 0)
	b.kvString("clip.gen.audio.projector_type", "lfm3a_gen")
	info, err := Parse(bytes.NewReader(b.bytes()), DefaultLimits())
	if err != nil || !info.AudioInput || info.AudioOutput || info.AudioType != "lfm3a" || info.AudioGenType != "lfm3a_gen" {
		t.Fatal(info, err)
	}
}

func TestAmbiguousProjector(t *testing.T) {
	for _, key := range []string{"clip.has_audio_encoder", "clip.has_vision_encoder", "clip.projector_type"} {
		b := newBuilder(Version3, 1, 5)
		b.kvString("general.architecture", "clip")
		b.kvBool("clip.has_audio_encoder", 1)
		b.kvString("clip.audio.projector_type", "lfm3a")
		b.kvBool("clip.has_vision_encoder", 1)
		b.kvBool(key, 1)
		info, err := Parse(bytes.NewReader(b.bytes()), DefaultLimits())
		if err != nil || info.AudioInput || info.VisionInput {
			t.Fatalf("ambiguous %s accepted: %+v %v", key, info, err)
		}
	}
}
