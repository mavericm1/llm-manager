# llama.cpp audio and Realtime

The following routes are independent. The [OpenAI transcription](https://developers.openai.com/api/reference/resources/audio/subresources/transcriptions/methods/create/), [speech](https://developers.openai.com/api/reference/resources/audio/subresources/speech/methods/create/) and [WebSocket](https://developers.openai.com/api/docs/guides/realtime-websocket/) contracts describe the client side. The local subsets below require a provisioned model and its matching projector. The router never downloads either on demand.

| Method and public path | Selector and upstream | Media | Required evidence |
| --- | --- | --- | --- |
| POST `/v1/audio/transcriptions` | One multipart `model`, same upstream path | Multipart to JSON or SSE | Audio input, type `lfm3a` |
| POST `/v1/audio/speech` | JSON `model`, same upstream path | JSON to WAV or signed PCM16 | Audio generation, type `lfm3a_gen` |
| GET `/v1/realtime` | One URL-encoded `model` query value, same upstream path | HTTP/1.1 WebSocket, JSON conversation events | Streaming input, type `lfm3a` |

All three use the managed llama.cpp v1 adapter, GGUF architecture `lfm3`, a `clip` mmproj with modality-specific types and no generic projector type override, generation mode and no extra engine arguments. Require `clip.has_audio_encoder` and `clip.audio.projector_type` for input. Separately require `clip.has_gen_audio_encoder` and `clip.gen.audio.projector_type` for output. A vision projector alone proves neither capability. Use a compatible LFM3-Audio or Omni pair. The metadata checks cannot guarantee that two arbitrary files have compatible tensor dimensions or templates.

## Evidence

The thirteen [llama.cpp pins](../engine-native-matrix.md#source-pins) are b13449, b13494, b13665, b13673 and b13675–b13683, all r1. Each registers the three [literal routes](https://github.com/ggml-org/llama.cpp/blob/0e66caddc718cfabf35b7c04c4097a8cfa26eb4e/tools/server/server.cpp#L215-L220). Source comparisons covered route registration, the server handlers, projector keys and the LFM3 streaming encoder. The later builds add internal prompt hints and a transcription template option. See the [earlier audio conversion](https://github.com/ggml-org/llama.cpp/blob/0e66caddc718cfabf35b7c04c4097a8cfa26eb4e/tools/server/server-chat.cpp#L727-L833), [later handlers](https://github.com/ggml-org/llama.cpp/blob/d5805a310531ead22814f7be4c148252bb0bcb4b/tools/server/server-context.cpp#L6544-L6618), [projector selection](https://github.com/ggml-org/llama.cpp/blob/0e66caddc718cfabf35b7c04c4097a8cfa26eb4e/tools/mtmd/mtmd-model.cpp#L130-L152), [streaming types](https://github.com/ggml-org/llama.cpp/blob/0e66caddc718cfabf35b7c04c4097a8cfa26eb4e/tools/mtmd/mtmd.cpp#L6006-L6015) and [supported events](https://github.com/ggml-org/llama.cpp/blob/0e66caddc718cfabf35b7c04c4097a8cfa26eb4e/tools/server/README.md#L1686-L1719). Other model families and forks lack this combined review. See [other engines and voice operations](media-endpoints.md).

On b13449-r1 CPU AVX2, [the optional integration test](../../internal/app/expanded_real_test.go) ran a [tiny LFM3-Omni test pair](https://huggingface.co/ggml-org-dev/tinyLFM3-Omni-for-testing-gguf/tree/c35594d03f861e4b3fde97c28a609684e770565b) through the production router and supervisor. One process returned JSON containing `text` for a silent WAV, generated RIFF audio and exchanged `session.created`, `session.update` and `session.updated` over a WebSocket. These checks cover protocol behavior. They do not assess intelligibility, recognition accuracy, GPU performance or a complete live conversation. Set `LLMMGR_TEST_AUDIO_GGUF` and `LLMMGR_TEST_AUDIO_PROJECTOR` to absolute local paths and run `nix develop --command go test ./internal/app -run TestExpandedReal/audio -v` with the CPU AVX2 build present.

## Client examples

Use the public ID `audio` below or substitute your exposed ID. Omit the Authorization header on a keyless loopback router.

```bash
base=http://127.0.0.1:8080
curl -fsS "$base/v1/audio/transcriptions" -H "Authorization: Bearer $LLMMGR_API_KEY" \
  -F model=audio -F file=@sample.wav -F response_format=json
curl -fsS "$base/v1/audio/speech" -H "Authorization: Bearer $LLMMGR_API_KEY" \
  -H 'Content-Type: application/json' --output speech.wav \
  -d '{"model":"audio","voice":"female","input":"Hello.","response_format":"wav","stream_format":"audio"}'
```

Upload one nonempty file with a plain filename up to 255 bytes. Do not send filenames containing path separators or directory references. Optional text fields are `prompt`, `language`, `response_format=json` and `stream=true|false`. The engine decodes the file. The router checks the entire form, rejects duplicate fields and preserves the original boundary and payload under its normal body limits. Speech requires a model-provided voice name and input text. The default is WAV. Explicit `pcm` uses the model's sample rate, which can differ from 24 kHz. Only `stream_format=audio` is accepted. Voice enrollment, speaker files, URL inputs, MP3 output and SSE speech are unavailable.

For a server-side Python client with `websockets` installed, use the following handshake. No browser Origin, subprotocol or first-event model selection is accepted. Authentication and the exact ID must be available before admission. The engine initiates the session, so deferring model selection until a client event would invert that order.

```python
import json, os
from urllib.parse import urlencode
from websockets.sync.client import connect

url = "ws://127.0.0.1:8080/v1/realtime?" + urlencode({"model": "audio"})
key = os.getenv("LLMMGR_API_KEY")
headers = {"Authorization": f"Bearer {key}"} if key else {}
with connect(url, additional_headers=headers, compression=None, open_timeout=180) as ws:
    print(json.loads(ws.recv())["type"])
    ws.send(json.dumps({"type": "session.update", "session": {"type": "realtime",
                         "output_modalities": ["text"]}}))
    print(json.loads(ws.recv())["type"])
```

Send base64 mono PCM16 using `input_audio_buffer.append` at the negotiated rate. The engine owns event validation. The router checks the upstream handshake, forwards frames unchanged with bounded copy buffers and holds the resident until disconnect. A resident started under another alias returns HTTP 409. Close clients when finished. A live connection prevents idle eviction. The simulated tests also exercise close frames, failed upgrades, disconnect, blocked writes and shutdown.
