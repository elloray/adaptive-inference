# Offline speech recognition with Qwen3-ASR-1.7B

The [speech frontend](../adaptive_apple/qwen3_asr.py) consumes an existing,
trusted, quantized Core AI package. No model or recording is bundled or fetched.
The [Qwen2 fixture](QWEN2.md) remains the numerical regression test across
PyTorch CPU, PyTorch MPS and Core AI. The two workloads have different
tokenizers, graphs and state layouts.

## Requirements

Use the isolated [build setup](QWEN2.md#set-up-the-experiment) through
`python -m adaptive_apple.coreai.build "$D/native"`. The speech path needs
only the `device` extra. It uses neither PyTorch nor Transformers. Choose a
local APFS cache directory with free space for Core AI specialization.

The tested v1 package has model ID `qwen3-asr-1.7b`, source revision
`7278e1e70fe206f11671096ffdd38061171dd6e5` and compression
`enc-8bit-dec-6bit-lm6-emb-int8`. It includes `echo-model.json`,
`metadata.json`, `audio_encoder.aimodel`, `decoder.aimodel`,
`embed_tokens.safetensors` and `tokenizer/tokenizer.json`. A Hugging Face
configuration directory or a generic language-model checkpoint will not work.
Pass a trusted inventory SHA-256 from the distributor separately. The
inventory hashes each path, size and digest in order, separated by tabs
with a trailing newline per entry. Every listed file and every consumed
asset is checked before load. Leave the package read-only during inference.

## Transcribe

Use a mono, 16 kHz, signed PCM16 WAV of up to 30 seconds. Set `ASR` to the
package directory, `PIN` to the trusted digest and `WAV` to the input file.

```sh
python -m adaptive_inference transcribe "$ASR" "$WAV" --digest "$PIN" \
    --encoder ane --output "$D/diagnostics.json"
```

The CLI prints the transcript and writes only model identity, preferences,
duration and token count to the optional diagnostics file. Handle stdout as
private data. The command shares the benchmark lock. For multiple clips,
load once and use a separate state per utterance.

```python
from adaptive_apple.qwen3_asr import Transcriber, audio_file

with Transcriber(package, digest, encoders=("ane",)) as model:
    for path in files:
        text, ids = model.transcribe(audio_file(path))
```

The frontend computes 128 log-Mel bands and packs 8 chunks of 100 frames
per window. The encoder emits at most 104 audio tokens per window. It joins
only the valid embeddings and dequantizes the required text rows on demand.
The decoder extends a 1024-position context in blocks of 64, 16 or 8. Each
new token rewrites its aligned 8-position block including the retained
prompt tail. The fused output encodes the token's block and inner index.
The decoder must return the ASR marker and reach EOS within the token limit.

The two native KV buffers are created from the specialized Core AI function
descriptor. Matching the logical dimensions alone can give the wrong
interleave. The state stays native across launches and is discarded after
the utterance. This code never opens another decoder midway through a request.

## Validate and measure

Use an authorized local audio directory and a JSON object keyed by WAV
basenames. Each value needs `sha256` and `seconds`, plus an optional
English `reference`. Supply ASCII basenames beginning with a letter, digit
or underscore. Avoid private filenames since they occur in raw evidence.
Set `CLIPS`, `MANIFEST` and the names of the files to time.

```sh
python -m experiments.qwen_asr_bench "$ASR" --digest "$PIN" \
    --clips "$CLIPS" --manifest "$MANIFEST" --measure "$SHORT" "$LONG" \
    --minimum-transcriptions 20 --out "$D/speech"
python -m experiments.qwen_asr_report "$D/speech"
```

Open `speech/index.html` offline. The report auditor rechecks the full
rotation, durations, word and token counts, meter windows and summary. The
raw directory retains digests and edit counts in `asr.json`, individual
durations, `macmon.jsonl` and per-series `summary.json` and `summary.csv`.
Recomputing edit distances from scratch requires the original references,
audio and model. The report contains no transcript or reference text.
Use `--minimum-transcriptions 20` to require at least 20 completed requests
in every measured full-transcription window. The default time-only protocol
can complete only a few requests on long clips. With fewer than 20 samples
the nearest-rank P95 equals the maximum. Always check the displayed counts.
The report pairs each GPU and ANE observation with the same clip, phase and
round under CPU encoding, so energy reversals remain visible.

* The encoder is Core AI CPU-only, GPU-preferred or ANE-preferred. All
  transcripts use the same ANE-preferred decoder. On the tested M4 the
  CPU-only decoder failed specialization. A separate GPU-preferred load
  exceeded a 4 GiB resident-memory guard. This is a local resource limit,
  not proof that GPU specialization is unsupported.
* English WER sums word edits over all reference words, lowercasing and
  retaining internal apostrophes. Missing references contribute no words.
  Token comparisons include punctuation and language markers. Encoder L2
  uses the quantized Core AI CPU path as a comparator. No independent FP32
  ASR checkpoint is assumed or reconstructed.
* Three rotating rounds use at least 12 warmups, 450 ms of warmup and 3.6 s
  of measurement. Encoding starts from in-memory PCM and ends at the copied
  embeddings. Full transcription includes feature extraction, KV allocation,
  token selection and text decoding. Timing excludes disk I/O, digest checks
  and model initialization. Every full request checks its output ID digest.
* With macmon 0.12.3, the meter samples every 100 ms. Discard 300 ms at the
  start and 100 ms at the end. Require at least 10 valid observations when a
  meter is present. A gap can extend the same series by up to 12 seconds.
  The offline audit still rejects an incomplete window. Multiply mean chip watts by mean milliseconds per clip
  within each round. Report medians and ranges with no idle subtraction.
  Missing power stays unknown. System activity does not identify individual
  operators. These diagnostic comparisons never train the text router.
