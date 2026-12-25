"""Read-only, offline transcription with a Qwen3-ASR-1.7B Core AI export.

The transcription frontend is deliberately separate from dense Qwen2. Neither
the weights nor the audio are part of the checkout. The only model format
accepted here has a trusted inventory, a fused decoder and int8 embeddings.
"""
from contextlib import ExitStack
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import wave

import numpy as np

from .coreai import Runtime


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify_bundle(root, expected):
    """Check all manifest paths, sizes and digests against an external pin."""
    try:
        return _verify_bundle(root, expected)
    except (KeyError, TypeError, AttributeError) as exc:
        raise ValueError("invalid ASR manifest or metadata") from exc


def _verify_bundle(root, expected):
    root = Path(root).resolve(strict=True)
    if (root / "echo-model.json").is_symlink():
        raise ValueError("unexpected symlink for ASR inventory")
    manifest = json.loads((root / "echo-model.json").read_text())
    if (manifest["modelID"] != "qwen3-asr-1.7b" or manifest["version"] != 1
            or manifest["sha256"] != expected):
        raise ValueError("unrecognized ASR bundle or digest")
    listed = set()
    recipe = hashlib.sha256()
    for entry in manifest["files"]:
        rel = entry["path"]
        asset = root / rel
        if (rel in listed or Path(rel).is_absolute() or ".." in Path(rel).parts
                or not asset.resolve(strict=True).is_relative_to(root)
                or not asset.is_file() or asset.is_symlink() or asset.stat().st_size != entry["bytes"]):
            raise ValueError("unexpected ASR package member")
        listed.add(rel)
        recipe.update(f"{rel}\t{entry['bytes']}\t{entry['sha256']}\n".encode())
    if recipe.hexdigest() != expected:
        raise ValueError("ASR inventory digest mismatch")
    consumed = {"metadata.json", "embed_tokens.safetensors", "tokenizer/tokenizer.json"}
    for sub in ("audio_encoder.aimodel", "decoder.aimodel"):
        if (root / sub).is_symlink() or not (root / sub).is_dir():
            raise ValueError("missing ASR program directory")
        for path in (root / sub).rglob("*"):
            if path.is_symlink():
                raise ValueError("unexpected symlink")
            if path.is_file():
                consumed.add(str(path.relative_to(root)))
    if not consumed <= listed:
        raise ValueError("unverified ASR asset")
    for entry in manifest["files"]:
        if sha(root / entry["path"]) != entry["sha256"]:
            raise ValueError("ASR file digest mismatch")
    meta = json.loads((root / "metadata.json").read_text())
    lang = meta["language"]
    if (meta["kind"] != "asr" or meta["source"]["hf_model_id"] != "Qwen/Qwen3-ASR-1.7B"
            or meta["compression"] != "enc-8bit-dec-6bit-lm6-emb-int8"
            or not lang["fused_decode"] or lang["max_context_length"] != 1024
            or lang["hidden_size"] != 2048 or lang["vocab_size"] != 151936
            or lang["argmax_block_size"] != 128
            or any(meta["asr"][k] != v for k, v in dict(
                window_frames=800, window_tokens=104, sample_rate=16000, n_fft=400,
                hop_length=160, n_mels=128).items())):
        raise ValueError("unsupported ASR configuration")
    return meta


def audio_file(path):
    try:
        stream = wave.open(str(path), "rb")
    except (wave.Error, EOFError) as exc:
        raise ValueError("invalid PCM WAV input") from exc
    with stream as wav:
        if ((wav.getnchannels(), wav.getframerate(), wav.getsampwidth()) != (1, 16000, 2)
                or not 0 < wav.getnframes() <= 16000*30):
            raise ValueError("use mono signed 16-bit PCM, 16 kHz, duration up to 30 seconds")
        pcm = np.frombuffer(wav.readframes(wav.getnframes()), dtype="<i2")
        if len(pcm) != wav.getnframes():
            raise ValueError("truncated WAV")
        return pcm.astype(np.float32) / 32768


@lru_cache(maxsize=1)
def mel_basis():
    # 128 area-normalized Slaney bands and a periodic Hann window.
    high = 15 + np.log(8) * 27 / np.log(6.4)
    mels = np.linspace(0, high, 130)
    edges = np.where(mels < 15, mels * (200/3), 1000 * 6.4 ** ((mels - 15) / 27))
    left, center, right = edges[:-2, None], edges[1:-1, None], edges[2:, None]
    hz = np.fft.rfftfreq(400, 1/16000)[None, :]
    tri = np.minimum((hz-left)/(center-left), (right-hz)/(right-center))
    filters = np.maximum(0, tri) * 2/(right-left)
    return filters.astype(np.float32), np.hanning(401)[:-1].astype(np.float32)


def features(pcm):
    """Whisper log-Mel frames packed into 8 x 100-frame encoder chunks."""
    if pcm.ndim != 1 or not 0 < len(pcm) <= 480000 or not np.isfinite(pcm).all():
        raise ValueError("invalid PCM")
    filters, window = mel_basis()
    audio = np.pad(pcm, (0, max(0, 16000-len(pcm))))
    framed = np.lib.stride_tricks.sliding_window_view(np.pad(audio, 200, mode="reflect"), 400)
    power = np.abs(np.fft.rfft(framed[::160][:-1] * window, axis=1))**2
    mel = np.log10(np.maximum(filters @ power.T, 1e-10))
    mel = (np.maximum(mel, mel.max()-8) + 4) / 4
    for start in range(0, mel.shape[1], 800):
        data = mel[:, start:start+800]
        n = data.shape[1]
        valid = (n//100)*13 + (n%100+7)//8
        packed = np.zeros((128, 800), dtype=np.float16)
        packed[:, :n] = data
        chunks = np.ascontiguousarray(packed.reshape(128, 8, 100).transpose(1, 0, 2)[:, None])
        mask = np.where(np.arange(104) < valid, 0, -40000).astype(np.float16)
        yield {"mel_chunks": chunks, "attention_mask": mask[None, None, None]}, valid


class Transcriber:
    """One trusted export. A fresh decoder state is allocated for every utterance."""

    def __init__(self, path, digest, *, encoders=("ane",)):
        from safetensors import safe_open
        from tokenizers import Tokenizer
        root = Path(path).resolve()
        self.meta = verify_bundle(root, digest)
        if not encoders or not set(encoders) <= {"cpu", "gpu", "ane"}:
            raise ValueError("specify supported encoder preferences")
        self.tokenizer = Tokenizer.from_file(str(root / "tokenizer/tokenizer.json"))
        self.prefix = self.tokenizer.encode("<|im_start|>system\n<|im_end|>\n<|im_start|>user\n").ids
        self.suffix = self.tokenizer.encode("<|im_end|>\n<|im_start|>assistant\n").ids
        self.context = self.meta["language"]["max_context_length"]
        self.resources = ExitStack()
        try:
            package = self.resources.enter_context(safe_open(root / "embed_tokens.safetensors", framework="np"))
            self.rows = package.get_slice("weight")
            self.scales = package.get_tensor("scale")
            if (self.rows.get_shape() != [151936, 2048] or self.rows.get_dtype() != "I8"
                    or self.scales.shape != (151936,) or self.scales.dtype != np.float16):
                raise ValueError("invalid row-quantized ASR embeddings")
            self.encoders = {}
            runtimes = {}
            for device in sorted(set(encoders) | {"ane"}):
                runtimes[device] = runtime = Runtime(device=device)
                self.resources.callback(runtime.close)
                if device in encoders:
                    encoder = runtime.load_prebuilt_sync(root / "audio_encoder.aimodel")
                    runtime.require(encoder, "main")
                    self.encoders[device] = runtime, encoder
            self.runtime = runtimes["ane"]
            self.decoder = self.runtime.load_prebuilt_sync(root / "decoder.aimodel")
            desc = self.runtime.describe(self.decoder)
            self.states = desc["states"]["extend_1024_8"]
            self.shapes = desc["inputs"]
            self.widths = [n for n in (64, 16, 8) if f"extend_1024_{n}" in self.shapes]
            for n in self.widths:
                key = f"extend_1024_{n}"
                if (desc["states"][key] != self.states or set(self.states) != {"key_cache", "value_cache"}
                        or set(self.shapes[key]) != {"transformer_input", "position_ids", "in_step", "target_pos_f16"}
                        or "next_token_pair" not in desc["outputs"][key]):
                    raise ValueError("incompatible decoder entries")
        except BaseException:
            self.close()
            raise

    def close(self):
        self.rows = self.decoder = None
        self.encoders = {}
        self.resources.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def encode(self, pcm, device):
        if device not in self.encoders:
            raise ValueError("encoder not loaded or transcriber closed")
        runtime, model = self.encoders[device]
        blocks = []
        for inputs, valid in features(pcm):
            y = runtime.launch_sync(model, inputs, entry="main")["audio_embeds"].numpy()
            if y.shape != (1, 104, 1, 2048) or y.dtype != np.float16 or not np.isfinite(y).all():
                raise RuntimeError("invalid audio encoder output")
            blocks.append(y[0, :valid, 0])
        return np.concatenate(blocks, axis=0)

    def _row(self, token):
        if not 0 <= token < len(self.scales):
            raise ValueError("ASR token outside vocabulary")
        data = self.rows[token:token+1][0].astype(np.float32)
        return (data * self.scales[token]).astype(np.float16)

    def _extend(self, history, state, offset, n, take):
        name = f"extend_1024_{n}"
        spec = self.shapes[name]
        inputs = {
            "transformer_input": history[offset:offset+n],
            "position_ids": np.arange(offset, offset+n, dtype=np.uint16),
            "in_step": np.array([offset], dtype=np.int32),
            "target_pos_f16": np.array([offset+take-1], dtype=np.float16),
        }
        bound = {k: a.reshape(spec[k]["shape"]) for k, a in inputs.items()}
        outputs = self.runtime.launch_sync(self.decoder, bound, entry=name, state=state)
        pair = outputs["next_token_pair"].numpy().reshape(-1)
        if len(pair) != 2 or not np.isfinite(pair).all():
            raise ValueError("decoder did not return a finite token pair")
        block, inner = (int(round(float(x))) for x in pair)
        stride = self.meta["language"]["argmax_block_size"]
        token = block * stride + inner
        if not (0 <= inner < stride and 0 <= token < len(self.scales)):
            raise ValueError("invalid decoder token pair")
        return token

    def decode(self, audio, limit=256):
        if self.decoder is None:
            raise RuntimeError("transcriber closed")
        if (audio.ndim != 2 or not len(audio) or audio.shape[1] != 2048
                or audio.dtype != np.float16 or not np.isfinite(audio).all()):
            raise ValueError("invalid ASR audio embeddings")
        asr = self.meta["asr"]
        header = self.prefix + [asr["audio_start_token_id"]]
        end = [asr["audio_end_token_id"]] + self.suffix
        length = len(header) + len(audio) + len(end)
        if limit < 1 or length + limit > self.context:
            raise ValueError("ASR request exceeds context")
        sequence = np.zeros((self.context, 2048), np.float16)
        sequence[:len(header)] = [self._row(t) for t in header]
        sequence[len(header):length-len(end)] = audio
        sequence[length-len(end):length] = [self._row(t) for t in end]
        state = self.runtime.make_state(self.decoder, "extend_1024_8")
        pos = 0
        while pos < length:
            width = next((w for w in self.widths if w <= length-pos), 8)
            take = min(width, length-pos)
            token = self._extend(sequence, state, pos, width, take)
            pos += take
        generated = []
        while token not in self.meta["language"]["eos_token_ids"]:
            if len(generated) == limit:
                raise RuntimeError("no end-of-speech token within budget")
            generated.append(token)
            sequence[pos] = self._row(token)
            # A fused 8-token call rewrites the aligned block. Retain the tail
            # of the prompt and all preceding tokens in the same block.
            token = self._extend(sequence, state, pos//8*8, 8, pos%8+1)
            pos += 1
        decoded = self.tokenizer.decode(generated, skip_special_tokens=False)
        _, marker, text = decoded.partition("<asr_text>")
        if not marker or not text.strip():
            raise RuntimeError("missing ASR output or language prefix")
        return text.strip(), generated

    def transcribe(self, pcm, device="ane"):
        return self.decode(self.encode(pcm, device))
