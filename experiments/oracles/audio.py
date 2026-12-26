"""Independent NumPy FFT reference for the Swift log-Mel frontend."""

import wave
from functools import lru_cache

import numpy as np


def audio_file(path):
    try:
        with wave.open(str(path), "rb") as wav:
            if (wav.getnchannels(), wav.getframerate(), wav.getsampwidth()) != (
                1,
                16000,
                2,
            ) or not 0 < wav.getnframes() <= 16000 * 30:
                raise ValueError("use mono signed 16-bit PCM, 16 kHz, duration up to 30 seconds")
            pcm = np.frombuffer(wav.readframes(wav.getnframes()), dtype="<i2")
            if len(pcm) != wav.getnframes():
                raise ValueError("truncated WAV")
            return pcm.astype(np.float32) / 32768
    except (wave.Error, EOFError) as exc:
        raise ValueError("invalid PCM WAV input") from exc


@lru_cache(maxsize=1)
def mel_basis():
    # 128 area-normalized Slaney bands and a periodic Hann window.
    high = 15 + np.log(8) * 27 / np.log(6.4)
    mels = np.linspace(0, high, 130)
    edges = np.where(mels < 15, mels * (200 / 3), 1000 * 6.4 ** ((mels - 15) / 27))
    left, center, right = edges[:-2, None], edges[1:-1, None], edges[2:, None]
    hz = np.fft.rfftfreq(400, 1 / 16000)[None, :]
    tri = np.minimum((hz - left) / (center - left), (right - hz) / (right - center))
    filters = np.maximum(0, tri) * 2 / (right - left)
    return filters.astype(np.float32), np.hanning(401)[:-1].astype(np.float32)


def features(pcm):
    """Whisper log-Mel frames packed into 8 x 100-frame encoder chunks."""
    if pcm.ndim != 1 or not 0 < len(pcm) <= 480000 or not np.isfinite(pcm).all():
        raise ValueError("invalid PCM")
    filters, window = mel_basis()
    audio = np.pad(pcm, (0, max(0, 16000 - len(pcm))))
    framed = np.lib.stride_tricks.sliding_window_view(np.pad(audio, 200, mode="reflect"), 400)
    power = np.abs(np.fft.rfft(framed[::160][:-1] * window, axis=1)) ** 2
    mel = np.log10(np.maximum(filters @ power.T, 1e-10))
    mel = (np.maximum(mel, mel.max() - 8) + 4) / 4
    for start in range(0, mel.shape[1], 800):
        data = mel[:, start : start + 800]
        n = data.shape[1]
        valid = (n // 100) * 13 + (n % 100 + 7) // 8
        packed = np.zeros((128, 800), dtype=np.float16)
        packed[:, :n] = data
        chunks = np.ascontiguousarray(packed.reshape(128, 8, 100).transpose(1, 0, 2)[:, None])
        mask = np.where(np.arange(104) < valid, 0, -40000).astype(np.float16)
        yield {"mel_chunks": chunks, "attention_mask": mask[None, None, None]}, valid
