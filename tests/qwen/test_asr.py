"""ASR frontend, state and evidence tests without application files or an SDK."""
import hashlib
import json
import wave

import pytest

np = pytest.importorskip("numpy")
from adaptive_apple.qwen3_asr import Transcriber, audio_file, features, verify_bundle
from experiments.qwen_asr_bench import word_errors
from experiments.qwen_asr_report import details


@pytest.mark.parametrize("size,expected", [(1, [13]), (16000, [13]), (78507, [64]),
                                           (128000, [104]), (144960, [104, 14])])
def test_audio_boundaries(size, expected):
    results = list(features(np.zeros(size, np.float32)))
    assert [n for inputs, n in results] == expected
    for inputs, valid in results:
        mel, mask = inputs["mel_chunks"], inputs["attention_mask"]
        assert mel.shape == (8, 1, 128, 100) and mask.shape == (1, 1, 1, 104)
        assert mask.dtype == mel.dtype == np.float16
        assert np.isfinite(mel).all() and (mask[..., :valid] == 0).all()
        assert (mask[..., valid:] == -40000).all()
    with pytest.raises(ValueError):
        list(features(np.array([np.nan])))


def test_noncanonical_wave_is_rejected(tmp_path):
    path = tmp_path / "input.wav"
    path.write_bytes(b"RIFF")
    with pytest.raises(ValueError, match="invalid PCM"):
        audio_file(path)
    with wave.open(str(path), "wb") as stream:
        stream.setparams((1, 2, 8000, 0, "NONE", ""))
        stream.writeframes(bytes(320))
    with pytest.raises(ValueError, match="16 kHz"):
        audio_file(path)


def test_english_reference():
    assert word_errors("THE farmer's field", "The farmer’s field.") == (0, 3)
    assert word_errors("ONE two THREE", "One more than three") == (2, 3)
    with pytest.raises(ValueError):
        word_errors("", "missing")


def test_asr_comparison_needs_consistent_reference_and_complete_inputs():
    row = dict(id_digest="1"*64, tokens=11, audio_tokens=39, words=5, word_errors=0,
               encoder_l2_vs_coreai_cpu=0.)
    results = dict(cpu=row, gpu=dict(row), ane=dict(row, word_errors=1, id_digest="0"*64))
    data = dict(decoder="ane", model="d"*64, idle_subtracted=False, measured=["name.wav"],
                metadata=dict(source=dict(hf_model_id="Qwen/Qwen3-ASR-1.7B")),
                cases={"name.wav": dict(seconds=3., results=results)})
    clip = details(data)["name.wav"]
    assert clip["changed"] == [False, False, True] and clip["edits"] == [0, 0, 1]
    for override in (dict(words=6), dict(word_errors=-1), dict(tokens=0),
                     dict(audio_tokens=40), dict(encoder_l2_vs_coreai_cpu=float("nan"))):
        results["ane"] = dict(row, **override)
        with pytest.raises(ValueError):
            details(data)
    del results["ane"]
    with pytest.raises(ValueError):
        details(data)


def test_incomplete_or_replaced_package_fails_before_load(tmp_path):
    path = tmp_path / "echo-model.json"
    digest = hashlib.sha256(b"").hexdigest()
    path.write_text("{}")
    with pytest.raises(ValueError, match="manifest"):
        verify_bundle(tmp_path, digest)
    path.write_text(json.dumps(dict(modelID="qwen3-asr-1.7b", version=1, files=[], sha256=digest)))
    with pytest.raises(ValueError, match="unrecognized"):
        verify_bundle(tmp_path, "wrong")
    for component in ("audio_encoder", "decoder"):
        (tmp_path / (component + ".aimodel")).mkdir()
    with pytest.raises(ValueError, match="unverified"):
        verify_bundle(tmp_path, digest)


def test_speech_cli_does_not_save_recording_paths_or_text(tmp_path, monkeypatch, capsys):
    from contextlib import nullcontext
    import sys
    from adaptive_inference.__main__ import main
    from adaptive_inference import hardware
    from adaptive_apple import qwen3_asr
    out = tmp_path / "diagnostics.json"
    monkeypatch.setattr(hardware, "exclusive", nullcontext)
    monkeypatch.setattr(qwen3_asr, "audio_file", lambda p: np.zeros(16000, np.float32))
    digest = "d"*64

    class Model:
        def __init__(self, path, pin, encoders):
            assert pin == digest and encoders == ("cpu",)

        def transcribe(self, pcm, device):
            assert len(pcm) == 16000 and device == "cpu"
            return "text visible on stdout", [3, 4]

    monkeypatch.setattr(qwen3_asr, "Transcriber", lambda *a, **k: nullcontext(Model(*a, **k)))
    monkeypatch.setattr(sys, "argv", ["adaptive-inference", "transcribe", "package", "sample.wav",
                                     "--digest", digest, "--encoder", "cpu", "--output", str(out)])
    main()
    assert capsys.readouterr().out == "text visible on stdout\n"
    assert json.loads(out.read_text()) == dict(model=digest, seconds=1., tokens=2, encoder="cpu", decoder="ane")


def test_fused_decode_reuses_partial_block_but_not_state():
    t = Transcriber.__new__(Transcriber)
    t.context, t.widths = 1024, [64, 16, 8]
    t.meta = dict(asr=dict(audio_start_token_id=1, audio_end_token_id=2),
                  language=dict(eos_token_ids=[10]))
    t.prefix, t.suffix = [0], [3]
    t._row = lambda n: np.full(2048, n, np.float16)
    t.states = dict(key_cache=dict(shape=[1], dtype="float16"))

    class Host:
        make_state = staticmethod(lambda model, name: {"key_cache": np.zeros(1, np.float16)})
        decode = staticmethod(lambda ids, **kwargs: "language English<asr_text>test")

    t.runtime = t.tokenizer = t.decoder = Host()
    calls = []

    def extend(data, state, offset, width, count):
        calls.append((offset, width, count, state, data[offset:offset+width, 0].tolist()))
        return [5, 6, 10][(len(calls)-1) % 3]

    t._extend = extend
    for _ in range(2):
        assert t.decode(np.full((3, 2048), 4, np.float16)) == ("test", [5, 6])
    assert [call[:3] for call in calls[:3]] == [(0, 8, 7), (0, 8, 8), (8, 8, 1)]
    assert calls[1][4] == [0, 1, 4, 4, 4, 2, 3, 5]
    assert calls[0][3] is calls[1][3] and calls[0][3] is not calls[3][3]
    with pytest.raises(ValueError, match="embeddings"):
        t.decode(np.full((3, 2048), np.nan, np.float16))
    with pytest.raises(ValueError, match="context"):
        t.decode(np.ones((3, 2048), np.float16), limit=1024)
