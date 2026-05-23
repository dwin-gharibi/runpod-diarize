"""Offline / CPU-only unit tests for the RunPod diarize handler.

These tests must run *without* the real pyannote.audio, torch, or soundfile
installed, because GPU-only / gated-model deps would refuse to import on a
laptop. We therefore inject lightweight fakes into ``sys.modules`` *before*
importing ``handler`` so its ``try/except`` import probes pick up our mocks.

NumPy and requests stay real – NumPy is used by the overlap math and we don't
want ``MagicMock`` arithmetic; requests is monkey-patched only where a URL
fetch is exercised.

Run::

    python3 test_handler.py
"""

from __future__ import annotations

import io
import os
import sys
import types
import unittest
from typing import Any, Iterable, List, Tuple
from unittest.mock import MagicMock, patch




def _build_fake_pyannote() -> Tuple[Any, Any, Any]:
    """Build a fake pyannote.audio module with Pipeline + Inference + Segment."""

    class _Seg:
        def __init__(self, start: float, end: float) -> None:
            self.start = float(start)
            self.end = float(end)

    class _Annotation:
        """Minimal duck-type matching pyannote's Annotation interface."""

        def __init__(self, turns: Iterable[Tuple[float, float, str]]) -> None:
            self._turns: List[Tuple[_Seg, str, str]] = []
            for i, (s, e, lab) in enumerate(turns):
                self._turns.append((_Seg(s, e), f"track{i}", lab))

        def itertracks(self, yield_label: bool = False):
            for seg, track, label in self._turns:
                if yield_label:
                    yield (seg, track, label)
                else:
                    yield (seg, track)

    class _FakePipeline:
        """Stand-in for ``pyannote.audio.Pipeline``."""

        DEFAULT_TURNS = [
            (0.0, 2.0, "SPEAKER_00"),
            (2.0, 3.5, "SPEAKER_01"),
            (3.5, 5.0, "SPEAKER_00"),
        ]

        def __init__(self) -> None:
            self.last_call_args: dict = {}
            self.turns = list(self.DEFAULT_TURNS)

        @classmethod
        def from_pretrained(cls, name, use_auth_token=None, **kwargs):
            inst = cls()
            inst.name = name
            inst.token = use_auth_token
            return inst

        def to(self, device):
            self.device = device
            return self

        def __call__(self, audio_path, **kwargs):
            self.last_call_args = {
                "audio_path": audio_path,
                **kwargs,
            }
            return _Annotation(self.turns)

    class _FakeInference:
        """Stand-in for ``pyannote.audio.Inference``."""

        def __init__(self, model_name, **kwargs):
            self.model_name = model_name
            self.kwargs = kwargs

        def crop(self, audio_path, segment):
            import numpy as _np

            return _np.array(
                [segment.start, segment.end, segment.end - segment.start, 1.0],
                dtype="float32",
            )

    fake_audio = types.ModuleType("pyannote.audio")
    fake_audio.Pipeline = _FakePipeline
    fake_audio.Inference = _FakeInference

    fake_core = types.ModuleType("pyannote.core")
    fake_core.Segment = _Seg

    fake_pkg = types.ModuleType("pyannote")
    fake_pkg.audio = fake_audio
    fake_pkg.core = fake_core

    return fake_pkg, fake_audio, fake_core


_fake_pkg, _fake_audio, _fake_core = _build_fake_pyannote()
sys.modules.setdefault("pyannote", _fake_pkg)
sys.modules["pyannote.audio"] = _fake_audio
sys.modules["pyannote.core"] = _fake_core

_fake_torch = types.ModuleType("torch")
_fake_torch.device = lambda x: x
sys.modules.setdefault("torch", _fake_torch)

_fake_sf = types.ModuleType("soundfile")


class _SfInfo:
    def __init__(self, frames=16000 * 5, samplerate=16000):
        self.frames = frames
        self.samplerate = samplerate


def _sf_info(_path: str):
    return _SfInfo()


_fake_sf.info = _sf_info
sys.modules.setdefault("soundfile", _fake_sf)

sys.modules.setdefault("librosa", types.ModuleType("librosa"))

os.environ.setdefault("HF_TOKEN", "test-token")

import numpy

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import handler




class AnnotationSerializationTests(unittest.TestCase):
    """Verify ``annotation_to_segments`` matches pyannote's iter semantics."""

    def _make_annotation(self, turns):
        Ann = _fake_audio.Pipeline().__call__.__self__.__class__
        pipe = _fake_audio.Pipeline.from_pretrained("test")
        pipe.turns = turns
        return pipe("/dev/null")

    def test_orders_by_start_time(self):
        ann = self._make_annotation([
            (3.5, 5.0, "SPEAKER_00"),
            (0.0, 2.0, "SPEAKER_00"),
            (2.0, 3.5, "SPEAKER_01"),
        ])
        segs = handler.annotation_to_segments(ann)
        self.assertEqual(len(segs), 3)
        self.assertEqual(segs[0]["start"], 0.0)
        self.assertEqual(segs[0]["end"], 2.0)
        self.assertEqual(segs[0]["speaker"], "SPEAKER_00")
        self.assertEqual(segs[1]["speaker"], "SPEAKER_01")
        self.assertEqual(segs[2]["start"], 3.5)
        for s in segs:
            self.assertEqual(s["score"], 1.0)

    def test_drops_zero_duration_turns(self):
        ann = self._make_annotation([
            (1.0, 1.0, "SPEAKER_00"),
            (1.0, 2.0, "SPEAKER_01"),
        ])
        segs = handler.annotation_to_segments(ann)
        self.assertEqual(len(segs), 1)
        self.assertEqual(segs[0]["speaker"], "SPEAKER_01")

    def test_handles_no_itertracks(self):
        self.assertEqual(handler.annotation_to_segments(object()), [])


class RttmFormatterTests(unittest.TestCase):
    """Exact-string comparison against the canonical RTTM layout."""

    def test_format_exact(self):
        segments = [
            {"start": 0.0, "end": 2.0, "speaker": "SPEAKER_00"},
            {"start": 2.0, "end": 3.5, "speaker": "SPEAKER_01"},
            {"start": 3.5, "end": 5.25, "speaker": "SPEAKER_00"},
        ]
        rttm = handler.segments_to_rttm(segments, file_id="jfk")
        expected = (
            "SPEAKER jfk 1 0.000 2.000 <NA> <NA> SPEAKER_00 <NA>\n"
            "SPEAKER jfk 1 2.000 1.500 <NA> <NA> SPEAKER_01 <NA>\n"
            "SPEAKER jfk 1 3.500 1.750 <NA> <NA> SPEAKER_00 <NA>\n"
        )
        self.assertEqual(rttm, expected)

    def test_empty_segments(self):
        self.assertEqual(handler.segments_to_rttm([], file_id="x"), "")

    def test_skips_degenerate_durations(self):
        segments = [
            {"start": 1.0, "end": 1.0, "speaker": "S"},
            {"start": 2.0, "end": 3.0, "speaker": "T"},
        ]
        rttm = handler.segments_to_rttm(segments, file_id="x")
        self.assertEqual(rttm.count("\n"), 1)
        self.assertIn("SPEAKER x 1 2.000 1.000 <NA> <NA> T <NA>", rttm)


class TranscribeAlignTests(unittest.TestCase):
    """Intersection-over-duration majority vote between whisper + pyannote."""

    def test_full_overlap_single_speaker(self):
        whisper = [{"start": 0.0, "end": 2.0, "text": "hello"}]
        diarize = [{"start": 0.0, "end": 2.0, "speaker": "SPEAKER_00"}]
        out = handler.assign_speakers_to_segments(whisper, diarize)
        self.assertEqual(len(out), 1)
        self.assertEqual(out[0]["speaker"], "SPEAKER_00")
        self.assertEqual(out[0]["text"], "hello")
        self.assertAlmostEqual(out[0]["speaker_score"], 1.0)

    def test_majority_vote_picks_larger_overlap(self):
        whisper = [{"start": 0.0, "end": 4.0, "text": "uneven"}]
        diarize = [
            {"start": 0.0, "end": 1.5, "speaker": "SPEAKER_00"},
            {"start": 1.5, "end": 4.0, "speaker": "SPEAKER_01"},
        ]
        out = handler.assign_speakers_to_segments(whisper, diarize)
        self.assertEqual(out[0]["speaker"], "SPEAKER_01")
        self.assertAlmostEqual(out[0]["speaker_score"], 0.625, places=3)

    def test_no_overlap_returns_none_speaker(self):
        whisper = [{"start": 10.0, "end": 12.0, "text": "lonely"}]
        diarize = [{"start": 0.0, "end": 5.0, "speaker": "SPEAKER_00"}]
        out = handler.assign_speakers_to_segments(whisper, diarize)
        self.assertIsNone(out[0]["speaker"])
        self.assertEqual(out[0]["speaker_score"], 0.0)

    def test_multiple_turns_aggregate_per_speaker(self):
        whisper = [{"start": 0.0, "end": 3.0, "text": "x"}]
        diarize = [
            {"start": 0.0, "end": 0.5, "speaker": "SPEAKER_00"},
            {"start": 0.5, "end": 1.3, "speaker": "SPEAKER_01"},
            {"start": 1.3, "end": 1.8, "speaker": "SPEAKER_00"},
        ]
        out = handler.assign_speakers_to_segments(whisper, diarize)
        self.assertEqual(out[0]["speaker"], "SPEAKER_00")
        self.assertAlmostEqual(out[0]["speaker_score"], 0.333, places=3)


class SpeakerKwargsTests(unittest.TestCase):
    """Ensure ``num_speakers`` / ``min_speakers`` / ``max_speakers`` get forwarded."""

    def test_num_speakers_only(self):
        kw = handler._safe_speaker_kwargs({"num_speakers": 3})
        self.assertEqual(kw, {"num_speakers": 3})

    def test_range_only(self):
        kw = handler._safe_speaker_kwargs({"min_speakers": 2, "max_speakers": 5})
        self.assertEqual(kw, {"min_speakers": 2, "max_speakers": 5})

    def test_none_means_omitted(self):
        kw = handler._safe_speaker_kwargs(
            {"num_speakers": None, "min_speakers": None, "max_speakers": None}
        )
        self.assertEqual(kw, {})

    def test_string_inputs_coerced(self):
        kw = handler._safe_speaker_kwargs(
            {"num_speakers": "4", "min_speakers": "1", "max_speakers": "9"}
        )
        self.assertEqual(kw, {"num_speakers": 4, "min_speakers": 1, "max_speakers": 9})

    def test_forwarded_to_pipeline(self):
        pipe = _fake_audio.Pipeline.from_pretrained("test")
        pipe.turns = [(0.0, 1.0, "SPEAKER_00")]
        kwargs = {"num_speakers": 2}
        handler.run_pipeline(pipe, "/tmp/audio.wav", kwargs)
        self.assertEqual(pipe.last_call_args.get("num_speakers"), 2)


class InputDispatchTests(unittest.TestCase):
    """audio_url / audio_b64 / audio_urls / audios all resolve."""

    def setUp(self):
        self._dl_patch = patch.object(handler, "_download", return_value=b"FAKE_WAV")
        self._dl_patch.start()
        handler._PIPELINE_CACHE.clear()

    def tearDown(self):
        self._dl_patch.stop()

    def test_audio_url_single(self):
        ev = {"input": {"audio_url": "https://x/y.wav"}}
        out = handler.handler(ev)
        self.assertEqual(len(out["results"]), 1)
        self.assertEqual(out["results"][0]["input"]["kind"], "audio_url")
        self.assertEqual(out["results"][0]["input"]["label"], "https://x/y.wav")
        self.assertNotIn("error", out["results"][0])

    def test_audio_b64(self):
        import base64 as _b64
        b64 = _b64.b64encode(b"FAKE_WAV").decode("ascii")
        ev = {"input": {"audio_b64": b64}}
        out = handler.handler(ev)
        self.assertEqual(out["results"][0]["input"]["kind"], "audio_b64")

    def test_audio_urls_list(self):
        ev = {
            "input": {
                "audio_urls": ["https://x/a.wav", "https://x/b.wav"],
            }
        }
        out = handler.handler(ev)
        self.assertEqual(len(out["results"]), 2)
        self.assertEqual(out["results"][0]["input"]["label"], "https://x/a.wav")
        self.assertEqual(out["results"][1]["input"]["label"], "https://x/b.wav")

    def test_audios_mixed_specs(self):
        import base64 as _b64
        b64 = _b64.b64encode(b"FAKE_WAV").decode("ascii")
        ev = {
            "input": {
                "audios": [
                    {"type": "url", "data": "https://x/c.wav"},
                    {"type": "b64", "data": b64},
                ]
            }
        }
        out = handler.handler(ev)
        self.assertEqual(len(out["results"]), 2)
        kinds = [r["input"]["kind"] for r in out["results"]]
        self.assertEqual(kinds, ["audio", "audio"])

    def test_missing_input_returns_error(self):
        out = handler.handler({"input": {}})
        self.assertIn("error", out)

    def test_unknown_pipeline_returns_error(self):
        out = handler.handler({"input": {
            "audio_url": "https://x/y.wav",
            "pipeline": "pyannote/does-not-exist",
        }})
        self.assertIn("error", out)
        self.assertIn("allowed", out)

    def test_unknown_task_returns_error(self):
        out = handler.handler({"input": {
            "audio_url": "https://x/y.wav",
            "tasks": ["diarize", "moonwalk"],
        }})
        self.assertIn("error", out)


class RttmOutputTaskTests(unittest.TestCase):
    """End-to-end: when ``tasks`` includes ``rttm``, the result carries RTTM text."""

    def setUp(self):
        self._dl_patch = patch.object(handler, "_download", return_value=b"FAKE_WAV")
        self._dl_patch.start()
        handler._PIPELINE_CACHE.clear()

    def tearDown(self):
        self._dl_patch.stop()

    def test_rttm_included(self):
        out = handler.handler({"input": {
            "audio_url": "https://x/jfk.wav",
            "tasks": ["diarize", "rttm"],
        }})
        r = out["results"][0]
        self.assertIn("rttm", r)
        self.assertIn("SPEAKER ", r["rttm"])
        self.assertEqual(r["rttm"].count("\n"), 3)
        self.assertIn("SPEAKER jfk 1 0.000 2.000", r["rttm"])


class TranscribeAlignTaskTests(unittest.TestCase):
    """End-to-end: ``transcribe_align`` task labels caller-provided segments."""

    def setUp(self):
        self._dl_patch = patch.object(handler, "_download", return_value=b"FAKE_WAV")
        self._dl_patch.start()
        handler._PIPELINE_CACHE.clear()

    def tearDown(self):
        self._dl_patch.stop()

    def test_aligned_segments_present(self):
        whisper_segments = [
            {"start": 0.0, "end": 1.5, "text": "hello there"},
            {"start": 2.0, "end": 3.0, "text": "general"},
            {"start": 4.0, "end": 5.0, "text": "kenobi"},
        ]
        out = handler.handler({"input": {
            "audio_url": "https://x/y.wav",
            "tasks": ["diarize", "transcribe_align"],
            "segments": whisper_segments,
        }})
        r = out["results"][0]
        self.assertIn("aligned_segments", r)
        self.assertEqual(len(r["aligned_segments"]), 3)
        self.assertEqual(r["aligned_segments"][0]["speaker"], "SPEAKER_00")
        self.assertEqual(r["aligned_segments"][0]["text"], "hello there")
        self.assertEqual(r["aligned_segments"][1]["speaker"], "SPEAKER_01")
        self.assertEqual(r["aligned_segments"][2]["speaker"], "SPEAKER_00")


class EmbedTaskTests(unittest.TestCase):
    """``embed`` task should populate one vector per detected speaker."""

    def setUp(self):
        self._dl_patch = patch.object(handler, "_download", return_value=b"FAKE_WAV")
        self._dl_patch.start()
        handler._PIPELINE_CACHE.clear()
        handler._INFERENCE_CACHE.clear()

    def tearDown(self):
        self._dl_patch.stop()

    def test_embeddings_per_speaker(self):
        out = handler.handler({"input": {
            "audio_url": "https://x/y.wav",
            "tasks": ["diarize", "embed"],
        }})
        r = out["results"][0]
        self.assertIn("embeddings", r)
        self.assertEqual(set(r["embeddings"].keys()), {"SPEAKER_00", "SPEAKER_01"})
        for vec in r["embeddings"].values():
            self.assertEqual(len(vec), 4)
            self.assertTrue(all(isinstance(v, float) for v in vec))


class HandlerEnvelopeTests(unittest.TestCase):
    """Top-level keys consistent with the whisper worker."""

    def setUp(self):
        self._dl_patch = patch.object(handler, "_download", return_value=b"FAKE_WAV")
        self._dl_patch.start()
        handler._PIPELINE_CACHE.clear()

    def tearDown(self):
        self._dl_patch.stop()

    def test_envelope_contains_model_and_tasks(self):
        out = handler.handler({"input": {
            "audio_url": "https://x/y.wav",
            "pipeline": "pyannote/speaker-diarization-3.1",
            "num_speakers": 2,
        }})
        self.assertEqual(out["model"], "pyannote/speaker-diarization-3.1")
        self.assertEqual(out["tasks"], ["diarize"])
        self.assertEqual(out["num_speakers"], 2)
        self.assertIn("elapsed_seconds", out)


def main() -> int:
    loader = unittest.TestLoader()
    suite = unittest.TestSuite()
    for cls in (
        AnnotationSerializationTests,
        RttmFormatterTests,
        TranscribeAlignTests,
        SpeakerKwargsTests,
        InputDispatchTests,
        RttmOutputTaskTests,
        TranscribeAlignTaskTests,
        EmbedTaskTests,
        HandlerEnvelopeTests,
    ):
        suite.addTests(loader.loadTestsFromTestCase(cls))
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    if not result.wasSuccessful():
        return 1
    print("ALL TESTS PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
