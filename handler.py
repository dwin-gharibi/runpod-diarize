"""Serverless speaker diarization worker for RunPod.

Wraps `pyannote.audio` Pipeline to expose four tasks:

    * ``diarize``           – return speaker turns ``[{start, end, speaker, score}]``.
    * ``rttm``              – return canonical RTTM transcript.
    * ``transcribe_align``  – relabel an incoming list of whisper segments with
                              the majority-voted speaker (intersection-over-duration).
    * ``embed``             – per-speaker mean embeddings via ``pyannote.audio.Inference``.

Input shape mirrors the runpod-whisper worker (``audio_url`` / ``audio_b64`` /
``audio_urls`` / ``audios``). Output exposes segments, optional RTTM string,
optional embeddings and the detected number of speakers.

The pipeline cache key is ``(pipeline_name, device)`` so warm starts hit zero
cost. ``HF_TOKEN`` is required at runtime because pyannote ships its weights
under gated repos on the Hugging Face Hub.
"""

from __future__ import annotations

import base64
import io
import math
import os
import shutil
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import requests

try:
    import runpod
except Exception:
    runpod = None

try:
    import numpy as np
except Exception as exc:
    raise RuntimeError("numpy is required") from exc

try:
    import torch
except Exception:
    torch = None

try:
    import soundfile as sf
except Exception:
    sf = None

try:
    from pyannote.audio import Pipeline
except Exception:
    Pipeline = None

try:
    from pyannote.audio import Inference
except Exception:
    Inference = None




DEFAULT_PIPELINE = os.environ.get(
    "DIARIZE_PIPELINE", "pyannote/speaker-diarization-3.1"
)
DEFAULT_DEVICE = os.environ.get("DIARIZE_DEVICE", "cuda")

ALLOWED_PIPELINES = {
    "pyannote/speaker-diarization-3.1",
    "pyannote/speaker-diarization-3.0",
    "pyannote/speaker-diarization",
}

VALID_TASKS = {"diarize", "rttm", "transcribe_align", "embed"}




_PIPELINE_CACHE: Dict[Tuple[str, str], Any] = {}
_INFERENCE_CACHE: Dict[Tuple[str, str], Any] = {}


def get_pipeline(pipeline_name: str, device: str) -> Any:
    """Lazy-load and cache a pyannote pipeline keyed by (name, device)."""
    if Pipeline is None:
        raise RuntimeError(
            "pyannote.audio is not available. Install pyannote.audio>=3.1.0."
        )
    key = (pipeline_name, device)
    if key in _PIPELINE_CACHE:
        return _PIPELINE_CACHE[key]
    token = os.environ.get("HF_TOKEN")
    if not token:
        raise RuntimeError(
            "HF_TOKEN env var is required to download pyannote pipelines. "
            "Visit https://huggingface.co/pyannote/speaker-diarization-3.1 "
            "and accept the model card terms, then create a token."
        )
    pipe = Pipeline.from_pretrained(pipeline_name, use_auth_token=token)
    if torch is not None and device and device.startswith("cuda"):
        try:
            pipe.to(torch.device(device))
        except Exception:
            pass
    _PIPELINE_CACHE[key] = pipe
    return pipe


def get_inference(pipeline_name: str, device: str) -> Any:
    """Build an Inference handle for speaker embeddings."""
    if Inference is None:
        raise RuntimeError(
            "pyannote.audio.Inference is not available. Install pyannote.audio>=3.1.0."
        )
    key = (pipeline_name, device)
    if key in _INFERENCE_CACHE:
        return _INFERENCE_CACHE[key]
    token = os.environ.get("HF_TOKEN")
    inf = Inference(
        "pyannote/embedding", window="whole", use_auth_token=token, device=device
    )
    _INFERENCE_CACHE[key] = inf
    return inf




class InputError(ValueError):
    """Raised for malformed handler input."""


def _resolve_b64(data: str) -> bytes:
    if data.startswith("data:"):
        try:
            data = data.split(",", 1)[1]
        except IndexError as exc:
            raise InputError("Malformed data URI") from exc
    try:
        return base64.b64decode(data, validate=False)
    except Exception as exc:
        raise InputError(f"Invalid base64 audio data: {exc}") from exc


def _download(url: str, timeout: int = 120) -> bytes:
    resp = requests.get(url, timeout=timeout, stream=True)
    resp.raise_for_status()
    buf = io.BytesIO()
    for chunk in resp.iter_content(chunk_size=64 * 1024):
        if chunk:
            buf.write(chunk)
    return buf.getvalue()


def load_audio_bytes(spec: Any) -> Tuple[bytes, str]:
    """Resolve a single audio spec to (bytes, label)."""
    if isinstance(spec, str):
        if spec.startswith("http://") or spec.startswith("https://"):
            return _download(spec), spec
        return _resolve_b64(spec), "<b64>"
    if isinstance(spec, dict):
        kind = spec.get("type", "url")
        data = spec.get("data") or spec.get("url")
        if data is None:
            raise InputError("audio spec missing 'data'/'url'")
        if kind == "url":
            return _download(str(data)), str(data)
        if kind == "b64":
            return _resolve_b64(str(data)), "<b64>"
        if kind == "path":
            with open(str(data), "rb") as fh:
                return fh.read(), str(data)
        raise InputError(f"Unknown audio type: {kind!r}")
    raise InputError(f"Audio spec must be str or dict, got {type(spec).__name__}")


def write_temp_audio(data: bytes, suffix: str = ".wav") -> str:
    fd, path = tempfile.mkstemp(suffix=suffix)
    with os.fdopen(fd, "wb") as fh:
        fh.write(data)
    return path


def _iter_inputs(payload: Dict[str, Any]) -> Iterable[Tuple[str, Any]]:
    if "audio_url" in payload and payload["audio_url"] is not None:
        yield ("audio_url", payload["audio_url"])
    if "audio_b64" in payload and payload["audio_b64"] is not None:
        yield ("audio_b64", {"type": "b64", "data": payload["audio_b64"]})
    if "audio_urls" in payload:
        for u in payload.get("audio_urls") or []:
            yield ("audio_url", u)
    if "audios" in payload:
        for spec in payload.get("audios") or []:
            yield ("audio", spec)




def annotation_to_segments(annotation: Any) -> List[Dict[str, Any]]:
    """Serialize a pyannote Annotation to ``[{start, end, speaker, score}]``.

    The real ``Annotation.itertracks(yield_label=True)`` yields
    ``(Segment(start, end), track_id, label)``. Our mock matches that shape.
    """
    out: List[Dict[str, Any]] = []
    iter_tracks = getattr(annotation, "itertracks", None)
    if iter_tracks is None:
        return out
    for tup in iter_tracks(yield_label=True):
        try:
            segment, _track, label = tup
        except Exception:
            continue
        start = float(getattr(segment, "start", 0.0) or 0.0)
        end = float(getattr(segment, "end", 0.0) or 0.0)
        if end <= start:
            continue
        out.append(
            {
                "start": round(start, 3),
                "end": round(end, 3),
                "speaker": str(label),
                "score": 1.0,
            }
        )
    out.sort(key=lambda s: (s["start"], s["end"], s["speaker"]))
    return out


def annotation_to_rttm(annotation: Any, file_id: str = "audio") -> str:
    """Render an Annotation as canonical RTTM text.

    Format::

        SPEAKER {file_id} 1 {start:.3f} {duration:.3f} <NA> <NA> {speaker} <NA>

    One line per turn, sorted by start time. Trailing newline included.
    """
    segments = annotation_to_segments(annotation)
    lines: List[str] = []
    for seg in segments:
        start = float(seg["start"])
        dur = float(seg["end"]) - start
        if dur <= 0:
            continue
        lines.append(
            "SPEAKER {fid} 1 {start:.3f} {dur:.3f} <NA> <NA> {spk} <NA>".format(
                fid=file_id, start=start, dur=dur, spk=seg["speaker"]
            )
        )
    return "\n".join(lines) + ("\n" if lines else "")


def segments_to_rttm(segments: Sequence[Dict[str, Any]], file_id: str = "audio") -> str:
    """Same as ``annotation_to_rttm`` but starting from already-serialized turns."""
    lines: List[str] = []
    for seg in segments:
        start = float(seg["start"])
        dur = float(seg["end"]) - start
        if dur <= 0:
            continue
        lines.append(
            "SPEAKER {fid} 1 {start:.3f} {dur:.3f} <NA> <NA> {spk} <NA>".format(
                fid=file_id, start=start, dur=dur, spk=seg["speaker"]
            )
        )
    return "\n".join(lines) + ("\n" if lines else "")


def speakers_from_segments(segments: Sequence[Dict[str, Any]]) -> List[str]:
    """Return sorted unique speakers."""
    return sorted({str(s.get("speaker")) for s in segments if s.get("speaker")})




def _overlap(a0: float, a1: float, b0: float, b1: float) -> float:
    return max(0.0, min(a1, b1) - max(a0, b0))


def assign_speakers_to_segments(
    whisper_segments: Sequence[Dict[str, Any]],
    diarize_segments: Sequence[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """For each whisper segment, attach the speaker with the largest overlap.

    Intersection-over-duration majority vote: for each whisper turn ``[ws, we]``
    we sum, per diarization speaker, the overlap with each diarization turn,
    then argmax. Segments with no overlap get speaker ``None``.
    """
    out: List[Dict[str, Any]] = []
    for ws in whisper_segments:
        start = float(ws.get("start", 0.0) or 0.0)
        end = float(ws.get("end", 0.0) or 0.0)
        per_speaker: Dict[str, float] = {}
        for ds in diarize_segments:
            ov = _overlap(
                start,
                end,
                float(ds.get("start", 0.0) or 0.0),
                float(ds.get("end", 0.0) or 0.0),
            )
            if ov > 0.0:
                spk = str(ds.get("speaker") or "")
                per_speaker[spk] = per_speaker.get(spk, 0.0) + ov
        if per_speaker:
            best = max(per_speaker.items(), key=lambda kv: kv[1])
            speaker = best[0]
            duration = max(end - start, 1e-9)
            score = round(min(1.0, best[1] / duration), 3)
        else:
            speaker = None
            score = 0.0
        new = dict(ws)
        new["speaker"] = speaker
        new["speaker_score"] = score
        out.append(new)
    return out




def audio_duration_seconds(path: str) -> Optional[float]:
    """Best-effort audio duration in seconds. Returns ``None`` on failure."""
    if sf is None:
        return None
    try:
        info = sf.info(path)
        if getattr(info, "frames", 0) and getattr(info, "samplerate", 0):
            return float(info.frames) / float(info.samplerate)
    except Exception:
        return None
    return None




def _safe_speaker_kwargs(payload: Dict[str, Any]) -> Dict[str, Any]:
    """Build the dict of speaker hints to forward to ``pipeline(...)``.

    pyannote accepts ``num_speakers`` (exact), ``min_speakers`` and
    ``max_speakers`` (range). Pass only the ones the caller specified.
    """
    kw: Dict[str, Any] = {}
    ns = payload.get("num_speakers")
    if ns is not None:
        try:
            kw["num_speakers"] = int(ns)
        except Exception:
            pass
    mns = payload.get("min_speakers")
    if mns is not None:
        try:
            kw["min_speakers"] = int(mns)
        except Exception:
            pass
    mxs = payload.get("max_speakers")
    if mxs is not None:
        try:
            kw["max_speakers"] = int(mxs)
        except Exception:
            pass
    return kw


def run_pipeline(
    pipeline: Any, audio_path: str, speaker_kwargs: Dict[str, Any]
) -> Any:
    """Run pyannote on a local audio file path. Returns an Annotation-like."""
    if speaker_kwargs:
        return pipeline(audio_path, **speaker_kwargs)
    return pipeline(audio_path)


def compute_embeddings(
    inference: Any,
    audio_path: str,
    diarize_segments: Sequence[Dict[str, Any]],
) -> Dict[str, List[float]]:
    """Mean speaker embedding by averaging per-turn embeddings.

    ``Inference.crop(file, Segment)`` returns either a numpy array (window=
    'whole') or an iterable of frame-level vectors. We coerce to a 1-D
    embedding per turn, then average across the speaker's turns.
    """
    if inference is None:
        return {}
    try:
        from pyannote.core import Segment
    except Exception:
        Segment = None

    per_speaker: Dict[str, List[np.ndarray]] = {}
    for seg in diarize_segments:
        if Segment is None:
            continue
        try:
            window = Segment(float(seg["start"]), float(seg["end"]))
            emb = inference.crop(audio_path, window)
        except Exception:
            continue
        arr = np.asarray(emb).astype("float32")
        if arr.ndim > 1:
            arr = arr.mean(axis=0)
        per_speaker.setdefault(str(seg["speaker"]), []).append(arr)

    out: Dict[str, List[float]] = {}
    for spk, vecs in per_speaker.items():
        if not vecs:
            continue
        stacked = np.stack(vecs, axis=0)
        mean = stacked.mean(axis=0).astype("float32")
        out[spk] = [round(float(v), 6) for v in mean.tolist()]
    return out


def process_one(
    pipeline_name: str,
    device: str,
    kind: str,
    spec: Any,
    payload: Dict[str, Any],
    tasks: List[str],
) -> Dict[str, Any]:
    """End-to-end work for a single audio input."""
    item: Dict[str, Any] = {"input": {"kind": kind}}
    path: Optional[str] = None
    started = time.time()
    try:
        data, label = load_audio_bytes(spec)
        item["input"]["label"] = label
        path = write_temp_audio(data)

        pipeline = get_pipeline(pipeline_name, device)
        speaker_kwargs = _safe_speaker_kwargs(payload)

        t0 = time.time()
        annotation = run_pipeline(pipeline, path, speaker_kwargs)
        item["diarize_seconds"] = round(time.time() - t0, 3)

        segments = annotation_to_segments(annotation)
        speakers = speakers_from_segments(segments)

        item["segments"] = segments
        item["speakers"] = len(speakers)
        item["speaker_labels"] = speakers

        duration = audio_duration_seconds(path)
        if duration is not None:
            item["duration"] = round(duration, 3)

        if "rttm" in tasks:
            file_id = label if isinstance(label, str) and label else "audio"
            file_id = Path(file_id).stem or "audio"
            item["rttm"] = segments_to_rttm(segments, file_id=file_id)

        if "transcribe_align" in tasks:
            whisper_segments = payload.get("segments") or []
            if not isinstance(whisper_segments, list):
                whisper_segments = []
            item["aligned_segments"] = assign_speakers_to_segments(
                whisper_segments, segments
            )

        if "embed" in tasks:
            try:
                inference = get_inference(pipeline_name, device)
                item["embeddings"] = compute_embeddings(inference, path, segments)
            except Exception as exc:
                item["embeddings"] = {}
                item.setdefault("warnings", []).append(
                    f"embed failed: {type(exc).__name__}: {exc}"
                )

    except Exception as exc:
        item["error"] = f"{type(exc).__name__}: {exc}"
    finally:
        if path and os.path.exists(path):
            try:
                os.unlink(path)
            except OSError:
                pass
    item["elapsed_seconds"] = round(time.time() - started, 3)
    return item




def handler(event: Dict[str, Any]) -> Dict[str, Any]:
    payload = (event or {}).get("input") or {}

    pipeline_name = str(payload.get("pipeline", DEFAULT_PIPELINE))
    if pipeline_name not in ALLOWED_PIPELINES:
        return {
            "error": f"Unknown pipeline {pipeline_name!r}",
            "allowed": sorted(ALLOWED_PIPELINES),
        }
    device = str(payload.get("device", DEFAULT_DEVICE))

    tasks = payload.get("tasks") or ["diarize"]
    if isinstance(tasks, str):
        tasks = [tasks]
    bad = [t for t in tasks if t not in VALID_TASKS]
    if bad:
        return {
            "error": f"Unknown task(s): {bad}. Valid tasks: {sorted(VALID_TASKS)}"
        }

    max_inputs = int(payload.get("max_inputs", 16))
    inputs = list(_iter_inputs(payload))
    if not inputs:
        return {
            "error": "Provide audio_url, audio_b64, audio_urls, or audios."
        }
    if len(inputs) > max_inputs:
        return {
            "error": f"Too many inputs ({len(inputs)} > max_inputs={max_inputs})"
        }

    started = time.time()
    results: List[Dict[str, Any]] = []
    for kind, spec in inputs:
        results.append(
            process_one(pipeline_name, device, kind, spec, payload, list(tasks))
        )

    return {
        "results": results,
        "model": pipeline_name,
        "device": device,
        "tasks": list(tasks),
        "num_speakers": payload.get("num_speakers"),
        "min_speakers": payload.get("min_speakers"),
        "max_speakers": payload.get("max_speakers"),
        "elapsed_seconds": round(time.time() - started, 3),
    }


if __name__ == "__main__" and runpod is not None:
    runpod.serverless.start({"handler": handler})
