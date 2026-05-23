# runpod-diarize

Serverless GPU **speaker diarization** worker for [RunPod](https://www.runpod.io/), built on [`pyannote.audio`](https://github.com/pyannote/pyannote-audio). Answers *"who spoke when?"* and (optionally) combines its answer with a faster-whisper transcript to produce a speaker-labelled, time-aligned conversation.

---

## Features

- **GPU-accelerated diarization** via the `pyannote/speaker-diarization-3.1` pipeline (latest), with 3.0 and the legacy `pyannote/speaker-diarization` available as drop-in alternatives.
- **Speaker hints**: pin the exact `num_speakers`, or constrain a `min_speakers` / `max_speakers` range when you have prior knowledge.
- **RTTM export**: emit canonical [RTTM](https://catalog.ldc.upenn.edu/docs/LDC2004T12/RTTM-format-v13.pdf) so the output drops into existing speaker-diarization evaluation tooling (e.g. `pyannote.metrics`, `dscore`, `md-eval.pl`).
- **Whisper alignment**: pass in faster-whisper-style `segments` and the worker relabels each one with the majority-voted speaker (intersection-over-duration). Build chat-style transcripts in one round trip.
- **Speaker embeddings**: per-speaker mean embedding vector for downstream verification / clustering.
- **Multi-audio batching**: ship a list of URLs / base64 blobs; each gets its own result entry with per-item error capture.
- **Warm-start caching**: pipelines are keyed by `(name, device)` and reused across invocations.

---

## Pipelines

| Pipeline name                            | Notes                                                                 |
|------------------------------------------|----------------------------------------------------------------------|
| `pyannote/speaker-diarization-3.1` (default) | Latest. Best accuracy. Requires `HF_TOKEN` and accepting the model card. |
| `pyannote/speaker-diarization-3.0`       | Previous generation; useful if you've benchmarked against it.        |
| `pyannote/speaker-diarization` (legacy)  | The 2.x lineage. Still functional, lighter footprint.                |

All three are gated repos on the Hugging Face Hub — see the [`HF_TOKEN` setup](#hf_token-setup) section.

---

## Tasks

Choose any combination via the `tasks` array. Default is `["diarize"]`.

| Task                | Effect                                                                                       |
|---------------------|---------------------------------------------------------------------------------------------|
| `diarize`           | Always implied. Returns `segments: [{start, end, speaker, score}]` and the speaker count.    |
| `rttm`              | Adds an RTTM string under `rttm`. One line per turn, sorted by start time.                  |
| `transcribe_align`  | Takes a `segments` array (whisper-style `{start, end, text}`) and relabels each segment with the majority-voted speaker. Returns `aligned_segments`. |
| `embed`             | Adds an `embeddings` map keyed by speaker label. Each value is a mean embedding vector taken across that speaker's turns via `pyannote.audio.Inference`. |

---

## Input schema

Inputs follow the same shape as `runpod-whisper`:

```jsonc
{
  "input": {
    // ONE of (you can combine them):
    "audio_url": "https://…/clip.wav",
    "audio_b64": "<raw base64 or data:audio/wav;base64,…>",
    "audio_urls": ["https://…/a.wav", "https://…/b.wav"],
    "audios": [
      {"type": "url", "data": "https://…/c.wav"},
      {"type": "b64", "data": "…"},
      {"type": "path", "data": "/mnt/local.wav"}
    ],

    // Pipeline & device.
    "pipeline": "pyannote/speaker-diarization-3.1",
    "device":   "cuda",                // or "cpu"

    // Tasks (default ["diarize"]).
    "tasks": ["diarize", "rttm", "transcribe_align", "embed"],

    // Speaker hints (all optional).
    "num_speakers":  2,
    "min_speakers":  1,
    "max_speakers":  4,

    // Whisper-style segments for `transcribe_align`.
    "segments": [
      {"start": 0.0, "end": 1.5, "text": "hello there"}
    ],

    // Batch guardrail.
    "max_inputs": 16
  }
}
```

---

## Output schema

```jsonc
{
  "results": [
    {
      "input": {"kind": "audio_url", "label": "https://…/clip.wav"},
      "speakers": 2,
      "speaker_labels": ["SPEAKER_00", "SPEAKER_01"],
      "segments": [
        {"start": 0.0, "end": 2.0, "speaker": "SPEAKER_00", "score": 1.0},
        {"start": 2.0, "end": 3.5, "speaker": "SPEAKER_01", "score": 1.0},
        {"start": 3.5, "end": 5.0, "speaker": "SPEAKER_00", "score": 1.0}
      ],
      "rttm": "SPEAKER clip 1 0.000 2.000 <NA> <NA> SPEAKER_00 <NA>\n…",
      "aligned_segments": [
        {"start": 0.0, "end": 1.5, "text": "hello there",
         "speaker": "SPEAKER_00", "speaker_score": 1.0}
      ],
      "embeddings": {
        "SPEAKER_00": [0.012, -0.041, …],
        "SPEAKER_01": [0.103,  0.008, …]
      },
      "duration": 5.0,
      "diarize_seconds": 1.823,
      "elapsed_seconds": 2.115
    }
  ],
  "model": "pyannote/speaker-diarization-3.1",
  "device": "cuda",
  "tasks": ["diarize", "rttm"],
  "num_speakers": null,
  "min_speakers": null,
  "max_speakers": null,
  "elapsed_seconds": 2.118
}
```

`speakers` is the count of unique cluster IDs. `score` on each turn is reported as `1.0` because pyannote's diarization pipeline does not expose a per-turn confidence — the field is preserved for downstream consumers that expect it.

---

## Example payloads

### 1. Basic diarization

```json
{
  "input": {
    "audio_url": "https://github.com/openai/whisper/raw/main/tests/jfk.flac"
  }
}
```

### 2. Pin the speaker count

```json
{
  "input": {
    "audio_url": "https://example.com/two-person-call.wav",
    "num_speakers": 2
  }
}
```

### 3. Constrain a speaker range

```json
{
  "input": {
    "audio_url": "https://example.com/meeting.wav",
    "min_speakers": 3,
    "max_speakers": 6
  }
}
```

### 4. Diarize + RTTM

```json
{
  "input": {
    "audio_url": "https://example.com/podcast.wav",
    "tasks": ["diarize", "rttm"]
  }
}
```

### 5. Whisper-aligned chat transcript

```json
{
  "input": {
    "audio_url": "https://example.com/interview.wav",
    "tasks": ["diarize", "transcribe_align"],
    "segments": [
      {"start": 0.0, "end": 2.5, "text": "Welcome to the show."},
      {"start": 2.5, "end": 6.4, "text": "Thanks for having me on."},
      {"start": 6.4, "end": 9.1, "text": "Let's start with your background."}
    ]
  }
}
```

Each `aligned_segments` entry gains a `speaker` (e.g. `SPEAKER_00`) and `speaker_score` (fraction of the whisper segment's duration covered by that speaker).

### 6. Per-speaker embeddings

```json
{
  "input": {
    "audio_url": "https://example.com/two-person-call.wav",
    "tasks": ["diarize", "embed"],
    "num_speakers": 2
  }
}
```

### 7. Multi-audio batch

```json
{
  "input": {
    "audio_urls": [
      "https://example.com/a.wav",
      "https://example.com/b.wav",
      "https://example.com/c.wav"
    ],
    "tasks": ["diarize"]
  }
}
```

Per-item failures don't fail the batch — they surface as `{"error": "..."}` on that result element.

---

## `HF_TOKEN` setup

`pyannote.audio` ships its weights under **gated** Hugging Face repositories. You must do all three:

1. Visit each pipeline you intend to use and click **"Agree and access repository"**:
   - https://huggingface.co/pyannote/speaker-diarization-3.1
   - https://huggingface.co/pyannote/segmentation-3.0
   - (And, if you use the legacy pipelines, their respective pages.)
   - For the `embed` task: https://huggingface.co/pyannote/embedding
2. Create a **read** access token at https://huggingface.co/settings/tokens.
3. Set the token in your RunPod endpoint as the `HF_TOKEN` environment variable.

If `HF_TOKEN` is unset at runtime, the handler returns a clear error pointing you back here rather than crashing during pipeline load.

---

## Local testing

The unit tests stub out `pyannote.audio`, `torch`, and `soundfile` via `sys.modules` injection, so they run on a laptop (no GPU, no HF login):

```bash
python3 test_handler.py
# … ALL TESTS PASSED
```

Tests cover the `Annotation -> segments` serialization, the RTTM formatter (exact-string), the `transcribe_align` overlap math (including unbalanced splits and zero-overlap fallthrough), the audio-input dispatch (`audio_url` / `audio_b64` / `audio_urls` / `audios`), and `num_speakers` / `min_speakers` / `max_speakers` forwarding.

---

## Deployment

### RunPod Hub

1. Push this directory to a public Git repo (or RunPod's hub-managed source).
2. RunPod reads `.runpod/hub.json` to provision the endpoint with the four presets.
3. Open the endpoint's **Environment** tab and paste your Hugging Face token into `HF_TOKEN` — this is the only manual step.
4. Hit **Deploy**. The first request to each pipeline downloads weights to `HF_HOME=/root/.cache/huggingface` and caches them on the worker for the lifetime of the container.

### Manual Docker

```bash
docker build -t runpod-diarize .
docker run --gpus all \
  -e HF_TOKEN=hf_xxx \
  -e DIARIZE_PIPELINE=pyannote/speaker-diarization-3.1 \
  -p 8000:8000 \
  runpod-diarize
```

### CI / smoke tests

`.runpod/tests.json` defines eight smoke tests (single URL, multi-URL batch, RTTM, `num_speakers=2`, min/max range, `transcribe_align`, `embed`, legacy pipeline). They hit a public JFK clip — make sure your endpoint has `HF_TOKEN` populated before running them.

---

## File map

| Path                  | Purpose                                                     |
|-----------------------|------------------------------------------------------------|
| `handler.py`          | Worker entry point; all task logic lives here.              |
| `requirements.txt`    | Python deps (excludes torch/torchaudio which come from the CUDA wheel index inside the Dockerfile). |
| `Dockerfile`          | CUDA 12.1 + cuDNN 8 base, ffmpeg/libsndfile, pyannote stack. |
| `.runpod/hub.json`    | RunPod hub config with presets and env metadata.            |
| `.runpod/tests.json`  | Endpoint smoke tests.                                       |
| `test_handler.py`     | CPU-runnable unit tests (mocks pyannote/torch/soundfile).   |
| `README.md`           | This file.                                                  |
| `.gitignore`          | Standard Python + audio-artifact ignores.                   |

---

## License & attribution

This worker is glue code around upstream open-source models. Respect the [`pyannote.audio` license](https://github.com/pyannote/pyannote-audio/blob/develop/LICENSE.txt) and each pipeline's model card before commercial use.
