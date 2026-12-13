"""Local transcription with Cohere Transcribe 2 (open weights, Apache-2.0).

Drop-in replacement for the ElevenLabs Scribe call in transcribe.py. It takes a
mono 16 kHz wav and returns a dict shaped like a Scribe response, so that
pack_transcripts.py, render.py (captions) and timeline_view.py work unchanged:

    {"language_code": "en", "language_probability": None, "text": "...",
     "words": [{"text", "start", "end", "type": "word"|"spacing",
                "speaker_id": "speaker_0"}, ...]}

What differs from Scribe:
  - no diarization: every token is "speaker_0"
  - no audio events: there are no "(laughter)" / "(sigh)" entries
  - "spacing" entries are synthesized from the gaps between words
  - verbatim mode is always on, so "uh", "um" and repeated words are kept

Models:
    nano  -> CohereLabs/cohere-transcribe-2.0-nano  (450M, default)
    2b    -> CohereLabs/cohere-transcribe-2.0       (2B)
    or any Hugging Face id / local path of a compatible checkpoint.

Needs: transformers>=5.27.0, torch, and torchaudio (Python 3.11+). See README-COHERE.md.
"""

from __future__ import annotations

import os
import sys
import threading
import wave
from pathlib import Path

# Must be set before torch is imported: lets the Apple GPU backend fall back to
# the CPU for any op it does not implement instead of crashing.
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

MODEL_ALIASES = {
    "nano": "CohereLabs/cohere-transcribe-2.0-nano",
    "2b": "CohereLabs/cohere-transcribe-2.0",
    "full": "CohereLabs/cohere-transcribe-2.0",
}
DEFAULT_MODEL = "nano"
SAMPLE_RATE = 16000
# Audio is fed to the model in windows of about this many seconds (the model
# itself splits each window into <=35 s pieces). Bounds memory on long takes.
WINDOW_S = 300.0
SEARCH_S = 15.0
SPEAKER = "speaker_0"
DEVICES = ("auto", "mps", "cuda", "cpu")
DTYPE_NAMES = {
    "float32": "float32",
    "fp32": "float32",
    "float16": "float16",
    "fp16": "float16",
    "bfloat16": "bfloat16",
    "bf16": "bfloat16",
}


def resolve_model(name: str | None) -> str:
    name = (name or DEFAULT_MODEL).strip()
    return MODEL_ALIASES.get(name.lower(), name)


def _load_runtime():
    """Import torch, transformers, and torchaudio, or exit with install instructions."""
    missing = []
    try:
        import torch
    except ImportError:
        missing.append("torch")
        torch = None
    try:
        from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor
    except ImportError:
        missing.append("transformers>=5.27.0")
        AutoModelForSpeechSeq2Seq = AutoProcessor = None
    try:
        import torchaudio  # noqa: F401  (word timestamps need it)
    except ImportError:
        missing.append("torchaudio")
    if missing or torch is None:
        sys.exit(
            "Cohere backend needs Python 3.11+ and "
            + ", ".join(missing or ["torch", "transformers>=5.27.0", "torchaudio"])
            + ".\nInstall them with: uv sync --extra local --python 3.12"
        )
    return torch, AutoModelForSpeechSeq2Seq, AutoProcessor


def _normalize_choice(requested: str | None, default: str = "auto") -> str:
    return (requested or default).strip().lower()


def pick_device(requested: str | None = None) -> str:
    import torch

    choice = _normalize_choice(requested)
    if choice not in DEVICES:
        sys.exit(f"unknown device {requested!r}; use one of: {', '.join(DEVICES)}")
    if choice == "auto":
        if torch.backends.mps.is_available():
            return "mps"
        if torch.cuda.is_available():
            return "cuda"
        return "cpu"
    if choice == "mps" and not torch.backends.mps.is_available():
        print("  warning: mps requested but not available; using cpu", file=sys.stderr, flush=True)
        return "cpu"
    if choice == "cuda" and not torch.cuda.is_available():
        print("  warning: cuda requested but not available; using cpu", file=sys.stderr, flush=True)
        return "cpu"
    return choice


def pick_dtype(device: str, requested: str | None = None):
    import torch

    names = {
        "float32": torch.float32,
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
    }
    choice = _normalize_choice(requested)
    if choice != "auto":
        canonical = DTYPE_NAMES.get(choice)
        if canonical is None:
            sys.exit(
                f"unknown dtype {requested!r}; use one of: auto, float32, float16, bfloat16"
            )
        return names[canonical]
    # float32 everywhere by default: the nano model is small (about 2 GB in
    # fp32), and half precision on MPS can break the word-timing heads.
    # CUDA is the exception, where fp16 is the safe fast path.
    return torch.float16 if device == "cuda" else torch.float32


def _is_accelerator_error(err: Exception) -> bool:
    """True when retrying on CPU might help. Input and import errors will not."""
    return not isinstance(err, (ValueError, TypeError, KeyError, FileNotFoundError, ImportError))


def read_wav(path: Path):
    """Load a 16-bit mono 16 kHz wav (what extract_audio writes) as float32."""
    import numpy as np

    with wave.open(str(path), "rb") as w:
        if w.getframerate() != SAMPLE_RATE or w.getnchannels() != 1 or w.getsampwidth() != 2:
            raise ValueError(
                f"expected 16 kHz mono 16-bit wav, got {w.getframerate()} Hz, "
                f"{w.getnchannels()} ch, {w.getsampwidth() * 8}-bit"
            )
        raw = w.readframes(w.getnframes())
    return np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0


def split_points(audio, window_s: float = WINDOW_S, search_s: float = SEARCH_S) -> list[int]:
    """Sample indices where to cut a long take: the quietest 50 ms frame in the
    last search_s seconds of each window, so a cut never lands inside a word."""
    import numpy as np

    n = len(audio)
    if window_s <= search_s:
        raise ValueError("window_s must be longer than search_s")
    win = int(window_s * SAMPLE_RATE)
    search = int(search_s * SAMPLE_RATE)
    if n <= win + search:
        return [0, n]
    frame = int(0.05 * SAMPLE_RATE)
    if frame <= 0:
        raise ValueError("search frame is empty")
    points = [0]
    while n - points[-1] > win + search:
        lo = points[-1] + win - search
        hi = min(points[-1] + win, n)
        seg = audio[lo:hi]
        usable = len(seg) // frame
        if usable == 0:
            cut = hi
        else:
            rms = np.sqrt((seg[: usable * frame].reshape(usable, frame) ** 2).mean(axis=1))
            cut = lo + int(np.argmin(rms)) * frame + frame // 2
        # A cut that does not move forward would spin forever. Step to the
        # end of this window instead; that is still a quiet-region boundary.
        if cut <= points[-1]:
            cut = hi
        if cut <= points[-1] or cut >= n:
            break
        points.append(cut)
    if points[-1] != n:
        points.append(n)
    return points


def per_chunk_transcripts(transcripts, num_rows: int) -> list[str]:
    """One decoded string per chunk row.

    processor.decode returns a list for a batch and a single string when the
    batch has one row. A string for several rows would mean the chunks were
    collapsed before alignment, and only part of the window would be timed.
    """
    if isinstance(transcripts, str):
        texts = [transcripts]
    else:
        texts = [str(t) for t in transcripts]
    if len(texts) != num_rows:
        raise RuntimeError(
            f"decoder returned {len(texts)} text(s) for {num_rows} audio chunk(s); "
            "refusing to align a partial window"
        )
    return texts


def single_window_alignment(aligned) -> dict:
    """The one audio dict align_word_timestamps returns for this window.

    A dict is the single-string return. A one-item list is the batch return
    after audio_chunk_index has joined the model's internal <=35 s chunks.
    More than one item means that join did not happen; keeping [0] would drop
    the rest of the window.
    """
    audios = [aligned] if isinstance(aligned, dict) else list(aligned)
    if len(audios) != 1:
        raise RuntimeError(
            f"expected 1 aligned transcript for this window, got {len(audios)}. "
            "Long audio must be joined via audio_chunk_index; refusing to keep only the first chunk."
        )
    return audios[0]


class CohereEngine:
    """One loaded model. Load once, transcribe many files (batch mode)."""

    def __init__(self, model: str | None = None, device: str | None = None,
                 dtype: str | None = None, verbose: bool = True):
        torch, AutoModelForSpeechSeq2Seq, AutoProcessor = _load_runtime()

        self.model_id = resolve_model(model)
        self.device = pick_device(device)
        self.dtype = pick_dtype(self.device, dtype)
        self.verbose = verbose
        self._lock = threading.Lock()
        self._torch = torch
        if verbose:
            print(f"  loading {self.model_id} on {self.device} ({str(self.dtype).split('.')[-1]})"
                  " - first run downloads the weights", flush=True)
        self.processor = AutoProcessor.from_pretrained(self.model_id)
        # Load on CPU, then move. A failed .to(mps/cuda) must not leave self.model unset,
        # or the CPU fallback below has nothing to move.
        self.model = AutoModelForSpeechSeq2Seq.from_pretrained(
            self.model_id, dtype=self.dtype
        ).eval()
        if self.device != "cpu":
            try:
                self.model.to(self.device)
            except Exception as e:
                if not _is_accelerator_error(e):
                    raise
                self._fall_back_to_cpu(e)

    def _fall_back_to_cpu(self, err: Exception) -> None:
        print(f"  warning: {self.device} failed ({type(err).__name__}: {str(err)[:200]}); "
              "falling back to CPU in float32", file=sys.stderr, flush=True)
        self.device = "cpu"
        self.dtype = self._torch.float32
        self.model = self.model.to("cpu", dtype=self.dtype)

    def _run_window(self, samples, language: str | None) -> list[dict]:
        torch = self._torch
        inputs = self.processor.apply_transcription_request(
            samples, language=language, transcript_mode="verbatim"
        )
        # Snapshot before generate. The processor's internal <=35 s chunks are
        # joined back into one transcript only when align_word_timestamps sees
        # this index. Official contract: one decoded string per chunk row.
        raw_index = inputs.get("audio_chunk_index")
        chunk_index = None if raw_index is None else [tuple(pair) for pair in raw_index]
        num_rows = len(chunk_index) if chunk_index is not None else int(inputs["attention_mask"].shape[0])
        inputs = inputs.to(self.device, dtype=self.dtype)
        # audio_chunk_index is processor metadata, not a generate() argument. Passing
        # the whole batch through makes GenerationMixin reject it as an unused kwarg.
        model_inputs = {
            key: inputs[key]
            for key in ("input_features", "attention_mask", "decoder_input_ids")
            if key in inputs
        }
        with torch.inference_mode():
            out = self.model.generate(**model_inputs, return_alignment_logits=True)
        transcripts = per_chunk_transcripts(
            self.processor.decode(out.sequences, skip_special_tokens=True),
            num_rows,
        )
        aligned = single_window_alignment(self.processor.align_word_timestamps(
            transcripts,
            out.alignment_logits,
            inputs["attention_mask"],
            language=language,
            audio_chunk_index=chunk_index,
        ))
        if aligned.get("unaligned_words"):
            print(f"  warning: {len(aligned['unaligned_words'])} words could not be timed "
                  f"({aligned.get('alignment_error')}) and were dropped", file=sys.stderr, flush=True)
        return aligned["chunks"]

    def transcribe(self, wav_path: Path, language: str | None = None) -> dict:
        audio = read_wav(wav_path)
        points = split_points(audio)
        words: list[dict] = []
        for i, (a, b) in enumerate(zip(points[:-1], points[1:])):
            if b <= a:
                continue
            offset = a / SAMPLE_RATE
            if self.verbose and len(points) > 2:
                print(f"  window {i + 1}/{len(points) - 1}  ({offset:.0f}s-{b / SAMPLE_RATE:.0f}s)", flush=True)
            samples = audio[a:b]
            with self._lock:
                try:
                    chunks = self._run_window(samples, language)
                except Exception as e:
                    # Accelerator hiccup: redo this window on CPU and stay there.
                    # Value errors (bad language, bad audio) are raised as-is.
                    if self.device == "cpu" or not _is_accelerator_error(e):
                        raise
                    self._fall_back_to_cpu(e)
                    chunks = self._run_window(samples, language)
            for c in chunks:
                text = (c.get("text") or "").strip()
                timestamp = c.get("timestamp")
                if not text or not timestamp or len(timestamp) != 2:
                    continue
                start, end = timestamp
                words.append({"text": text, "start": start + offset, "end": end + offset})
        return to_scribe_json(words, language)


def to_scribe_json(words: list[dict], language: str | None) -> dict:
    """Word list -> Scribe-shaped response with synthesized spacing entries."""
    out: list[dict] = []
    prev_end: float | None = None
    for w in sorted(words, key=lambda w: (float(w["start"]), float(w["end"]))):
        start = round(float(w["start"]), 3)
        end = round(max(float(w["end"]), start), 3)
        if prev_end is not None and start > prev_end:
            out.append({"text": " ", "start": prev_end, "end": start,
                        "type": "spacing", "speaker_id": SPEAKER})
        out.append({"text": w["text"], "start": start, "end": end,
                    "type": "word", "speaker_id": SPEAKER})
        prev_end = max(end, prev_end or 0.0)
    return {
        "language_code": language or "auto",
        "language_probability": None,
        "text": " ".join(w["text"] for w in out if w["type"] == "word"),
        "words": out,
        "backend": "cohere-transcribe-2",
    }


_engines: dict[tuple, CohereEngine] = {}
_engines_lock = threading.Lock()


def get_engine(model: str | None = None, device: str | None = None,
               dtype: str | None = None, verbose: bool = True) -> CohereEngine:
    """Process-wide cache, so batch mode loads the weights once."""
    key = (resolve_model(model), _normalize_choice(device), _normalize_choice(dtype))
    with _engines_lock:
        if key not in _engines:
            _engines[key] = CohereEngine(model, device, dtype, verbose)
        return _engines[key]


def call_cohere(wav_path: Path, language: str | None = None, model: str | None = None,
                device: str | None = None, dtype: str | None = None,
                verbose: bool = True) -> dict:
    return get_engine(model, device, dtype, verbose).transcribe(wav_path, language)
