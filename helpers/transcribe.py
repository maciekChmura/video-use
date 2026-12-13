"""Transcribe a video with ElevenLabs Scribe or a local Cohere Transcribe 2 model.

Extracts mono 16kHz audio via ffmpeg, then either
  - elevenlabs: uploads to Scribe with verbatim + diarize + audio events +
    word-level timestamps, or
  - cohere: runs Cohere Transcribe 2 locally (verbatim, word-level timestamps,
    no diarization, no audio events) and writes a Scribe-shaped JSON.
Writes the result to <edit_dir>/transcripts/<video_stem>.json.

Backend: --backend, else TRANSCRIBE_BACKEND (env or .env), else elevenlabs when
ELEVENLABS_API_KEY is set, else cohere.

Cached: if the output file already exists, transcription is skipped.

Usage:
    python helpers/transcribe.py <video_path>
    python helpers/transcribe.py <video_path> --edit-dir /custom/edit
    python helpers/transcribe.py <video_path> --language en
    python helpers/transcribe.py <video_path> --num-speakers 2      (elevenlabs only)
    python helpers/transcribe.py <video_path> --backend cohere --model 2b
"""

from __future__ import annotations

import argparse
import array
import json
import math
import os
import subprocess
import sys
import tempfile
import time
import wave
from pathlib import Path

import requests


SCRIBE_URL = "https://api.elevenlabs.io/v1/speech-to-text"


def read_setting(name: str) -> str:
    """A setting from .env at the repo root, ./.env, or the environment ("" if unset)."""
    for candidate in [Path(__file__).resolve().parent.parent / ".env", Path(".env")]:
        if candidate.exists():
            for line in candidate.read_text().splitlines():
                line = line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                k, v = line.split("=", 1)
                if k.strip() == name and v.strip().strip('"').strip("'"):
                    return v.strip().strip('"').strip("'")
    return os.environ.get(name, "")


def load_api_key() -> str:
    v = read_setting("ELEVENLABS_API_KEY")
    if not v:
        sys.exit("ELEVENLABS_API_KEY not found in .env or environment "
                 "(or use the local backend: --backend cohere)")
    return v


BACKENDS = ("elevenlabs", "cohere")


def resolve_backend(explicit: str | None = None) -> str:
    """--backend, else TRANSCRIBE_BACKEND, else elevenlabs if a key exists, else cohere."""
    choice = (explicit or read_setting("TRANSCRIBE_BACKEND")).strip().lower()
    if choice:
        if choice not in BACKENDS:
            sys.exit(f"unknown backend {choice!r}; use one of: {', '.join(BACKENDS)}")
        return choice
    return "elevenlabs" if read_setting("ELEVENLABS_API_KEY") else "cohere"


def cohere_options(model: str | None = None, device: str | None = None,
                   dtype: str | None = None) -> dict:
    """Flags win over COHERE_MODEL / COHERE_DEVICE / COHERE_DTYPE settings."""
    return {
        "model": model or read_setting("COHERE_MODEL") or None,
        "device": device or read_setting("COHERE_DEVICE") or None,
        "dtype": dtype or read_setting("COHERE_DTYPE") or None,
    }


def count_audio_tracks(video_path: Path) -> int:
    """How many audio streams the container holds."""
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "a",
         "-show_entries", "stream=index", "-of", "csv=p=0", str(video_path)],
        capture_output=True, text=True,
    )
    return len([ln for ln in out.stdout.splitlines() if ln.strip()])


def peak_dbfs(wav_path: Path) -> float:
    """Peak level of a 16-bit PCM wav, in dBFS. -inf for digital silence."""
    peak = 0
    with wave.open(str(wav_path), "rb") as w:
        # A chunk at a time: batch mode runs several of these at once, and a two-hour
        # take is 230 MB of 16 kHz mono before the array copy doubles it.
        while frames := w.readframes(1 << 16):
            samples = array.array("h", frames)
            peak = max(peak, max(samples), -min(samples))
    return 20 * math.log10(peak / 32768) if peak > 0 else float("-inf")


def extract_audio(video_path: Path, dest: Path, audio_track: int = 0) -> None:
    cmd = [
        "ffmpeg", "-y", "-i", str(video_path),
        "-map", f"0:a:{audio_track}",
        "-vn", "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le",
        str(dest),
    ]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def call_scribe(
    audio_path: Path,
    api_key: str,
    language: str | None = None,
    num_speakers: int | None = None,
) -> dict:
    data: dict[str, str] = {
        "model_id": "scribe_v1",
        "diarize": "true",
        "tag_audio_events": "true",
        "timestamps_granularity": "word",
    }
    if language:
        data["language_code"] = language
    if num_speakers:
        data["num_speakers"] = str(num_speakers)

    with open(audio_path, "rb") as f:
        resp = requests.post(
            SCRIBE_URL,
            headers={"xi-api-key": api_key},
            files={"file": (audio_path.name, f, "audio/wav")},
            data=data,
            timeout=1800,
        )

    if resp.status_code != 200:
        raise RuntimeError(f"Scribe returned {resp.status_code}: {resp.text[:500]}")

    return resp.json()


def transcript_path(edit_dir: Path, video: Path, audio_track: int = 0) -> Path:
    """Where a video's transcript lands.

    The track belongs in the name, or a rerun with --audio-track hands back the transcript of
    the track it is meant to replace. Track 0 keeps the plain name, so transcripts made before
    the flag existed stay valid. Batch mode tests its cache with this too — one function, so
    the two cannot drift apart.
    """
    suffix = "" if audio_track == 0 else f".track{audio_track}"
    return edit_dir / "transcripts" / f"{video.stem}{suffix}.json"


def transcribe_one(
    video: Path,
    edit_dir: Path,
    api_key: str | None = None,
    language: str | None = None,
    num_speakers: int | None = None,
    verbose: bool = True,
    audio_track: int = 0,
    backend: str | None = None,
    cohere: dict | None = None,
) -> Path:
    """Transcribe a single video. Returns path to transcript JSON.

    Cached: returns existing path immediately if the transcript already exists.
    backend: "elevenlabs" or "cohere" (default: resolve_backend()). cohere: dict
    from cohere_options().
    """
    backend = backend or resolve_backend()
    transcripts_dir = edit_dir / "transcripts"
    transcripts_dir.mkdir(parents=True, exist_ok=True)
    out_path = transcript_path(edit_dir, video, audio_track)

    if out_path.exists():
        if verbose:
            print(f"cached: {out_path.name}")
        return out_path

    if verbose:
        print(f"  extracting audio from {video.name}", flush=True)

    n_tracks = count_audio_tracks(video)
    if n_tracks > 1 and verbose:
        print(f"  note: {video.name} has {n_tracks} audio tracks, using track "
              f"{audio_track + 1} (--audio-track to change)", flush=True)

    t0 = time.time()
    with tempfile.TemporaryDirectory() as tmp:
        audio = Path(tmp) / f"{video.stem}.wav"
        extract_audio(video, audio, audio_track)

        # Silence returns nothing (and Scribe bills it like speech), so catch
        # the wrong-track case before transcribing.
        peak = peak_dbfs(audio)
        if peak < -60.0:
            raise RuntimeError(
                f"track {audio_track + 1} of {video.name} is silent "
                f"(peak {peak:.1f} dBFS) - not transcribing. "
                + (f"The file has {n_tracks} audio tracks; try --audio-track "
                   + " or ".join(str(i) for i in range(n_tracks) if i != audio_track) + "."
                   if n_tracks > 1 else "Check the source audio.")
            )

        if backend == "cohere":
            from transcribe_cohere import call_cohere  # heavy deps: import lazily

            if verbose:
                print(f"  transcribing {video.stem}.wav locally (Cohere Transcribe 2)", flush=True)
            payload = call_cohere(audio, language, verbose=verbose, **(cohere or cohere_options()))
        else:
            size_mb = audio.stat().st_size / (1024 * 1024)
            if verbose:
                print(f"  uploading {video.stem}.wav ({size_mb:.1f} MB)", flush=True)
            payload = call_scribe(audio, api_key or load_api_key(), language, num_speakers)

    out_path.write_text(json.dumps(payload, indent=2))
    dt = time.time() - t0

    if verbose:
        kb = out_path.stat().st_size / 1024
        print(f"  saved: {out_path.name} ({kb:.1f} KB) in {dt:.1f}s")
        if isinstance(payload, dict) and "words" in payload:
            print(f"    words: {len(payload['words'])}")

    return out_path


def add_backend_args(ap: argparse.ArgumentParser) -> None:
    ap.add_argument("--backend", choices=BACKENDS, default=None,
                    help="Transcription backend (default: TRANSCRIBE_BACKEND, else elevenlabs "
                         "if ELEVENLABS_API_KEY is set, else cohere).")
    ap.add_argument("--model", default=None,
                    help="cohere backend: 'nano' (450M, default), '2b' (2B), or a HF id / path. "
                         "Env: COHERE_MODEL.")
    ap.add_argument("--device", default=None, choices=["auto", "mps", "cuda", "cpu"],
                    help="cohere backend: auto picks mps, then cuda, then cpu. Env: COHERE_DEVICE.")
    ap.add_argument("--dtype", default=None, choices=["auto", "float32", "float16", "bfloat16"],
                    help="cohere backend: auto = float32 (float16 on CUDA). Env: COHERE_DTYPE.")


def main() -> None:
    ap = argparse.ArgumentParser(description="Transcribe a video with ElevenLabs Scribe or local Cohere Transcribe 2")
    ap.add_argument("video", type=Path, help="Path to video file")
    ap.add_argument(
        "--edit-dir",
        type=Path,
        default=None,
        help="Edit output directory (default: <video_parent>/edit)",
    )
    ap.add_argument(
        "--language",
        type=str,
        default=None,
        help="Optional ISO language code (e.g., 'en'). Omit to auto-detect "
             "(cohere: pass it for clips shorter than ~4 s).",
    )
    ap.add_argument(
        "--num-speakers",
        type=int,
        default=None,
        help="Optional number of speakers when known. Improves diarization accuracy "
             "(elevenlabs only; the cohere backend does not diarize).",
    )
    add_backend_args(ap)
    ap.add_argument(
        "--audio-track",
        type=int,
        default=0,
        help="Zero-based audio track to transcribe. OBS writes the game on track 0 "
             "and the mic on track 1; without this ffmpeg applies its default audio "
             "stream selection, which picks the track with the most channels.",
    )
    args = ap.parse_args()

    video = args.video.resolve()
    if not video.exists():
        sys.exit(f"video not found: {video}")

    edit_dir = (args.edit_dir or (video.parent / "edit")).resolve()
    backend = resolve_backend(args.backend)
    api_key = load_api_key() if backend == "elevenlabs" else None
    if backend == "cohere" and args.num_speakers:
        print("note: --num-speakers is ignored by the cohere backend (no diarization)")

    transcribe_one(
        video=video,
        edit_dir=edit_dir,
        api_key=api_key,
        language=args.language,
        num_speakers=args.num_speakers,
        audio_track=args.audio_track,
        backend=backend,
        cohere=cohere_options(args.model, args.device, args.dtype),
    )


if __name__ == "__main__":
    main()
