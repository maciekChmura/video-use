# video-use with local transcription (Cohere Transcribe 2)

This fork of [browser-use/video-use](https://github.com/browser-use/video-use) can transcribe on your own machine with
[Cohere Transcribe 2](https://huggingface.co/CohereLabs/cohere-transcribe-2.0) (open weights, Apache-2.0) instead of calling
ElevenLabs Scribe. No API key, no upload. Everything downstream (`pack_transcripts.py`, captions in `render.py`,
`timeline_view.py`) is unchanged: the Cohere backend writes the same JSON shape as Scribe.

## Install on an Apple Silicon Mac

```bash
# 1. tools
brew install ffmpeg uv

# 2. get the code (this fork already includes the local backend)
git clone https://github.com/maciekChmura/video-use ~/Developer/video-use

# 3. Python deps. The local backend needs Python 3.11+ (uv downloads it if needed)
cd ~/Developer/video-use
uv sync --extra local --python 3.12
#    without uv:  python3.12 -m venv .venv && source .venv/bin/activate && pip install -e ".[local]"

# 4. choose the local backend
cp .env.example .env
printf 'TRANSCRIBE_BACKEND=cohere\n' >> .env

# 5. register the skill with Claude Code (symlink the whole directory)
ln -sfn ~/Developer/video-use ~/.claude/skills/video-use
```

The agent runs the helpers with plain `python`, so make sure that is the venv Python: start Claude Code from an
activated venv (`source ~/Developer/video-use/.venv/bin/activate`), or tell it to use `uv run python helpers/...`
from the repo directory.

First transcription downloads the model from Hugging Face (nano is about 1 GB; 2B about 4 GB) into `~/.cache/huggingface`.
Set `HF_TOKEN` if you hit download rate limits.

## Try it

```bash
cd ~/Developer/video-use
python helpers/transcribe.py /path/to/vlog.mp4 --language en     # writes /path/to/edit/transcripts/vlog.json
python helpers/pack_transcripts.py --edit-dir /path/to/edit      # writes edit/takes_packed.md
```

Open `takes_packed.md`: you should see your "uh" / "um" and repeated words in the text. Then start Claude Code in the
footage folder and say: "edit these into a daily vlog".

## Settings

| Setting (env or `.env`) | Flag | Values | Default |
|---|---|---|---|
| `TRANSCRIBE_BACKEND` | `--backend` | `cohere`, `elevenlabs` | `elevenlabs` if `ELEVENLABS_API_KEY` is set, else `cohere` |
| `COHERE_MODEL` | `--model` | `nano` (450M), `2b`, or any HF id / local path | `nano` |
| `COHERE_DEVICE` | `--device` | `auto`, `mps`, `cuda`, `cpu` | `auto` (mps, then cuda, then cpu) |
| `COHERE_DTYPE` | `--dtype` | `auto`, `float32`, `float16`, `bfloat16` | `auto` = float32 (float16 on CUDA) |
| | `--language` | ISO code, e.g. `en` | auto-detect |

- If you also have an ElevenLabs key in `.env`, set `TRANSCRIBE_BACKEND=cohere` explicitly, otherwise Scribe wins.
- `transcribe_batch.py` uses 1 worker with Cohere (the model is loaded once and shared), 4 with Scribe.
- Long takes are fed to the model in about 5-minute windows, cut at the quietest moment, so memory stays flat on any length.
- If MPS raises an error, the helper prints a warning and redoes that window on the CPU (float32).
- `PYTORCH_ENABLE_MPS_FALLBACK=1` is set automatically, so ops MPS lacks run on the CPU instead of crashing.

## What differs from Scribe

- **No speaker diarization.** Every word is `speaker_0`. Irrelevant for a solo vlog.
- **No audio events.** No `(laughter)`, `(sigh)`, `(applause)` markers in the transcript.
- **Spacing entries are synthesized** from the gaps between word timestamps (10 ms resolution).
- **Verbatim is always on:** "uh", "um", false starts and repeated words stay in, which is what the editor needs to cut them.
- Word timing was benchmarked by Cohere only on English, French and Dutch. English vlogs are the well-covered case.
- On clips shorter than about 4 s, pass `--language en` (auto-detect is less reliable there).
- `nano` makes more errors than `2b` on code-switching (mixed-language speech). Use `--model 2b` for that.

## Tested / not tested

Tested on Linux x86-64, CPU only, nano and 2B models: transcription of a clip with fillers and of a 55 s clip that needs the
model's internal 35 s chunking, an artificial multi-window split, batch mode, `pack_transcripts.py`, `render.py --build-subtitles`
(captions burned into a render), `timeline_view.py`, and the unit tests in `tests/`.

**Not tested: MPS (Apple GPU).** No Mac was available. The code follows the model card's API and falls back to the CPU on any MPS
error, but you are the first real MPS run. If the output is garbled or timings look wrong on MPS, run with `--device cpu`
(also fast: see below) or `--dtype float32` if you changed the dtype. The ElevenLabs path was only checked with a mocked API call.

## Speed

On an 8-core Linux CPU, the nano model transcribed 55 s of speech in about 2 s after a one-time ~9 s model load, and the 2B model in about 6 s (17 s load). That is far faster than real time on plain CPU. Apple-silicon speed was not measured; expect the same order of magnitude, but treat it as unverified.
