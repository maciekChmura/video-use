import importlib.util
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

HELPERS = Path(__file__).parents[1] / "helpers"
sys.path.insert(0, str(HELPERS))


def load(name):
    spec = importlib.util.spec_from_file_location(name, HELPERS / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


cohere = load("transcribe_cohere")
transcribe = load("transcribe")
pack = load("pack_transcripts")
render = load("render")

# Shape of processor.align_word_timestamps(...)[0]["chunks"] (10 ms resolution).
CHUNKS = [
    {"text": "Yesterday", "timestamp": (0.93, 1.52)},
    {"text": "it", "timestamp": (1.52, 1.63)},
    {"text": "was,", "timestamp": (1.63, 1.99)},
    {"text": "uh,", "timestamp": (1.99, 2.17)},
    {"text": "so", "timestamp": (3.40, 3.60)},  # 1.23 s pause before this word
    {"text": "yes.", "timestamp": (3.60, 3.90)},
]


def words_of(chunks):
    return [{"text": c["text"], "start": c["timestamp"][0], "end": c["timestamp"][1]} for c in chunks]


class ScribeShapeTests(unittest.TestCase):
    def setUp(self):
        self.doc = cohere.to_scribe_json(words_of(CHUNKS), "en")

    def test_top_level_fields(self):
        self.assertEqual(self.doc["language_code"], "en")
        self.assertEqual(self.doc["text"], "Yesterday it was, uh, so yes.")
        self.assertIsInstance(self.doc["words"], list)

    def test_every_entry_has_scribe_fields(self):
        for w in self.doc["words"]:
            self.assertIn(w["type"], {"word", "spacing"})
            self.assertEqual(w["speaker_id"], "speaker_0")
            self.assertLessEqual(w["start"], w["end"])

    def test_spacing_covers_gaps_only(self):
        spacing = [w for w in self.doc["words"] if w["type"] == "spacing"]
        self.assertEqual([(s["start"], s["end"]) for s in spacing], [(2.17, 3.4)])

    def test_fillers_survive_as_words(self):
        self.assertIn("uh,", [w["text"] for w in self.doc["words"] if w["type"] == "word"])

    def test_json_roundtrip(self):
        self.assertEqual(json.loads(json.dumps(self.doc)), self.doc)


class DownstreamTests(unittest.TestCase):
    def setUp(self):
        self.doc = cohere.to_scribe_json(words_of(CHUNKS), None)

    def test_pack_breaks_phrase_on_the_pause(self):
        phrases = pack.group_into_phrases(self.doc["words"], 0.5)
        self.assertEqual([p["text"] for p in phrases], ["Yesterday it was, uh,", "so yes."])
        self.assertEqual({p["speaker_id"] for p in phrases}, {"speaker_0"})

    def test_master_srt_from_cohere_transcript(self):
        with tempfile.TemporaryDirectory() as d:
            edit = Path(d)
            (edit / "transcripts").mkdir()
            (edit / "transcripts" / "take.json").write_text(json.dumps(self.doc))
            edl = {"sources": {"take": "take.mp4"}, "ranges": [{"source": "take", "start": 0.9, "end": 4.0}]}
            out = edit / "master.srt"
            render.build_master_srt(edl, edit, out)
            cues = [b.splitlines()[2] for b in out.read_text().strip().split("\n\n")]
            self.assertEqual(cues[0], "YESTERDAY IT")
            self.assertEqual(cues[-1], "SO YES.")


class SplitPointsTests(unittest.TestCase):
    def test_short_audio_is_one_window(self):
        import numpy as np
        self.assertEqual(cohere.split_points(np.zeros(16000 * 60, dtype="float32")), [0, 16000 * 60])

    def test_long_audio_is_cut_in_the_quiet_spot(self):
        import numpy as np
        sr = cohere.SAMPLE_RATE
        rng = np.random.default_rng(0)
        audio = (rng.standard_normal(sr * 100) * 0.1).astype("float32")
        quiet = 38 * sr  # a 0.3 s hole inside the last 15 s of the 40 s window
        audio[quiet:quiet + int(0.3 * sr)] = 0.0
        points = cohere.split_points(audio, window_s=40.0, search_s=15.0)
        self.assertEqual(points[0], 0)
        self.assertEqual(points[-1], len(audio))
        self.assertTrue(quiet <= points[1] <= quiet + int(0.3 * sr), points)
        self.assertEqual(points, sorted(points))
        self.assertTrue(all(b > a for a, b in zip(points, points[1:])), points)

    def test_just_over_one_window_still_covers_the_end(self):
        import numpy as np
        sr = cohere.SAMPLE_RATE
        # window + search is still one piece; one sample past that must split
        # and still end on the last sample.
        n = int(40 * sr) + int(15 * sr) + 1
        points = cohere.split_points(np.zeros(n, dtype="float32"), window_s=40.0, search_s=15.0)
        self.assertGreater(len(points), 2)
        self.assertEqual(points[0], 0)
        self.assertEqual(points[-1], n)
        self.assertTrue(all(b > a for a, b in zip(points, points[1:])), points)

    def test_window_must_be_longer_than_the_search(self):
        import numpy as np
        with self.assertRaises(ValueError):
            cohere.split_points(np.zeros(1000, dtype="float32"), window_s=10.0, search_s=15.0)


class BackendSelectionTests(unittest.TestCase):
    def run_with_env(self, **env):
        keys = ["TRANSCRIBE_BACKEND", "ELEVENLABS_API_KEY"]
        old = {k: os.environ.pop(k, None) for k in keys}
        os.environ.update(env)
        # Keep a stray .env in the repo or cwd from deciding the result.
        old_read = transcribe.read_setting
        transcribe.read_setting = lambda name: os.environ.get(name, "")
        try:
            return transcribe.resolve_backend()
        finally:
            transcribe.read_setting = old_read
            for k in keys:
                os.environ.pop(k, None)
                if old[k] is not None:
                    os.environ[k] = old[k]

    def test_no_key_means_cohere(self):
        self.assertEqual(self.run_with_env(), "cohere")

    def test_key_means_elevenlabs(self):
        self.assertEqual(self.run_with_env(ELEVENLABS_API_KEY="x"), "elevenlabs")

    def test_env_overrides_key(self):
        self.assertEqual(self.run_with_env(ELEVENLABS_API_KEY="x", TRANSCRIBE_BACKEND="cohere"), "cohere")

    def test_model_aliases(self):
        self.assertEqual(cohere.resolve_model(None), "CohereLabs/cohere-transcribe-2.0-nano")
        self.assertEqual(cohere.resolve_model("Nano"), "CohereLabs/cohere-transcribe-2.0-nano")
        self.assertEqual(cohere.resolve_model("2b"), "CohereLabs/cohere-transcribe-2.0")
        self.assertEqual(cohere.resolve_model("me/custom"), "me/custom")

    def test_unknown_backend(self):
        with self.assertRaises(SystemExit):
            transcribe.resolve_backend("whisper")


class AlignmentGuardTests(unittest.TestCase):
    def test_single_string_is_one_row(self):
        self.assertEqual(cohere.per_chunk_transcripts("hello", 1), ["hello"])

    def test_refuses_a_collapsed_long_window(self):
        with self.assertRaises(RuntimeError):
            cohere.per_chunk_transcripts("only the first chunk", 2)

    def test_dict_and_single_item_list(self):
        doc = {"chunks": [{"text": "hi", "timestamp": (0.0, 0.1)}]}
        self.assertIs(cohere.single_window_alignment(doc), doc)
        self.assertIs(cohere.single_window_alignment([doc]), doc)

    def test_refuses_to_drop_unjoined_chunks(self):
        with self.assertRaises(RuntimeError):
            cohere.single_window_alignment([{"chunks": []}, {"chunks": []}])


class ScribeShapeEdgeTests(unittest.TestCase):
    def test_sorts_and_clamps_inverted_times(self):
        doc = cohere.to_scribe_json([
            {"text": "b", "start": 2.0, "end": 1.5},
            {"text": "a", "start": 0.5, "end": 0.8},
        ], "en")
        words = [w for w in doc["words"] if w["type"] == "word"]
        self.assertEqual([w["text"] for w in words], ["a", "b"])
        self.assertGreaterEqual(words[1]["end"], words[1]["start"])
        self.assertEqual(words[1]["end"], 2.0)

    def test_empty_word_list(self):
        doc = cohere.to_scribe_json([], None)
        self.assertEqual(doc["words"], [])
        self.assertEqual(doc["text"], "")
        self.assertEqual(doc["language_code"], "auto")
        self.assertEqual(doc["backend"], "cohere-transcribe-2")


if __name__ == "__main__":
    unittest.main()
