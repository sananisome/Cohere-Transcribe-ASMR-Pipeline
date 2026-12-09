"""Unit tests for Cohere-Transcribe-ASMR-Pipeline pure logic and config/export."""
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import infer
from pipeline.audio import analyze_stereo, collect_media_files
from pipeline.postprocess import (
    collapse_repetition_loops,
    group_aligned_tokens,
    merge_binaural_segments,
)
from pipeline.subtitles import export_subtitles


class PipelineUnitTests(unittest.TestCase):
    def test_collapse_repetition_loops(self):
        self.assertEqual(collapse_repetition_loops("ねえねえ、うんうんうんうんうんうんうん"), "ねえねえ、うんうん")
        self.assertEqual(collapse_repetition_loops("やだ。もう、もう、もう、もう、もう、もう、"), "やだ。もう、もう、")
        normal = "お待たせしました。準備もできましたので、カーテンを開けましょうか。"
        self.assertEqual(collapse_repetition_loops(normal), normal)

    def test_analyze_stereo_mono_vs_binaural(self):
        rng = np.random.default_rng(42)
        left = rng.standard_normal(16000 * 3).astype(np.float32)
        same_right = left.copy()
        res_mono = analyze_stereo(left, same_right, sr=16000, corr_threshold=0.85)
        self.assertFalse(res_mono["is_binaural"])
        self.assertGreater(res_mono["lr_corr"], 0.99)

        indep_right = rng.standard_normal(16000 * 3).astype(np.float32)
        res_bin = analyze_stereo(left, indep_right, sr=16000, corr_threshold=0.85)
        self.assertTrue(res_bin["is_binaural"])
        self.assertLess(abs(res_bin["lr_corr"]), 0.2)

    def test_group_aligned_tokens(self):
        tokens = [
            {"text": "お", "timestamp": (0.10, 0.20)},
            {"text": "は", "timestamp": (0.20, 0.30)},
            {"text": "よ", "timestamp": (0.30, 0.40)},
            {"text": "う", "timestamp": (0.40, 0.50)},
            {"text": "。", "timestamp": (0.50, 0.55)},
            {"text": "今", "timestamp": (1.20, 1.35)},
            {"text": "日", "timestamp": (1.35, 1.50)},
            {"text": "は", "timestamp": (1.50, 1.60)},
        ]
        segs = group_aligned_tokens(tokens, time_offset=10.0)
        self.assertEqual(len(segs), 2)
        self.assertEqual(segs[0]["text"], "おはよう。")
        self.assertAlmostEqual(segs[0]["start"], 10.10, places=2)
        self.assertAlmostEqual(segs[0]["end"], 10.55, places=2)
        self.assertEqual(segs[1]["text"], "今日は")
        self.assertAlmostEqual(segs[1]["start"], 11.20, places=2)

    def test_merge_binaural_segments(self):
        left = [
            {"start": 1.0, "end": 4.0, "text": "開けてくださいませ、人間。"},
            {"start": 5.0, "end": 8.0, "text": "左耳だけで囁いていますよ。"},
        ]
        right = [
            {"start": 1.05, "end": 4.1, "text": "開けてくださいませ人間"},
            {"start": 5.2, "end": 8.3, "text": "右耳から同時に話しかけているぞ。"},
        ]
        merged = merge_binaural_segments(left, right, label_mode="tag")
        self.assertEqual(len(merged), 3)
        self.assertEqual(merged[0]["channel"], "C")
        self.assertEqual(merged[0]["text"], "開けてくださいませ、人間。")
        self.assertEqual({merged[1]["channel"], merged[2]["channel"]}, {"L", "R"})
        self.assertTrue(merged[1]["text"].startswith("[L] ") or merged[1]["text"].startswith("[R] "))

    def test_export_subtitles_and_collect(self):
        segs = [
            {"start": 0.5, "end": 2.34, "text": "テスト字幕一行目"},
            {"start": 3.0, "end": 5.5, "text": "テスト字幕二行目"},
        ]
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            base = td_path / "sample"
            written = export_subtitles(segs, base, ["srt", "vtt", "lrc", "txt", "json"], meta={"ok": True})
            self.assertEqual(len(written), 5)
            self.assertIn("00:00:00,500 --> 00:00:02,340", (td_path / "sample.srt").read_text(encoding="utf-8"))
            self.assertTrue((td_path / "sample.vtt").read_text(encoding="utf-8").startswith("WEBVTT"))
            self.assertIn("[00:00.50]テスト字幕一行目", (td_path / "sample.lrc").read_text(encoding="utf-8"))
            data = json.loads((td_path / "sample.json").read_text(encoding="utf-8"))
            self.assertEqual(len(data["segments"]), 2)

            # Also verify dotted base names (e.g. ".L" / ".R") do not get stripped
            ear_written = export_subtitles(segs, Path(f"{base}.L"), ["srt"])
            self.assertEqual(ear_written[0].name, "sample.L.srt")
            self.assertTrue(ear_written[0].exists())

            # Test collect_media_files filters non-media
            (td_path / "a.wav").write_bytes(b"")
            (td_path / "b.txt").write_text("hi", encoding="utf-8")
            found = collect_media_files([str(td_path)])
            self.assertEqual([f.name for f in found], ["a.wav"])

    def test_config_and_arg_override(self):
        defaults = infer.load_config(PROJECT_ROOT / "config.json")
        parser = infer.build_arg_parser(defaults)
        args = parser.parse_args(["--no-vad", "--channel_mode", "binaural", "--output_format", "srt,vtt", "foo.wav"])
        self.assertFalse(args.vad_enabled)
        self.assertEqual(args.channel_mode, "binaural")
        self.assertEqual(args.output_format, "srt,vtt")
        self.assertEqual(args.output_subdir, "auto")

    def test_per_mode_output_subdirs(self):
        subdirs = {
            infer.infer_default_output_subdir(backend="local", channel_mode="mix", vad_enabled=True),
            infer.infer_default_output_subdir(backend="local", channel_mode="binaural", vad_enabled=True),
            infer.infer_default_output_subdir(
                backend="local", channel_mode="mix", vad_enabled=True, model="CohereLabs/cohere-transcribe-2.0-nano"
            ),
            infer.infer_default_output_subdir(backend="local", channel_mode="mix", vad_enabled=False),
            infer.infer_default_output_subdir(backend="colab", channel_mode="binaural", vad_enabled=True, gpu="T4"),
            infer.infer_default_output_subdir(backend="modal", channel_mode="binaural", vad_enabled=True, gpu="L4"),
        }
        self.assertEqual(len(subdirs), 6)
        self.assertIn("Cohere_Colab云端_T4_双耳分轨", subdirs)
        self.assertIn("Cohere_Modal云端_L4_双耳分轨", subdirs)
        self.assertEqual(infer.resolve_effective_subdir("none", backend="local"), "")
        self.assertEqual(infer.resolve_effective_subdir("CustomDir", backend="local"), "CustomDir")

        with tempfile.TemporaryDirectory() as td:
            media = Path(td) / "track.wav"
            base_no_create = infer.resolve_output_base(
                media, "", output_subdir="Cohere_本地_标准混音", create_dir=False
            )
            self.assertEqual(base_no_create, Path(td) / "Cohere_本地_标准混音" / "track")
            self.assertFalse(base_no_create.parent.exists())

            base_flat = infer.resolve_output_base(media, "", output_subdir="", create_dir=False)
            self.assertEqual(base_flat, Path(td) / "track")

            explicit_dir = Path(td) / "explicit"
            base_explicit = infer.resolve_output_base(
                media, str(explicit_dir), output_subdir="Cohere_本地_标准混音", create_dir=True
            )
            self.assertEqual(base_explicit, explicit_dir / "track")
            self.assertTrue(explicit_dir.exists())


if __name__ == "__main__":
    unittest.main()
