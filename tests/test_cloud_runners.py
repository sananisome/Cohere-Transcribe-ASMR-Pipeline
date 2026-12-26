"""Unit tests for Colab CLI, Modal GPU runners, and Antigravity MCP registration."""
import base64
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest import mock

import numpy as np
import soundfile as sf

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Ensure modal can be imported inside sandbox without reading C:\Users\<user>\.modal.toml
os.environ.setdefault("MODAL_CONFIG_PATH", str(PROJECT_ROOT / "_sandbox_modal_test.toml"))

import colab_infer
import modal_infer
from pipeline.audio import compress_to_16k_flac, prepare_cloud_upload


class CloudRunnersTests(unittest.TestCase):
    def test_build_pipeline_zip_and_remote_args(self):
        with tempfile.TemporaryDirectory() as td:
            zp = Path(td) / "pipe.zip"
            colab_infer.build_pipeline_zip(zp)
            self.assertTrue(zp.exists())
            with zipfile.ZipFile(zp, "r") as zf:
                names = set(zf.namelist())
            self.assertIn("infer.py", names)
            self.assertIn("config.json", names)
            self.assertIn("pipeline/vad.py", names)
            self.assertIn("pipeline/asr.py", names)
            self.assertIn("pipeline/postprocess.py", names)

        parser = colab_infer.build_arg_parser({})
        args = parser.parse_args(["--gpu", "L4", "--channel_mode", "binaural", "--no-vad", "demo.wav"])
        self.assertEqual(args.gpu, "L4")
        remote_args = colab_infer.build_remote_args_from_ns(args)
        self.assertIn("--no-vad", remote_args)
        self.assertIn("binaural", remote_args)
        self.assertIn("--ear_subdir", remote_args)
        self.assertIn("LR", remote_args)
        self.assertIn("--split_ear_lr", remote_args)
        self.assertIn("--format_subdir", remote_args)
        setup_src = colab_infer.build_remote_setup_script()
        run_src = colab_infer.build_remote_run_script(remote_args)
        launch_src = colab_infer.build_remote_launch_script("setup", setup_src)
        poll_src = colab_infer.build_remote_poll_script("setup", 0)
        chunk_init_src = colab_infer.build_remote_chunk_init_script()
        chunk_assemble_src = colab_infer.build_remote_chunk_assemble_script(
            "/content/cohere_work/upload_parts", "/content/cohere_work/input.flac", 1024, 2
        )
        for src in (setup_src, run_src, launch_src, poll_src, chunk_init_src, chunk_assemble_src):
            self.assertTrue(src.isascii())
            compile(src, "<test>", "exec")

    def test_compress_to_16k_flac(self):
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            src = td_path / "stereo_48k.wav"
            dst = td_path / "out_16k.flac"
            t = np.linspace(0, 1.0, 48000, endpoint=False, dtype=np.float32)
            stereo = np.stack([0.2 * np.sin(2 * np.pi * 440 * t), 0.2 * np.sin(2 * np.pi * 880 * t)], axis=-1)
            sf.write(str(src), stereo, 48000)

            compress_to_16k_flac(src, dst)
            self.assertTrue(dst.exists())
            info = sf.info(str(dst))
            self.assertEqual(info.subtype, "PCM_16")
            data, sr = sf.read(str(dst), dtype="float32")
            self.assertEqual(sr, 16000)
            self.assertEqual(data.ndim, 2)
            self.assertEqual(data.shape[1], 2)

            up_wav, fname_wav = prepare_cloud_upload(src, td_path, stem="upload")
            self.assertEqual(fname_wav, "upload.flac")
            self.assertLess(up_wav.stat().st_size, src.stat().st_size)

            mp3_src = td_path / "small.mp3"
            subprocess.run(
                ["ffmpeg", "-y", "-v", "error", "-i", str(src), "-b:a", "128k", str(mp3_src)],
                check=True,
            )
            up_mp3, fname_mp3 = prepare_cloud_upload(mp3_src, td_path, stem="upload")
            self.assertEqual(up_mp3, mp3_src)
            self.assertEqual(fname_mp3, "upload.mp3")

    def test_colab_pipeline_mocked_workflow_and_stop(self):
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            audio = td_path / "sample.wav"
            sf.write(str(audio), np.zeros((16000, 2), dtype=np.float32), 16000)
            fake_bin = td_path / "colab.exe"
            fake_bin.write_text("", encoding="utf-8")

            import subprocess as real_subprocess
            orig_run = real_subprocess.run
            calls = []
            poll_counts = {"poll_setup.py": 0, "poll_infer_1.py": 0}

            def _poll_line(offset: int, chunk: bytes, done: bool, rc=None, more: bool = False) -> str:
                payload = {
                    "offset": offset,
                    "chunk_b64": base64.b64encode(chunk).decode("ascii"),
                    "done": done,
                    "rc": rc,
                    "alive": not done,
                    "more": more,
                }
                return colab_infer.POLL_SENTINEL + json.dumps(payload) + "\n"

            def fake_run(cmd, *args, **kwargs):
                if cmd and ("ffprobe" in str(cmd[0]) or "ffmpeg" in str(cmd[0])):
                    return orig_run(cmd, *args, **kwargs)
                calls.append(cmd)
                if "exec" in cmd:
                    script_name = Path(cmd[-1]).name
                    if script_name.startswith("launch_"):
                        return mock.Mock(returncode=0, stdout="COHERE_JOB_STARTED:12345\n", stderr="")
                    if script_name == "poll_setup.py":
                        poll_counts["poll_setup.py"] += 1
                        n = poll_counts["poll_setup.py"]
                        if n == 1:
                            return mock.Mock(returncode=0, stdout=_poll_line(12, b"[colab] init\n", done=False), stderr="")
                        if n == 2:
                            ssl_tb = (
                                "MaxRetryError: SSLError(SSLEOFError(8, '[SSL: UNEXPECTED_EOF_WHILE_READING]'))\n"
                                "  if error.response.status_code == 404:\n"
                                "connectionpool.py:470 | connection.py:400"
                            )
                            return mock.Mock(returncode=1, stdout="", stderr=ssl_tb)
                        return mock.Mock(returncode=0, stdout=_poll_line(24, b"[colab] ok\n", done=True, rc=0), stderr="")
                    if script_name == "poll_infer_1.py":
                        poll_counts["poll_infer_1.py"] += 1
                        if poll_counts["poll_infer_1.py"] == 1:
                            return mock.Mock(
                                returncode=1,
                                stdout="",
                                stderr="SSLEOFError: [SSL: UNEXPECTED_EOF_WHILE_READING]\nif error.response.status_code == 404:",
                            )
                        return mock.Mock(returncode=0, stdout=_poll_line(18, b"[colab] infer ok\n", done=True, rc=0), stderr="")
                # Detect download manifest or output files and materialize them locally
                if "download" in cmd:
                    remote_path = cmd[-2]
                    local_target = Path(cmd[-1])
                    if remote_path.endswith("manifest.json"):
                        local_target.write_text(
                            json.dumps(["srt/input.srt", "srt/LR/L/input.L.srt", "srt/LR/R/input.R.srt"]),
                            encoding="utf-8",
                        )
                    elif remote_path.endswith("srt/LR/L/input.L.srt"):
                        local_target.write_text("1\n00:00:00,000 --> 00:00:01,000\n左テスト\n", encoding="utf-8")
                    elif remote_path.endswith("srt/LR/R/input.R.srt"):
                        local_target.write_text("1\n00:00:00,000 --> 00:00:01,000\n右テスト\n", encoding="utf-8")
                    elif remote_path.endswith("srt/input.srt"):
                        local_target.write_text("1\n00:00:00,000 --> 00:00:01,000\nテスト\n", encoding="utf-8")
                return mock.Mock(returncode=0, stdout="", stderr="")

            parser = colab_infer.build_arg_parser({})
            args = parser.parse_args([
                "--colab_bin", str(fake_bin),
                "--gpu", "T4",
                "--channel_mode", "binaural",
                "--output_format", "srt",
                str(audio),
            ])
            with (
                mock.patch("colab_infer.subprocess.run", side_effect=fake_run),
                mock.patch("colab_infer.time.sleep", return_value=None),
            ):
                rc = colab_infer.run_colab_pipeline(args)
            expected_dir = td_path / "Cohere_Colab云端_T4_双耳分轨"
            self.assertEqual(rc, 0)
            self.assertTrue((expected_dir / "srt" / "sample.srt").exists())
            self.assertTrue((expected_dir / "srt" / "LR" / "L" / "sample.L.srt").exists())
            self.assertTrue((expected_dir / "srt" / "LR" / "R" / "sample.R.srt").exists())
            self.assertFalse((expected_dir / "sample.srt").exists())
            self.assertFalse((expected_dir / "sample.L.srt").exists())
            self.assertFalse((td_path / "sample.srt").exists())
            self.assertEqual(poll_counts["poll_setup.py"], 3)
            self.assertEqual(poll_counts["poll_infer_1.py"], 2)
            # Verify `new`, launch/poll `exec`, and `stop` were called
            flat_cmds = [" ".join(c) for c in calls]
            self.assertTrue(any(" new -s cohere-asr --gpu T4" in s for s in flat_cmds))
            self.assertTrue(any("launch_setup.py" in s for s in flat_cmds))
            self.assertTrue(any("launch_infer_1.py" in s for s in flat_cmds))
            self.assertTrue(any(" stop -s cohere-asr" in s for s in flat_cmds))

    def test_is_non_retryable_colab_error_classification(self):
        ssl_traceback = (
            "SSLEOFError: [SSL: UNEXPECTED_EOF_WHILE_READING]\n"
            "  178 | if error.response.status_code == 404:\n"
            "  400 | ssl_wrap_socket\n"
            "MaxRetryError: HTTPSConnectionPool(...)"
        )
        self.assertFalse(colab_infer.is_non_retryable_colab_error(ssl_traceback))
        self.assertFalse(colab_infer.is_non_retryable_colab_error("RuntimeError: Connection was lost."))
        self.assertTrue(
            colab_infer.is_non_retryable_colab_error("[colab] Session 'cohere-asr' appears to be lost (404/401). Cleaning up.")
        )
        self.assertTrue(colab_infer.is_non_retryable_colab_error("401 Unauthorized"))
        self.assertTrue(colab_infer.is_non_retryable_colab_error("403 Forbidden"))
        self.assertTrue(colab_infer.is_non_retryable_colab_error("400 Client Error: GPU quota exceeded"))
        self.assertFalse(
            colab_infer.is_non_retryable_colab_error(
                "[colab] Upload failed: ('Connection aborted.', TimeoutError('The write operation timed out'))"
            )
        )

    def test_colab_chunked_upload_and_quota_helpers(self):
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            src = td_path / "big.bin"
            payload_bytes = b"0123456789ABCDEF" * 640  # 10240 bytes -> 3 chunks at 4096
            src.write_bytes(payload_bytes)
            uploaded_parts: dict[str, bytes] = {}
            part_calls = {"count": 0}
            exec_scripts: list[str] = []

            def fake_run(cmd, *args, **kwargs):
                if "exec" in cmd:
                    script_name = Path(cmd[-1]).name
                    exec_scripts.append(script_name)
                    if script_name == "chunk_assemble.py":
                        return mock.Mock(
                            returncode=0,
                            stdout=f"{colab_infer.UPLOAD_OK_SENTINEL}{len(payload_bytes)}\n",
                            stderr="",
                        )
                    return mock.Mock(returncode=0, stdout="", stderr="")
                if "upload" in cmd:
                    local_chunk = Path(cmd[-2])
                    remote_part = cmd[-1]
                    part_calls["count"] += 1
                    if remote_part.endswith("part_0001.bin") and part_calls["count"] == 2:
                        return mock.Mock(
                            returncode=1,
                            stdout="",
                            stderr="[colab] Upload failed: ('Connection aborted.', TimeoutError('The write operation timed out'))",
                        )
                    uploaded_parts[remote_part] = local_chunk.read_bytes()
                    return mock.Mock(returncode=0, stdout="", stderr="")
                return mock.Mock(returncode=0, stdout="", stderr="")

            with (
                mock.patch("colab_infer.subprocess.run", side_effect=fake_run),
                mock.patch("colab_infer.time.sleep", return_value=None),
            ):
                colab_infer.upload_file_resilient(
                    "colab.exe",
                    "cohere-asr",
                    src,
                    "/content/cohere_work/input.flac",
                    td_path,
                    chunk_bytes=4096,
                )

            self.assertEqual(exec_scripts, ["chunk_init.py", "chunk_assemble.py"])
            self.assertEqual(len(uploaded_parts), 3)
            reassembled = b"".join(uploaded_parts[k] for k in sorted(uploaded_parts))
            self.assertEqual(reassembled, payload_bytes)
            self.assertFalse((td_path / "_upload_chunk.bin").exists())

        paid_q0 = colab_infer.parse_colab_usage_output(
            "Current balance: 98.45 compute units\nUsage rate: 1.96/hr\nActive assignments: 1\n"
        )
        paid_q1 = colab_infer.parse_colab_usage_output(
            "Current balance: 97.95 compute units\nUsage rate: 1.96/hr\nActive assignments: 1\n"
        )
        self.assertIsNotNone(paid_q0)
        line_paid = colab_infer.format_colab_quota_line(paid_q1, paid_q0, 900.0)
        self.assertIn("97.95 CU", line_paid)
        self.assertIn("0.50 CU", line_paid)

        free_q = colab_infer.parse_colab_usage_output(
            "Current balance: 0.00 compute units\nUsage rate: 1.96/hr\nActive assignments: 1\n"
        )
        line_free = colab_infer.format_colab_quota_line(free_q, free_q, 600.0)
        self.assertIn("0.00 CU", line_free)
        self.assertIn("10.0 分钟", line_free)

    def test_colab_pipeline_remote_job_failure_stops_session(self):
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            audio = td_path / "sample.wav"
            sf.write(str(audio), np.zeros((16000, 2), dtype=np.float32), 16000)
            fake_bin = td_path / "colab.exe"
            fake_bin.write_text("", encoding="utf-8")

            calls = []

            def fake_run(cmd, *args, **kwargs):
                calls.append(cmd)
                if "exec" in cmd:
                    script_name = Path(cmd[-1]).name
                    if script_name.startswith("launch_"):
                        return mock.Mock(returncode=0, stdout="COHERE_JOB_STARTED:99\n", stderr="")
                    if script_name == "poll_setup.py":
                        payload = {
                            "offset": 10,
                            "chunk_b64": base64.b64encode(b"pip fail\n").decode("ascii"),
                            "done": True,
                            "rc": 1,
                            "alive": False,
                            "more": False,
                        }
                        return mock.Mock(
                            returncode=0,
                            stdout=colab_infer.POLL_SENTINEL + json.dumps(payload) + "\n",
                            stderr="",
                        )
                return mock.Mock(returncode=0, stdout="", stderr="")

            parser = colab_infer.build_arg_parser({})
            args = parser.parse_args([
                "--colab_bin", str(fake_bin),
                "--gpu", "T4",
                str(audio),
            ])
            with (
                mock.patch("colab_infer.subprocess.run", side_effect=fake_run),
                mock.patch("colab_infer.time.sleep", return_value=None),
            ):
                rc = colab_infer.run_colab_pipeline(args)
            self.assertEqual(rc, 1)
            flat_cmds = [" ".join(c) for c in calls]
            self.assertTrue(any(" stop -s cohere-asr" in s for s in flat_cmds))

    def test_modal_app_structure_and_writeback(self):
        self.assertEqual(modal_infer.app.name, "cohere-transcribe-asmr")
        self.assertEqual(modal_infer.VOLUME_NAME, "cohere-transcribe-asmr-cache")
        opts = modal_infer.build_modal_options({}, channel_mode="binaural", gpu=None)
        self.assertEqual(opts["channel_mode"], "binaural")
        self.assertEqual(opts["vad_max_speech_s"], 25.0)
        self.assertTrue(opts["format_subdir"])
        self.assertEqual(opts["ear_subdir"], "LR")
        self.assertTrue(opts["split_ear_lr"])

        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            media = td_path / "track01.wav"
            media.write_bytes(b"")
            written = modal_infer.write_modal_outputs(
                {
                    "srt/upload.srt": "srt-body",
                    "srt/LR/L/upload.L.srt": "left-body",
                    "srt/LR/R/upload.R.srt": "right-body",
                    "lrc/upload.lrc": "lrc-body",
                },
                media,
                output_dir="",
                remote_stem="upload",
                output_subdir="Cohere_Modal云端_L4_双耳分轨",
            )
            modal_dir = td_path / "Cohere_Modal云端_L4_双耳分轨"
            self.assertEqual(
                {p.relative_to(modal_dir).as_posix() for p in written},
                {"srt/track01.srt", "srt/LR/L/track01.L.srt", "srt/LR/R/track01.R.srt", "lrc/track01.lrc"},
            )
            self.assertEqual((modal_dir / "srt" / "track01.srt").read_text(encoding="utf-8"), "srt-body")
            self.assertEqual((modal_dir / "srt" / "LR" / "L" / "track01.L.srt").read_text(encoding="utf-8"), "left-body")
            self.assertEqual((modal_dir / "srt" / "LR" / "R" / "track01.R.srt").read_text(encoding="utf-8"), "right-body")
            self.assertEqual((modal_dir / "lrc" / "track01.lrc").read_text(encoding="utf-8"), "lrc-body")
            self.assertFalse((modal_dir / "track01.srt").exists())
            self.assertFalse((modal_dir / "track01.L.srt").exists())
            self.assertFalse((td_path / "track01.srt").exists())

        cost_l4 = modal_infer.estimate_modal_cost("L4", 3600.0)
        self.assertAlmostEqual(cost_l4, 0.87, places=3)
        line_modal = modal_infer.format_modal_quota_line(
            file_cost=0.05,
            session_cost=0.10,
            cur_summary={"metered_cost": 1.25, "billed_cost": 0.00},
            initial_summary={"metered_cost": 1.20, "billed_cost": 0.00},
            monthly_credit=30.0,
        )
        self.assertIn("$0.0500", line_modal)
        self.assertIn("1.30", line_modal)
        self.assertIn("28.70", line_modal)

    def test_modal_module_imports_without_local_infer_or_pipeline(self):
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            shutil.copy2(PROJECT_ROOT / "modal_infer.py", td_path / "modal_infer.py")
            env = os.environ.copy()
            env["MODAL_CONFIG_PATH"] = str(PROJECT_ROOT / "_sandbox_modal_test.toml")
            env.pop("PYTHONPATH", None)
            proc = subprocess.run(
                [sys.executable, "-c", "import modal_infer; print(modal_infer.app.name)"],
                cwd=str(td_path),
                env=env,
                capture_output=True,
                text=True,
            )
            self.assertEqual(proc.returncode, 0, msg=proc.stderr or proc.stdout)
            self.assertEqual(proc.stdout.strip(), modal_infer.APP_NAME)

    def test_cloud_launchers_and_docs_present(self):
        for fname in (
            "运行(Colab云端GPU).bat",
            "运行(Modal云端GPU).bat",
            "运行(Modal云端GPU-混音).bat",
            "requirements-cloud.txt",
            "colab/cohere_transcribe_2_colab.ipynb",
        ):
            self.assertTrue((PROJECT_ROOT / fname).exists(), f"Missing {fname}")
        nb = json.loads((PROJECT_ROOT / "colab" / "cohere_transcribe_2_colab.ipynb").read_text(encoding="utf-8"))
        self.assertEqual(nb["nbformat"], 4)

        bat_files = sorted(PROJECT_ROOT.glob("*.bat"))
        self.assertEqual(len(bat_files), 7)
        for bat in bat_files:
            raw = bat.read_bytes()
            self.assertFalse(raw.startswith(b"\xef\xbb\xbf"), f"BOM found in {bat.name}")
            self.assertTrue(raw.isascii(), f"Non-ASCII bytes found in {bat.name}")
            self.assertEqual(raw.count(b"\n"), raw.count(b"\r\n"), f"Bare LF found in {bat.name}")


if __name__ == "__main__":
    unittest.main()
