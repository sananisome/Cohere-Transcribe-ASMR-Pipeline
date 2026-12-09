"""Run Cohere-Transcribe-ASMR-Pipeline remotely on Google Colab GPU via official `colab` CLI."""
from __future__ import annotations

import argparse
import base64
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import zipfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import infer as local_infer
from pipeline.audio import collect_media_files, compress_to_16k_flac

DEFAULT_POLL_INTERVAL = 6.0
POLL_SENTINEL = "COHERE_POLL_JSON:"


def find_colab_cli(explicit: str = "") -> str:
    """Locate the `colab` CLI executable installed via `uv tool` or pip."""
    candidates: list[str] = []
    if explicit:
        candidates.append(explicit)
    which_hit = shutil.which("colab")
    if which_hit:
        candidates.append(which_hit)
    user_home = Path(os.environ.get("USERPROFILE") or Path.home())
    candidates.extend([
        str(user_home / ".local" / "bin" / "colab.exe"),
        str(user_home / ".local" / "bin" / "colab"),
    ])
    for c in candidates:
        if c and Path(c).exists():
            return c
    raise FileNotFoundError(
        "未找到 `colab` CLI，请先运行: uv tool install --python 3.13 google-colab-cli"
    )


def build_pipeline_zip(zip_path: Path) -> Path:
    """Bundle `pipeline/`, `infer.py`, and `config.json` into a lightweight zip for upload."""
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for fname in ("infer.py", "config.json"):
            fpath = PROJECT_ROOT / fname
            if fpath.exists():
                zf.write(fpath, arcname=fname)
        for py in (PROJECT_ROOT / "pipeline").rglob("*.py"):
            if "__pycache__" in py.parts:
                continue
            zf.write(py, arcname=str(py.relative_to(PROJECT_ROOT)).replace("\\", "/"))
    return zip_path


def run_colab_cmd(
    colab_bin: str,
    cmd_args: list[str],
    auth_mode: str = "oauth2",
    config_file: str = "",
    capture: bool = False,
) -> subprocess.CompletedProcess:
    base = [colab_bin, f"--auth={auth_mode}"]
    if config_file:
        base.extend(["--config", config_file])
    full_cmd = base + cmd_args
    proc = subprocess.run(
        full_cmd,
        capture_output=capture,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    if proc.returncode != 0:
        detail = (proc.stderr or proc.stdout or "").strip()
        raise RuntimeError(f"命令失败 ({' '.join(full_cmd)}): {detail}")
    return proc


def is_non_retryable_colab_error(detail: str) -> bool:
    """Return True only for definite auth, quota, or lost-session errors."""
    lower = detail.lower()
    if any(m in lower for m in ("appears to be lost", "session not found", "no active session")):
        return True

    # Transient TLS/HTTP/WebSocket drops in rich tracebacks often include unrelated
    # source lines such as `if error.response.status_code == 404:` or line numbers `:404`.
    transient_markers = (
        "ssleoferror",
        "sslerror",
        "maxretryerror",
        "connectionerror",
        "connection was lost",
        "remotedisconnected",
        "protocolerror",
        "readtimeout",
        "connecttimeout",
        "unexpected_eof_while_reading",
        "timed out",
    )
    if any(m in lower for m in transient_markers):
        return False

    non_retryable_phrases = (
        "invalid_grant",
        "invalid_client",
        "quota exceeded",
        "insufficient quota",
        "cannot connect to gpu",
        "re-authenticate",
    )
    if any(m in lower for m in non_retryable_phrases):
        return True

    non_retryable_patterns = (
        r"\b(?:401|403)\s+(?:client error|unauthorized|forbidden)\b",
        r"\b400\s+(?:client error|bad request)\b",
        r"\bhttperror:\s*(?:400|401|403|404)\b",
    )
    return any(re.search(pat, lower) for pat in non_retryable_patterns)


def run_colab_cmd_with_retry(
    colab_bin: str,
    cmd_args: list[str],
    auth_mode: str = "oauth2",
    config_file: str = "",
    capture: bool = False,
    retries: int = 3,
    retry_delay: float = 3.0,
) -> subprocess.CompletedProcess:
    """Execute a Colab CLI command, retrying transient transport/proxy failures."""
    for attempt in range(1, retries + 1):
        try:
            return run_colab_cmd(
                colab_bin,
                cmd_args,
                auth_mode=auth_mode,
                config_file=config_file,
                capture=capture,
            )
        except RuntimeError as exc:
            if attempt >= retries or is_non_retryable_colab_error(str(exc)):
                raise
            print(f"[colab] 命令短暂中断，{retry_delay * attempt:.0f}s 后重试 ({attempt}/{retries - 1})...")
            time.sleep(retry_delay * attempt)
    raise RuntimeError("unreachable")


def _streaming_runner_helper() -> str:
    return (
        "def _run_live(cmd, env=None):\n"
        "    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1, env=env)\n"
        "    for line in proc.stdout:\n"
        "        print(line, end='', flush=True)\n"
        "    rc = proc.wait()\n"
        "    if rc != 0:\n"
        "        raise subprocess.CalledProcessError(rc, cmd)\n"
    )


def build_remote_setup_script() -> str:
    """Build pure-ASCII setup script for Colab VM with fast incremental install."""
    return (
        "import importlib.util, os, shutil, subprocess, sys, zipfile\n"
        + _streaming_runner_helper()
        + "print('[colab] python:', sys.version.split()[0], flush=True)\n"
        "try:\n"
        "    gpu_out = subprocess.check_output(\n"
        "        ['nvidia-smi', '--query-gpu=name,memory.total', '--format=csv,noheader'],\n"
        "        text=True,\n"
        "        stderr=subprocess.DEVNULL,\n"
        "    ).strip()\n"
        "    if gpu_out:\n"
        "        print('[colab] gpu:', gpu_out, flush=True)\n"
        "except Exception:\n"
        "    pass\n"
        "os.makedirs('/content/cohere_pipeline', exist_ok=True)\n"
        "os.makedirs('/content/cohere_work/out', exist_ok=True)\n"
        "with zipfile.ZipFile('/content/cohere_pipeline.zip', 'r') as zf:\n"
        "    zf.extractall('/content/cohere_pipeline')\n"
        "def _verify_env(quiet=False):\n"
        "    code = (\n"
        "        'from transformers import AutoProcessor, AutoModelForSpeechSeq2Seq, CohereAsrV2ForConditionalGeneration; '\n"
        "        'import onnxruntime, soundfile, librosa, accelerate, torch; '\n"
        "        \"print('[colab] verified:', torch.__version__, 'cuda=', torch.cuda.is_available())\"\n"
        "    )\n"
        "    kw = {'stdout': subprocess.DEVNULL, 'stderr': subprocess.DEVNULL} if quiet else {}\n"
        "    return subprocess.run([sys.executable, '-c', code], **kw).returncode\n"
        "def _has_cohere_model():\n"
        "    code = 'from transformers import CohereAsrV2ForConditionalGeneration'\n"
        "    return subprocess.run([sys.executable, '-c', code], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode == 0\n"
        "uv_bin = shutil.which('uv')\n"
        "def _pip_install(pkgs, no_deps=False, upgrade=False):\n"
        "    if not pkgs:\n"
        "        return\n"
        "    if uv_bin:\n"
        "        cmd = [uv_bin, 'pip', 'install', '--system']\n"
        "    else:\n"
        "        cmd = [sys.executable, '-m', 'pip', 'install']\n"
        "    if no_deps:\n"
        "        cmd.append('--no-deps')\n"
        "    if upgrade:\n"
        "        cmd.append('--upgrade')\n"
        "    cmd.extend(pkgs)\n"
        "    print('[colab] installing:', ' '.join(pkgs), flush=True)\n"
        "    _run_live(cmd)\n"
        "marker = '/content/cohere_pipeline/.deps_ok'\n"
        "if os.path.exists(marker) and _verify_env(quiet=False) == 0:\n"
        "    print('[colab] remote environment ready', flush=True)\n"
        "    raise SystemExit(0)\n"
        "missing_base = [p for p in ('onnxruntime', 'soundfile', 'librosa', 'accelerate') if importlib.util.find_spec(p) is None]\n"
        "if missing_base:\n"
        "    _pip_install(missing_base)\n"
        "tarball_url = 'https://github.com/huggingface/transformers/archive/refs/heads/main.tar.gz'\n"
        "if not _has_cohere_model():\n"
        "    _pip_install([tarball_url], no_deps=True, upgrade=True)\n"
        "    if _verify_env(quiet=True) != 0:\n"
        "        _pip_install([\n"
        "            'huggingface_hub', 'tokenizers', 'safetensors',\n"
        "            'packaging', 'pyyaml', 'regex', 'requests', 'tqdm', 'filelock',\n"
        "        ], upgrade=True)\n"
        "        if _verify_env(quiet=True) != 0:\n"
        "            _pip_install([tarball_url], upgrade=True)\n"
        "if _verify_env(quiet=False) != 0:\n"
        "    raise RuntimeError('remote dependency verification failed')\n"
        "open(marker, 'w', encoding='ascii').write('ok')\n"
        "print('[colab] remote environment ready', flush=True)\n"
    )


def build_remote_run_script(remote_args: list[str]) -> str:
    args_literal = json.dumps(remote_args, ensure_ascii=True)
    return (
        "import glob, json, os, shutil, subprocess, sys\n"
        + _streaming_runner_helper()
        + "out_dir = '/content/cohere_work/out'\n"
        "shutil.rmtree(out_dir, ignore_errors=True)\n"
        "os.makedirs(out_dir, exist_ok=True)\n"
        "env = os.environ.copy()\n"
        "env['PYTHONUNBUFFERED'] = '1'\n"
        "env['PYTHONIOENCODING'] = 'utf-8'\n"
        f"cmd = [sys.executable, '-u', '/content/cohere_pipeline/infer.py', '/content/cohere_work/input.flac', '--output_dir', out_dir, '--overwrite', *{args_literal}]\n"
        "_run_live(cmd, env=env)\n"
        "files = sorted(os.path.basename(p) for p in glob.glob(os.path.join(out_dir, '*')) if os.path.isfile(p))\n"
        "open('/content/cohere_work/manifest.json', 'w', encoding='utf-8').write(json.dumps(files, ensure_ascii=False))\n"
        "print('[colab] produced files:', files, flush=True)\n"
    )


def build_remote_launch_script(job_name: str, worker_source: str) -> str:
    """Build pure-ASCII script that spawns a detached background worker on Colab."""
    payload_b64 = base64.b64encode(worker_source.encode("utf-8")).decode("ascii")
    job_lit = json.dumps(job_name, ensure_ascii=True)
    return (
        "import base64, os, subprocess, sys\n"
        "job_dir = '/content/cohere_work/jobs'\n"
        "os.makedirs(job_dir, exist_ok=True)\n"
        f"job_name = {job_lit}\n"
        "log_path = os.path.join(job_dir, job_name + '.log')\n"
        "rc_path = os.path.join(job_dir, job_name + '.rc')\n"
        "rc_tmp = rc_path + '.tmp'\n"
        "pid_path = os.path.join(job_dir, job_name + '.pid')\n"
        "worker_py = os.path.join(job_dir, job_name + '.py')\n"
        "runner_py = os.path.join(job_dir, job_name + '_runner.py')\n"
        "for stale in (log_path, rc_path, rc_tmp, pid_path):\n"
        "    if os.path.exists(stale):\n"
        "        os.remove(stale)\n"
        f"worker_bytes = base64.b64decode({json.dumps(payload_b64, ensure_ascii=True)})\n"
        "with open(worker_py, 'wb') as wf:\n"
        "    wf.write(worker_bytes)\n"
        "runner_code = (\n"
        "    'import os, subprocess, sys, traceback\\n'\n"
        "    'rc = 1\\n'\n"
        "    'try:\\n'\n"
        "    f'    res = subprocess.run([sys.executable, \"-u\", {worker_py!r}])\\n'\n"
        "    '    rc = int(res.returncode)\\n'\n"
        "    'except Exception:\\n'\n"
        "    '    traceback.print_exc()\\n'\n"
        "    '    rc = 1\\n'\n"
        "    'finally:\\n'\n"
        "    f'    with open({rc_tmp!r}, \"w\", encoding=\"ascii\") as f:\\n'\n"
        "    '        f.write(str(rc))\\n'\n"
        "    f'    os.replace({rc_tmp!r}, {rc_path!r})\\n'\n"
        ")\n"
        "with open(runner_py, 'w', encoding='ascii') as rf:\n"
        "    rf.write(runner_code)\n"
        "env = os.environ.copy()\n"
        "env['PYTHONUNBUFFERED'] = '1'\n"
        "env['PYTHONIOENCODING'] = 'utf-8'\n"
        "log_fh = open(log_path, 'wb')\n"
        "proc = subprocess.Popen(\n"
        "    [sys.executable, '-u', runner_py],\n"
        "    stdin=subprocess.DEVNULL,\n"
        "    stdout=log_fh,\n"
        "    stderr=subprocess.STDOUT,\n"
        "    start_new_session=True,\n"
        "    close_fds=True,\n"
        "    env=env,\n"
        ")\n"
        "log_fh.close()\n"
        "with open(pid_path, 'w', encoding='ascii') as pf:\n"
        "    pf.write(str(proc.pid))\n"
        "print('COHERE_JOB_STARTED:' + str(proc.pid), flush=True)\n"
    )


def build_remote_poll_script(job_name: str, offset: int, max_bytes: int = 65536) -> str:
    """Build pure-ASCII script that reads incremental logs and checks background job state."""
    job_lit = json.dumps(job_name, ensure_ascii=True)
    sentinel_lit = json.dumps(POLL_SENTINEL, ensure_ascii=True)
    return (
        "import base64, json, os\n"
        "job_dir = '/content/cohere_work/jobs'\n"
        f"job_name = {job_lit}\n"
        f"offset = {int(offset)}\n"
        f"max_bytes = {int(max_bytes)}\n"
        "log_path = os.path.join(job_dir, job_name + '.log')\n"
        "rc_path = os.path.join(job_dir, job_name + '.rc')\n"
        "pid_path = os.path.join(job_dir, job_name + '.pid')\n"
        "chunk = b''\n"
        "new_offset = offset\n"
        "more = False\n"
        "if os.path.exists(log_path):\n"
        "    size = os.path.getsize(log_path)\n"
        "    if offset > size:\n"
        "        offset = size\n"
        "    with open(log_path, 'rb') as f:\n"
        "        f.seek(offset)\n"
        "        chunk = f.read(max_bytes)\n"
        "    new_offset = offset + len(chunk)\n"
        "    more = size > new_offset\n"
        "done = False\n"
        "rc = None\n"
        "alive = False\n"
        "def _check_pid_alive(path):\n"
        "    if not os.path.exists(path):\n"
        "        return False\n"
        "    try:\n"
        "        pid = int(open(path, 'r', encoding='ascii').read().strip())\n"
        "        os.kill(pid, 0)\n"
        "    except Exception:\n"
        "        return False\n"
        "    stat_path = f'/proc/{pid}/stat'\n"
        "    if os.path.exists(stat_path):\n"
        "        try:\n"
        "            stat_txt = open(stat_path, 'r', encoding='ascii', errors='replace').read()\n"
        "            rparen = stat_txt.rfind(')')\n"
        "            if rparen != -1:\n"
        "                state = stat_txt[rparen + 2:rparen + 3]\n"
        "                if state == 'Z':\n"
        "                    return False\n"
        "        except Exception:\n"
        "            pass\n"
        "    return True\n"
        "if os.path.exists(rc_path):\n"
        "    rc = int(open(rc_path, 'r', encoding='ascii').read().strip())\n"
        "    done = True\n"
        "else:\n"
        "    alive = _check_pid_alive(pid_path)\n"
        "    if not alive:\n"
        "        if os.path.exists(rc_path):\n"
        "            rc = int(open(rc_path, 'r', encoding='ascii').read().strip())\n"
        "            done = True\n"
        "        else:\n"
        "            done = True\n"
        "            rc = -1\n"
        "payload = {\n"
        "    'offset': new_offset,\n"
        "    'chunk_b64': base64.b64encode(chunk).decode('ascii'),\n"
        "    'done': done,\n"
        "    'rc': rc,\n"
        "    'alive': alive,\n"
        "    'more': more,\n"
        "}\n"
        f"print({sentinel_lit} + json.dumps(payload, ensure_ascii=True), flush=True)\n"
    )


def run_remote_job(
    colab_bin: str,
    session: str,
    job_name: str,
    worker_source: str,
    work_dir: Path,
    auth_mode: str = "oauth2",
    config_file: str = "",
    poll_interval: float | None = None,
    max_consecutive_errors: int = 12,
) -> None:
    """Launch a detached remote job on Colab and stream logs via resilient short polls."""
    if poll_interval is None:
        poll_interval = DEFAULT_POLL_INTERVAL

    launch_file = work_dir / f"launch_{job_name}.py"
    launch_file.write_text(build_remote_launch_script(job_name, worker_source), encoding="ascii")
    run_colab_cmd_with_retry(
        colab_bin,
        ["exec", "-s", session, "--timeout", "60", "-f", str(launch_file)],
        auth_mode=auth_mode,
        config_file=config_file,
        capture=True,
        retries=3,
    )

    offset = 0
    consecutive_errors = 0
    poll_file = work_dir / f"poll_{job_name}.py"

    while True:
        poll_file.write_text(build_remote_poll_script(job_name, offset), encoding="ascii")
        try:
            proc = run_colab_cmd(
                colab_bin,
                ["exec", "-s", session, "--timeout", "30", "-f", str(poll_file)],
                auth_mode=auth_mode,
                config_file=config_file,
                capture=True,
            )
        except RuntimeError as exc:
            if is_non_retryable_colab_error(str(exc)):
                raise
            consecutive_errors += 1
            if consecutive_errors > max_consecutive_errors:
                raise
            print(
                f"[colab] 轮询连接中断 (重试 {consecutive_errors}/{max_consecutive_errors})，远端任务仍在后台运行...",
                flush=True,
            )
            time.sleep(min(10.0, 2.0 * consecutive_errors))
            continue

        payload = None
        for line in reversed((proc.stdout or "").splitlines()):
            if line.startswith(POLL_SENTINEL):
                try:
                    payload = json.loads(line[len(POLL_SENTINEL):])
                    break
                except json.JSONDecodeError:
                    payload = None

        if payload is None:
            consecutive_errors += 1
            if consecutive_errors > max_consecutive_errors:
                raise RuntimeError(f"远端轮询 `{job_name}` 未返回状态数据: {(proc.stdout or '').strip()}")
            time.sleep(min(10.0, 2.0 * consecutive_errors))
            continue

        consecutive_errors = 0
        chunk_b64 = payload.get("chunk_b64") or ""
        if chunk_b64:
            text_chunk = base64.b64decode(chunk_b64).decode("utf-8", errors="replace")
            if text_chunk:
                sys.stdout.write(text_chunk)
                sys.stdout.flush()

        offset = int(payload.get("offset", offset))

        if payload.get("more"):
            continue

        if payload.get("done"):
            rc = payload.get("rc")
            if rc != 0:
                raise RuntimeError(f"远端任务 `{job_name}` 失败 (exit code {rc})")
            return

        time.sleep(poll_interval)


def build_remote_args_from_ns(args: argparse.Namespace) -> list[str]:
    remote = [
        "--model", args.model,
        "--language", args.language,
        "--transcript_mode", args.transcript_mode,
        "--channel_mode", args.channel_mode,
        "--binaural_corr_threshold", str(args.binaural_corr_threshold),
        "--binaural_label", args.binaural_label,
        "--vad_threshold", str(args.vad_threshold),
        "--vad_min_speech_ms", str(args.vad_min_speech_ms),
        "--vad_min_silence_ms", str(args.vad_min_silence_ms),
        "--vad_speech_pad_ms", str(args.vad_speech_pad_ms),
        "--vad_max_speech_s", str(args.vad_max_speech_s),
        "--batch_size", str(args.batch_size),
        "--output_format", args.output_format,
    ]
    remote.append("--vad" if args.vad_enabled else "--no-vad")
    remote.append("--save_ear_subtitles" if args.save_ear_subtitles else "--no-save_ear_subtitles")
    remote.append("--timestamps" if args.timestamps else "--no-timestamps")
    remote.append("--dedup_loops" if args.dedup_loops else "--no-dedup_loops")
    return remote


def build_arg_parser(defaults: dict) -> argparse.ArgumentParser:
    p = local_infer.build_arg_parser(defaults)
    p.description = "通过官方 Google Colab CLI 在 Colab 云端 GPU 上运行 Cohere-Transcribe-ASMR-Pipeline"
    p.add_argument("--gpu", default="T4", choices=["T4", "L4", "G4", "A100", "H100"], help="Colab 远程 GPU 类型")
    p.add_argument("--session", default="cohere-asr", help="Colab 会话名称")
    p.add_argument("--keep_session", action="store_true", help="跑完后保留 Colab 会话（不自动 colab stop）")
    p.add_argument("--auth_mode", default="oauth2", choices=["oauth2", "adc"], help="Colab CLI 鉴权方式")
    p.add_argument("--colab_bin", default="", help="手动指定 colab 可执行文件路径")
    p.add_argument("--colab_config", default="", help="Colab CLI 会话状态文件路径（可选）")
    return p


def run_colab_pipeline(args: argparse.Namespace) -> int:
    raw_inputs = list(args.inputs)
    if not raw_inputs:
        print("=" * 60)
        print("Cohere Transcribe 2.0 [Google Colab CLI 云端 GPU 模式]")
        print("请拖入音频/视频文件或文件夹到此处，然后按回车（直接回车退出）:")
        try:
            entered = input("> ").strip()
        except EOFError:
            entered = ""
        if not entered:
            return 0
        raw_inputs = [entered]

    media_files = collect_media_files(raw_inputs, recursive=args.recursive)
    if not media_files:
        print("[!] 未找到支持的音视频文件。")
        return 1

    formats = [f.strip().lower().lstrip(".") for f in args.output_format.split(",") if f.strip()] or ["srt"]
    effective_subdir = local_infer.resolve_effective_subdir(
        args.output_subdir,
        backend="colab",
        channel_mode=args.channel_mode,
        vad_enabled=args.vad_enabled,
        model=args.model,
        gpu=args.gpu,
    )
    pending = []
    for mp in media_files:
        base_out = local_infer.resolve_output_base(
            mp, args.output_dir, output_subdir=effective_subdir, create_dir=False
        )
        if not args.overwrite and local_infer.all_outputs_exist(base_out, formats):
            print(f"[SKIP] 已存在全部目标输出，跳过: {mp.name}")
        else:
            pending.append(mp)

    if not pending:
        print("[+] 所有文件均已处理完成。")
        return 0

    colab_bin = find_colab_cli(args.colab_bin)
    subdir_msg = f" | 输出子目录: {effective_subdir}" if (not args.output_dir and effective_subdir) else ""
    print(f"[*] 使用 Colab CLI: {colab_bin} | 目标 GPU: {args.gpu} | 会话: {args.session}{subdir_msg}")

    remote_args = build_remote_args_from_ns(args)
    session_created = False

    with tempfile.TemporaryDirectory() as td:
        td_path = Path(td)
        zip_path = build_pipeline_zip(td_path / "cohere_pipeline.zip")
        setup_source = build_remote_setup_script()
        run_source = build_remote_run_script(remote_args)

        try:
            print(f"[*] 正在申请 Colab {args.gpu} 实例（首次使用将弹出浏览器完成 Google 登录授权）...")
            run_colab_cmd(
                colab_bin,
                ["new", "-s", args.session, "--gpu", args.gpu],
                auth_mode=args.auth_mode,
                config_file=args.colab_config,
            )
            session_created = True

            print(f"[*] 上传流水线代码 ({zip_path.stat().st_size / 1024:.1f} KB)...")
            run_colab_cmd_with_retry(
                colab_bin,
                ["upload", "-s", args.session, str(zip_path), "/content/cohere_pipeline.zip"],
                auth_mode=args.auth_mode,
                config_file=args.colab_config,
            )

            print("[*] 在 Colab GPU 节点安装/校验运行依赖（后台守护 + 断线自动重连）...")
            run_remote_job(
                colab_bin,
                args.session,
                "setup",
                setup_source,
                td_path,
                auth_mode=args.auth_mode,
                config_file=args.colab_config,
            )

            for idx, media_path in enumerate(pending, 1):
                print(f"\n[{idx}/{len(pending)}] 本地预压缩并上传: {media_path.name}")
                flac_path = td_path / f"upload_{idx}.flac"
                compress_to_16k_flac(media_path, flac_path)
                print(f"  压缩后体积: {flac_path.stat().st_size / (1024 * 1024):.2f} MB")

                run_colab_cmd_with_retry(
                    colab_bin,
                    ["upload", "-s", args.session, str(flac_path), "/content/cohere_work/input.flac"],
                    auth_mode=args.auth_mode,
                    config_file=args.colab_config,
                )

                print("  [*] 在 Colab GPU 上执行 Whisper-VAD + Cohere ASR（后台守护 + 断线自动重连）...")
                run_remote_job(
                    colab_bin,
                    args.session,
                    f"infer_{idx}",
                    run_source,
                    td_path,
                    auth_mode=args.auth_mode,
                    config_file=args.colab_config,
                )

                manifest_local = td_path / f"manifest_{idx}.json"
                run_colab_cmd_with_retry(
                    colab_bin,
                    ["download", "-s", args.session, "/content/cohere_work/manifest.json", str(manifest_local)],
                    auth_mode=args.auth_mode,
                    config_file=args.colab_config,
                )
                produced = json.loads(manifest_local.read_text(encoding="utf-8"))
                base_out = local_infer.resolve_output_base(
                    media_path, args.output_dir, output_subdir=effective_subdir, create_dir=True
                )
                base_out.parent.mkdir(parents=True, exist_ok=True)

                for fname in produced:
                    # input.<ext> -> <media_stem>.<ext>, input.L.srt -> <media_stem>.L.srt
                    suffix_part = fname[len("input"):] if fname.startswith("input") else f".{fname}"
                    target = Path(f"{base_out}{suffix_part}")
                    run_colab_cmd_with_retry(
                        colab_bin,
                        ["download", "-s", args.session, f"/content/cohere_work/out/{fname}", str(target)],
                        auth_mode=args.auth_mode,
                        config_file=args.colab_config,
                    )
                    print(f"  [+] 已拉回: {target}")

        except Exception as exc:
            print(f"\n[-] Colab 云端执行中断: {exc}")
            print("提示：若遇 401/403 鉴权问题，请先运行 `colab sessions` 登录或改用 `--auth_mode adc`；若遇 GPU 配额 400 错误请改用 `--gpu T4`；若远端命令失败可运行 `colab log -s " + args.session + "` 查看远端日志。")
            return 1
        finally:
            if session_created and not args.keep_session:
                try:
                    print(f"\n[*] 正在释放 Colab 会话 `{args.session}`...")
                    run_colab_cmd(
                        colab_bin,
                        ["stop", "-s", args.session],
                        auth_mode=args.auth_mode,
                        config_file=args.colab_config,
                    )
                except Exception as stop_exc:
                    print(f"[!] 释放会话失败，请手动执行 `colab stop -s {args.session}`: {stop_exc}")

    return 0


def main():
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--config", default=str(PROJECT_ROOT / "config.json"))
    known, _ = pre.parse_known_args()
    defaults = local_infer.load_config(Path(known.config))
    parser = build_arg_parser(defaults)
    args = parser.parse_args()
    raise SystemExit(run_colab_pipeline(args))


if __name__ == "__main__":
    main()
