r"""pi-H3 v1.5 next to v1.0 (MiniMax H3): the GPU checks of the plan's 確認 → GPU (product code read only).

Items (each one only with the owner's OK, the owner's backend stopped first):

  B0   the v1.0 baseline with the code BEFORE C2 (run it right before C2 is committed): exactly the
       2026-11-23 P1 request (runs/P1/result.json of the archive: FL2VA, T2V, 1280x768x73, 24 fps, seed 1234,
       sage, VRAM 16GB mode on, prefetch on, keep_resident off, pi_h3 "4steps", steps / shifts left to the
       server). Saves the video / audio stream MD5s (ffmpeg packet copy, the container left out). Whether
       they equal the archived P1 MD5s is recorded as a reference only (not a pass condition).
  R    after C2 / C3 and the v1.5 install: ONE backend session, keep_resident on (the setting of the
       2026-11-23 item R, so the DiT is kept between jobs), 4steps -> v15_4steps -> 4steps, otherwise the
       B0 request. Jobs 1 and 3: stream MD5 == B0's. Each job: DiT built from the file (dit_source "file");
       jobs 2 and 3: h3.pi_h3.resident_dropped == the previous job's choice (job 1 is the session's first
       job: no kept DiT exists, so the engine writes no resident_dropped; recorded, not judged). Job 2:
       the v1.5 record checks below.
  A2   one v15_2steps job with the B0 request: the same v1.5 record checks.

The v1.5 record checks: pi_h3_used == choice, h3.pi_h3.choice == choice, h3.pi_h3.steps and the job's
steps / shifts (4 or 2, 12, 3), h3.pi_h3.sigmas == the v1.5 closed form plus the terminal 0 (within
SIGMA_TOL; video [1, 30/31, 0.9, 2/3] / audio [1, 15/17, 9/13, 1/3] for 4 steps, video [1, 6/7] /
audio [1, 0.6] for 2), initial_state.sigma0_video == sigma0_audio == 1.0, LoRA pairs 138, adapter counts
12 / 50 / 4 / 7 (quant_layers / adaln_weights / adaln_biases / final_tensors), DWD chunks recorded, the
decode by DWD. The v1.0 jobs keep the 2026-11-23 record checks (pi_checks).

Gate before each item (as 2026-11-23): nothing listens on the owner's port 18620, no engine worker process
is left, the GPU memory used is at most 3,072 MiB (and no other python / uvicorn on the GPU). Otherwise
the item is refused. Before the gate, each item's prerequisites (prereq()) are checked: B0 refuses when
the working tree already accepts the v1.5 choices (C2 present; --allow-b0-after-c2 overrides), R needs
B0's MD5s, and R / A2 need C2 and the v1.5 file installed.

From the repo root (PowerShell or Git Bash; the APP venv; this script never imports torch):

    .venv/Scripts/python.exe -X utf8 outputs/h3-pih3-v15-gates-2026-12-12/h3_pih3_v15_gates.py --dry-run
    .venv/Scripts/python.exe -X utf8 outputs/h3-pih3-v15-gates-2026-12-12/h3_pih3_v15_gates.py --gate-check
    .venv/Scripts/python.exe -X utf8 outputs/h3-pih3-v15-gates-2026-12-12/h3_pih3_v15_gates.py --live --only B0
    .venv/Scripts/python.exe -X utf8 outputs/h3-pih3-v15-gates-2026-12-12/h3_pih3_v15_gates.py --post-only

Adapted from Docs/Outputs-archive/h3-pih3-gates-2026-11-23/h3_pih3_gates.py (temp yaml / state under _rt/,
own port, gate, backend stopped in finally, stream MD5, home-path scrub, halt marker, result.json per item,
--post-only summary). A verdict other than "pass" (or "refused") writes runs/_halt.json; later items refuse
until --continue-after-halt is given.

Exit codes: 0 = ran (verdicts are in the records), 1 = gate / prerequisites / setup refused,
2 = bad arguments, 3 = a job failed / an item did not pass / refused by the halt marker.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import socket
import subprocess
import sys
import time
import traceback
import urllib.error
import urllib.request
from datetime import datetime
from pathlib import Path
from typing import Any

sys.dont_write_bytecode = True

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
PY_APP = REPO / ".venv" / "Scripts" / "python.exe"
RUNS = HERE / "runs"
RT = HERE / "_rt"
LOG_DIR = HERE / "logs"
HALT = RUNS / "_halt.json"
SUMMARY_JSON = HERE / "summary.json"
SUMMARY_MD = HERE / "summary.md"
PORT_DEFAULT = 18699
OWNER_PORT = 18620
GPU_BUSY_MIB = 3072
TEMP_CONFIG_NAME = "config.h3pih3v15gates.yaml"
TEMP_STATE_NAME = "state.h3pih3v15gates.json"
H3 = "MiniMaxH3"
H3_CATEGORIES = ("transformer", "text_encoder", "video_vae", "audio")
JOB_TIMEOUT = 1200

ARCHIVE = REPO / "Docs" / "Outputs-archive" / "h3-pih3-gates-2026-11-23"
P1_RESULT = ARCHIVE / "runs" / "P1" / "result.json"
#: The 2026-11-23 P1's stream MD5s (= the 2026-11-22 spike's P1), runs/P1/result.json compare.md5.
P1_MD5 = {"video": "5032270a5c480c84d940fb34a158374b", "audio": "3fb0f609263a27c60ce105da10cb9ff9"}

WEIGHTS = REPO / "models" / "MiniMaxH3" / "Weights"
FL2VA = "minimax_h3_fl2va_pruned_int8_convrot.safetensors"
#: The plan's descriptor minimum (2,100,000,000 B); h3_pih3_format.PI_H3_MIN_BYTES once C2 has it.
PI_H3_MIN_BYTES_PLAN = 2_100_000_000

#: Same string as the 2026-11-22 spike's DEFAULT_PROMPT and the 2026-11-23 P1 (VERIFICATION_LOG §223.6).
CITY = ("A busy city street at dusk seen from the sidewalk. Pedestrians walk past the camera, their footsteps "
        "clicking on the pavement; cars and a bus drive by with engine hum and tire noise, and a car horn honks "
        "in the distance. Steady camera.")

V10 = ("4steps", "2steps")
V15 = ("v15_4steps", "v15_2steps")
STEPS = {"4steps": 4, "2steps": 2, "v15_4steps": 4, "v15_2steps": 2}
#: The plan's PI_H3_VARIANTS (max_raw_t, final_step_size_scale); used only by the dry-run's self-check.
SCHEDULE = {"4steps": (0.96, 0.6), "2steps": (0.93, 0.6), "v15_4steps": (1.0, 0.5), "v15_2steps": (1.0, 0.5)}
#: The v1.5 sigmas in closed form (the plan's テストと門 table), each followed by the terminal 0 the
#: engine records (pi_h3_sigma_schedule: float32 [n_steps + 1]; the 2026-11-23 P1 record has 5 values).
V15_SIGMAS = {
    "v15_4steps": {"video": [1.0, 30 / 31, 0.9, 2 / 3, 0.0], "audio": [1.0, 15 / 17, 9 / 13, 1 / 3, 0.0]},
    "v15_2steps": {"video": [1.0, 6 / 7, 0.0], "audio": [1.0, 0.6, 0.0]},
}
ADAPTER_COUNTS = {"quant_layers": 12, "adaln_weights": 50, "adaln_biases": 4, "final_tensors": 7}
LORA_PAIRS = 138
SHIFT_VIDEO, SHIFT_AUDIO = 12.0, 3.0
SIGMA_TOL = 1e-6
WORKER_RE = re.compile(r"-m\s+engine\w*\.worker|engine\w*[\\/]worker\.py|engine_direct\.py")

# ---------------------------------------------------------------------------------------------
# Home-folder scrubbing (copied from the predecessor)
# ---------------------------------------------------------------------------------------------


def _home_variants() -> list[str]:
    v: set[str] = set()
    for h in (os.path.expanduser("~"), os.environ.get("USERPROFILE"), os.environ.get("HOME")):
        if h and len(h) >= 6:
            v.add(h.rstrip("\\/"))
    if os.name == "nt":
        try:
            import ctypes  # noqa: PLC0415

            for h in list(v):
                buf = ctypes.create_unicode_buffer(1024)
                if ctypes.windll.kernel32.GetShortPathNameW(h, buf, 1024):
                    v.add(buf.value.rstrip("\\/"))
        except Exception:  # noqa: BLE001
            pass
    out: set[str] = set()
    for h in v:
        out |= {h, h.replace("\\", "/"), h.replace("\\", "\\\\")}
    return sorted(out, key=len, reverse=True)


_HOME_RE = re.compile("|".join(re.escape(h) for h in _home_variants()) or r"(?!x)x", re.I)


def scrub(obj: Any) -> Any:
    if isinstance(obj, str):
        return _HOME_RE.sub("<user>", obj)
    if isinstance(obj, dict):
        return {scrub(k) if isinstance(k, str) else k: scrub(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [scrub(x) for x in obj]
    return obj


def scrub_files() -> list[str]:
    changed = []
    for base in (LOG_DIR, RT, RUNS):
        if not base.exists():
            continue
        for p in base.rglob("*"):
            if p.is_file() and p.suffix.lower() in (".log", ".txt", ".json", ".yaml", ".yml"):
                try:
                    text = p.read_text(encoding="utf-8", errors="replace")
                except OSError:
                    continue
                new = _HOME_RE.sub("<user>", text)
                if new != text:
                    p.write_text(new, encoding="utf-8", newline="\n")
                    changed.append(rel(p))
    return changed


def rel(p) -> str:
    try:
        return Path(p).resolve().relative_to(REPO).as_posix()
    except (ValueError, OSError):
        return scrub(str(p))


def absolute(p) -> str:
    """For the owner's viewing list: the Windows path to open."""
    return scrub(str(Path(p).resolve()))


# ---------------------------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------------------------


class Log:
    def __init__(self) -> None:
        self.file = None

    def open(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self.file = open(path, "a", encoding="utf-8", newline="\n")

    def __call__(self, msg: str) -> None:
        line = scrub(f"[{datetime.now().strftime('%H:%M:%S')}] {msg}")
        print(line, flush=True)
        if self.file is not None:
            self.file.write(line + "\n")
            self.file.flush()

    def close(self) -> None:
        if self.file is not None:
            self.file.close()
            self.file = None


log = Log()


def now_iso() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(scrub(json.loads(json.dumps(obj, default=str))), ensure_ascii=False, indent=2) + "\n",
                   encoding="utf-8", newline="\n")
    os.replace(tmp, path)


def read_json(path: Path) -> dict:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        return {}


def write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(scrub(text.replace("\r\n", "\n")), encoding="utf-8", newline="\n")


def tool(name: str) -> str:
    local = REPO / "tools" / "ffmpeg" / "bin" / f"{name}.exe"
    if local.is_file():
        return str(local)
    found = shutil.which(name)
    if not found:
        raise SystemExit(f"{name} not found")
    return found


def run_cmd(cmd: list[str], timeout: float | None = None, cwd=None, env=None) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=timeout,
                          cwd=cwd, env=env)


def git_info() -> dict:
    out: dict[str, Any] = {}
    try:
        out["head"] = run_cmd(["git", "rev-parse", "HEAD"], 60, str(REPO)).stdout.strip() or None
        out["branch"] = run_cmd(["git", "rev-parse", "--abbrev-ref", "HEAD"], 60, str(REPO)).stdout.strip() or None
        st = run_cmd(["git", "status", "--porcelain"], 120, str(REPO))
        out["status_porcelain"] = [ln for ln in (st.stdout or "").splitlines() if ln.strip()]
        out["dirty"] = bool(out["status_porcelain"])
    except Exception as exc:  # noqa: BLE001
        out["error"] = f"{type(exc).__name__}: {exc}"
    return out


def get(d: Any, *keys, default=None):
    for k in keys:
        if not isinstance(d, dict):
            return default
        d = d.get(k)
    return default if d is None else d


# ---------------------------------------------------------------------------------------------
# Media: probe, stream MD5, frame / audio differences (ffmpeg + numpy, no GPU; from the predecessor)
# ---------------------------------------------------------------------------------------------


def ffprobe(path: Path) -> dict:
    exe = tool("ffprobe")
    v = run_cmd([exe, "-v", "error", "-select_streams", "v:0", "-count_frames", "-show_entries",
                 "stream=codec_name,width,height,pix_fmt,r_frame_rate,nb_read_frames,duration", "-of", "json",
                 str(path)])
    a = run_cmd([exe, "-v", "error", "-select_streams", "a:0", "-show_entries",
                 "stream=codec_name,sample_rate,channels,duration", "-of", "json", str(path)])
    vs = (json.loads(v.stdout or "{}").get("streams") or [{}])[0]
    as_ = (json.loads(a.stdout or "{}").get("streams") or [None])[0]
    nb = vs.get("nb_read_frames")
    vs["nb_read_frames"] = int(nb) if nb not in (None, "N/A") else None
    return {"path": rel(path), "video": vs, "audio": as_}


def stream_md5(mp4: Path, which: str) -> str | None:
    """MD5 of one stream's packets, the container left out (the predecessor's stream_md5)."""
    proc = subprocess.run([tool("ffmpeg"), "-v", "error", "-i", str(mp4), "-map", f"0:{which}:0", "-c", "copy",
                           "-f", "md5", "-"], capture_output=True, encoding="utf-8", errors="replace")
    if proc.returncode != 0:
        if "matches no streams" in (proc.stderr or ""):
            return None
        raise RuntimeError(f"ffmpeg md5 ({which}) failed: {proc.stderr.strip()[-300:]}")
    line = (proc.stdout or "").strip().splitlines()[-1:] or [""]
    return line[0].split("=", 1)[1] if line[0].startswith("MD5=") else None


def stream_md5s(mp4: Path) -> dict:
    return {"video": stream_md5(mp4, "v"), "audio": stream_md5(mp4, "a")}


def frame_diff(a: Path, b: Path) -> dict:
    """Per-frame PSNR (rgb24, 0-255) between two mp4 of the same size, frame by frame through two ffmpeg pipes."""
    import numpy as np  # noqa: PLC0415

    pa, pb = ffprobe(a)["video"], ffprobe(b)["video"]
    if (pa.get("width"), pa.get("height")) != (pb.get("width"), pb.get("height")):
        return {"error": f"size differs {pa.get('width')}x{pa.get('height')} vs {pb.get('width')}x{pb.get('height')}"}
    w, h = int(pa["width"]), int(pa["height"])
    n = w * h * 3
    cmd = lambda p: [tool("ffmpeg"), "-v", "error", "-i", str(p), "-map", "0:v:0", "-f", "rawvideo",  # noqa: E731
                     "-pix_fmt", "rgb24", "-"]
    ka = subprocess.Popen(cmd(a), stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    kb = subprocess.Popen(cmd(b), stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    psnr, ratio, maxd, frames, extra = [], [], 0, 0, False
    try:
        while True:
            ra, rb = ka.stdout.read(n), kb.stdout.read(n)
            if len(ra) < n or len(rb) < n:
                extra = (len(ra) == n) != (len(rb) == n)
                break
            x = np.frombuffer(ra, np.uint8).astype(np.int16)
            y = np.frombuffer(rb, np.uint8).astype(np.int16)
            d = np.abs(x - y)
            mse = float((d.astype(np.float64) ** 2).mean())
            psnr.append(float("inf") if mse == 0 else float(10 * np.log10(255.0 ** 2 / mse)))
            ratio.append(float((d > 0).mean()))
            maxd = max(maxd, int(d.max()))
            frames += 1
    finally:
        for k in (ka, kb):
            k.kill()
            k.wait()
    fin = [p for p in psnr if p != float("inf")]
    return {"frames_compared": frames, "frame_count_differs": bool(extra) or pa.get("nb_read_frames") != pb.get("nb_read_frames"),
            "identical_frames": sum(1 for p in psnr if p == float("inf")),
            "psnr_min_db": round(min(fin), 3) if fin else None,
            "psnr_mean_db_finite": round(sum(fin) / len(fin), 3) if fin else None,
            "differing_value_ratio": round(sum(ratio) / len(ratio), 6) if ratio else None,
            "max_abs_diff": maxd, "psnr_per_frame": [None if p == float("inf") else round(p, 2) for p in psnr]}


def audio_diff(a: Path, b: Path) -> dict:
    import numpy as np  # noqa: PLC0415

    def pcm(p):
        r = subprocess.run([tool("ffmpeg"), "-v", "error", "-i", str(p), "-map", "0:a:0", "-f", "f32le", "-ac", "2",
                            "-"], capture_output=True)
        return np.frombuffer(r.stdout, np.float32) if r.returncode == 0 else None

    x, y = pcm(a), pcm(b)
    if x is None or y is None:
        return {"error": "no audio stream in one of the files"}
    m = min(len(x), len(y))
    d = np.abs(x[:m] - y[:m]) if m else np.zeros(1, np.float32)
    return {"samples": [int(len(x)), int(len(y))], "max_abs_diff": float(d.max()),
            "rms_diff": float(np.sqrt((d.astype(np.float64) ** 2).mean()))}


def compare(mp4: Path, ref: dict) -> dict:
    """``ref``: {"label", "mp4": Path | None, "md5": {"video", "audio"} | None}. MD5 first; when it differs and
    the reference mp4 exists, the frame / audio differences."""
    out: dict[str, Any] = {"label": ref["label"], "ref_mp4": rel(ref["mp4"]) if ref.get("mp4") else None}
    ref_md5 = ref.get("md5")
    if ref_md5 is None and ref.get("mp4") and Path(ref["mp4"]).is_file():
        ref_md5 = stream_md5s(Path(ref["mp4"]))
    if not ref_md5 or not ref_md5.get("video"):
        out["error"] = "reference missing"
        return out
    md5 = stream_md5s(mp4)
    out.update(md5=md5, ref_md5=ref_md5, video_equal=md5["video"] == ref_md5.get("video"),
               audio_equal=md5["audio"] == ref_md5.get("audio"))
    out["equal"] = out["video_equal"] and out["audio_equal"]
    if not out["equal"] and ref.get("mp4") and Path(ref["mp4"]).is_file():
        if not out["video_equal"]:
            fd = frame_diff(mp4, Path(ref["mp4"]))
            out["frames"] = {k: v for k, v in fd.items() if k != "psnr_per_frame"}
            out["psnr_per_frame"] = fd.get("psnr_per_frame")
        if not out["audio_equal"]:
            out["audio"] = audio_diff(mp4, Path(ref["mp4"]))
    return out


# ---------------------------------------------------------------------------------------------
# The items
# ---------------------------------------------------------------------------------------------


def base_body(**kw) -> dict:
    """The 2026-11-23 P1 request without pi_h3 (its runs/P1/result.json jobs[0].request; the dry-run compares)."""
    b = {"prompt": CITY, "width": 1280, "height": 768, "num_frames": 73, "frame_rate": 24.0, "seed": 1234,
         "attention_backend": "sage", "vram16_mode": True, "block_swap_prefetch": True, "keep_resident": False}
    b.update(kw)
    return b


def pi(choice: str, **kw) -> dict:
    # steps / shifts left out: the server fills the choice's values (adapter.prefill_request)
    return base_body(pi_h3=choice, **kw)


def job(name: str, body: dict, *, compare_to: str | None = None, resident: dict | None = None) -> dict:
    """``compare_to``: "P1" (B0's reference only) / "B0" (R's v1.0 jobs, judged). ``resident``: R's switch
    checks, {"first": True} or {"expect_dropped": <the previous job's choice>}."""
    return {"name": name, "file": FL2VA, "body": body, "compare_to": compare_to, "resident": resident,
            "timeout": JOB_TIMEOUT}


def items() -> dict[str, dict]:
    I: dict[str, dict] = {}
    I["B0"] = {"title": "v1.0 4steps の基準（P1 と同じ要求・C2 の前のコード）",
               "rule": "完了し、フレーム数・画角・音声が期待どおりで、記録（pi_h3_used・h3.pi_h3）が揃う。"
                       "ストリームの MD5 を保存する。P1 の MD5 と同じかどうかは参考の記録で、合否に入れない",
               "jobs": [job("B0", pi("4steps"), compare_to="P1")]}
    kr = {"keep_resident": True}
    I["R"] = {"title": "常駐 on の 1 セッションで 4steps → v15_4steps → 4steps",
              "rule": "3 本とも完了し、1 本目と 3 本目のストリームの MD5 が B0 と一致。毎回、本体をファイルから組み直し"
                      "（dit_source file）、2 本目と 3 本目の h3.pi_h3.resident_dropped が前のジョブの選択。"
                      "2 本目は v1.5 の記録の検査（pi_h3_used・choice・ステップ数 4・shift 12/3・シグマが閉じた式・"
                      "sigma0 が 1.0・LoRA 138 組・12/50/4/7・DWD の塊）に合格",
              "jobs": [job("R1_4steps", pi("4steps", **kr), compare_to="B0", resident={"first": True}),
                       job("R2_v15_4steps", pi("v15_4steps", **kr), resident={"expect_dropped": "4steps"}),
                       job("R3_4steps", pi("4steps", **kr), compare_to="B0", resident={"expect_dropped": "v15_4steps"})]}
    I["A2"] = {"title": "v15_2steps の単発（B0 と同じ要求）",
               "rule": "完了し、フレーム数・画角・音声が期待どおりで、v1.5 の記録の検査（ステップ数 2・シグマは映像 "
                       "[1, 6/7]・音声 [1, 0.6]、ほかは R の 2 本目と同じ）に合格",
               "jobs": [job("A2", pi("v15_2steps"))]}
    return I


ITEMS = items()
VIEWING = [("R の 1 本目（v1.0 4s）", "R", "R1_4steps"), ("R の 2 本目（v1.5 4s）", "R", "R2_v15_4steps"),
           ("任意: A2（v1.5 2s）", "A2", "A2")]


def mp4_name(item: str, job_name: str) -> str:
    return "output.mp4" if job_name == item else f"{job_name}.mp4"


def p1_record() -> dict:
    """The archived P1: request, stream MD5s and sigmas."""
    r = read_json(P1_RESULT)
    j = (r.get("jobs") or [{}])[0]
    return {"request": j.get("request"), "md5": get(j, "compare", "md5"),
            "sigmas": get(j, "picks", "pi_h3", "sigmas"), "verdict": r.get("verdict")}


def b0_md5() -> dict | None:
    j = (read_json(RUNS / "B0" / "result.json").get("jobs") or [{}])[0]
    md5 = j.get("stream_md5")
    return md5 if md5 and md5.get("video") and md5.get("audio") else None


def ref_for(name: str) -> dict:
    if name == "P1":
        return {"label": "P1 (2026-11-23, archived record; reference only)", "mp4": None, "md5": P1_MD5}
    mp4 = RUNS / "B0" / "output.mp4"
    return {"label": "B0 (this script)", "mp4": mp4 if mp4.is_file() else None, "md5": b0_md5()}


# ---------------------------------------------------------------------------------------------
# Prerequisites (torch-free imports of the working tree): C2 present?  pi-H3 files installed?
# ---------------------------------------------------------------------------------------------


def descriptor() -> dict:
    return read_json(REPO / "scripts" / "manifests" / "40-minimaxh3.json")


def pi_min_bytes() -> int:
    try:
        sys.path.insert(0, str(REPO))
        import h3_pih3_format as PF  # noqa: PLC0415

        return int(getattr(PF, "PI_H3_MIN_BYTES", PI_H3_MIN_BYTES_PLAN))
    except Exception:  # noqa: BLE001
        return PI_H3_MIN_BYTES_PLAN


def pi_file(choice: str) -> dict:
    """The descriptor's asset for ``choice`` (key f"pi_h3_{choice}_path", the plan's §2), and whether the file
    is installed (exists and at least the minimum size, the plan's §3 rule)."""
    key = f"pi_h3_{choice}_path"
    relp = (descriptor().get("assets") or {}).get(key)
    rec: dict[str, Any] = {"choice": choice, "asset_key": key, "declared": bool(relp)}
    if not relp:
        rec.update(path=None, exists=False, size=None, installed=False)
        return rec
    p = REPO / "models" / relp
    rec["path"] = rel(p)
    rec["exists"] = p.is_file()
    rec["size"] = p.stat().st_size if rec["exists"] else None
    rec["min_bytes"] = pi_min_bytes()
    rec["installed"] = bool(rec["exists"] and rec["size"] >= rec["min_bytes"])
    return rec


def c2_markers() -> dict:
    """Does the working tree accept the v1.5 choices (api.models' Literal, C2)?"""
    sys.path.insert(0, str(REPO))
    out: dict[str, Any] = {}
    try:
        from api.models import GenerateRequest  # noqa: PLC0415

        for ch in V15:
            try:
                GenerateRequest(**pi(ch))
                out[f"api_accepts_{ch}"] = True
            except Exception:  # noqa: BLE001
                out[f"api_accepts_{ch}"] = False
    except Exception as exc:  # noqa: BLE001
        out["error"] = f"{type(exc).__name__}: {exc}"
    try:
        import h3_pih3_format as PF  # noqa: PLC0415

        out["format_has_PI_H3_VARIANTS"] = hasattr(PF, "PI_H3_VARIANTS")
    except Exception as exc:  # noqa: BLE001
        out["format_error"] = f"{type(exc).__name__}: {exc}"
    out["present"] = any(out.get(f"api_accepts_{ch}") for ch in V15) or bool(out.get("format_has_PI_H3_VARIANTS"))
    return out


def prereq(item: str, allow_b0_after_c2: bool = False) -> dict:
    """What an item needs before its gate; ``blocking`` lists the reasons it cannot run yet."""
    c2 = c2_markers()
    rec: dict[str, Any] = {"c2": c2, "blocking": []}
    need = {"B0": ["4steps"], "R": ["4steps", "v15_4steps"], "A2": ["v15_2steps"]}[item]
    rec["pi_files"] = {ch: pi_file(ch) for ch in need}
    for ch, f in rec["pi_files"].items():
        if not f["installed"]:
            why = ("記述子に無い" if not f["declared"] else "ファイルが無い" if not f["exists"]
                   else f"{f['size']} B で最小 {f['min_bytes']} B に足りない")
            rec["blocking"].append(f"pi-H3 {ch} が導入されていない（assets.{f['asset_key']}: {why}）")
    if item == "B0" and c2["present"] and not allow_b0_after_c2:
        rec["blocking"].append("作業ツリーに C2 が入っている（v1.5 の選択を受け付ける）。B0 は C2 の前のコードで回す"
                               "（承知の上なら --allow-b0-after-c2）")
    if item in ("R", "A2"):
        for ch in {"R": ["v15_4steps"], "A2": ["v15_2steps"]}[item]:
            if not c2.get(f"api_accepts_{ch}"):
                rec["blocking"].append(f"API が pi_h3=\"{ch}\" を受け付けない（C2 がまだ）")
    if item == "R" and not b0_md5():
        rec["blocking"].append("B0 のストリームの MD5 が無い（先に B0 を回す）")
    return rec


# ---------------------------------------------------------------------------------------------
# The gate (port 18620, leftover workers, GPU). Counts only: no process path is recorded. (predecessor)
# ---------------------------------------------------------------------------------------------


def port_listening(port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.settimeout(1.0)
        return s.connect_ex(("127.0.0.1", port)) == 0


def all_processes() -> list[dict]:
    ps = ("Get-CimInstance Win32_Process | Select-Object ProcessId,ParentProcessId,Name,CommandLine | "
          "ConvertTo-Json -Depth 3")
    r = run_cmd(["powershell", "-NoProfile", "-NonInteractive", "-Command", ps], timeout=120)
    try:
        data = json.loads(r.stdout or "null")
    except json.JSONDecodeError:
        return []
    if data is None:
        return []
    if isinstance(data, dict):
        data = [data]
    return [{"pid": d.get("ProcessId"), "ppid": d.get("ParentProcessId"), "cmdline": d.get("CommandLine") or ""}
            for d in data]


def descendants(root_pid: int, procs: list[dict]) -> list[dict]:
    out, seen, frontier = [], {root_pid}, {root_pid}
    while frontier:
        kids = [p for p in procs if p["ppid"] in frontier and p["pid"] not in seen]
        for p in kids:
            seen.add(p["pid"])
            out.append(p)
        frontier = {p["pid"] for p in kids}
    return out


def gpu_judge(app_lines: list[str], mem_line: str, my_pid: int, rc: tuple[int, int] = (0, 0)) -> dict:
    """Pure: nvidia-smi's compute-app lines and the memory line -> the record (counts only) + blocking reasons."""
    apps = [a.strip() for a in app_lines if a.strip()]
    others = [a for a in apps if a.split(",", 1)[0].strip() != str(my_pid)
              and any(w in a.lower() for w in ("python", "uvicorn"))]
    parts = [x.strip() for x in (mem_line or ",,").split(",")]
    try:
        used, total = int(parts[1]), int(parts[2])
    except (IndexError, ValueError):
        used, total = -1, -1
    rec = {"name": parts[0] if parts else None, "memory_used_mib": used, "memory_total_mib": total,
           "compute_apps_count": len(apps), "python_like_count": len(others), "returncodes": list(rc),
           "bound_mib": GPU_BUSY_MIB, "blocking": []}
    if rc != (0, 0) or used < 0:
        rec["blocking"].append(f"nvidia-smi が失敗（{rc[0]}/{rc[1]}）")
    if others:
        rec["blocking"].append(f"GPU を別の python／uvicorn が使っている（{len(others)} 件）")
    if used > GPU_BUSY_MIB:
        rec["blocking"].append(f"GPU の使用量 {used} MiB が {GPU_BUSY_MIB} MiB を超えている")
    return rec


def gpu_busy_check() -> dict:
    exe = shutil.which("nvidia-smi")
    if not exe:
        return {"blocking": ["nvidia-smi が見つからない"]}
    apps = run_cmd([exe, "--query-compute-apps=pid,process_name,used_memory", "--format=csv,noheader"], 60)
    mem = run_cmd([exe, "--query-gpu=name,memory.used,memory.total", "--format=csv,noheader,nounits"], 60)
    return gpu_judge((apps.stdout or "").splitlines(), ((mem.stdout or "").splitlines() or [""])[0], os.getpid(),
                     (apps.returncode, mem.returncode))


def preflight_checks() -> dict:
    rec: dict[str, Any] = {"at": now_iso(), "blocking": []}
    listening = port_listening(OWNER_PORT)
    rec["owner_server"] = {"port": OWNER_PORT, "listening": listening}
    if listening:
        rec["blocking"].append(f"ポート {OWNER_PORT} で何かが待ち受けている")
    rec["gpu"] = gpu_busy_check()
    rec["blocking"] += rec["gpu"]["blocking"]
    workers = [p["pid"] for p in all_processes() if WORKER_RE.search(p["cmdline"] or "")]
    rec["engine_workers"] = {"count": len(workers), "pids": workers}
    if workers:
        rec["blocking"].append(f"エンジンのワーカーのプロセスが残っている（{len(workers)} 件）")
    return rec


def log_gate(rec: dict) -> None:
    g = rec["gpu"]
    log(f"gate: port {OWNER_PORT} {'LISTENING' if rec['owner_server']['listening'] else 'free'}; "
        f"GPU {g.get('name')} used {g.get('memory_used_mib')} MiB (bound {GPU_BUSY_MIB}), compute apps "
        f"{g.get('compute_apps_count')}, python/uvicorn {g.get('python_like_count')}; "
        f"leftover workers {rec['engine_workers']['count']}")
    for b in rec["blocking"]:
        log(f"gate refuses: {b}")


# ---------------------------------------------------------------------------------------------
# The backend (temp yaml + temp state under _rt/, own port; stopped in finally). (predecessor)
# ---------------------------------------------------------------------------------------------


def write_temp_config(port: int) -> Path:
    import yaml  # noqa: PLC0415

    for sub in ("logs", "outputs", "uploads"):
        (RT / sub).mkdir(parents=True, exist_ok=True)
    raw = yaml.safe_load((REPO / "config.yaml").read_text(encoding="utf-8"))
    raw["server"]["port"] = port
    raw["server"]["log_dir"] = str(RT / "logs")
    raw.setdefault("output", {})["dir"] = str(RT / "outputs")
    raw.setdefault("upload", {})["dir"] = str(RT / "uploads")
    raw["state_file"] = str(RT / TEMP_STATE_NAME)
    cfg = RT / TEMP_CONFIG_NAME
    cfg.write_text(yaml.safe_dump(raw, allow_unicode=True, sort_keys=False), encoding="utf-8", newline="\n")
    selections: dict = {}
    current = read_json(REPO / "state.json")
    if isinstance(current.get("selections"), dict):
        selections = {k: dict(v) for k, v in current["selections"].items() if isinstance(v, dict)}
    for base in ("LTX23", "LTX25"):
        selections.setdefault(base, {c: "default" for c in H3_CATEGORIES})
    selections[H3] = {c: "default" for c in H3_CATEGORIES}
    (RT / TEMP_STATE_NAME).write_text(json.dumps({"schema": 1, "active_base_model": H3, "selections": selections},
                                                 indent=2), encoding="utf-8", newline="\n")
    return cfg


def api_key() -> str | None:
    try:
        import yaml  # noqa: PLC0415

        return (yaml.safe_load((REPO / "config.yaml").read_text(encoding="utf-8")).get("server") or {}).get("api_key")
    except Exception:  # noqa: BLE001
        return None


def http(port: int, method: str, path: str, body=None, timeout: float = 60.0):
    data = None if body is None else json.dumps(body).encode("utf-8")
    headers = {"Content-Type": "application/json"} if data is not None else {}
    key = api_key()
    if key:
        headers["Authorization"] = f"Bearer {key}"
    req = urllib.request.Request(f"http://127.0.0.1:{port}/api/v1{path}", data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            txt = resp.read().decode("utf-8")
            return resp.status, (json.loads(txt) if txt else None)
    except urllib.error.HTTPError as exc:
        txt = exc.read().decode("utf-8", errors="replace")
        try:
            return exc.code, json.loads(txt)
        except Exception:  # noqa: BLE001
            return exc.code, {"raw": txt[:2000]}


class Server:
    def __init__(self, port: int, tag: str) -> None:
        self.port, self.tag = port, tag
        self.proc: subprocess.Popen | None = None
        self.fh = None
        self.record: dict[str, Any] = {"port": port}

    def alive(self) -> bool:
        try:
            return http(self.port, "GET", "/status", timeout=5)[0] == 200
        except Exception:  # noqa: BLE001
            return False

    def start(self) -> None:
        if port_listening(self.port):
            raise RuntimeError(f"port {self.port} is already in use; pick another with --port")
        cfg = write_temp_config(self.port)
        env = dict(os.environ)
        prefix = "".join(f"{d};" for d in (REPO / "tools" / "uv", REPO / "tools" / "ffmpeg" / "bin") if d.exists())
        env.update(PATH=prefix + env.get("PATH", ""), UV_PYTHON_INSTALL_DIR=str(REPO / ".python"),
                   PYTHONIOENCODING="utf-8", PYTHONUNBUFFERED="1")
        self.fh = (RT / "server.console.log").open("a", encoding="utf-8", errors="replace", newline="\n")
        self.fh.write(f"\n===== {now_iso()} h3_pih3_v15_gates.py [{self.tag}] =====\n")
        self.fh.flush()
        self.proc = subprocess.Popen([str(PY_APP), "-u", str(REPO / "main.py"), "--config", str(cfg)], cwd=str(REPO),
                                     stdin=subprocess.DEVNULL, stdout=self.fh, stderr=subprocess.STDOUT, env=env,
                                     creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        self.record.update(pid=self.proc.pid, config=rel(cfg), started_at=now_iso())
        deadline = time.time() + 180
        while time.time() < deadline:
            if self.alive():
                log(f"backend up (pid {self.proc.pid}, port {self.port})")
                return
            if self.proc.poll() is not None:
                raise RuntimeError("backend exited while starting (see _rt/server.console.log)")
            time.sleep(1.0)
        raise RuntimeError("/api/v1/status did not answer within 180 s")

    def stop(self) -> None:
        """unload -> terminate -> taskkill /T /F; then kill any descendant (worker) left."""
        if self.proc is None:
            return
        rec: dict[str, Any] = {"at": now_iso()}
        pid = self.proc.pid
        kids = descendants(pid, all_processes())
        try:
            rec["unload_http"] = http(self.port, "POST", "/pipeline/unload", timeout=600)[0]
        except Exception as exc:  # noqa: BLE001
            rec["unload_http"] = f"{type(exc).__name__}: {exc}"
        try:
            self.proc.terminate()
            self.proc.wait(timeout=60)
            rec["terminate"] = "ok"
        except Exception as exc:  # noqa: BLE001
            rec["terminate"] = f"{type(exc).__name__}: {exc}"
            run_cmd(["taskkill", "/PID", str(pid), "/T", "/F"])
        self.proc = None
        alive = {p["pid"] for p in all_processes()}
        left = [p["pid"] for p in kids if p["pid"] in alive]
        for p in left:
            run_cmd(["taskkill", "/PID", str(p), "/T", "/F"])
        rec["descendants_killed_after"] = left
        if self.fh is not None:
            self.fh.close()
            self.fh = None
        self.record["stop"] = rec
        log(f"backend stopped (pid {pid}; descendants killed afterwards {left})")


def file_offset(p: Path) -> int:
    return p.stat().st_size if p.exists() else 0


def read_since(p: Path, off: int) -> str:
    if not p.exists():
        return ""
    with p.open("rb") as fh:
        fh.seek(off)
        return fh.read().decode("utf-8", errors="replace")


def resolve_transformer(port: int, file: str) -> str | None:
    st, models = http(port, "GET", "/models", timeout=120)
    for e in get(models, "categories", "transformer", "entries", default=[]) or []:
        if Path(str(e.get("path") or "")).name == file and e.get("exists", True):
            return e.get("name")
    return None


def load_weight(port: int, file: str, timeout_sec: float = 1800) -> dict:
    rec: dict[str, Any] = {"file": file}
    name = resolve_transformer(port, file)
    rec["name"] = name
    if name is None:
        rec["error"] = f"{file} is not in GET /models transformer entries"
        return rec
    t0 = time.monotonic()
    http(port, "POST", "/pipeline/unload", timeout=600)
    st, body = http(port, "POST", "/pipeline/load", {"base_model": H3, "models": {"transformer": name}},
                    timeout=timeout_sec)
    rec["load_http"] = st
    if st not in (200, 409):
        rec["error"] = f"load {st}: {body}"
        return rec
    while time.monotonic() - t0 < timeout_sec:
        _, s = http(port, "GET", "/status", timeout=30)
        if s and s.get("pipeline_loaded") and s.get("base_model") == H3 and s.get("state") in ("ready", "running"):
            rec.update(ok=True, seconds=round(time.monotonic() - t0, 1), status_pi_h3=s.get("pi_h3"))
            return rec
        if s and s.get("state") == "error":
            rec["error"] = f"pipeline state error: {s.get('state')}"
            return rec
        time.sleep(5)
    rec["error"] = f"not loaded after {timeout_sec} s"
    return rec


def run_api_job(port: int, item: str, jb: dict, out_dir: Path) -> dict:
    """POST /generate, poll GET /jobs/{id}, copy output.mp4 + metadata.json, slice the logs."""
    body = dict(jb["body"])
    rec: dict[str, Any] = {"job": jb["name"], "file": jb["file"], "request": body, "started_at": now_iso()}
    wk_log, srv_log = RT / "logs" / "h3_worker.log", RT / "logs" / "server.log"
    wk_off, srv_off = file_offset(wk_log), file_offset(srv_log)
    t0 = time.monotonic()
    st, resp = http(port, "POST", "/generate", body, timeout=300)
    rec["submit_http"] = st
    if st != 202:
        rec.update(status="refused", error=resp, finished_at=now_iso())
        log(f"  {jb['name']}: refused {st}: {json.dumps(resp, ensure_ascii=False)[:400]}")
        return rec
    job_id = resp["job_id"]
    rec["job_id"] = job_id
    last_key, stages, s = None, [], {}
    while True:
        _, s = http(port, "GET", f"/jobs/{job_id}", timeout=60)
        s = s or {}
        key = (s.get("status"), s.get("stage"), s.get("current_step"))
        if key != last_key:
            stages.append({"t": round(time.monotonic() - t0, 1), "status": s.get("status"), "stage": s.get("stage"),
                           "step": s.get("current_step"), "total": s.get("total_steps")})
            log(f"  {jb['name']} {job_id[:8]} status={s.get('status')} stage={s.get('stage')} "
                f"step={s.get('current_step')}/{s.get('total_steps')}")
            last_key = key
        if s.get("status") in ("completed", "failed", "cancelled"):
            break
        if time.monotonic() - t0 > jb["timeout"]:
            rec["timed_out_after_sec"] = jb["timeout"]
            break
        time.sleep(5)
    rec["seconds_wall"] = round(time.monotonic() - t0, 1)
    rec["stages"] = stages
    rec["status"] = "timeout" if rec.get("timed_out_after_sec") else s.get("status")
    rec["error"] = s.get("error")
    if rec["status"] == "failed" and len(stages) > 1:
        rec["failed_stage"] = next((x["stage"] for x in reversed(stages) if x["stage"]), None)
    wk, srv = read_since(wk_log, wk_off), read_since(srv_log, srv_off)
    write_text(out_dir / f"{jb['name']}.worker_log.txt", wk)
    write_text(out_dir / f"{jb['name']}.server_log.txt", srv)
    rec["worker_generate_line"] = next((ln for ln in wk.splitlines() if "] generate:" in ln), None)
    # the engine's rebuild line (pipeline_h3._denoise): "the kept DiT carries pi-H3 'x', this job asks 'y'; rebuilt"
    rec["worker_rebuild_line"] = next((ln for ln in wk.splitlines() if "this job asks" in ln), None)
    src = RT / "outputs" / job_id
    if rec["status"] == "completed":
        mp4 = out_dir / mp4_name(item, jb["name"])
        shutil.copy2(src / "output.mp4", mp4)
        rec["mp4"] = rel(mp4)
        if (src / "metadata.json").is_file():
            write_text(out_dir / f"{jb['name']}.metadata.json", (src / "metadata.json").read_text(encoding="utf-8"))
            rec["metadata_file"] = rel(out_dir / f"{jb['name']}.metadata.json")
    rec["finished_at"] = now_iso()
    log(f"  {jb['name']}: {rec['status']} in {rec['seconds_wall']} s" + (f" ({rec['error']})" if rec["error"] else ""))
    return rec


# ---------------------------------------------------------------------------------------------
# Picks and checks
# ---------------------------------------------------------------------------------------------


def picks(meta: dict) -> dict:
    h3 = meta.get("h3") or {}
    ph = h3.get("phases") or {}
    den, dec = ph.get("denoise") or {}, ph.get("decode") or {}
    dwd = dec.get("dwd") or {}
    return {
        "transformer": get(meta, "models", "selection", "transformer", "file"),
        "generation_time_seconds": meta.get("generation_time_seconds"),
        "steps_shift": [h3.get("num_inference_steps"), h3.get("shift_video"), h3.get("shift_audio")],
        "pi_h3_used": meta.get("pi_h3_used"), "keep_resident_used": meta.get("keep_resident_used"),
        "vram16_mode_used": meta.get("vram16_mode_used"), "attention_used": meta.get("attention_used"),
        "seconds": {"encode": get(ph, "encode", "seconds"), "denoise": den.get("seconds"),
                    "decode": dec.get("seconds"), "dwd": dwd.get("seconds")},
        "vram_peak_mib": {"job": [meta.get("vram_optimization", {}).get("peak_vram_mb"), meta.get("peak_vram_reserved_mb")],
                          "denoise": [den.get("peak_vram_mb"), den.get("peak_vram_reserved_mb")],
                          "decode": [dec.get("peak_vram_mb"), dec.get("peak_vram_reserved_mb")]},
        "rss_peak_gib": h3.get("rss_peak_gib"), "commit_peak_gib": h3.get("commit_peak_gib"),
        "vae_source": dec.get("vae_source"),
        "dwd_chunks": [{k: c.get(k) for k in ("keep_blocks", "context_blocks", "latents", "frames", "seconds")}
                       for c in dwd.get("chunks") or []],
        "pi_h3": h3.get("pi_h3"),
    }


def max_abs(got, want) -> float:
    if not isinstance(got, list) or len(got) != len(want):
        return float("inf")
    try:
        return max(abs(float(a) - float(b)) for a, b in zip(got, want))
    except (TypeError, ValueError):
        return float("inf")


def pi_checks(p: dict, choice: str) -> dict:
    """The 2026-11-23 record checks of a pi-H3 job (v1.0 jobs; its pi_checks without the spike comparison)."""
    rec = p.get("pi_h3") or {}
    steps = STEPS[choice]
    return {
        "pi_h3_used": p.get("pi_h3_used") == choice,
        "record_choice_steps": rec.get("choice") == choice and rec.get("steps") == steps,
        "lora_pairs_138": get(rec, "lora", "pairs_applied") == LORA_PAIRS,
        "adapter_counts": bool(get(rec, "adapter", "counts")) or rec.get("dit_source") == "resident",
        "sigmas_lengths": len(get(rec, "sigmas", "video", default=[])) == steps + 1
        and len(get(rec, "sigmas", "audio", default=[])) == steps + 1,
        "dwd_chunks_recorded": isinstance(get(rec, "dwd", "chunks"), int) and rec["dwd"]["chunks"] >= 1,
        "decode_by_dwd": p.get("vae_source") == "dwd",
        "steps_shift": p.get("steps_shift") == [steps, SHIFT_VIDEO, SHIFT_AUDIO],
    }


def v15_checks(p: dict, choice: str) -> tuple[dict, dict]:
    """The v1.5 record checks (R's job 2, A2) -> (pass/fail per check, the measured values)."""
    rec = p.get("pi_h3") or {}
    steps = STEPS[choice]
    want = V15_SIGMAS[choice]
    sig = rec.get("sigmas") or {}
    ini = rec.get("initial_state") or {}
    counts = get(rec, "adapter", "counts", default={}) or {}
    dv, da = max_abs(sig.get("video"), want["video"]), max_abs(sig.get("audio"), want["audio"])
    checks = {
        "pi_h3_used": p.get("pi_h3_used") == choice,
        "record_choice": rec.get("choice") == choice,
        "record_steps": rec.get("steps") == steps,
        "steps_shift": p.get("steps_shift") == [steps, SHIFT_VIDEO, SHIFT_AUDIO],
        "sigmas_video_closed_form": dv <= SIGMA_TOL,
        "sigmas_audio_closed_form": da <= SIGMA_TOL,
        "sigma0_video_1": ini.get("sigma0_video") == 1.0,
        "sigma0_audio_1": ini.get("sigma0_audio") == 1.0,
        "lora_pairs_138": get(rec, "lora", "pairs_applied") == LORA_PAIRS,
        "adapter_counts_12_50_4_7": {k: counts.get(k) for k in ADAPTER_COUNTS} == ADAPTER_COUNTS,
        "dwd_chunks_recorded": isinstance(get(rec, "dwd", "chunks"), int) and rec["dwd"]["chunks"] >= 1
        and bool(p.get("dwd_chunks")),
        "decode_by_dwd": p.get("vae_source") == "dwd",
    }
    values = {"sigmas": sig, "expected_sigmas": want, "sigmas_max_abs_diff": {"video": dv, "audio": da},
              "sigma_tol": SIGMA_TOL, "initial_state": ini,
              "adapter_counts": {k: counts.get(k) for k in ADAPTER_COUNTS},
              "lora_pairs": get(rec, "lora", "pairs_applied"), "dwd": rec.get("dwd"),
              "dwd_chunks": len(p.get("dwd_chunks") or [])}
    return checks, values


def resident_checks(p: dict, spec: dict) -> tuple[dict, dict]:
    """R's switch checks: built from the file every time; jobs 2 / 3 drop the previous job's DiT."""
    rec = p.get("pi_h3") or {}
    checks = {"rebuilt_from_file": rec.get("dit_source") == "file",
              "keep_resident_on": p.get("keep_resident_used") == "on"}
    info = {"dit_source": rec.get("dit_source"), "resident_dropped_present": "resident_dropped" in rec,
            "resident_dropped": rec.get("resident_dropped")}
    if spec.get("first"):
        info["note"] = "セッションの最初のジョブ。常駐の本体がまだ無いので、エンジンは resident_dropped を書かない（判定に入れない）"
    else:
        checks["resident_dropped"] = "resident_dropped" in rec and rec.get("resident_dropped") == spec["expect_dropped"]
        info["expect_dropped"] = spec["expect_dropped"]
    return checks, info


def output_checks(rec: dict, body: dict) -> dict:
    mp4 = REPO / rec["mp4"] if rec.get("mp4") else None
    if mp4 is None or not mp4.is_file():
        return {"output": False}
    pr = ffprobe(mp4)
    v = pr["video"]
    return {"probe": pr, "frames_ok": v.get("nb_read_frames") == body.get("num_frames"),
            "size_ok": (v.get("width"), v.get("height")) == (body.get("width"), body.get("height")),
            "audio_ok": bool(pr.get("audio"))}


def check_job(item: str, jb: dict, j: dict) -> None:
    """Fills j's picks / checks / compare (a completed job)."""
    meta = read_json(REPO / j["metadata_file"]) if j.get("metadata_file") else {}
    j["picks"] = p = picks(meta)
    if j.get("status") != "completed":
        return
    b = jb["body"]
    choice = b["pi_h3"]
    j["checks"] = output_checks(j, b)
    mp4 = REPO / j["mp4"]
    j["stream_md5"] = stream_md5s(mp4)
    if choice in V15:
        j["v15_checks"], j["v15_values"] = v15_checks(p, choice)
    else:
        j["pi_checks"] = pi_checks(p, choice)
    if jb.get("resident"):
        j["resident_checks"], j["resident_info"] = resident_checks(p, jb["resident"])
    if item == "B0":
        ref = p1_record().get("sigmas") or {}
        got = (p.get("pi_h3") or {}).get("sigmas") or {}
        d = {k: max_abs(got.get(k), ref.get(k) or []) for k in ("video", "audio")}
        j["reference"] = {"sigmas_vs_P1_max_abs_diff": d, "sigmas_equal_P1": all(v == 0.0 for v in d.values()),
                          "request_equal_P1": b == p1_record().get("request")}
    ct = jb.get("compare_to")
    if ct:
        j["compare"] = c = compare(mp4, ref_for(ct))
        log(f"  {jb['name']}: vs {c['label']}: " + (c["error"] if c.get("error") else
            f"video {'=' if c.get('video_equal') else '≠'} audio {'=' if c.get('audio_equal') else '≠'}"
            + (f"; PSNR min {get(c, 'frames', 'psnr_min_db')} dB" if c.get("frames") else "")))
    for k in ("pi_checks", "v15_checks", "resident_checks"):
        if j.get(k):
            bad = [n for n, ok in j[k].items() if not ok]
            log(f"  {jb['name']}: {k} {'all ok' if not bad else 'NG ' + str(bad)}")


def judge(item: str, jobs: list[dict]) -> str:
    """pass / changed (R: a v1.0 job's stream differs from B0) / record_missing / fail."""
    n_want = len(ITEMS[item]["jobs"])
    if len(jobs) != n_want or any(j.get("status") != "completed" for j in jobs):
        return "fail"
    if not all(all(j.get("checks", {}).get(k, False) for k in ("frames_ok", "size_ok", "audio_ok")) for j in jobs):
        return "fail"
    if item == "R":
        cmps = [j.get("compare") or {} for j, jb in zip(jobs, ITEMS[item]["jobs"]) if jb.get("compare_to") == "B0"]
        if any(c.get("error") or "equal" not in c for c in cmps):
            return "fail"
        if not all(c["equal"] for c in cmps):
            return "changed"
    rec_ok = all(all((j.get(k) or {}).values()) for j in jobs for k in ("pi_checks", "v15_checks", "resident_checks"))
    return "pass" if rec_ok else "record_missing"


def run_item(item: str, port: int, out_dir: Path) -> dict:
    spec = ITEMS[item]
    rec: dict[str, Any] = {"jobs": []}
    srv = Server(port, item)
    try:
        srv.start()
        ld = load_weight(port, FL2VA)
        rec["load"] = ld
        if not ld.get("ok"):
            rec["jobs"].append({"job": spec["jobs"][0]["name"], "status": "load_error", "error": ld.get("error")})
        else:
            for jb in spec["jobs"]:
                j = run_api_job(port, item, jb, out_dir)
                check_job(item, jb, j)
                rec["jobs"].append(j)
                if j.get("status") != "completed":
                    log(f"  {jb['name']}: {j.get('status')} -> the rest of {item} is not run")
                    break
    except BaseException as exc:  # noqa: BLE001 -- recorded; the backend is stopped below
        rec["error"] = f"{type(exc).__name__}: {exc}"
        rec["traceback"] = traceback.format_exc()
        log(f"{item}: stopped: {rec['error']}")
    finally:
        try:
            srv.stop()
        except Exception as exc:  # noqa: BLE001
            srv.record["stop_error"] = f"{type(exc).__name__}: {exc}"
        rec["server"] = srv.record
    rec["verdict"] = "script_error" if rec.get("error") else judge(item, rec["jobs"])
    return rec


# ---------------------------------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------------------------------

VERDICT_JA = {"pass": "合格", "changed": "v1.0 の出力が変わった", "record_missing": "記録の検査で不合格",
              "fail": "不合格", "refused": "断った（関門・前提）", "halted": "止めた（_halt.json）",
              "script_error": "台本の誤り", None: "—"}
OK = lambda v: "✓" if v else "✗"  # noqa: E731


def summarize() -> dict:
    out: dict[str, Any] = {"made_at": now_iso(), "items": {}, "viewing": []}
    for it, spec in ITEMS.items():
        r = read_json(RUNS / it / "result.json")
        if not r:
            continue
        row: dict[str, Any] = {"title": spec["title"], "rule": spec["rule"], "verdict": r.get("verdict"),
                               "finished_at": r.get("finished_at"), "git_head": get(r, "git", "head"),
                               "git_dirty": get(r, "git", "dirty"), "refused": (r.get("gate") or {}).get("blocking")
                               or (r.get("prereq") or {}).get("blocking"), "jobs": []}
        for j in r.get("jobs") or []:
            p = j.get("picks") or {}
            c = j.get("compare") or {}
            row["jobs"].append({
                "job": j.get("job"), "status": j.get("status"), "error": j.get("error"),
                "mp4": j.get("mp4"), "stream_md5": j.get("stream_md5"),
                "generation_time_seconds": p.get("generation_time_seconds"), "seconds": p.get("seconds"),
                "seconds_wall": j.get("seconds_wall"),
                "compare": {k: c.get(k) for k in ("label", "video_equal", "audio_equal", "error")} if c else None,
                "frames": c.get("frames"),
                "checks": {k: (j.get("checks") or {}).get(k) for k in ("frames_ok", "size_ok", "audio_ok")},
                "pi_checks": j.get("pi_checks"), "v15_checks": j.get("v15_checks"),
                "resident_checks": j.get("resident_checks"), "resident_info": j.get("resident_info"),
                "v15_values": {k: (j.get("v15_values") or {}).get(k) for k in
                               ("sigmas", "sigmas_max_abs_diff", "initial_state", "adapter_counts", "lora_pairs",
                                "dwd_chunks")} if j.get("v15_values") else None,
                "reference": j.get("reference"),
                "pi_h3": {k: (p.get("pi_h3") or {}).get(k) for k in ("choice", "steps", "dit_source",
                                                                      "resident_dropped")}})
        out["items"][it] = row
    for label, it, name in VIEWING:
        mp4 = RUNS / it / mp4_name(it, name)
        out["viewing"].append({"label": label, "path": absolute(mp4), "exists": mp4.is_file()})
    out["halt"] = read_json(HALT) or None
    return out


def write_summary(inv: dict | None = None) -> dict:
    s = summarize()
    old = read_json(SUMMARY_JSON)
    s["invocations"] = (old.get("invocations") or []) + ([inv] if inv else [])
    write_json(SUMMARY_JSON, s)
    L = ["# pi-H3 v1.5 の実機の確認（記録）", "",
         f"台本 `{rel(HERE / 'h3_pih3_v15_gates.py')}`。作成 {s['made_at']}。", ""]
    if s.get("halt"):
        L += [f"**止めた印あり**（`runs/_halt.json`）: {s['halt'].get('item')} の {s['halt'].get('verdict')}。"
              "原因を確かめてから `--continue-after-halt` で先へ進みます。", ""]
    L += ["## 判定", "", "| 項目 | 内容 | 判定 | 要点 |", "|---|---|---|---|"]
    for it in ITEMS:
        row = s["items"].get(it)
        if not row:
            L.append(f"| {it} | {ITEMS[it]['title']} | まだ | — |")
            continue
        parts = []
        if row.get("refused"):
            parts.append("断った理由: " + "／".join(row["refused"]))
        for j in row["jobs"]:
            t = f"{j['job']}: {j['status']}・全体 {j.get('generation_time_seconds')} 秒"
            if j.get("stream_md5"):
                t += f"・MD5 映像 `{str(j['stream_md5'].get('video'))[:8]}…` 音声 `{str(j['stream_md5'].get('audio'))[:8]}…`"
            c = j.get("compare")
            if c:
                t += (f"・vs {c['label']}: {c['error']}" if c.get("error") else
                      f"・vs {c['label'].split(' (')[0]}: 映像 {'=' if c.get('video_equal') else '≠'} "
                      f"音声 {'=' if c.get('audio_equal') else '≠'}")
                if j.get("frames"):
                    t += f"（PSNR 最小 {j['frames'].get('psnr_min_db')} dB）"
            for k in ("pi_checks", "v15_checks", "resident_checks"):
                if j.get(k):
                    bad = [n for n, ok in j[k].items() if not ok]
                    t += f"・{k} {'全部 ✓' if not bad else '✗ ' + ', '.join(bad)}"
            if j.get("error"):
                t += f"・誤り {str(j['error'])[:200]}"
            parts.append(t)
        L.append(f"| {it} | {row['title']} | **{VERDICT_JA.get(row['verdict'], row['verdict'])}** | {'<br>'.join(parts)} |")
    L += ["", "- B0 の「vs P1」は参考の記録で、合否に入れません。", ""]
    L += ["## オーナーの視聴（最小の組。見比べを含めて約 3 分）", "",
          "同じプロンプト・seed の 2 本を見比べます。A2 は任意です。", ""]
    for v in s["viewing"]:
        L.append(f"- {v['label']}: `{v['path']}`" + ("" if v["exists"] else "（まだ無い）"))
    L += ["", "## 検査の内訳", ""]
    for it, row in s["items"].items():
        for j in row["jobs"]:
            if not any(j.get(k) for k in ("pi_checks", "v15_checks", "resident_checks", "reference")):
                continue
            L.append(f"### {it} / {j['job']}")
            L.append("")
            L.append(f"- 出力: フレーム数 {OK(j['checks'].get('frames_ok'))}・画角 {OK(j['checks'].get('size_ok'))}・"
                     f"音声 {OK(j['checks'].get('audio_ok'))}")
            for k in ("pi_checks", "v15_checks", "resident_checks"):
                if j.get(k):
                    L.append(f"- {k}: " + "・".join(f"{n} {OK(ok)}" for n, ok in j[k].items()))
            if j.get("resident_info"):
                ri = j["resident_info"]
                L.append(f"- 常駐: dit_source {ri.get('dit_source')}・resident_dropped "
                         f"{json.dumps(ri.get('resident_dropped')) if ri.get('resident_dropped_present') else '（記録なし）'}"
                         + (f"（期待 {json.dumps(ri['expect_dropped'])}）" if "expect_dropped" in ri else "")
                         + (f"。{ri['note']}" if ri.get("note") else ""))
            if j.get("v15_values"):
                vv = j["v15_values"]
                L.append(f"- シグマ（記録）: 映像 {get(vv, 'sigmas', 'video')}・音声 {get(vv, 'sigmas', 'audio')}"
                         f"（閉じた式との差の最大: 映像 {get(vv, 'sigmas_max_abs_diff', 'video')}・音声 "
                         f"{get(vv, 'sigmas_max_abs_diff', 'audio')}、許容 {SIGMA_TOL:g}）")
                L.append(f"- sigma0: {vv.get('initial_state')}・差分の数 {vv.get('adapter_counts')}・LoRA {vv.get('lora_pairs')} 組・"
                         f"DWD の塊 {vv.get('dwd_chunks')}")
            if j.get("reference"):
                ref = j["reference"]
                L.append(f"- 参考: 要求が P1 と同じ {OK(ref.get('request_equal_P1'))}・シグマが P1 と同じ "
                         f"{OK(ref.get('sigmas_equal_P1'))}（差の最大 {ref.get('sigmas_vs_P1_max_abs_diff')}）")
            L.append("")
    L += ["## 合格の条件", ""] + [f"- {it}: {spec['rule']}" for it, spec in ITEMS.items()]
    write_text(SUMMARY_MD, "\n".join(L) + "\n")
    return s


def print_viewing(s: dict) -> None:
    log("owner's viewing set:")
    for v in s["viewing"]:
        log(f"  {v['label']}: {v['path']}" + ("" if v["exists"] else "  (not made yet)"))


# ---------------------------------------------------------------------------------------------
# Dry run (no GPU, no backend)
# ---------------------------------------------------------------------------------------------


def formula_sigmas(n: int, shift: float, max_t: float, f: float) -> list[float]:
    """float64 mirror of pi_h3_sigma_schedule: raw = linspace(max_t, max_t f / (n - 1 + f), n),
    sigma = s t / (1 + (s - 1) t), then the terminal 0."""
    end = max_t * f / (n - 1 + f)
    raw = [max_t + (end - max_t) * i / (n - 1) for i in range(n)]
    out = []
    for t in raw:
        pct = 1.0 - t
        out.append(1.0 if pct <= 0.0 else 0.0 if pct >= 1.0 else shift * t / (1 + (shift - 1) * t))
    return out + [0.0]


def dry_run(order: list[str], allow_b0_after_c2: bool) -> int:
    sys.path.insert(0, str(REPO))
    problems: list[str] = []
    notes: list[str] = []
    out: dict[str, Any] = {"made_at": now_iso(), "git": git_info(), "order": order}
    log(f"git {out['git'].get('branch')} {out['git'].get('head')}; changed paths {len(out['git'].get('status_porcelain') or [])}")
    # gate: the pure judge on synthetic lines, then the real read-only gate
    t = {"free": gpu_judge(["1234, [Insufficient Permissions], [N/A]"], "RTX, 1200, 16376", 99),
         "python_on_gpu": gpu_judge(["555, C:\\x\\python.exe, 900 MiB"], "RTX, 1200, 16376", 99),
         "busy": gpu_judge([], "RTX, 5000, 16376", 99), "smi_failed": gpu_judge([], "", 99, (1, 0))}
    gate_unit = {k: v["blocking"] for k, v in t.items()}
    gate_unit_ok = (not gate_unit["free"] and len(gate_unit["python_on_gpu"]) == 1 and len(gate_unit["busy"]) == 1
                    and len(gate_unit["smi_failed"]) >= 1 and "C:\\x" not in json.dumps(t))
    out["gate_unit"] = {"blocking": gate_unit, "ok": gate_unit_ok}
    log(f"gate judge on synthetic inputs: {'ok' if gate_unit_ok else 'FAILED'}")
    problems += [] if gate_unit_ok else ["gate judge"]
    out["gate_now"] = pre = preflight_checks()
    log_gate(pre)
    if pre["blocking"]:
        notes.append("the gate refuses right now (fine for a dry-run; a live item would be refused)")
    out["halt_marker"] = read_json(HALT) or None
    if out["halt_marker"]:
        notes.append(f"runs/_halt.json exists: {out['halt_marker']}")
    # the archived P1: B0's request and MD5 come from it
    p1 = p1_record()
    out["p1"] = {"result": rel(P1_RESULT), "verdict": p1.get("verdict"), "md5": p1.get("md5"),
                 "md5_equals_constant": p1.get("md5") == P1_MD5,
                 "request_equals_B0": p1.get("request") == ITEMS["B0"]["jobs"][0]["body"]}
    log(f"archived P1: verdict {p1.get('verdict')}; MD5 {p1.get('md5')} "
        f"({'= constant' if out['p1']['md5_equals_constant'] else 'DIFFERS from the constant'}); request "
        f"{'== B0 body' if out['p1']['request_equals_B0'] else 'DIFFERS from B0 body'}")
    if not out["p1"]["md5_equals_constant"]:
        problems.append("P1 MD5 constant vs archive")
    if not out["p1"]["request_equals_B0"]:
        problems.append("B0 body vs archived P1 request")
    # files
    files = {"venv / tools": [PY_APP, Path(tool("ffmpeg")), Path(tool("ffprobe")), REPO / "config.yaml",
                              REPO / "state.json", REPO / "main.py", REPO / "scripts/manifests/40-minimaxh3.json"],
             "weights": [WEIGHTS / FL2VA]}
    out["files"] = {g: {rel(p): p.exists() for p in ps} for g, ps in files.items()}
    for g, d in out["files"].items():
        miss = [k for k, v in d.items() if not v]
        log(f"files [{g}]: {'all present' if not miss else 'MISSING ' + str(miss)}")
        if miss:
            problems.append(f"missing {miss}")
    # pi-H3 files: declared / present / size / header match against FL2VA (the product's torch-free check)
    import h3_pih3_format as PF  # noqa: PLC0415

    out["pi_files"] = {}
    for ch in V10 + V15:
        f = pi_file(ch)
        if f["exists"] and (WEIGHTS / FL2VA).is_file():
            pr = PF.model_problems(REPO / f["path"], WEIGHTS / FL2VA)
            f["header_vs_FL2VA"] = pr[:5] if pr else "match"
        out["pi_files"][ch] = f
        state = ("not declared in the descriptor" if not f["declared"] else "declared, file MISSING" if not f["exists"]
                 else f"{f['size']:,} B ({'>=' if f['installed'] else '<'} min {f['min_bytes']:,}); header vs FL2VA: "
                      f"{f.get('header_vs_FL2VA')}")
        log(f"pi-H3 {ch}: {f.get('path') or 'assets.' + f['asset_key']}: {state}")
        ok = f["installed"] and f.get("header_vs_FL2VA") == "match"
        if ch == "4steps" and not ok:
            problems.append(f"pi-H3 4steps (needed by B0 and R): {state}")
        elif ch in V15 and not ok:
            notes.append(f"pi-H3 {ch} not usable yet ({state}); needed by {'R' if ch == 'v15_4steps' else 'A2'}")
    folder = REPO / "models" / "MiniMaxH3" / "VAE" / "pi-H3"
    out["pi_folder"] = {p.name: p.stat().st_size for p in sorted(folder.glob("*"))} if folder.is_dir() else None
    log(f"files in {rel(folder)}: {out['pi_folder']}")
    # the sigma closed forms: the float64 formula with the plan's table == v1.0's recorded P1 sigmas and == V15_SIGMAS
    selfchk: dict[str, Any] = {}
    f10 = {k: formula_sigmas(4, sh, *SCHEDULE["4steps"]) for k, sh in (("video", SHIFT_VIDEO), ("audio", SHIFT_AUDIO))}
    selfchk["v1.0_4steps_formula_vs_P1_record"] = {k: max_abs((p1.get("sigmas") or {}).get(k), f10[k]) for k in f10}
    for ch in V15:
        fm = {k: formula_sigmas(STEPS[ch], sh, *SCHEDULE[ch]) for k, sh in (("video", SHIFT_VIDEO), ("audio", SHIFT_AUDIO))}
        selfchk[f"{ch}_formula_vs_closed_form"] = {k: max_abs(V15_SIGMAS[ch][k], fm[k]) for k in fm}
    sig_ok = (all(v <= 1e-7 for v in selfchk["v1.0_4steps_formula_vs_P1_record"].values())
              and all(v <= 1e-12 for ch in V15 for v in selfchk[f"{ch}_formula_vs_closed_form"].values()))
    out["sigma_selfcheck"] = {"max_abs_diff": selfchk, "ok": sig_ok}
    log(f"sigma closed-form self-check: {'ok' if sig_ok else 'FAILED'} {selfchk}")
    problems += [] if sig_ok else ["sigma closed-form self-check"]
    # C2 present?  each item's prerequisites
    c2 = c2_markers()
    out["c2"] = c2
    log(f"C2 in the working tree: {c2}")
    out["prereq"] = {}
    for it in order:
        pq = prereq(it, allow_b0_after_c2)
        done = read_json(RUNS / it / "result.json").get("verdict")
        out["prereq"][it] = {"blocking": pq["blocking"], "done": done}
        log(f"{it} prerequisites: {'ready' if not pq['blocking'] else 'not yet: ' + ' / '.join(pq['blocking'])}"
            + (f" (result exists: {done})" if done else ""))
        if it == "B0" and pq["blocking"] and not (done and done != "refused"):
            problems.append(f"B0 cannot run: {pq['blocking']}")
        elif pq["blocking"] and it != "B0":
            notes.append(f"{it} not ready yet: {pq['blocking']}")
    # requests through the product's family rules (no backend)
    from api.models import GenerateRequest  # noqa: PLC0415
    from services import engines  # noqa: PLC0415

    def assets(k: str) -> Path:
        return REPO / "models" / descriptor()["assets"][k]

    out["requests"] = {}
    for it in order:
        for jb in ITEMS[it]["jobs"]:
            b = dict(jb["body"])
            jr: dict[str, Any] = {"item": it, "body": b}
            try:
                req = GenerateRequest(**b)
                engines.reject_unsupported("h3", req)
                engines.validate_for_family("h3", req)
                engines.preflight_request("h3", req, assets=assets, transformer=lambda: WEIGHTS / FL2VA)
                jr["family_rules"] = "passed"
                jr["filled"] = {k: getattr(req, k) for k in ("num_inference_steps", "shift_video", "shift_audio",
                                                             "pi_h3", "vram16_mode", "keep_resident",
                                                             "block_swap_prefetch", "attention_backend")}
                want = [STEPS[b["pi_h3"]], SHIFT_VIDEO, SHIFT_AUDIO]
                got = [jr["filled"]["num_inference_steps"], jr["filled"]["shift_video"], jr["filled"]["shift_audio"]]
                jr["filled_ok"] = got == want
                if not jr["filled_ok"]:
                    problems.append(f"{it}/{jb['name']}: filled {got} != {want}")
            except Exception as exc:  # noqa: BLE001
                jr["family_rules"] = f"{type(exc).__name__}: {getattr(exc, 'detail', None) or exc}"
            out["requests"][jb["name"]] = jr
            v15 = b["pi_h3"] in V15
            log(f"  {it}/{jb['name']}: pi_h3={b['pi_h3']} keep_resident={b['keep_resident']} -> family rules "
                f"{str(jr['family_rules'])[:160]}" + (f"; filled {jr.get('filled')}" if jr.get("filled") else ""))
            if jr["family_rules"] != "passed":
                if v15 and not c2.get(f"api_accepts_{b['pi_h3']}"):
                    notes.append(f"{jb['name']}: refused as expected before C2")
                elif v15 and not pi_file(b["pi_h3"])["installed"]:
                    notes.append(f"{jb['name']}: refused (v1.5 file not installed yet)")
                else:
                    problems.append(f"{it}/{jb['name']}: {jr['family_rules']}")
    out["torch_imported"] = "torch" in sys.modules
    log(f"torch imported by this process: {out['torch_imported']}")
    problems += ["torch was imported"] if out["torch_imported"] else []
    out["notes"] = notes
    out["problems"] = problems
    out["ok"] = not problems
    write_json(HERE / "dry_run.json", out)
    for n in notes:
        log(f"note: {n}")
    log(f"dry-run record: {rel(HERE / 'dry_run.json')} ({'OK' if not problems else 'PROBLEMS ' + str(problems)})")
    return 0 if not problems else 1


# ---------------------------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------------------------


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description="pi-H3 v1.5 GPU checks (B0 / R / A2)")
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--dry-run", action="store_true", help="plan and checks; no GPU, no backend")
    mode.add_argument("--gate-check", action="store_true", help="the GPU gate only (read-only queries)")
    mode.add_argument("--live", action="store_true", help="run the items named by --only on the GPU")
    mode.add_argument("--post-only", action="store_true", help="rewrite summary.json / summary.md from runs/")
    ap.add_argument("--only", default=None, help=f"comma list of {','.join(ITEMS)} (required with --live)")
    ap.add_argument("--redo", action="store_true", help="run an item again even if its result exists (old one moved aside)")
    ap.add_argument("--continue-after-halt", action="store_true", help="run although runs/_halt.json exists")
    ap.add_argument("--allow-b0-after-c2", action="store_true",
                    help="run B0 although the working tree already accepts the v1.5 choices (not the plan's B0)")
    ap.add_argument("--port", type=int, default=PORT_DEFAULT)
    a = ap.parse_args(argv)
    if a.only:
        names = [x.strip() for x in a.only.split(",") if x.strip()]
        bad = [x for x in names if x not in ITEMS]
        if bad or not names:
            ap.error(f"--only: unknown item(s) {bad}; choose from {','.join(ITEMS)}")
        a.order = [k for k in ITEMS if k in names]
    elif a.live:
        ap.error("--live needs --only (each item runs only with the owner's OK)")
    else:
        a.order = list(ITEMS)
    if a.port == OWNER_PORT:
        ap.error(f"port {OWNER_PORT} is the owner's server")
    return a


def main(argv=None) -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:  # noqa: BLE001
        pass
    a = parse_args(argv)
    mode = "dry_run" if a.dry_run else "gate_check" if a.gate_check else "post_only" if a.post_only else "live"
    log.open(LOG_DIR / f"{mode}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log")
    try:
        if a.dry_run:
            return dry_run(a.order, a.allow_b0_after_c2)
        if a.gate_check:
            pre = preflight_checks()
            log_gate(pre)
            write_json(HERE / "gate_check.json", pre)
            log(f"gate: {'OK (a live item may start)' if not pre['blocking'] else 'REFUSES'}")
            return 0 if not pre["blocking"] else 1
        if a.post_only:
            s = write_summary()
            log(f"summary: {rel(SUMMARY_MD)}")
            print_viewing(s)
            return 0
        inv: dict[str, Any] = {"started_at": now_iso(), "argv": sys.argv[1:], "git": git_info(), "items": {}}
        code = 0
        for it in a.order:
            spec = ITEMS[it]
            out_dir = RUNS / it
            prev = read_json(out_dir / "result.json")
            if prev.get("verdict") and prev.get("verdict") not in ("refused", "halted") and not a.redo:
                log(f"{it}: done before ({prev['verdict']}); skipped (--redo to run again)")
                continue
            if HALT.exists() and not a.continue_after_halt:
                h = read_json(HALT)
                log(f"{it}: refused: runs/_halt.json ({h.get('item')}: {h.get('verdict')}); --continue-after-halt to go on")
                inv["items"][it] = "halted"
                code = 3
                break
            if out_dir.exists() and prev:
                out_dir.rename(out_dir.with_name(f"{it}.old-{datetime.now().strftime('%Y%m%d_%H%M%S')}"))
            out_dir.mkdir(parents=True, exist_ok=True)
            rec: dict[str, Any] = {"item": it, "title": spec["title"], "rule": spec["rule"],
                                   "started_at": now_iso(), "git": git_info()}
            log(f"=== {it}: {spec['title']} (git {str(rec['git'].get('head'))[:10]}, "
                f"{len(rec['git'].get('status_porcelain') or [])} changed path(s)) ===")
            rec["prereq"] = pq = prereq(it, a.allow_b0_after_c2)
            for b in pq["blocking"]:
                log(f"prerequisite refuses: {b}")
            if not pq["blocking"]:
                rec["gate"] = pre = preflight_checks()
                log_gate(pre)
            if pq["blocking"] or rec["gate"]["blocking"]:
                rec.update(verdict="refused", finished_at=now_iso())
                write_json(out_dir / "result.json", rec)
                inv["items"][it] = "refused"
                code = 1
                break
            try:
                rec.update(run_item(it, a.port, out_dir))
            except BaseException as exc:  # noqa: BLE001
                rec.update(verdict="script_error", error=f"{type(exc).__name__}: {exc}", traceback=traceback.format_exc())
            rec["finished_at"] = now_iso()
            rec["workers_after"] = [p["pid"] for p in all_processes() if WORKER_RE.search(p["cmdline"] or "")]
            write_json(out_dir / "result.json", rec)
            inv["items"][it] = rec["verdict"]
            log(f"{it}: verdict {rec['verdict']} ({VERDICT_JA.get(rec['verdict'], '')})")
            if rec["workers_after"]:
                log(f"WARNING: engine worker process(es) still alive after {it}: {rec['workers_after']}")
            if rec["verdict"] != "pass":
                write_json(HALT, {"item": it, "verdict": rec["verdict"], "at": now_iso()})
                log(f"{it}: {rec['verdict']} -> runs/_halt.json written; later items refuse until --continue-after-halt")
                code = 3
                break
        inv["finished_at"] = now_iso()
        inv["scrubbed"] = scrub_files()
        s = write_summary(inv)
        log(f"summary: {rel(SUMMARY_MD)} (exit {code})")
        print_viewing(s)
        return code
    finally:
        log.close()


if __name__ == "__main__":
    sys.exit(main())
