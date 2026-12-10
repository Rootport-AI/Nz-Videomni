r"""Latent anchor スパイク（2026-12-08）：1 回の H3 Chained 生成を、``_denoise`` ラッパー付きで本番の部品のまま実行する。

計画: ``humble-scribbling-cupcake-...md``（「介入方法」「Stage 0.0」「Stage 2」「Stage 3」）。本番コードは変更しない。
補正の原理は AdaIN 型のチャンネル統計合わせ（``anchor_core``）。comfy-h3md-director（AGPL）のコードはコピーしていない。

リポジトリのルートから（Git Bash）::

    PY=./.venv-engine-h3/Scripts/python.exe; S=Docs/Outputs-archive/h3-latent-anchor-spike-2026-12-08/anchor_run.py
    $PY -I $S --prepare-inputs                                   # CPU：参照画像 6 件をコピーし sha を記録
    $PY -I $S --dry-run [--load-payload FILE]                    # CPU：GPU を隠し、組み立てと検査だけ
    $PY -I $S --mode none --tag s00_none --load-payload FILE     # GPU：Stage 0.0（再現性ゲート）
    $PY -I $S --mode a --k 0.75 --clamp 0.8,1.25 --tag s2_a --load-payload FILE           # GPU：Stage 2 (a)
    $PY -I $S --mode b --k 0.75 --N 7 --clamp 0.8,1.25 --tag s2_b --load-payload FILE     # GPU：Stage 2 (b)
    # 差し替え（run_batch_hr.ps1）：--width 896 --height 1152 [--reference PNG]。プロンプトは基準のまま。
    # dry-run は差し替えた項目を "overridden" として基準と照合し、live の sha 照合はプロンプトだけにする。
    # 追試（run_batch_v2.ps1、計画 2026-12-09）：
    #   --prompts-json FILE --no-reference   T2V：共有・クリップのプロンプトを JSON に、参照を空に（メモリ上だけ）
    #   --begins-only-clip0                  合成後のプロンプトの BEGINS_PHRASE を clip 1〜5 から 1 回だけ取り除く
    #   --drop-begins-all                    同じく clip 0〜5 のすべてから
    # 差し替えたクリップのプロンプトは metadata の sha と照合せず「対象外」と記録する。

（``-I`` は PYTHONPATH を無視するので、リポジトリのルートはこのスクリプトが ``sys.path`` に入れる。先行例
``h3-pih3-gates-2026-11-23/engine_direct.py``・``h3-sol-spike-2026-11-23/h3_sol_spike.py`` と同じ置き方。）

組み立て:

* load メッセージ：``--load-payload`` の JSON（``{"op": "load", ...}``）。adapter の ``_build_load_payload``
  （``services/engines/h3/adapter.py:1145``）は pydantic を要し、エンジンの venv では import できない
  （エスカレーション済み。README 参照）。``--dry-run`` は ``logs/h3_worker.log`` の基準ジョブ直前の load 行
  （``load: <field> OK ... <path>`` と ``LOAD_OK`` の options）から復元した値を ``load_payload.from_log.json``
  に書き、渡された JSON と照合する。
* generate_chain メッセージ：adapter の ``generate_chain``（adapter.py:1583-1656）が送る形をここで組む。
  クリップのプロンプトは ``api/models.py`` の ``compose_clip_prompt`` を ast で取り出してそのまま使う
  （api/models.py は pydantic を import するため、関数本体だけを実行する。写しではない）。
* ``H3ChainSpec`` の組み立てと ``run_chain_h3`` の呼び出しは worker の ``_do_generate_chain``
  （engine_h3/worker.py:1070-1130）そのもの、load は ``_do_load``（436-491）そのものを呼ぶ。
  ``_emit``（stdout のプロトコル行）だけを差し替えて ``done`` を受け取る。
* ``pipe._denoise`` をインスタンス単位で包む（``anchor_core.DenoiseAnchor``）。

出力:

* 小さいもの（JSON・ログ）: ``Docs/Outputs-archive/h3-latent-anchor-spike-2026-12-08/runs/<tag>/``
  （``run.json``・``anchor_stats.json``・``console.log``）
* 大きいもの: ``outputs/h3-latent-anchor-spike-2026-12-08/runs/<tag>/``（``output.mp4``・``clip{i}_video.pt``・
  ``clip{i}_audio.pt``）

終了コード: 0 = 完了、1 = 失敗、2 = 引数・前提の不備で拒否。
"""

from __future__ import annotations

import os
import sys

sys.dont_write_bytecode = True
os.environ.setdefault("TORCH_COMPILE_DISABLE", "1")
import argparse  # noqa: E402
import ast  # noqa: E402
import dataclasses  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import logging  # noqa: E402
import re  # noqa: E402
import shutil  # noqa: E402
import time  # noqa: E402
import traceback  # noqa: E402
from pathlib import Path  # noqa: E402

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
if not (REPO / "engine_h3").is_dir():
    raise SystemExit(f"リポジトリのルートが見つかりません: {REPO}")
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(HERE))

SPIKE = "h3-latent-anchor-spike-2026-12-08"
BIG = REPO / "outputs" / SPIKE
INPUTS = BIG / "inputs"
BASELINE_JOB = "5778d4e9-f350-47f7-8bcf-5c601b5bf932"
BASELINE_META = REPO / "outputs" / BASELINE_JOB / "metadata.json"
ORIGINAL_PNG = REPO / "uploads" / "H3-latent-anchor-spike" / "11-高雄軍服_(00002-5020647.png"
WORKER_LOG = REPO / "logs" / "h3_worker.log"
SERVER_LOG = REPO / "logs" / "server.log"
MANIFEST = REPO / "scripts" / "manifests" / "40-minimaxh3.json"
CONFIG_YAML = REPO / "config.yaml"
#: adapter のテスト（tests/test_engine_h3_adapter.py GOLDEN_LOAD_KEYS_H3）の鍵の順。
LOAD_KEYS = ["op", "transformer_path", "text_encoder_path", "video_vae_path", "audio_vae_path", "tokenizer_dir",
             "blocks_on_gpu", "attention_backend", "block_swap_prefetch", "deterministic"]
#: 基準の共有プロンプトの一文（末尾の空白を含む）。--begins-only-clip0 / --drop-begins-all が合成後の
#: クリップのプロンプトから ``str.replace(..., 1)`` で 1 回だけ取り除く（空白をまとめる置換はしない）。
BEGINS_PHRASE = "The video begins as shown in <Picture 1>. "


def log(msg: str) -> None:
    print(f"[anchor_run] {msg}", file=sys.stderr, flush=True)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha_text(text: str) -> str:
    return hashlib.sha256(str(text).encode("utf-8")).hexdigest()


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=1, default=str), encoding="utf-8")


def load_meta(path: Path = BASELINE_META) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def reference_ids(meta: dict) -> list[list[dict]]:
    """クリップごとの参照（``request.clips[i].references``）。"""
    return [list(c.get("references") or []) for c in meta["request"]["clips"]]


# --------------------------------------------------------------------------- #
# 参照画像のコピー（--prepare-inputs）
# --------------------------------------------------------------------------- #

def prepare_inputs(meta: dict) -> dict:
    """``uploads/<id>/input.png``（読むだけ）を ``outputs/<spike>/inputs/<id>/input.png`` にコピーし、sha を記録する。"""
    rows = []
    for i, refs in enumerate(reference_ids(meta)):
        for r in refs:
            if r.get("kind") != "picture":
                raise SystemExit(f"clip {i}: 画像以外の参照（{r.get('kind')}）は想定外")
            src = REPO / "uploads" / r["id"] / "input.png"
            dst = INPUTS / r["id"] / "input.png"
            if not src.is_file():
                raise SystemExit(f"参照画像がありません: {src}")
            dst.parent.mkdir(parents=True, exist_ok=True)
            if not dst.is_file() or sha256_file(dst) != sha256_file(src):
                shutil.copy2(src, dst)
            rows.append({"clip": i, "slot": r.get("slot"), "id": r["id"], "source": str(src.relative_to(REPO)),
                         "copy": str(dst.relative_to(REPO)), "sha256_source": sha256_file(src),
                         "sha256_copy": sha256_file(dst), "bytes": dst.stat().st_size})
    shas = sorted({r["sha256_copy"] for r in rows})
    orig = {"path": str(ORIGINAL_PNG.relative_to(REPO)), "exists": ORIGINAL_PNG.is_file()}
    if ORIGINAL_PNG.is_file():
        orig.update(sha256=sha256_file(ORIGINAL_PNG), bytes=ORIGINAL_PNG.stat().st_size,
                    equals_upload=sha256_file(ORIGINAL_PNG) in shas)
    rec = {"baseline_job": BASELINE_JOB, "references": rows, "distinct_sha256": shas,
           "all_copies_equal_sources": all(r["sha256_source"] == r["sha256_copy"] for r in rows),
           "original_png": orig, "written_at": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
    write_json(HERE / "inputs.json", rec)
    return rec


def prepare_reference(src: Path) -> dict:
    """``--reference``：PNG（読むだけ）を ``outputs/<spike>/inputs/sha256-<sha>/input.png`` にコピーする。

    置き場所は ``--prepare-inputs`` のコピー（``inputs/<id>/input.png``）と同じ形で、id だけが sha 由来。"""
    src = Path(src).resolve()
    if not src.is_file() or src.suffix.lower() != ".png":
        raise SystemExit(f"--reference は PNG ファイル: {src}")
    sha = sha256_file(src)
    rid = f"sha256-{sha}"
    dst = INPUTS / rid / "input.png"
    if not dst.is_file() or sha256_file(dst) != sha:
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
    if sha256_file(dst) != sha:
        raise SystemExit(f"--reference のコピーの sha が元と一致しない: {dst}")
    return {"source": str(src), "sha256": sha, "id": rid, "copy": str(dst.relative_to(REPO)),
            "bytes": dst.stat().st_size}


def read_prompts_json(path: Path) -> dict:
    """``--prompts-json``：``{"shared": 文字列, "clips": [文字列, ...]}``（UTF-8、BOM なし）を読んで形を検査する。"""
    obj = json.loads(Path(path).read_text(encoding="utf-8"))
    if (not isinstance(obj, dict) or set(obj) != {"shared", "clips"} or not isinstance(obj["shared"], str)
            or not isinstance(obj["clips"], list) or not all(isinstance(c, str) for c in obj["clips"])):
        raise SystemExit(f'--prompts-json は {{"shared": 文字列, "clips": [文字列, ...]}} の形: {path}')
    return obj


def apply_overrides(meta: dict, args) -> dict:
    """``--width/--height``・``--reference``・``--prompts-json``・``--no-reference`` を ``meta["request"]`` に
    （メモリ上だけ）当て、``--begins-only-clip0`` / ``--drop-begins-all`` を記録する。

    参照は各クリップの picture 参照の ``id`` を差し替える（パスの組み立ては ``build_chain_msg`` のまま）。
    ``--no-reference`` は全クリップの ``references`` を空にする（``build_chain_msg`` がキーごと落とす）。
    一文の除去そのものは ``build_chain_msg`` の ``drop_begins``（dry-run と live で同じ処理）。
    幅・高さの 32 の倍数などの検査は worker に任せる。戻り値は run.json / dry_run.json に記録する。"""
    ov: dict = {}
    if (args.width is None) != (args.height is None):
        raise SystemExit("--width と --height は両方とも付けるか、両方とも付けない")
    rq = meta["request"]
    if args.width is not None:
        ov["width"] = {"baseline": rq["width"], "override": int(args.width)}
        ov["height"] = {"baseline": rq["height"], "override": int(args.height)}
        rq["width"], rq["height"] = int(args.width), int(args.height)
    if args.reference:
        ref = prepare_reference(Path(args.reference))
        replaced = []
        for i, c in enumerate(rq["clips"]):
            refs = c.get("references") or []
            if not refs:
                raise SystemExit(f"clip {i}: 基準に参照がありません（--reference は想定外）")
            for r in refs:
                if r.get("kind") != "picture":
                    raise SystemExit(f"clip {i}: 画像以外の参照（{r.get('kind')}）は想定外")
                replaced.append({"clip": i, "slot": r.get("slot"), "baseline_id": r["id"]})
                r["id"] = ref["id"]
        ov["reference"] = {**ref, "replaced": replaced}
    if args.prompts_json:
        pj_path = Path(args.prompts_json)
        pj = read_prompts_json(pj_path)
        if len(pj["clips"]) != len(rq["clips"]):
            raise SystemExit(f"--prompts-json のクリップ数 {len(pj['clips'])} が基準の {len(rq['clips'])} と違う")
        if args.no_reference:
            parts = [("shared", pj["shared"])] + [(f"clips[{i}]", s) for i, s in enumerate(pj["clips"])]
            bad = [name for name, s in parts if "<Picture" in s or "<Subject" in s]
            if bad:
                raise SystemExit(f"--no-reference なのに --prompts-json の {bad} に <Picture / <Subject があります")
        ov["prompts_json"] = {
            "path": str(pj_path.resolve()), "sha256": sha256_file(pj_path),
            "shared": {"baseline_sha256": sha_text(rq["prompt"]), "override_sha256": sha_text(pj["shared"])},
            "clips": [{"clip": i, "baseline_sha256": sha_text(c.get("prompt") or ""), "override_sha256": sha_text(p)}
                      for i, (c, p) in enumerate(zip(rq["clips"], pj["clips"]))]}
        rq["prompt"] = pj["shared"]
        for c, p in zip(rq["clips"], pj["clips"]):
            c["prompt"] = p
    if args.no_reference:
        removed = [{"clip": i, "slot": r.get("slot"), "baseline_id": r.get("id")}
                   for i, c in enumerate(rq["clips"]) for r in c.get("references") or []]
        for c in rq["clips"]:
            c["references"] = []
        ov["no_reference"] = {"removed": removed}
    if args.begins_only_clip0 or args.drop_begins_all:
        n = len(rq["clips"])
        drop = list(range(1, n)) if args.begins_only_clip0 else list(range(n))
        ov["begins"] = {"option": "--begins-only-clip0" if args.begins_only_clip0 else "--drop-begins-all",
                        "phrase": BEGINS_PHRASE, "drop_clips": drop,
                        "expected_counts": [0 if i in drop else 1 for i in range(n)]}
    return ov


def begins_drop_clips(overrides: dict) -> list[int]:
    """一文を取り除くクリップ（``--begins-only-clip0`` → 1..N-1、``--drop-begins-all`` → 0..N-1、なし → []）。"""
    return list((overrides.get("begins") or {}).get("drop_clips") or [])


def begins_counts(msg: dict) -> dict:
    """送るメッセージの各クリップのプロンプトでの一文の出現回数（末尾の空白あり／なしの両方）。"""
    return {"with_trailing_space": [c["prompt"].count(BEGINS_PHRASE) for c in msg["clips"]],
            "sentence_only": [c["prompt"].count(BEGINS_PHRASE.rstrip()) for c in msg["clips"]]}


def begins_problem(overrides: dict, msg: dict) -> str | None:
    """``--begins-only-clip0`` / ``--drop-begins-all`` のとき、出現回数が想定（[1,0,…] / [0,…]）と違えばその説明。"""
    if "begins" not in overrides:
        return None
    want = overrides["begins"]["expected_counts"]
    got = begins_counts(msg)
    if got["with_trailing_space"] != want or got["sentence_only"] != want:
        return f"一文の出現回数が想定と違う: want={want} got={got}"
    return None


def prompt_overridden_clips(overrides: dict, n: int) -> list[int]:
    """プロンプトを差し替えたクリップ（metadata の prompt_sha256 との照合は「対象外」）。"""
    if "prompts_json" in overrides:
        return list(range(n))
    return begins_drop_clips(overrides)


# --------------------------------------------------------------------------- #
# メッセージの組み立て
# --------------------------------------------------------------------------- #

def load_compose_clip_prompt():
    """``api/models.py`` の ``compose_clip_prompt`` を ast で取り出して実行する（pydantic を import しないため）。"""
    src_path = REPO / "api" / "models.py"
    tree = ast.parse(src_path.read_text(encoding="utf-8"))
    fns = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "compose_clip_prompt"]
    if len(fns) != 1:
        raise SystemExit("api/models.py に compose_clip_prompt が 1 つだけ見つかりません")
    ns: dict = {}
    exec(compile(ast.Module(body=fns, type_ignores=[]), str(src_path), "exec"), ns)  # noqa: S102
    return ns["compose_clip_prompt"], {"file": "api/models.py", "lineno": fns[0].lineno,
                                       "source_sha256": sha_text(ast.get_source_segment(
                                           src_path.read_text(encoding="utf-8"), fns[0]) or "")}


def sol_vae_path_from_manifest() -> str:
    """adapter の ``sol_vae_path``（adapter.py:182）と同じ規則：記述子の ``assets.sol_vae_path`` を
    ``config.yaml`` の ``model.models_dir`` からの相対で解決した絶対パス。（app の venv でしか import できない
    ため、記述子と config.yaml を直接読む。``logs/h3_worker.log`` の Sol の読み込み行と照合する。）"""
    import yaml  # noqa: PLC0415

    man = json.loads(MANIFEST.read_text(encoding="utf-8-sig"))
    rel = (man.get("assets") or {}).get("sol_vae_path")
    if not rel:
        return ""
    cfg = yaml.safe_load(CONFIG_YAML.read_text(encoding="utf-8")) or {}
    models_dir = ((cfg.get("model") or {}).get("models_dir")) or "./models"
    return str((REPO / Path(models_dir) / rel).resolve())


def build_chain_msg(meta: dict, *, seed: int, output_path: Path, sol_path: str, drop_begins=()) -> dict:
    """adapter.py:1583-1656 の ``generate_chain`` メッセージを、基準の ``metadata.json`` の request から組む。

    参照のパスは ``outputs/<spike>/inputs/<id>/input.png``（コピー）。キーの順と「真のときだけ載せる」規則は adapter のまま。
    ``drop_begins``（クリップ番号の並び）：そのクリップの合成後のプロンプトから ``BEGINS_PHRASE`` を
    ``str.replace(..., 1)`` で 1 回だけ取り除く（無ければ何もしない。出現回数の検査は呼び出し側）。"""
    compose, _src = load_compose_clip_prompt()
    drop = {int(i) for i in drop_begins}
    rq = meta["request"]
    if rq.get("loras"):
        raise SystemExit("基準に LoRA があります（このスクリプトは想定していません）")
    if rq.get("source_video") or rq.get("retake") or rq.get("end_source") or rq.get("source_audio"):
        raise SystemExit("基準に source_video / retake / end_source / source_audio があります（想定外）")
    clips = []
    for i, c in enumerate(rq["clips"]):
        if c.get("conditioning_images"):
            raise SystemExit("基準にキーフレームがあります（想定外）")
        if c.get("source_audio"):
            raise SystemExit("基準にクリップの音声があります（想定外）")
        prompt = compose(rq["prompt"], c.get("prompt"))
        if i in drop:
            prompt = prompt.replace(BEGINS_PHRASE, "", 1)
        entry: dict = {"prompt": prompt, "num_frames": int(c["num_frames"])}
        refs = []
        for r in c.get("references") or []:
            e = {"kind": r["kind"], "path": str(INPUTS / r["id"] / "input.png"), "slot": r["slot"]}
            if r.get("max_sec") is not None:
                e["max_sec"] = float(r["max_sec"])
            refs.append(e)
        if refs:
            entry["references"] = refs
        clips.append(entry)
    payload: dict = {
        "op": "generate_chain",
        "prompt": rq["prompt"].strip(),
        "seed": int(seed),
        "width": rq["width"],
        "height": rq["height"],
        "frame_rate": rq["frame_rate"],
        "num_inference_steps": rq["num_inference_steps"],
        "shift_video": rq["shift_video"],
        "shift_audio": rq["shift_audio"],
        "loras": [],
        "attention_backend": rq["attention_backend"],
        "block_swap_prefetch": bool(rq["block_swap_prefetch"]),
        "vram16_mode": rq["vram16_mode"] is not False,
        "output_path": str(output_path),
        "clips": clips,
    }
    if rq.get("nag_enabled"):
        payload["nag"] = {"negative_prompt": rq["negative_prompt"], "method": rq["neg_method"],
                          "vsf_scale": float(rq["vsf_scale"])}
    if rq.get("pi_h3", "off") != "off":
        raise SystemExit("基準が pi-H3 です（想定外）")
    if rq.get("sol_vae"):
        payload["sol_vae"] = {"path": sol_path}
    if rq.get("spark_h3"):
        payload["spark_h3"] = {"topk_ratio": float(rq["spark_h3_topk_ratio"]),
                               "full_steps": int(rq["spark_h3_full_steps"])}
    for key in ("keep_reference_latents", "keep_text_conditioning", "te_combined_read", "keep_resident"):
        if rq.get(key):
            payload[key] = True
    return payload


def load_payload_from_log(seed: int) -> dict:
    """``logs/h3_worker.log`` で、基準ジョブ（``generate_chain: seed=<seed>``）の直前の load を復元する。

    パスは worker の ``load: <field> OK ... <path>`` 行、数値の鍵は ``LOAD_OK`` の ``options``。adapter の
    ``_build_load_payload`` の代わりではなく、それと照合するための記録から復元した値。"""
    lines = WORKER_LOG.read_text(encoding="utf-8", errors="replace").splitlines()
    job = [i for i, ln in enumerate(lines) if ln.startswith(f"[h3_worker] generate_chain: seed={seed} ")]
    if not job:
        raise SystemExit(f"h3_worker.log に seed={seed} の generate_chain 行がありません")
    j = job[-1]
    oks = [i for i in range(j) if lines[i].startswith("[h3_worker] LOAD_OK ")]
    if not oks:
        raise SystemExit("h3_worker.log に基準ジョブより前の LOAD_OK がありません")
    k = oks[-1]
    prev = oks[-2] if len(oks) > 1 else -1
    paths = {}
    for ln in lines[prev + 1:k]:
        m = re.match(r"\[h3_worker\] load: (\w+) OK (?:\(\d+ bytes\) )?(.+)$", ln)
        if m:
            paths[m.group(1)] = m.group(2).strip()
    opts = json.loads(lines[k][len("[h3_worker] LOAD_OK "):])["options"]
    payload = {"op": "load", **{f: paths.get(f) for f in LOAD_KEYS[1:6]},
               "blocks_on_gpu": opts["blocks_on_gpu"], "attention_backend": opts["attention_backend"],
               "block_swap_prefetch": opts["block_swap_prefetch"], "deterministic": opts["deterministic"]}
    return {"payload": payload, "log_lines": {"load_ok": k + 1, "generate_chain": j + 1},
            "generate_chain_line": lines[j], "missing": [f for f in LOAD_KEYS[1:6] if not paths.get(f)]}


def server_log_overrides(job_id: str) -> str | None:
    """``logs/server.log``：基準ジョブより前の最後の「Model-management overrides」行（記録用）。"""
    if not SERVER_LOG.is_file():
        return None
    lines = SERVER_LOG.read_text(encoding="utf-8", errors="replace").splitlines()
    start = [i for i, ln in enumerate(lines) if f"Chain job {job_id} start" in ln]
    if not start:
        return None
    ov = [ln for ln in lines[:start[0]] if "Model-management overrides:" in ln]
    return ov[-1] if ov else None


# --------------------------------------------------------------------------- #
# worker の部品
# --------------------------------------------------------------------------- #

class _Capture:
    """worker の ``_emit`` / ``_log`` の差し替え先。"""

    def __init__(self, tee: Path | None = None) -> None:
        self.events: list[dict] = []
        self.logs: list[str] = []
        self.tee = open(tee, "a", encoding="utf-8") if tee else None

    def emit(self, event: str, **fields) -> None:
        if event == "progress":
            if fields.get("stage") != "stage1_denoise" or fields.get("index") == fields.get("total"):
                self.log(f"progress {fields.get('stage')} {fields.get('index')}/{fields.get('total')}"
                         + (f" clip {fields['outer_index'] + 1}/{fields['outer_total']}"
                            if fields.get("outer_index") is not None else ""))
            return
        self.events.append({"event": event, **fields})

    def log(self, msg: str) -> None:
        line = f"[h3_worker] {msg}"
        self.logs.append(line)
        print(line, file=sys.stderr, flush=True)
        if self.tee:
            self.tee.write(line + "\n")
            self.tee.flush()

    def close(self) -> None:
        if self.tee:
            self.tee.close()
            self.tee = None


def spec_via_worker(msg: dict, attention: tuple[str, bool]):
    """worker の ``_do_generate_chain`` をそのまま通して ``H3ChainSpec`` を得る（dry-run 用）。

    ``run_chain_h3`` を捕まえる関数に一時的に差し替え、``_PIPE`` は番兵、``_resolve_attention`` は
    load 時の値を返すものに差し替える（sage の probe を CPU のみの dry-run で走らせないため）。すべて元に戻す。"""
    from engine_h3 import chain_h3, worker  # noqa: PLC0415

    cap = _Capture()
    got: dict = {}

    def fake_run(pipe, spec, progress, log_fn):
        got["spec"] = spec
        return {"seed_used": spec.seed}

    saved = (chain_h3.run_chain_h3, worker._PIPE, worker._emit, worker._log, worker._resolve_attention,
             worker._ATTENTION)
    try:
        chain_h3.run_chain_h3 = fake_run
        worker._PIPE = object()
        worker._emit = cap.emit
        worker._log = cap.log
        worker._resolve_attention = lambda m: attention
        worker._ATTENTION = attention
        worker._do_generate_chain(msg)
    finally:
        (chain_h3.run_chain_h3, worker._PIPE, worker._emit, worker._log, worker._resolve_attention,
         worker._ATTENTION) = saved
    line = next((ln for ln in cap.logs if ln.startswith("[h3_worker] generate_chain: ")), None)
    return got["spec"], line


def _strip_output(line: str | None) -> str | None:
    return None if line is None else re.sub(r" -> .*$", "", line)


# --------------------------------------------------------------------------- #
# sha の照合
# --------------------------------------------------------------------------- #

NA_OVERRIDDEN = "not applicable (overridden)"


def sha_table(result: dict, meta: dict, overridden: list[str] | None = None,
              prompt_na: list[int] | None = None) -> dict:
    """クリップごとに conditioning_sha256 → latents_sha256 → prompt_sha256 を基準と照合する。

    基準の場所: ``metadata.h3.phases.clips[i].encode.conditioning_sha256`` / ``metadata.h3.clips[i]``
    （latents_sha256・prompt_sha256）。実行側: ``done.h3.phases.clips[i].encode.conditioning_sha256`` /
    ``done.chain.clips[i]``。

    ``overridden``（幅・高さ・参照・プロンプトを差し替えたとき）：conditioning・latents の照合は 576×800 の基準とは
    意味がないので ``NA_OVERRIDDEN`` とし、``all_match`` はプロンプトの sha だけで判定する。
    ``prompt_na``（プロンプトを差し替えたクリップ）：そのクリップの prompt 列も ``NA_OVERRIDDEN``（列の意味は
    基準との比較のまま）。照合したクリップが 1 つも無ければ ``all_match`` は None。"""
    if overridden:
        tab = sha_table(result, meta)
        na = ("conditioning_positive", "conditioning_tags", "latents_video", "latents_audio")
        skip = {int(i) for i in (prompt_na or [])}
        for r in tab["rows"]:
            for k in na:
                r[k] = NA_OVERRIDDEN
            if r["clip"] in skip:
                r["prompt"] = NA_OVERRIDDEN
        tab["first_mismatch"] = {k: (NA_OVERRIDDEN if k in na else v) for k, v in tab["first_mismatch"].items()}
        tab["first_mismatch"]["prompt"] = next((r["clip"] for r in tab["rows"] if r["prompt"] is False), None)
        compared = [r for r in tab["rows"] if r["prompt"] != NA_OVERRIDDEN]
        tab["all_match"] = all(r["prompt"] is True for r in compared) if compared else None
        tab["overridden"] = list(overridden)
        tab["compared"] = "prompt_sha256 only"
        if skip:
            tab["prompt_not_applicable_clips"] = sorted(skip)
        return tab
    b_ph = meta["h3"]["phases"]["clips"]
    b_cl = meta["h3"]["clips"]
    r_ph = result["h3"]["phases"]["clips"]
    r_cl = result["chain"]["clips"]
    rows = []
    for i in range(max(len(b_cl), len(r_cl))):
        bc = (b_ph[i]["encode"].get("conditioning_sha256") or {}) if i < len(b_ph) else {}
        rc = (r_ph[i]["encode"].get("conditioning_sha256") or {}) if i < len(r_ph) else {}
        bl = b_cl[i]["latents_sha256"] if i < len(b_cl) else {}
        rl = r_cl[i]["latents_sha256"] if i < len(r_cl) else {}
        row = {"clip": i,
               "prompt": (b_cl[i]["prompt_sha256"] == r_cl[i]["prompt_sha256"]) if i < min(len(b_cl), len(r_cl)) else None,
               "conditioning_positive": (bc.get("positive") == rc.get("positive")) if bc and rc else None,
               "conditioning_tags": (bc.get("tags") == rc.get("tags")) if bc and rc else None,
               "latents_video": bl.get("video") == rl.get("video") if bl and rl else None,
               "latents_audio": bl.get("audio") == rl.get("audio") if bl and rl else None,
               "run": {"conditioning": rc, "latents": rl}}
        rows.append(row)

    def first(key):
        return next((r["clip"] for r in rows if r[key] is False), None)

    return {"rows": rows, "first_mismatch": {k: first(k) for k in ("prompt", "conditioning_positive",
                                                                     "conditioning_tags", "latents_video",
                                                                     "latents_audio")},
            "all_match": all(r[k] is True for r in rows for k in ("prompt", "conditioning_positive",
                                                                   "conditioning_tags", "latents_video",
                                                                   "latents_audio"))}


def print_sha_table(tab: dict) -> None:
    log("clip | prompt | cond.pos | cond.tags | lat.video | lat.audio")
    for r in tab["rows"]:
        log(f"  {r['clip']}  | {r['prompt']} | {r['conditioning_positive']} | {r['conditioning_tags']} | "
            f"{r['latents_video']} | {r['latents_audio']}")
    log(f"first mismatch: {tab['first_mismatch']}  all_match={tab['all_match']}")


# --------------------------------------------------------------------------- #
# main
# --------------------------------------------------------------------------- #

def parse_clamp(s: str | None):
    if s is None:
        return None
    lo, hi = (float(v) for v in s.split(","))
    return (lo, hi)


def overridden_fields(overrides: dict, seed_offset: int) -> list[str]:
    """差し替えた項目の名前（dry-run の照合で「不一致」ではなく「overridden」として扱う）。"""
    names = []
    if "width" in overrides:
        names += ["width", "height"]
    if "reference" in overrides:
        names.append("reference")
    if "prompts_json" in overrides:
        names.append("prompts")
    if "no_reference" in overrides:
        names.append("no_reference")
    if "begins" in overrides:
        names.append("begins")
    if int(seed_offset):
        names.append("seed")
    return names


def msg_diff(a, b, path: str = "") -> list[dict]:
    """2 つのメッセージ（dict / list / 値）の違う所を ``{"path", "dry_run", "baseline"}`` で列挙する。"""
    if isinstance(a, dict) and isinstance(b, dict):
        out = []
        for k in list(a) + [k for k in b if k not in a]:
            p = f"{path}.{k}" if path else str(k)
            if k not in a or k not in b:
                out.append({"path": p, "dry_run": a.get(k, "<missing>"), "baseline": b.get(k, "<missing>")})
            else:
                out += msg_diff(a[k], b[k], p)
        if list(a) != list(b) and set(a) == set(b):
            out.append({"path": f"{path}<key order>", "dry_run": list(a), "baseline": list(b)})
        return out
    if isinstance(a, list) and isinstance(b, list) and len(a) == len(b):
        return [d for i, (x, y) in enumerate(zip(a, b)) for d in msg_diff(x, y, f"{path}[{i}]")]
    return [] if a == b else [{"path": path, "dry_run": a, "baseline": b}]


def _is_overridden_path(path: str, names: list[str], begins_clips=()) -> bool:
    """``begins_clips``：一文を取り除いたクリップ（その ``clips[i].prompt`` だけが差し替え扱い）。"""
    if path in ("width", "height") and "width" in names:
        return True
    if path == "seed" and "seed" in names:
        return True
    if path == "prompt" and "prompts" in names:
        return True
    m = re.fullmatch(r"clips\[(\d+)\]\.prompt", path)
    if m and ("prompts" in names or int(m.group(1)) in {int(i) for i in begins_clips}):
        return True
    # --no-reference：build_chain_msg が空の references をキーごと落とす（基準側にだけキーがある）
    if "no_reference" in names and re.fullmatch(r"clips\[\d+\]\.references", path):
        return True
    return "reference" in names and re.fullmatch(r"clips\[\d+\]\.references\[\d+\]\.path", path) is not None


def _normalize_line(line: str | None, names: list[str]) -> str | None:
    """worker の generate_chain 行から出力パスと、差し替えた項目（WxH・seed）を伏せる。"""
    s = _strip_output(line)
    if s is None:
        return None
    if "width" in names:
        s = re.sub(r"^(\[h3_worker\] generate_chain: seed=\S+) \d+x\d+ ", r"\1 <WxH> ", s)
    if "seed" in names:
        s = re.sub(r"generate_chain: seed=\d+ ", "generate_chain: seed=<seed> ", s)
    return s


def dry_run(args, meta: dict, base_meta: dict | None = None, overrides: dict | None = None) -> int:
    import torch  # noqa: PLC0415

    import h3_format  # noqa: PLC0415
    from engine_h3 import pipeline_h3 as P  # noqa: PLC0415
    from engine_h3.chain_h3 import _check_spec, clip_requests  # noqa: PLC0415
    from h3_chain_math import compute_h3_chain_layout  # noqa: PLC0415

    overrides = overrides or {}
    base_meta = base_meta if base_meta is not None else meta
    names = overridden_fields(overrides, args.seed_offset)
    seed = int(meta["seed_used"]) + int(args.seed_offset)
    out_dir = HERE / "runs" / "_dry_run"
    rec: dict = {"torch": torch.__version__, "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
                 "tag": args.tag, "seed": seed, "seed_offset": int(args.seed_offset),
                 "overrides": overrides, "overridden_fields": names, "problems": []}
    # 1. 参照画像のコピー
    missing_inputs = [str(INPUTS / r["id"] / "input.png") for refs in reference_ids(meta) for r in refs
                      if not (INPUTS / r["id"] / "input.png").is_file()]
    rec["missing_inputs"] = missing_inputs
    if missing_inputs:
        rec["problems"].append("参照画像のコピーがありません（--prepare-inputs を先に）")
    # 2. load
    from_log = load_payload_from_log(int(meta["seed_used"]))
    write_json(HERE / "load_payload.from_log.json", from_log["payload"])
    rec["load_payload_from_log"] = from_log
    rec["server_log_overrides"] = server_log_overrides(BASELINE_JOB)
    if args.load_payload:
        given = json.loads(Path(args.load_payload).read_text(encoding="utf-8"))
        rec["load_payload"] = given
        rec["load_payload_source"] = str(args.load_payload)
        rec["load_payload_key_order_ok"] = list(given) == LOAD_KEYS
        rec["load_payload_diff_vs_log"] = {k: [given.get(k), from_log["payload"].get(k)] for k in LOAD_KEYS
                                           if given.get(k) != from_log["payload"].get(k)}
        load_msg = given
    else:
        rec["load_payload_source"] = "なし（ログから復元した値で検査のみ。実行には --load-payload が必要）"
        load_msg = from_log["payload"]
    try:
        # worker の _do_load と同じ最初の検査（torch を使わない）
        rec["check_model_paths"] = h3_format.check_model_paths(
            files={f: load_msg.get(f) for f in LOAD_KEYS[1:5]}, dirs={"tokenizer_dir": load_msg.get("tokenizer_dir")})
    except Exception as exc:  # noqa: BLE001
        rec["check_model_paths"] = f"{type(exc).__name__}: {exc}"
        rec["problems"].append("load のパス検査に失敗")
    # 3. generate_chain
    sol_path = sol_vae_path_from_manifest()
    drop = begins_drop_clips(overrides)
    msg = build_chain_msg(meta, seed=seed, output_path=BIG / "runs" / "_dry_run" / "output.mp4", sol_path=sol_path,
                          drop_begins=drop)
    rec["chain_msg"] = msg
    # 基準（差し替え前の request・seed オフセットなし・一文はそのまま）から組んだメッセージとの照合（出力パスは除く）
    base_msg = build_chain_msg(base_meta, seed=int(base_meta["seed_used"]),
                               output_path=BIG / "runs" / "_dry_run" / "output.mp4", sol_path=sol_path)
    diffs = msg_diff(msg, base_msg)
    rec["chain_msg_vs_baseline"] = {
        "overridden": [d for d in diffs if _is_overridden_path(d["path"], names, drop)],
        "mismatch": [d for d in diffs if not _is_overridden_path(d["path"], names, drop)]}
    if rec["chain_msg_vs_baseline"]["mismatch"]:
        rec["problems"].append("generate_chain メッセージが基準と違う（差し替えた項目以外）")
    if "width" in overrides and (msg["width"], msg["height"]) != (overrides["width"]["override"],
                                                                  overrides["height"]["override"]):
        rec["problems"].append("メッセージの幅・高さが --width/--height と違う")
    if "reference" in overrides:
        want = str(INPUTS / overrides["reference"]["id"] / "input.png")
        got_paths = [r["path"] for c in msg["clips"] for r in c.get("references") or []]
        if len(got_paths) != len(msg["clips"]) or any(p != want for p in got_paths):
            rec["problems"].append("メッセージの参照パスが --reference のコピーと違う")
    if "no_reference" in overrides and any("references" in c for c in msg["clips"]):
        rec["problems"].append("--no-reference なのにメッセージに references がある")
    compose, src = load_compose_clip_prompt()
    rec["compose_clip_prompt"] = src
    # 一文（BEGINS_PHRASE）の出現回数（--begins-only-clip0 → [1,0,…]、--drop-begins-all → [0,…]）
    rec["begins"] = {"phrase": BEGINS_PHRASE, "counts": begins_counts(msg),
                     "expected_counts": (overrides.get("begins") or {}).get("expected_counts")}
    bp = begins_problem(overrides, msg)
    if bp:
        rec["problems"].append(bp)
    # 送るプロンプトの文字列そのものの照合（sha ではない）：基準（--prompts-json なら JSON を compose したもの）
    # から、一文を取り除くクリップだけ 1 回取り除いたものと完全に一致すること
    if "prompts_json" in overrides:
        pj = read_prompts_json(Path(args.prompts_json))
        ref_name, ref_prompts = "prompts_json", [compose(pj["shared"], p) for p in pj["clips"]]
        rec["prompts_json_shared_equal"] = msg["prompt"] == pj["shared"].strip()
        if not rec["prompts_json_shared_equal"]:
            rec["problems"].append("メッセージの共有プロンプトが --prompts-json の shared と違う")
    else:
        ref_name, ref_prompts = "baseline", [c["prompt"] for c in base_msg["clips"]]
    want_prompts = [p.replace(BEGINS_PHRASE, "", 1) if i in drop else p for i, p in enumerate(ref_prompts)]
    rec["prompt_string_check"] = {
        "reference": ref_name,
        "rows": [{"clip": i, "begins_dropped": i in drop,
                  "equal": i < len(want_prompts) and c["prompt"] == want_prompts[i]} for i, c in enumerate(msg["clips"])]}
    if len(want_prompts) != len(msg["clips"]) or not all(r["equal"] for r in rec["prompt_string_check"]["rows"]):
        rec["problems"].append(f"送るプロンプトが「{ref_name} から一文を取り除いたもの」と文字列で一致しない")
    # プロンプトの sha（metadata.h3.clips[i].prompt_sha256）。差し替えたクリップは「対象外」
    na_clips = set(prompt_overridden_clips(overrides, len(msg["clips"])))
    base_sha = [c["prompt_sha256"] for c in meta["h3"]["clips"]]
    rows = [{"clip": i, "composed_sha256": sha_text(c["prompt"]), "metadata_sha256": base_sha[i],
             "match": NA_OVERRIDDEN if i in na_clips else sha_text(c["prompt"]) == base_sha[i]}
            for i, c in enumerate(msg["clips"])]
    rec["prompt_sha256"] = rows
    if not all(r["match"] is True for r in rows if r["match"] != NA_OVERRIDDEN):
        rec["problems"].append("合成プロンプトの sha が metadata と一致しない")
    # sol の読み込み行（ログ）とパスの照合
    sol_lines = [ln for ln in WORKER_LOG.read_text(encoding="utf-8", errors="replace").splitlines()
                 if "sft_load:" in ln and "sol_vae" in ln and "tensors," in ln]
    rec["sol_vae_path"] = {"derived": sol_path, "exists": Path(sol_path).is_file() if sol_path else False,
                           "in_worker_log": bool(sol_lines) and any(sol_path in ln for ln in sol_lines[-3:])}
    if not rec["sol_vae_path"]["in_worker_log"]:
        rec["problems"].append("sol_vae のパスがログの読み込み行と一致しない")
    # 4. worker の _do_generate_chain を通して spec を得る
    spec, line = spec_via_worker(msg, (msg["attention_backend"], False))
    base_line = from_log["generate_chain_line"]
    rec["worker_log_line"] = {"dry_run": line, "baseline": base_line,
                              "equal_except_output_path": _strip_output(line) == _strip_output(base_line),
                              "overridden_fields": names,
                              "equal_except_output_path_and_overridden":
                                  _normalize_line(line, names) == _normalize_line(base_line, names)}
    if not rec["worker_log_line"]["equal_except_output_path_and_overridden"]:
        rec["problems"].append("worker の generate_chain 行が基準と違う（差し替えた項目以外）")
    if line is None or f" {msg['width']}x{msg['height']} " not in line or f"seed={seed} " not in line:
        rec["problems"].append("worker の generate_chain 行に期待した WxH / seed がない")
    # worker が組んだ spec の幅・高さと参照パス
    rec["spec_size"] = [spec.base.width, spec.base.height]
    rec["spec_references"] = [[str(r.path) for r in c.references] for c in spec.clips]
    if rec["spec_size"] != [msg["width"], msg["height"]]:
        rec["problems"].append("spec の幅・高さがメッセージと違う")
    if rec["spec_references"] != [[r["path"] for r in c.get("references") or []] for c in msg["clips"]]:
        rec["problems"].append("spec の参照パスがメッセージと違う")
    if "no_reference" in overrides and any(rec["spec_references"]):
        rec["problems"].append("--no-reference なのに spec に参照がある")
    _check_spec(spec)
    layout = compute_h3_chain_layout([c.num_frames for c in spec.clips])
    rec["layout"] = layout.to_dict()
    for i, req in enumerate(clip_requests(spec)):
        P.validate_request(req, dit_path=load_msg["transformer_path"])
    rec["validate_request"] = "passed"
    rec["spec"] = dataclasses.asdict(spec)
    rec["expected"] = {"calls": len(spec.clips), "frozen_after_clip0": layout.overlap_latents,
                       "anchor_region": [7, layout.clip_latent_frames[0]],
                       "seam_px": layout.segment_seam_junctions}
    if layout.overlap_latents != 7:
        rec["problems"].append(f"重なりの潜在フレーム数が 7 ではない（{layout.overlap_latents}）")
    rec["torch_cuda_initialized"] = bool(torch.cuda.is_initialized())
    out_file = out_dir / (f"dry_run_{args.tag}.json" if args.tag else "dry_run.json")
    write_json(out_file, rec)
    log(f"dry-run: written {out_file}")
    for r in rows:
        log(f"  clip {r['clip']} prompt sha match={r['match']}")
    log(f"  prompt string check vs {rec['prompt_string_check']['reference']} (begins dropped in {drop}) = "
        f"{[r['equal'] for r in rec['prompt_string_check']['rows']]}")
    log(f"  begins phrase counts = {rec['begins']['counts']['with_trailing_space']} "
        f"(sentence only {rec['begins']['counts']['sentence_only']}; expected {rec['begins']['expected_counts']})")
    if "prompts_json" in overrides:
        log(f"  prompts json = {overrides['prompts_json']['path']} sha256 = {overrides['prompts_json']['sha256']}; "
            f"shared equal = {rec['prompts_json_shared_equal']}")
    log(f"  size = {msg['width']}x{msg['height']} (spec {rec['spec_size']}); seed = {seed}")
    log(f"  references = {sorted({p for c in rec['spec_references'] for p in c})}"
        + ("  (--no-reference: msg has no references key = "
           f"{not any('references' in c for c in msg['clips'])})" if "no_reference" in overrides else ""))
    if "reference" in overrides:
        log(f"  reference source = {overrides['reference']['source']} sha256 = {overrides['reference']['sha256']}")
    for d in rec["chain_msg_vs_baseline"]["overridden"]:
        if re.fullmatch(r"(clips\[\d+\]\.)?prompt", d["path"]):   # 全文は dry_run.json に。ログは sha と長さだけ
            log(f"  overridden: {d['path']}: baseline sha={sha_text(d['baseline'])[:12]} len={len(d['baseline'])} -> "
                f"sha={sha_text(d['dry_run'])[:12]} len={len(d['dry_run'])}")
        else:
            log(f"  overridden: {d['path']}: baseline={d['baseline']} -> {d['dry_run']}")
    log(f"  chain msg mismatch vs baseline (non-overridden) = {rec['chain_msg_vs_baseline']['mismatch']}")
    log(f"  worker line equal (except output path) = {rec['worker_log_line']['equal_except_output_path']}; "
        f"(except output path and overridden {names}) = "
        f"{rec['worker_log_line']['equal_except_output_path_and_overridden']}")
    log(f"  load payload source = {rec['load_payload_source']}; diff vs log = {rec.get('load_payload_diff_vs_log')}")
    log(f"  sol_vae path = {sol_path} (in log: {rec['sol_vae_path']['in_worker_log']})")
    log(f"  problems = {rec['problems']}  cuda initialized = {rec['torch_cuda_initialized']}")
    return 0 if not rec["problems"] else 1


def live(args, meta: dict, overrides: dict | None = None) -> int:
    import torch  # noqa: PLC0415

    from anchor_core import DenoiseAnchor  # noqa: PLC0415

    overrides = overrides or {}
    # 幅・高さ・参照・プロンプトの差し替えがあると、576×800 の基準との conditioning / latents の照合は意味がない
    sha_na = overridden_fields(overrides, 0)

    tag = args.tag
    small = HERE / "runs" / tag
    big = BIG / "runs" / tag
    if (small / "run.json").exists() and not args.force:
        log(f"{small / 'run.json'} があります（上書きは --force）")
        return 2
    if not args.load_payload:
        log("--load-payload が必要です（README のエスカレーション参照）")
        return 2
    missing = [r["id"] for refs in reference_ids(meta) for r in refs if not (INPUTS / r["id"] / "input.png").is_file()]
    if missing:
        log(f"参照画像のコピーがありません（--prepare-inputs）: {missing}")
        return 2
    seed = int(meta["seed_used"]) + int(args.seed_offset)
    msg = build_chain_msg(meta, seed=seed, output_path=big / "output.mp4", sol_path=sol_vae_path_from_manifest(),
                          drop_begins=begins_drop_clips(overrides))
    bp = begins_problem(overrides, msg)
    if bp:   # 何も書かずに拒否（runs/<tag>/run.json を残さない）
        log(bp)
        return 2
    if not torch.cuda.is_available():
        log("CUDA が使えません")
        return 2
    small.mkdir(parents=True, exist_ok=True)
    big.mkdir(parents=True, exist_ok=True)
    cap = _Capture(tee=small / "console.log")
    fh = logging.FileHandler(small / "console.log", encoding="utf-8")
    fh.setFormatter(logging.Formatter("[h3_worker] %(name)s: %(message)s"))
    logging.getLogger().addHandler(fh)
    load_msg = json.loads(Path(args.load_payload).read_text(encoding="utf-8"))
    rec: dict = {"tag": tag, "mode": args.mode, "k": args.k, "N": args.N, "clamp": parse_clamp(args.clamp),
                 "seed": seed, "seed_offset": int(args.seed_offset), "load_msg": load_msg, "chain_msg": msg,
                 "baseline_job": BASELINE_JOB, "started_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                 "torch": torch.__version__, "overrides": overrides,
                 "options": {"prompts_json": args.prompts_json, "no_reference": bool(args.no_reference),
                             "begins_only_clip0": bool(args.begins_only_clip0),
                             "drop_begins_all": bool(args.drop_begins_all)},
                 "begins": {"phrase": BEGINS_PHRASE, "counts": begins_counts(msg),
                            "expected_counts": (overrides.get("begins") or {}).get("expected_counts")}}
    if "reference" in overrides:
        rec["reference"] = {"source": overrides["reference"]["source"],
                            "sha256": overrides["reference"]["sha256"], "copy": overrides["reference"]["copy"]}
    write_json(small / "run.json", rec)
    from engine_h3 import worker  # noqa: PLC0415

    worker._emit = cap.emit
    worker._log = cap.log
    anchor = None
    code = 1
    t0 = time.perf_counter()
    try:
        worker._do_load(load_msg)
        pipe = worker._PIPE
        rec["ready"] = [e for e in cap.events if e["event"] == "ready"]
        anchor = DenoiseAnchor(pipe, mode=args.mode, k=args.k, N=args.N, clamp=parse_clamp(args.clamp),
                               dump_dir=big, log=cap.log)
        anchor.install()
        bp = begins_problem(overrides, msg)   # 送る直前の再確認（上の検査を通ったメッセージのまま）
        if bp:
            raise RuntimeError(bp)
        worker._do_generate_chain(msg)
        done = [e for e in cap.events if e["event"] == "done"]
        if len(done) != 1:
            raise RuntimeError(f"done が {len(done)} 件")
        result = done[0]
        rec["result"] = result
        n = len(msg["clips"])
        if anchor.calls != n:
            raise RuntimeError(f"_denoise の呼び出しが {anchor.calls} 回（{n} 回のはず）")
        tab = sha_table(result, meta, sha_na or None, prompt_overridden_clips(overrides, n))
        rec["sha_vs_baseline"] = tab
        print_sha_table(tab)
        # 送ったプロンプトと、worker が記録した prompt_sha256 の照合（sha_vs_baseline とは別のキー）
        r_cl = result["chain"]["clips"]
        rec["prompt_sha_vs_sent"] = [
            {"clip": i, "match": i < len(r_cl) and r_cl[i].get("prompt_sha256") == sha_text(c["prompt"])}
            for i, c in enumerate(msg["clips"])]
        log(f"prompt sha vs sent: {[r['match'] for r in rec['prompt_sha_vs_sent']]}")
        code = 0
    except BaseException as exc:  # noqa: BLE001 -- 中断も記録する
        rec["error"] = f"{type(exc).__name__}: {exc}"
        rec["traceback"] = traceback.format_exc()
        log(rec["error"])
    finally:
        if anchor is not None:
            anchor.write(small / "anchor_stats.json")
            rec["anchor_calls"] = anchor.calls
            anchor.uninstall()
        try:
            if worker._PIPE is not None:
                worker._PIPE.close()
        except Exception as exc:  # noqa: BLE001
            log(f"pipe.close failed (ignored): {exc!r}")
        rec["seconds"] = round(time.perf_counter() - t0, 1)
        rec["finished_at"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
        write_json(small / "run.json", rec)
        logging.getLogger().removeHandler(fh)
        fh.close()
        cap.close()
    return code


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Latent anchor スパイク：1 回の生成")
    ap.add_argument("--mode", choices=("none", "a", "b"))
    ap.add_argument("--k", type=float, default=0.0)
    ap.add_argument("--N", type=int, default=0)
    ap.add_argument("--clamp", help="lo,hi（mode a / b では必須。Stage 1 の実測から決める）")
    ap.add_argument("--tag", help="runs/<tag>/ の名前（英数字・._-）")
    ap.add_argument("--seed-offset", type=int, default=0)
    ap.add_argument("--load-payload", help="load メッセージの JSON（{\"op\": \"load\", ...}）")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--prepare-inputs", action="store_true")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--width", type=int, help="幅の差し替え（--height と組。検査は worker）")
    ap.add_argument("--height", type=int, help="高さの差し替え（--width と組）")
    refs = ap.add_mutually_exclusive_group()
    refs.add_argument("--reference", help="全クリップの参照画像を差し替える PNG（inputs/sha256-<sha>/ にコピーして使う）")
    refs.add_argument("--no-reference", action="store_true", help="全クリップの references を空にする（T2V）")
    ap.add_argument("--prompts-json", help='共有・クリップのプロンプトを差し替える JSON（{"shared": ..., "clips": [...]}）')
    begins = ap.add_mutually_exclusive_group()
    begins.add_argument("--begins-only-clip0", action="store_true",
                        help=f"合成後のプロンプトの {BEGINS_PHRASE!r} を clip 1〜5 から 1 回だけ取り除く")
    begins.add_argument("--drop-begins-all", action="store_true", help="同じ一文を clip 0〜5 のすべてから取り除く")
    args = ap.parse_args(argv)
    try:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    except Exception:  # noqa: BLE001
        pass
    meta = load_meta()
    base_meta = load_meta()   # 差し替え前（dry-run の照合用）
    if args.prepare_inputs:
        rec = prepare_inputs(meta)
        log(f"inputs: {len(rec['references'])} 件コピー、distinct sha {len(rec['distinct_sha256'])} 件、"
            f"元 PNG と一致={rec['original_png'].get('equals_upload')}")
        return 0
    if args.tag is not None and not re.fullmatch(r"[A-Za-z0-9_.-]+", args.tag):
        log("--tag は英数字・._-")
        return 2
    overrides = apply_overrides(meta, args)
    if args.dry_run and args.mode is None:
        return dry_run(args, meta, base_meta, overrides)
    if args.mode is None or (not args.tag and not args.dry_run):
        log("--mode と --tag（英数字・._-）が必要です")
        return 2
    if args.mode in ("a", "b"):
        if args.clamp is None or args.k <= 0:
            log("mode a / b は --k（>0）と --clamp lo,hi が必要です")
            return 2
        if (args.mode == "a") != (args.N == 0):
            log("mode a は N=0、mode b は N>0")
            return 2
    elif args.k or args.N or args.clamp:
        log("mode none に --k / --N / --clamp は付けません")
        return 2
    if args.dry_run:   # 引数の検査だけ済ませて dry-run（バッチの -DryRun 用）
        return dry_run(args, meta, base_meta, overrides)
    return live(args, meta, overrides)


if __name__ == "__main__":
    if "--dry-run" in sys.argv or "--prepare-inputs" in sys.argv:
        # "-1"：デバイスを見せない（Windows では空文字の値は環境から落ちる。engine_direct.py と同じ）。
        # スクリプトとして実行したときだけ（anchor_offline からの import では環境を変えない）。torch はまだ読まれていない。
        os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    sys.exit(main())
