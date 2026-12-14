r"""Stage 2 の要求を組み、``api.models`` と系統の検査で確かめて保存するだけ（送らない）。アプリの venv、CPU。

リポジトリのルートから::

    .venv\Scripts\python.exe -I -B Docs\Outputs-archive\h3-latent-anchor-v2v-2026-12-14\b_requests.py

組むもの（計画 §5.1・§5.2・§11.1）:

* LTX 2.5 の i2v Single 3 本（takao・marine・atago）: 896×1152、241 フレーム、24 fps。雛形は ``outputs/*/metadata.json``
  の LTX 2.5 の最新のジョブの ``request``（無ければ止める）。
* H3 の i2v Single 3 本: 896×1152、362 フレーム。高速化の設定は E0 の要求
  （``outputs/h3-latent-anchor-prod-2026-12-10/e0_request.json``）の共通の欄を写す。
* 続き（クリップ 1 本の v2v、243 フレーム）7 本: H3 の素材 3・LTX の素材 3（896×1152）・APEX（1344×768）。
  Latent anchor も参照素材も付けない。設定は E0 の要求のまま。
* 高速化を切った APEX の対照 1 本: Spark-H3・Sol-H3-VAE をオフ。重み・4 ステップ・seed・プロンプト・キャンバスは同じ。
* 読み込みの要求: LTX 2.5（``base_model`` "LTX25"、雛形のジョブと同じ "default" の 4 つ）と H3
  （``e0_load_request.json`` に ``base_model`` "MiniMaxH3" を足したもの）。

アップロードの ID は置き場所の文字列（``__IMG_TAKAO__``・``__SRC_H3_TAKAO__`` など）にしておき、``b_run.ps1`` が
走らせるときに埋める。seed+1 の作り直し用の要求（``*.reroll.json``）も同じ検査を通して置く。

検査: ``GenerateRequest`` / ``GenerateChainRequest`` / ``LoadPipelineRequest`` の ``model_validate`` と、系統の検査
（``services.engines.reject_unsupported`` + ``validate_for_family``、``reject_chain`` + ``validate_chain_for_family``）。
系統の検査が書き戻した値（既定値）は ``validation.json`` に記録する（送る本文は書き戻さない）。

出力: ``Docs/.../stage2/requests/``（要求の JSON・``manifest.json``・``validation.json``）。
"""

from __future__ import annotations

import copy
import glob
import hashlib
import json
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
if not (REPO / "api").is_dir():
    raise SystemExit(f"リポジトリのルートが見つかりません: {REPO}")
sys.path.insert(0, str(REPO))

from PIL import Image  # noqa: E402

from api.models import GenerateChainRequest, GenerateRequest  # noqa: E402
from api.pipeline import LoadPipelineRequest  # noqa: E402
from services import engines  # noqa: E402

OUT = HERE / "stage2" / "requests"
E0_DIR = REPO / "outputs" / "h3-latent-anchor-prod-2026-12-10"
UPLOADS = REPO / "uploads" / "H3-latent-anchor-spike"
MANIFESTS = REPO / "scripts" / "manifests"

#: 参照画像（§5.1）。ASCII の名前は b_run.ps1 がアップロード用に写すときの名前。
IMAGES = {
    "takao": "11-高雄軍服_(00002-5020647.png",
    "marine": "16-宝鍾マリン_00379-2097674512.png",
    "atago": "00-愛宕制服_00012-1531648481.png",
}
IMAGE_SIZE = (1344, 1728)
APEX = "APEX-live.mp4"
PAIRS = ("takao", "marine", "atago")

CANVAS = (896, 1152)
CANVAS_APEX = (1344, 768)
LTX_FRAMES = 241
H3_SINGLE_FRAMES = 362
CONT_FRAMES = 243
CONTEXT_FRAMES = 22
CONT_NEW_FRAMES = CONT_FRAMES - CONTEXT_FRAMES

#: seed（§5.2 の例のまま: 素材 202612141〜6、続き 202612151〜7）。作り直しは seed+1 で 1 回だけ。
SEEDS = {
    "single_h3_takao": 202612141, "single_h3_marine": 202612142, "single_h3_atago": 202612143,
    "single_ltx_takao": 202612144, "single_ltx_marine": 202612145, "single_ltx_atago": 202612146,
    "cont_h3_takao": 202612151, "cont_h3_marine": 202612152, "cont_h3_atago": 202612153,
    "cont_ltx_takao": 202612154, "cont_ltx_marine": 202612155, "cont_ltx_atago": 202612156,
    "cont_apex": 202612157, "cont_apex_noaccel": 202612157,
}
#: 1 本あたりの見込み（分、§5.6）の 3 倍を、待ちの打ち切りにする。
TIMEOUT_MIN = {"single_h3": 45, "single_ltx": 30, "cont": 30}

# --------------------------------------------------------------------------- #
# プロンプト（§5.2。「The video begins as shown in <Picture 1>」は入れない。色や照明の指示も入れない）
# --------------------------------------------------------------------------- #

PROMPT_H3_SINGLE = (
    "It is shot from a stationary camera. The girl in the picture stands in place and looks at the viewer. "
    "She is silent and quiet. At 00.03.000 she shifts her weight slightly while staying in the same spot. "
    "At 00.07.000 she moves one arm a little. At 00.11.000 she tilts her head slightly.\n\n"
    "overall_soundscape:\nOnly quiet room tone.\n\nnon_diegetic_music:N/A"
)
PROMPT_LTX_SINGLE = (
    "A girl stands in place and looks at the camera. The camera is static. "
    "She shifts her weight slightly, moves one arm a little and tilts her head."
)
PROMPT_CONT_GIRL = (
    "The video continues from the previous shot without a cut. It is shot from a stationary camera. "
    "The girl keeps standing in the same place and looks at the viewer. She is silent and quiet. "
    "At 00.04.000 she tilts her head slightly. At 00.07.000 she moves one arm a little.\n\n"
    "overall_soundscape:\nOnly quiet room tone.\n\nnon_diegetic_music:N/A"
)
#: APEX（§11.1 のオーナーの説明から: Apex Legends のロビーの待機画面。待機中のキャラクター〔白い特殊スキンの
#: ミラージュ〕が画面の左へ歩き去る）。§5.2 の形: 静止したカメラ、時刻つきの動き、色や照明の語なし、begins なし。
#: 「white」は計画 §11.3 の裁定（E1）で入れる: 場面の衣装の説明で、色調や照明の指示ではない（オーナー自身の説明）。
PROMPT_CONT_APEX = (
    "The video continues from the previous shot without a cut. It is shot from a stationary camera. "
    "It shows the lobby waiting screen of the video game Apex Legends. The waiting character, Mirage in a "
    "white special skin, stands in the lobby. At 00.02.000 Mirage turns toward the left side of the screen. "
    "At 00.04.000 he walks off to the left and leaves the screen. At 00.07.000 the lobby screen remains "
    "with no character in it.\n\n"
    "overall_soundscape:\nOnly quiet room tone.\n\nnon_diegetic_music:N/A"
)
#: 色・照明の語の簡単な検査（完全一致の語と、先頭が一致する語）
COLOUR_EXACT = ("white", "black", "red", "blue", "green", "yellow", "orange", "purple", "pink", "gold", "golden",
                "silver", "dark", "warm", "cool", "vivid", "pastel", "neon", "lit", "sunset", "sunlight", "dim")
COLOUR_PREFIX = ("colour", "color", "bright", "light", "saturat", "glow", "shadow", "hue", "tint", "tone")
#: 検査で許す語（計画 §11.3 の E1: APEX の「white special skin」は衣装の説明）
ALLOWED_WORDS = {"cont_apex": ("white",)}


def sha(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def sha_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def colour_words(text: str) -> list[str]:
    import re  # noqa: PLC0415

    # 「room tone」（音の欄の決まり文句、§5.2 の下書きのまま）は色の語ではないので外す
    words = re.findall(r"[a-z]+", text.lower().replace("room tone", "room"))
    return sorted({w for w in words if w in COLOUR_EXACT or w.startswith(COLOUR_PREFIX)})


def latest_ltx25_meta() -> tuple[Path, dict]:
    best = None
    for p in glob.glob(str(REPO / "outputs" / "*" / "metadata.json")):
        try:
            m = json.loads(Path(p).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if (m.get("models") or {}).get("base_model") != "LTX25" or m.get("status") != "completed":
            continue
        if best is None or str(m.get("created_at")) > str(best[1].get("created_at")):
            best = (Path(p), m)
    if best is None:
        raise SystemExit("LTX 2.5 のジョブの metadata.json が outputs/ に見つかりません")
    return best


# --------------------------------------------------------------------------- #
# 組み立て
# --------------------------------------------------------------------------- #

def build_ltx_single(tpl: dict, pair: str, seed: int) -> dict:
    rq = copy.deepcopy(tpl)
    rq.update(prompt=PROMPT_LTX_SINGLE, width=CANVAS[0], height=CANVAS[1], num_frames=LTX_FRAMES, frame_rate=24.0,
              seed=seed, crop_output=None, dynamic_prompts_enabled=False,
              conditioning_images=[{"image_id": f"__IMG_{pair.upper()}__", "frame_idx": 0, "strength": None,
                                    "crf": None}])
    return rq


def build_h3_single(e0: dict, pair: str, seed: int) -> dict:
    fields = GenerateRequest.model_fields
    rq = {k: copy.deepcopy(v) for k, v in e0.items() if k in fields}
    rq.update(prompt=PROMPT_H3_SINGLE, width=CANVAS[0], height=CANVAS[1], num_frames=H3_SINGLE_FRAMES, seed=seed,
              crop_output=None, dynamic_prompts_enabled=False, references=[], loras=[], source_audio=None,
              conditioning_images=[{"image_id": f"__IMG_{pair.upper()}__", "frame_idx": 0, "strength": None,
                                    "crf": None}])
    return {k: rq[k] for k in [*[k for k in e0 if k in rq], *[k for k in rq if k not in e0]]}


def build_cont(e0: dict, src_placeholder: str, canvas: tuple[int, int], prompt: str, seed: int) -> dict:
    rq = copy.deepcopy(e0)
    rq.update(prompt=prompt, width=canvas[0], height=canvas[1], seed=seed, dynamic_prompts_enabled=False,
              clips=[{"prompt": None, "num_frames": CONT_FRAMES, "conditioning_images": [], "references": [],
                      "source_audio": None}],
              source_video={"video_id": src_placeholder, "context_frames": CONTEXT_FRAMES},
              source_audio=None, retake=None, end_source=None, loras=[])
    rq.pop("latent_anchor", None)
    return rq


def reroll(rq: dict) -> dict:
    out = copy.deepcopy(rq)
    out["seed"] = int(rq["seed"]) + 1
    return out


# --------------------------------------------------------------------------- #
# 検査
# --------------------------------------------------------------------------- #

def _err(exc: BaseException) -> str:
    detail = getattr(exc, "detail", None)
    return f"{type(exc).__name__}: {detail if detail is not None else exc}"


def _diff(sent: dict, dumped: dict, prefix: str = "") -> dict:
    out = {}
    for k, v in dumped.items():
        s = sent.get(k, "<absent>") if isinstance(sent, dict) else "<absent>"
        if isinstance(v, dict) and isinstance(s, dict):
            out.update(_diff(s, v, f"{prefix}{k}."))
        elif isinstance(v, list) and isinstance(s, list) and len(v) == len(s) and all(isinstance(x, dict) for x in v):
            for i, (a, b) in enumerate(zip(s, v)):
                out.update(_diff(a, b, f"{prefix}{k}[{i}]."))
        elif s != v:
            out[f"{prefix}{k}"] = {"sent": s, "after_validation": v}
    return out


def validate(kind: str, family: str, body: dict) -> dict:
    rec: dict = {"family": family, "endpoint": "/generate" if kind == "single" else "/generate/chain"}
    model_cls = GenerateRequest if kind == "single" else GenerateChainRequest
    unknown = sorted(set(body) - set(model_cls.model_fields))
    rec["unknown_keys"] = unknown
    try:
        m = model_cls.model_validate(copy.deepcopy(body))
        rec["schema_ok"] = True
    except Exception as exc:  # noqa: BLE001
        rec.update(schema_ok=False, error=_err(exc))
        return rec
    try:
        if kind == "single":
            engines.reject_unsupported(family, m)
            engines.validate_for_family(family, m)
        else:
            engines.reject_chain(family, m)
            engines.validate_chain_for_family(family, m)
        rec["family_ok"] = True
    except Exception as exc:  # noqa: BLE001
        rec.update(family_ok=False, error=_err(exc))
        return rec
    dumped = m.model_dump(mode="json")
    rec["written_back"] = _diff(body, dumped)
    if kind == "chain":
        composed = m.clip_prompt(0)
        rec["worker_prompt_clip0_sha256"] = sha(composed)
        rec["worker_prompt_clip0_equals_prompt"] = composed == body["prompt"].strip()
    rec["ok"] = not unknown
    return rec


def write(path: Path, obj: dict) -> str:
    body = json.dumps(obj, ensure_ascii=False, indent=1).encode("utf-8")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(body)
    return hashlib.sha256(body).hexdigest()


def main() -> int:
    problems: list[str] = []
    e0 = json.loads((E0_DIR / "e0_request.json").read_text(encoding="utf-8"))
    e0_load = json.loads((E0_DIR / "e0_load_request.json").read_text(encoding="utf-8"))
    ltx_meta_path, ltx_meta = latest_ltx25_meta()
    ltx_tpl = ltx_meta["request"]

    # 参照画像と APEX の確かめ（読むだけ）
    images = {}
    for pair, name in IMAGES.items():
        p = UPLOADS / name
        if not p.is_file():
            problems.append(f"参照画像がありません: {p}")
            continue
        with Image.open(p) as im:
            size = im.size
        if size != IMAGE_SIZE:
            problems.append(f"{name}: 寸法 {size}（{IMAGE_SIZE} のはず）")
        images[pair] = {"placeholder": f"__IMG_{pair.upper()}__", "file": str(p.relative_to(REPO)).replace("\\", "/"),
                        "ascii_name": f"{pair}.png", "size": list(size), "sha256": sha_file(p)}
    apex = UPLOADS / APEX
    if not apex.is_file():
        problems.append(f"APEX がありません: {apex}")

    jobs: list[dict] = []
    bodies: dict[str, tuple[str, str, dict]] = {}

    def add(name, phase, group, req_kind, family, body, **extra):
        bodies[name] = (req_kind, family, body)
        jobs.append({"name": name, "phase": phase, "group": group, "endpoint": "/generate" if req_kind == "single"
                     else "/generate/chain", "request": f"{name}.json", "reroll": f"{name}.reroll.json",
                     "seed": body["seed"], "reroll_seed": body["seed"] + 1, **extra})

    # 素材: LTX が先（§8.3 の 4、v2 の監督の修正）
    for pair in PAIRS:
        add(f"single_ltx_{pair}", "singles", "ltx25", "single", "ltx25",
            build_ltx_single(ltx_tpl, pair, SEEDS[f"single_ltx_{pair}"]),
            kind="ltx", canvas=list(CANVAS), expect_frames=LTX_FRAMES, placeholders=[f"__IMG_{pair.upper()}__"],
            timeout_min=TIMEOUT_MIN["single_ltx"])
    for pair in PAIRS:
        add(f"single_h3_{pair}", "singles", "h3", "single", "h3",
            build_h3_single(e0, pair, SEEDS[f"single_h3_{pair}"]),
            kind="h3", canvas=list(CANVAS), expect_frames=H3_SINGLE_FRAMES, placeholders=[f"__IMG_{pair.upper()}__"],
            timeout_min=TIMEOUT_MIN["single_h3"])
    # 続き
    videos = {}
    for src in ("h3", "ltx"):
        for pair in PAIRS:
            ph = f"__SRC_{src.upper()}_{pair.upper()}__"
            videos[ph] = {"from_job": f"single_{src}_{pair}"}
            add(f"cont_{src}_{pair}", "continue", "h3", "chain", "h3",
                build_cont(e0, ph, CANVAS, PROMPT_CONT_GIRL, SEEDS[f"cont_{src}_{pair}"]),
                kind=src, canvas=list(CANVAS), expect_frames=CONT_NEW_FRAMES, placeholders=[ph],
                material_job=f"single_{src}_{pair}", timeout_min=TIMEOUT_MIN["cont"])
    videos["__SRC_APEX__"] = {"file": f"uploads/H3-latent-anchor-spike/{APEX}"}
    apex_body = build_cont(e0, "__SRC_APEX__", CANVAS_APEX, PROMPT_CONT_APEX, SEEDS["cont_apex"])
    add("cont_apex", "continue", "h3", "chain", "h3", apex_body, kind="apex", canvas=list(CANVAS_APEX),
        expect_frames=CONT_NEW_FRAMES, placeholders=["__SRC_APEX__"],
        material_file=f"uploads/H3-latent-anchor-spike/{APEX}", timeout_min=TIMEOUT_MIN["cont"])
    noaccel = copy.deepcopy(apex_body)
    noaccel.update(spark_h3=False, sol_vae=False)
    add("cont_apex_noaccel", "continue", "h3", "chain", "h3", noaccel, kind="apex_noaccel", canvas=list(CANVAS_APEX),
        expect_frames=CONT_NEW_FRAMES, placeholders=["__SRC_APEX__"],
        material_file=f"uploads/H3-latent-anchor-spike/{APEX}", timeout_min=TIMEOUT_MIN["cont"])

    # 検査と書き出し
    validation: dict = {"requests": {}}
    for j in jobs:
        kind, family, body = bodies[j["name"]]
        for which, b in (("request", body), ("reroll", reroll(body))):
            v = validate(kind, family, b)
            v["sha256"] = write(OUT / j[which], b)
            v["seed"] = b["seed"]
            validation["requests"][j[which]] = v
            if not (v.get("schema_ok") and v.get("family_ok") and v.get("ok", False)):
                problems.append(f"{j[which]}: {v.get('error') or v.get('unknown_keys')}")

    # 読み込みの要求
    ltx_cats = list(json.loads((MANIFESTS / "20-ltx25.json").read_text(encoding="utf-8-sig"))["categories"])
    h3_cats = list(json.loads((MANIFESTS / "40-minimaxh3.json").read_text(encoding="utf-8-sig"))["categories"])
    load_ltx = {"base_model": "LTX25", "models": {c: ((ltx_meta.get("models") or {}).get("selection") or {})
                                                  .get(c, {}).get("name", "default") for c in ltx_cats}}
    load_h3 = {"base_model": "MiniMaxH3", "models": dict(e0_load["models"])}
    for name, body, cats in (("load_ltx25.json", load_ltx, ltx_cats), ("load_h3.json", load_h3, h3_cats)):
        rec = {"categories_known": sorted(set(body["models"]) - set(cats)) == []}
        try:
            LoadPipelineRequest.model_validate(body)
            rec["schema_ok"] = True
        except Exception as exc:  # noqa: BLE001
            rec.update(schema_ok=False, error=_err(exc))
        rec["sha256"] = write(OUT / name, body)
        validation["requests"][name] = rec
        if not (rec["schema_ok"] and rec["categories_known"]):
            problems.append(f"{name}: {rec}")
    tf = REPO / "models" / "MiniMaxH3" / "Weights" / f"{e0_load['models']['transformer']}.safetensors"
    validation["h3_transformer_file"] = {"path": str(tf.relative_to(REPO)), "exists": tf.is_file()}
    if not tf.is_file():
        problems.append(f"H3 の重みのファイルがありません: {tf}")

    prompts = {"h3_single": PROMPT_H3_SINGLE, "ltx_single": PROMPT_LTX_SINGLE, "cont_girl": PROMPT_CONT_GIRL,
               "cont_apex": PROMPT_CONT_APEX}
    validation["prompt_checks"] = {k: {"sha256": sha(v), "begins_as_shown": "begins as shown" in v.lower(),
                                       "colour_or_light_words": colour_words(v),
                                       "allowed_words": sorted(ALLOWED_WORDS.get(k, ()))} for k, v in prompts.items()}
    for k, c in validation["prompt_checks"].items():
        if c["begins_as_shown"] or set(c["colour_or_light_words"]) - set(c["allowed_words"]):
            problems.append(f"プロンプト {k}: {c}")
    manifest = {
        "experiment": "h3-latent-anchor-v2v-2026-12-14", "built": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "templates": {"ltx25": {"metadata": str(ltx_meta_path.relative_to(REPO)).replace("\\", "/"),
                                "job_id": ltx_meta.get("job_id")},
                      "h3": "outputs/h3-latent-anchor-prod-2026-12-10/e0_request.json",
                      "h3_load": "outputs/h3-latent-anchor-prod-2026-12-10/e0_load_request.json"},
        "load": {"ltx25": "load_ltx25.json", "h3": "load_h3.json"},
        "uploads": {"images": images, "videos": videos},
        "prompts": prompts,
        "jobs": jobs,
    }
    write(OUT / "manifest.json", manifest)
    validation["problems"] = problems
    validation["built"] = manifest["built"]
    write(OUT / "validation.json", validation)
    for j in jobs:
        v = validation["requests"][j["request"]]
        print(f"{j['name']:22s} {j['endpoint']:16s} seed={j['seed']} canvas={j['canvas']} "
              f"frames={'%d' % j['expect_frames']} ok={v.get('schema_ok') and v.get('family_ok') and v.get('ok')} "
              f"written_back={sorted(v.get('written_back', {}))}")
    print(f"problems: {problems or 'none'}")
    return 0 if not problems else 1


if __name__ == "__main__":
    sys.exit(main())
