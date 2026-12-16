# -*- coding: utf-8 -*-
"""台帳 1-291（2026-12-16）MiniMax H3 の BF16 のブロックを含む重みの快適上限 -- 結果の突き合わせ台本。

11-13 の check_results_quant.py を今回向けに書き直したもの（計画 plan_1-291.md §8.1）。
runs/<label>/{run.json, metadata.json, point.json, request.json, job.json, wddm.csv} と、
作業場所の load_*.txt・plans/ だけを読む（GPU・サーバーには触れない）。比べるための 11-13 の値は
写し元 outputs/comfort-calib-h3-quant-2026-11-13/runs/<label>/run.json から読む（読むだけ）。

出すもの:
  analysis/results.json      点ごとの値・検査・結論（機械可読）
  analysis/results_table.md  点ごとの表と検査の一覧
  RESULTS.md                 結論（上の 2 つの値だけから組み立てる。手で数を打たない）

判定は run.json の verdict を写さず、ここで v3'' を独立に組み直して run.json と突き合わせる:
  OOM  = job の error が "GPU_OOM:" で始まる
  退避 = denoise／decode の窓の共有メモリの中央値（wddm.csv から再計算）が同じ腕の基準点より
         +300MB を超える（calib.py analyse_h3 と同じ ">"）
  降格 = 完走して block_swap_prefetch_used が "on" でない

  set PYTHONUTF8=1 & ..\\..\\.venv\\Scripts\\python.exe check_results_bf16.py
"""
import glob
import io
import json
import os
import re
import statistics
import sys
from datetime import datetime

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
OUT = os.path.join(HERE, "analysis")
PREV = os.path.join(REPO, "outputs", "comfort-calib-h3-quant-2026-11-13")   # 11-13（読むだけ）
MiB = 2 ** 20
sys.path.insert(0, HERE)
import calib  # noqa: E402  （行数の計算だけに使う。サーバーには触れない）

# ---------------------------------------------------------------- 固定値（計画から）
S3 = "Sulphur-3_Ref2VA-hybrid_mid_int8_convrot_keepB0-1-49"
E10 = "10Eros_Max_h3_8stepTURBO_beta7_int8HQ"
TURBO = "minimax_h3_fl2v_turbo_4step_v1.2_768p_comfyui_bf16"
WEIGHT_OF = {"default": "int8", S3: "s3", E10: "e10"}
# 計画 §6・§2: 読み込みの期待（LOAD_OK の形式ごとの層の数・量子化の型の数・ファイルの大きさ）
EXPECT_LOAD = {
    "int8": ({"int8_tensorwise": 200}, 1, 20970379616),
    "s3": ({"int8_tensorwise": 235}, 2, 22104811854),
    "e10": ({"int8_tensorwise": 180}, 1, 22893150024),
}
# 計画 §1・§5 仮説 9: 受け皿の 1 枠の大きさ（MB）
EXPECT_RING = {"int8": 371.1, "bf16": 738.3, "turbo": 774.2}
# 打った点（計画 §6 と、監督の返信で決まった木の点）。(ラベル, 重み, W, H, F, K, Turbo, 役割, 基準点)
PLAN = [
    ("warm__default", "default", 640, 384, 56, 1, False, "煙", None),
    ("b1080_int8", "default", 1920, 1088, 56, 1, False, "基準点", None),
    ("s1080_362_int8", "default", 1920, 1088, 362, 1, False, "対照", "b1080_int8"),
    ("warm__" + S3, S3, 640, 384, 56, 1, False, "煙", None),
    ("b1080_s3", S3, 1920, 1088, 56, 1, False, "基準点", None),
    ("s1080_243_s3", S3, 1920, 1088, 243, 1, False, "点", "b1080_s3"),
    ("s1080_260_s3", S3, 1920, 1088, 260, 1, False, "点", "b1080_s3"),
    ("s1080_277_s3", S3, 1920, 1088, 277, 1, False, "点", "b1080_s3"),
    ("s1080_260_s3_r2", S3, 1920, 1088, 260, 1, False, "点", "b1080_s3"),
    ("s1080_277_k0_s3", S3, 1920, 1088, 277, 0, False, "点", "b1080_s3"),
    ("s1080_277_k0_s3_r2", S3, 1920, 1088, 277, 0, False, "点", "b1080_s3"),
    ("b1440_s3", S3, 2560, 1472, 56, 1, False, "基準点", None),
    ("s1440_124_s3", S3, 2560, 1472, 124, 1, False, "点", "b1440_s3"),
    ("s1440_141_s3", S3, 2560, 1472, 141, 1, False, "点", "b1440_s3"),
    ("s1440_158_s3", S3, 2560, 1472, 158, 1, False, "点", "b1440_s3"),
    ("s1440_141_s3_r2", S3, 2560, 1472, 141, 1, False, "点", "b1440_s3"),
    ("b720_s3", S3, 1280, 768, 56, 1, False, "基準点", None),
    ("s720_481_s3", S3, 1280, 768, 481, 1, False, "点", "b720_s3"),
    ("t1080_260_s3", S3, 1920, 1088, 260, 1, True, "Turbo", "b1080_s3"),
    ("warm__" + E10, E10, 640, 384, 56, 1, False, "煙", None),
    ("b1080_e10", E10, 1920, 1088, 56, 1, False, "基準点", None),
    ("s1080_260_e10", E10, 1920, 1088, 260, 1, False, "点", "b1080_e10"),
    ("s1080_277_e10", E10, 1920, 1088, 277, 1, False, "点", "b1080_e10"),
    ("s1080_260_e10_r2", E10, 1920, 1088, 260, 1, False, "点", "b1080_e10"),
    ("b1440_e10", E10, 2560, 1472, 56, 1, False, "基準点", None),
    ("s1440_141_e10", E10, 2560, 1472, 141, 1, False, "点", "b1440_e10"),
    ("s1440_158_e10", E10, 2560, 1472, 158, 1, False, "点", "b1440_e10"),
    ("s1440_141_e10_r2", E10, 2560, 1472, 141, 1, False, "点", "b1440_e10"),
]
# 計画 §6 に書かれた S（較正のプロンプト 30 行込み）。木で足した点（277・158）は計画の表に無い
PLAN_S = {(640, 384, 56, 1): 4784, (1920, 1088, 56, 1): 38984, (1920, 1088, 243, 1): 151808,
          (1920, 1088, 260, 1): 162064, (1920, 1088, 362, 1): 223604, (2560, 1472, 56, 1): 70144,
          (2560, 1472, 124, 1): 143972, (2560, 1472, 141, 1): 162428, (1280, 768, 56, 1): 18464,
          (1280, 768, 481, 1): 139882, (1920, 1088, 277, 0): 168234}
# 計画 §5 仮説 1 の int8 の割り当ての山（記録簿 §212.3・11-04 の記録）。今回の int8 の点・11-13 の run で照合する
INT8_ALLOC = {"smoke": 3816, (1920, 1088): 4340, (2560, 1472): 5709, (1280, 768): 3932}
# 計画 §5 の予約の山の見込みの 4 項（11-04 の int8 の当てはめ＋受け皿の増分＋1 行あたりの上乗せ＋断片化の余裕）
FIT_INTERCEPT_MIB, FIT_PER_ROW_B, FIT_PER_TEXT_B = 2252.0, 51102, 10287
ARENA_INC_MIB, PER_ROW_EXTRA_B, FRAG_MIB = 2204.0, 5376, 900.0
# 11-13 の check_results_quant.py の INT8_REF（11-04 の int8 の 1280×768×481 の予約の山。照合の参考）
INT8_720_481_RES = 11352
CAP_BAND = (13999, 14025)
PLATEAU_MB = 300.0
JUDGED = ("denoise", "decode")
OOM_PREFIX = "GPU_OOM:"
LINE_PROVISIONAL = 160472   # 記述子 scripts/manifests/40-minimaxh3.json の "bf16_blocks"（計画 §0。変えない）
SWITCH_KEYS_FORBIDDEN = ("pi_h3", "sol_vae", "spark_h3", "keep_reference_latents",
                         "keep_text_conditioning", "te_combined_read", "keep_resident", "vram16_mode")
BODY_KEYS_K1 = sorted(["prompt", "width", "height", "num_frames", "frame_rate", "seed", "attention_backend",
                       "block_swap_prefetch", "num_inference_steps", "loras", "references", "conditioning_images"])
REC_RE = re.compile(r"^warm__(?P<tr>.+)_rec\d{10}$")


# ---------------------------------------------------------------- 読み出し
def jload(path):
    if not os.path.exists(path):
        return None
    return json.load(io.open(path, encoding="utf-8"))


def get(d, path):
    for k in path.split("."):
        if not isinstance(d, dict):
            return None
        d = d.get(k)
    return d


CACHE = {}


def files(label, root=HERE):
    key = (root, label)
    if key not in CACHE:
        d = os.path.join(root, "runs", label)
        CACHE[key] = {n: jload(os.path.join(d, n + ".json")) for n in ("run", "metadata", "point", "request", "job")}
    return CACHE[key]


def ts(text):
    return datetime.strptime(text, "%Y-%m-%d %H:%M:%S.%f").timestamp()


def wddm(label):
    rows = []
    p = os.path.join(HERE, "runs", label, "wddm.csv")
    if not os.path.exists(p):
        return rows
    for line in io.open(p, encoding="ascii", errors="replace"):
        parts = line.strip().split(",")
        if len(parts) < 4 or parts[0] == "timestamp":
            continue
        try:
            rows.append((ts(parts[0]), float(parts[2])))
        except ValueError:
            pass
    return rows


def window_median(label, name):
    """共有メモリの中央値を wddm.csv から組み直す（窓の端は run.json の v3dprime.windows）。"""
    w = get(files(label)["run"], "v3dprime.windows." + name) or {}
    if not w.get("start_iso") or not w.get("end_iso"):
        return None, 0
    t0, t1 = ts(w["start_iso"]), ts(w["end_iso"])
    v = [s for t, s in wddm(label) if t0 <= t <= t1]
    return (round(statistics.median(v), 1) if v else None), len(v)


# ---------------------------------------------------------------- OOM の文と場所
UNIT = r"([\d.]+) (GiB|MiB)"
OOMRE = re.compile(r"Tried to allocate %s\. GPU \d+ has a total capacity of %s of which %s is free\. %s allowed; "
                   r"Of the allocated memory %s is allocated by PyTorch, and %s is reserved" % ((UNIT,) * 6))


def mib(v, u):
    return round(float(v) * 1024.0, 1) if u == "GiB" else float(v)


def oom_numbers(error):
    m = OOMRE.search(error or "")
    if not m:
        return None
    g = m.groups()
    names = ("要求", "総量", "free", "許可", "割り当て", "予約済みの空き")
    return {"表記": {n: "%s %s" % (g[2 * i], g[2 * i + 1]) for i, n in enumerate(names) if n != "総量"},
            "MiB": {n: mib(g[2 * i], g[2 * i + 1]) for i, n in enumerate(names)}}


SAGE_SRC = None


def sage_lines():
    global SAGE_SRC
    if SAGE_SRC is None:
        SAGE_SRC = set()
        for f in glob.glob(os.path.join(REPO, ".venv-engine-h3", "Lib", "site-packages", "sageattention", "**", "*.py"),
                           recursive=True):
            for l in io.open(f, encoding="utf-8", errors="replace"):
                if l.strip():
                    SAGE_SRC.add(l.strip())
    return SAGE_SRC


def oom_place(error):
    """traceback の最後のコードの行から場所を分類（traceback の途中は切られていて、行の頭が欠けることがある）。"""
    head = (error or "").split("torch.OutOfMemoryError")[0]
    lines = [l for l in head.splitlines() if l.strip() and not set(l.strip()) <= set("^~")]
    code = lines[-1].strip() if lines else ""
    if code.startswith("o = torch.empty"):
        return "注意の出力 o の確保（block_forward）", code, None
    hits = [l for l in sage_lines() if len(code) >= 20 and code in l]
    if hits:
        return "SageAttention の中", code, hits[0]
    return "その他", code, None


# ---------------------------------------------------------------- 1 点
def point_row(spec):
    L, tr, W, H, F, K, turbo, role, base = spec
    fs = files(L)
    r, meta, pt, rq, job = fs["run"], fs["metadata"] or {}, fs["point"] or {}, fs["request"] or {}, fs["job"] or {}
    checks = []

    def chk(name, ok, detail=""):
        checks.append({"検査": name, "合否": bool(ok), "詳細": detail})

    if r is None:
        chk("run.json がある", False)
        return {"label": L, "検査": checks}
    g = r["geometry"]
    body = rq.get("body") or {}
    weight = WEIGHT_OF[tr]
    completed = r.get("status") == "completed"
    err = r.get("error") or job.get("error") or ""
    # --- 形・要求
    kf = len(get(g, "keyframes.frame_idx") or [])
    chk("計画の形（重み・幅・高さ・フレーム数・K・Turbo）", (pt.get("transformer"), g["width"], g["height"], g["num_frames"], kf,
        bool(g.get("loras"))) == (tr, W, H, F, K, turbo), "%s %dx%dx%d K=%d loras=%s" % (pt.get("transformer"), g["width"],
        g["height"], g["num_frames"], kf, g.get("loras")))
    want_keys = BODY_KEYS_K1 if K else [k for k in BODY_KEYS_K1 if k != "conditioning_images"]
    chk("要求の鍵（K=1 は 12 個・K=0 は 11 個）", sorted(body) == want_keys, "%d 個" % len(body))
    chk("要求に既定 off のスイッチ・keep_resident・vram16_mode を送っていない",
        not any(k in body for k in SWITCH_KEYS_FORBIDDEN))
    chk("要求の中身（attention sage・先読み on・4 ステップ・seed 12345・fps 24・形）",
        (body.get("attention_backend"), body.get("block_swap_prefetch"), body.get("num_inference_steps"), body.get("seed"),
         body.get("frame_rate"), body.get("width"), body.get("height"), body.get("num_frames"))
        == ("sage", True, 4, 12345, 24.0, W, H, F))
    want_loras = [{"name": TURBO, "strength": 1.0}] if turbo else []
    chk("要求の LoRA（Turbo の点だけ強さ 1.0）", body.get("loras") == want_loras, json.dumps(body.get("loras")))
    # --- S
    S_pred = get(r, "predict.S_estimate")
    S_act, S_src = get(r, "h3.axes.S"), get(r, "h3.axes.S_source")
    if completed:
        S_meta = get(meta, "h3.phases.denoise.sequence.total")
        chk("S の実測（metadata）が予測と同じ", S_meta == S_pred and S_src == "metadata", "%s / %s" % (S_meta, S_pred))
    else:
        chk("S（ワーカーのログから組み立て）が予測と同じ", S_act == S_pred and S_src == "worker_log", "%s / %s（%s）" % (S_act, S_pred, S_src))
    if (W, H, F, K) in PLAN_S:
        chk("予測の S が計画 §6 の値と同じ", S_pred == PLAN_S[(W, H, F, K)], "%s / %s" % (S_pred, PLAN_S[(W, H, F, K)]))
    # --- 読み込み
    lo = get(r, "worker_conditions.load.load_ok_dit") or {}
    by_fmt, n_specs, size = EXPECT_LOAD[weight]
    path_line = get(r, "worker_conditions.load.transformer_path_line") or ""
    file_ok = ("(%d bytes)" % size) in path_line and (tr == "default" or (tr + ".safetensors") in path_line)
    chk("読み込み（LOAD_OK の層の数・形式・量子化の型の数・ファイルと大きさ）",
        lo.get("quant_layers_by_format") == by_fmt and len(lo.get("quant_specs") or []) == n_specs
        and lo.get("fp8_mode") is None and file_ok, "%s %s" % (json.dumps(lo.get("quant_layers_by_format")), lo.get("quant_specs")))
    ring = get(r, "worker_conditions.arenas_ring") or {}
    want_ring = EXPECT_RING["int8"] if weight == "int8" else (EXPECT_RING["turbo"] if turbo else EXPECT_RING["bf16"])
    chk("受け皿の行（6 枠・1 枠の大きさ）", ring.get("slots") == 6 and ring.get("slot_mb") == want_ring,
        "%s x %s MB" % (ring.get("slots"), ring.get("slot_mb")))
    gl = get(r, "worker_conditions.generate_line") or ""
    chk("ワーカーの generate: 行（pi_h3=・sol_vae=・spark_h3= なし、keep_*・te_combined_read は False）",
        not any((k + "=") in gl for k in ("pi_h3", "sol_vae", "spark_h3"))
        and all(("%s=False" % k) in gl for k in ("keep_reference_latents", "keep_text_conditioning", "te_combined_read")))
    if turbo:
        chk("ワーカーの generate: 行の LoRA が Turbo・強さ 1.0", ("('%s.safetensors', 1.0)" % TURBO) in gl)
    # --- 使われた条件（完了の点だけ。OOM の点は metadata が無い）
    if completed:
        chk("used_check_h3（使われた条件が要求と一致）", get(r, "used_matches_request.ok") is True,
            json.dumps(get(r, "used_matches_request.mismatches"), ensure_ascii=False))
        chk("metadata の重みの名前が計画と同じ", get(meta, "models.selection.transformer.name") == tr)
        chk("metadata に pi_h3_used・sol_vae_used・spark_h3_used が無い",
            not any(k in json.dumps(meta) for k in ('"pi_h3_used"', '"sol_vae_used"', '"spark_h3_used"')))
    # --- 窓（再計算）と判定 v3''
    wins = {}
    for n in JUDGED:
        med, n_s = window_median(L, n)
        wins[n] = {"中央値_MB": med, "標本": n_s, "run_json": get(r, "v3dprime.windows.%s.shared_median_mb" % n)}
        if med is not None:
            chk("窓 %s の中央値の再計算が run.json と同じ" % n, abs(med - (wins[n]["run_json"] or 0)) < 0.05,
                "%s / %s" % (med, wins[n]["run_json"]))
    oom = err.startswith(OOM_PREFIX)
    reasons = []
    if role in ("煙",):
        verdict = "煙"
    elif role == "基準点":
        verdict = "基準点"
        chk("基準点の窓の標本が 10 以上", all(wins[n]["標本"] >= 10 for n in JUDGED),
            "/".join(str(wins[n]["標本"]) for n in JUDGED))
    elif not completed:
        verdict = "OOM" if oom else (r.get("status") or "不明")
    else:
        for n in JUDGED:
            bmed, bn = window_median(base, n)
            wins[n]["基準点_MB"], wins[n]["基準点の標本"] = bmed, bn
            if wins[n]["中央値_MB"] is not None and bmed is not None:
                wins[n]["差_MB"] = round(wins[n]["中央値_MB"] - bmed, 1)
                if wins[n]["中央値_MB"] > bmed + PLATEAU_MB:
                    reasons.append("退避:%s" % n)
        if meta.get("block_swap_prefetch_used") != "on":
            reasons.append("降格")
        decidable = all(wins[n]["中央値_MB"] is not None and wins[n]["標本"] >= 10 for n in JUDGED)
        verdict = "・".join(reasons) if reasons else ("快適" if decidable else "判定不能")
    if not completed and role not in ("煙", "基準点"):
        for n in JUDGED:
            bmed, _ = window_median(base, n)
            if wins[n]["中央値_MB"] is not None and bmed is not None:
                wins[n]["基準点_MB"], wins[n]["差_MB"] = bmed, round(wins[n]["中央値_MB"] - bmed, 1)
    rj = r.get("verdict_v3dprime")
    want_rj = {"煙": "smoke", "基準点": "baseline", "快適": "comfortable", "OOM": "oom"}.get(verdict, verdict)
    chk("判定 v3'' の組み直しが run.json と同じ", rj == want_rj, "%s / %s" % (verdict, rj))
    if role in ("点", "Turbo", "対照") and base:
        chk("点と基準点の重みが同じ", (files(base)["point"] or {}).get("transformer") == tr)
    # --- 山
    cap = get(r, "h3.vram16.cap_mib")
    if completed:
        chk("上限が帯 %d〜%d の中" % CAP_BAND, cap is not None and CAP_BAND[0] <= cap <= CAP_BAND[1], str(cap))
        chk("run.json の山が metadata と同じ",
            (get(r, "h3.phase_peak_vram_reserved_mb.denoise"), get(r, "h3.phase_peak_vram_mb.denoise"))
            == (get(meta, "h3.phases.denoise.peak_vram_reserved_mb"), get(meta, "h3.phases.denoise.peak_vram_mb")))
    # --- OOM
    oomd = None
    if oom:
        place, code, src = oom_place(err)
        loc = get(r, "v3dprime.oom_location") or {}
        done = get(r, "h3_spans.denoise.last_done")
        oomd = {"場所": place, "行": code, "sage のソースの行": src, "段": loc.get("stage"),
                "線に数える": loc.get("counts_for_line"), "落ちたステップ": (done or 0) + 1, "数": oom_numbers(err)}
        chk("OOM の段が denoise（線に数える）", loc.get("stage") == "denoise" and loc.get("counts_for_line") is True)
        chk("OOM の文が VRAM 16GB mode のもの", calib.H3_VRAM16_OOM_NEEDLE in err)
        chk("OOM の文の数が読める", oomd["数"] is not None)
    res = get(r, "h3.phase_peak_vram_reserved_mb") or {}
    al = get(r, "h3.phase_peak_vram_mb") or {}
    vr = get(r, "h3.vram16") or {}
    return {
        "label": L, "重み": weight, "役割": role, "基準点": base, "W": W, "H": H, "F": F, "K": K, "Turbo": turbo,
        "S": S_pred, "S_実測": S_act, "S_出所": S_src, "status": r.get("status"), "判定": verdict, "判定_run_json": rj,
        "理由": reasons, "窓": wins, "上限": cap,
        "予約_denoise": res.get("denoise"), "予約_decode": res.get("decode"),
        "割当_denoise": al.get("denoise"), "割当_decode": al.get("decode"),
        "余裕": (cap - res["denoise"]) if (cap and res.get("denoise")) else None,
        "retries": vr.get("num_alloc_retries"), "inactive_split": vr.get("inactive_split_peak_mib"),
        "秒_ステップ_log": get(r, "h3.sec_per_step_log"), "所要秒": get(r, "wall.seconds"),
        "開始": (get(r, "wall.start_iso") or "")[11:19], "終了": (get(r, "wall.end_iso") or "")[11:19],
        "受け皿": ring, "CPU_masters": (re.search(r"(\d+) MB of CPU masters", " ".join(get(r, "worker_conditions.prefetch_ready_lines") or [])) or [None, None])[1],
        "OOM": oomd, "検査": checks,
    }


# ---------------------------------------------------------------- 点をまたぐ検査
def same_peaks(a, b):
    keys = ("予約_denoise", "予約_decode", "割当_denoise", "割当_decode", "retries", "inactive_split", "上限")
    return all(a[k] == b[k] for k in keys), {k: (a[k], b[k]) for k in keys if a[k] != b[k]}


def cross_checks(rows):
    by = {p["label"]: p for p in rows}
    out = []

    def chk(name, ok, detail=""):
        out.append({"検査": name, "合否": bool(ok), "詳細": detail})

    # 打った点が全部ある
    chk("計画の点が全て runs にある", all(L in by and by[L].get("S") is not None for L, *_ in PLAN))
    # 立て直しの暖機（drive2.sh recover）
    recs = sorted(os.path.basename(os.path.dirname(f)) for f in glob.glob(os.path.join(HERE, "runs", "warm__*_rec*", "run.json")))
    for L in recs:
        r = files(L)["run"]
        chk("立て直しの暖機 %s が完了・煙と同じ山" % L, r.get("status") == "completed"
            and get(r, "h3.phase_peak_vram_reserved_mb.denoise") == by["warm__" + REC_RE.match(L).group("tr")]["予約_denoise"])
    # c の 2 回目
    for a, b in (("s1080_260_s3", "s1080_260_s3_r2"), ("s1080_277_k0_s3", "s1080_277_k0_s3_r2"),
                 ("s1440_141_s3", "s1440_141_s3_r2"), ("s1080_260_e10", "s1080_260_e10_r2"),
                 ("s1440_141_e10", "s1440_141_e10_r2")):
        ok, diff = same_peaks(by[a], by[b])
        chk("%s と %s が両方快適で山が MiB 単位で同じ" % (a, b),
            ok and by[a]["判定"] == by[b]["判定"] == "快適", json.dumps(diff, ensure_ascii=False))
    # 2 本の重み（同じ形）
    for s, e in (("warm__" + S3, "warm__" + E10), ("b1080_s3", "b1080_e10"), ("s1080_260_s3", "s1080_260_e10"),
                 ("b1440_s3", "b1440_e10"), ("s1440_141_s3", "s1440_141_e10")):
        ok, diff = same_peaks(by[s], by[e])
        out.append({"検査": "（記録）%s と %s の山が MiB 単位で同じ" % (s, e), "合否": None if not ok else True,
                    "詳細": "差: %s" % json.dumps(diff, ensure_ascii=False) if diff else "差なし"})
    for s, e in (("s1080_277_s3", "s1080_277_e10"), ("s1440_158_s3", "s1440_158_e10")):
        a, b = by[s]["OOM"], by[e]["OOM"]
        chk("%s と %s の OOM の文の数・場所・ステップが同じ" % (s, e),
            a and b and a["数"]["表記"] == b["数"]["表記"] and a["場所"] == b["場所"] and a["落ちたステップ"] == b["落ちたステップ"])
    # 対照（11-13 と同じ）
    prev = files("s1080_362_int8", PREV)["run"]
    pn = oom_numbers(prev.get("error"))
    cn = by["s1080_362_int8"]["OOM"]["数"]
    chk("対照 s1080_362_int8 の OOM の文の数が 11-13 と同じ", pn and cn and pn["表記"] == cn["表記"],
        json.dumps(cn["表記"], ensure_ascii=False))
    chk("対照 s1080_362_int8 の落ちたステップが 11-13 と同じ（2 ステップ目）",
        by["s1080_362_int8"]["OOM"]["落ちたステップ"] == (get(prev, "h3_spans.denoise.last_done") or 0) + 1 == 2)
    for L in ("warm__default", "b1080_int8"):
        pr = files(L, PREV)["run"]
        want = (get(pr, "h3.phase_peak_vram_reserved_mb.denoise"), get(pr, "h3.phase_peak_vram_reserved_mb.decode"),
                get(pr, "h3.phase_peak_vram_mb.denoise"), get(pr, "h3.phase_peak_vram_mb.decode"))
        got = (by[L]["予約_denoise"], by[L]["予約_decode"], by[L]["割当_denoise"], by[L]["割当_decode"])
        chk("対照 %s の山が 11-13 と同じ" % L, want == got, "%s / %s" % (got, want))
    # int8 の割り当ての山（計画 §5 の値）を今回と 11-13 の run で照合
    chk("計画 §5 の int8 の値（煙 %d・1920×1088 %d）が今回の int8 の点と同じ" % (INT8_ALLOC["smoke"], INT8_ALLOC[(1920, 1088)]),
        by["warm__default"]["割当_denoise"] == INT8_ALLOC["smoke"] and by["b1080_int8"]["割当_denoise"] == INT8_ALLOC[(1920, 1088)])
    p1440 = files("b1440_int8", PREV)["run"]
    chk("計画 §5 の int8 の値（2560×1472 %d）が 11-13 の b1440_int8 と同じ" % INT8_ALLOC[(2560, 1472)],
        get(p1440, "h3.phase_peak_vram_mb.denoise") == INT8_ALLOC[(2560, 1472)])
    # 計画 §7 の 2: 煙の点の割り当ての増分が +2,204 から 300MiB 以内
    for L in ("warm__" + S3, "warm__" + E10):
        inc = by[L]["割当_denoise"] - by["warm__default"]["割当_denoise"]
        chk("%s の割り当ての増分が +%d から 300MiB 以内" % (L, ARENA_INC_MIB), abs(inc - ARENA_INC_MIB) < 300, "%+d" % inc)
    # 監督の注意（2026-12-16）: 約 +500MB の型の溢れが無い
    deltas = [w.get("差_MB") for p in rows for w in p["窓"].values() if w.get("差_MB") is not None]
    chk("全点で共有メモリの基準点との差が +300MB 以下（約 +500MB の型も無い）", deltas and max(deltas) <= PLATEAU_MB,
        "最小 %+.1f・最大 %+.1f MB" % (min(deltas), max(deltas)))
    return out


# ---------------------------------------------------------------- 結論
def line_conclusion(rows):
    pts = [p for p in rows if p["重み"] == "s3" and p["役割"] == "点"]
    comf = [p for p in pts if p["判定"] == "快適"]
    oom = [p for p in pts if p["判定"] == "OOM"]
    s_max = max(p["S"] for p in comf)
    s_min = min(p["S"] for p in oom)
    basis = sorted({p["label"].replace("_r2", "") for p in comf if p["S"] == s_max})
    times = sum(1 for p in comf if p["S"] == s_max)
    return {"快適だった S の最大": s_max, "その点": basis, "その点の快適の回数": times,
            "OOM だった S の最小": s_min, "その OOM の点": sorted(p["label"] for p in oom if p["S"] == s_min),
            "形": "一本" if s_max < s_min else "表せない", "線の候補": s_max if s_max < s_min else None,
            "暫定の線 %d との差" % LINE_PROVISIONAL: s_max - LINE_PROVISIONAL}


def marks(line):
    """線の候補で、解像度ごと・K ごとに、S が線以下の最大のフレーム数（17n+5）。較正台と同じ行数の計算。"""
    base = json.loads(io.open(os.path.join(HERE, "plans", "p_s1080_243_s3.json"), encoding="utf-8").read())[0]
    out = []
    for (W, H) in ((1920, 1088), (2560, 1472), (1280, 768)):
        for K in (1, 0):
            best = None
            for F in range(calib.H3_FRAMES_MIN, calib.H3_FRAMES_MAX + 1):
                if (F - calib.H3_FRAMES_OFFSET) % calib.H3_FRAMES_STEP:
                    continue
                p = dict(base, width=W, height=H, num_frames=F, label="x")
                if K:
                    p["keyframes"] = {"image_path": "keyframe_f0.png", "frame_idx": [0]}
                else:
                    p.pop("keyframes", None)
                S = calib.token_counts_h3(p)["predict"]["S_estimate"]
                if S <= line:
                    best = (F, S)
            out.append({"W": W, "H": H, "K": K, "フレーム数": best[0] if best else None, "S": best[1] if best else None})
    return out


def hypotheses(rows):
    by = {p["label"]: p for p in rows}
    h1 = []
    for L, ref, what in (("warm__" + S3, by["warm__default"]["割当_denoise"], "煙（今回の int8 の煙）"),
                         ("warm__" + E10, by["warm__default"]["割当_denoise"], "煙（今回の int8 の煙）"),
                         ("b1080_s3", by["b1080_int8"]["割当_denoise"], "1920×1088×56（今回の int8 の基準点）"),
                         ("b1440_s3", get(files("b1440_int8", PREV)["run"], "h3.phase_peak_vram_mb.denoise"),
                          "2560×1472×56（11-13 の b1440_int8）"),
                         ("b720_s3", INT8_ALLOC[(1280, 768)], "1280×768×56（計画 §5 の値・11-04）")):
        h1.append({"点": L, "比べる int8": what, "int8_割当": ref, "割当": by[L]["割当_denoise"],
                   "増分_割当": by[L]["割当_denoise"] - ref})
    rings = {L: by[L]["受け皿"] for L in ("warm__default", "warm__" + S3, "t1080_260_s3")}
    # 仮説 2: 同じ解像度・K の 2 点の傾き（バイト／行）
    h2 = []
    for a, b in (("s1080_243_s3", "s1080_260_s3"), ("s1440_124_s3", "s1440_141_s3")):
        dS = by[b]["S"] - by[a]["S"]
        h2.append({"点": "%s → %s" % (a, b), "S の差": dS,
                   "割当の差_MiB": by[b]["割当_denoise"] - by[a]["割当_denoise"],
                   "割当の傾き_B": round((by[b]["割当_denoise"] - by[a]["割当_denoise"]) * MiB / dS),
                   "予約の傾き_B": round((by[b]["予約_denoise"] - by[a]["予約_denoise"]) * MiB / dS)})
    # 計画 §5 の見込み（中央）と実測の予約の山
    pred = []
    for p in rows:
        if p["重み"] != "s3" or p["判定"] != "快適" or p["label"].endswith("_r2"):
            continue
        text = get(files(p["label"])["run"], "h3.axes.text")
        core = (FIT_INTERCEPT_MIB + p["S"] * FIT_PER_ROW_B / MiB + text * FIT_PER_TEXT_B / MiB
                + ARENA_INC_MIB + p["S"] * PER_ROW_EXTRA_B / MiB)
        pred.append({"点": p["label"], "S": p["S"], "text": text, "見込み_断片化なし": round(core),
                     "見込み_中央（+900）": round(core + FRAG_MIB), "予約の実測": p["予約_denoise"],
                     "実測−見込み_中央": p["予約_denoise"] - round(core + FRAG_MIB),
                     "実測−見込み_断片化なし": p["予約_denoise"] - round(core),
                     "割当の実測": p["割当_denoise"], "割当−見込み_断片化なし": p["割当_denoise"] - round(core),
                     "予約−割当": p["予約_denoise"] - p["割当_denoise"], "余裕": p["余裕"],
                     "見込みの余裕": round(13999 - (core + FRAG_MIB))})
    return {"仮説1": h1, "受け皿": rings, "仮説2": h2, "見込みと実測": pred}


# ---------------------------------------------------------------- 書き出し
def md_rows(rows):
    head = ("| ラベル | 重み | 役割 | 形 | S（予測／実測・出所） | 判定（組み直し／run.json） | 予約の山 denoise／decode | "
            "割り当ての山 denoise／decode | 上限 | 余裕 | retries | inactive_split | 1 ステップ秒（log） | Δ共有 denoise／decode | "
            "受け皿 | OOM | 所要秒 | 検査 |\n|" + "---|" * 18 + "\n")
    out = [head]
    for p in rows:
        w = p["窓"]
        d = "／".join(("%+.1f" % w[n]["差_MB"]) if w[n].get("差_MB") is not None else "—" for n in JUDGED)
        o = p["OOM"]
        ot = ("%s・%d ステップ目・%s" % (o["場所"], o["落ちたステップ"],
              "・".join("%s %s" % (k, v) for k, v in o["数"]["表記"].items()))) if o else "—"
        nck = [c for c in p["検査"] if c["合否"] is False]
        out.append("| %s | %s | %s | %dx%dx%d K=%d%s | %s／%s（%s） | %s／%s | %s／%s | %s／%s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s |\n" % (
            p["label"], p["重み"], p["役割"], p["W"], p["H"], p["F"], p["K"], "・Turbo" if p["Turbo"] else "",
            format(p["S"], ","), format(p["S_実測"], ",") if p["S_実測"] else "—", p["S_出所"], p["判定"], p["判定_run_json"],
            p["予約_denoise"] or "—", p["予約_decode"] or "—", p["割当_denoise"] or "—", p["割当_decode"] or "—",
            p["上限"] or "—", p["余裕"] if p["余裕"] is not None else "—", p["retries"] if p["retries"] is not None else "—",
            p["inactive_split"] if p["inactive_split"] is not None else "—", p["秒_ステップ_log"] or "—", d,
            "%sx%s" % (p["受け皿"].get("slots"), p["受け皿"].get("slot_mb")), ot, p["所要秒"],
            ("違反 %d" % len(nck)) if nck else "%d 件合格" % len(p["検査"])))
    return "".join(out)


def main():
    os.makedirs(OUT, exist_ok=True)
    rows = [point_row(s) for s in PLAN]
    cross = cross_checks(rows)
    concl = line_conclusion(rows)
    mk = marks(concl["線の候補"]) if concl["線の候補"] else []
    hyp = hypotheses(rows)
    by = {p["label"]: p for p in rows}
    violations = [(p["label"], c) for p in rows for c in p["検査"] if c["合否"] is False]
    violations += [("（点をまたぐ）", c) for c in cross if c["合否"] is False]
    n_checks = sum(len(p["検査"]) for p in rows) + sum(1 for c in cross if c["合否"] is not None)
    e10_same = {"同": all(by[a]["判定"] == by[b]["判定"] for a, b in (
        ("s1080_260_s3", "s1080_260_e10"), ("s1080_277_s3", "s1080_277_e10"),
        ("s1440_141_s3", "s1440_141_e10"), ("s1440_158_s3", "s1440_158_e10")))}
    turbo = by["t1080_260_s3"]
    nt = by["s1080_260_s3"]
    tn = turbo["OOM"]["数"]["MiB"]
    turbo_info = {
        "判定": turbo["判定"], "落ちたステップ": turbo["OOM"]["落ちたステップ"], "場所": turbo["OOM"]["場所"],
        "受け皿_MB": (turbo["受け皿"]["slots"], turbo["受け皿"]["slot_mb"], turbo["受け皿"]["total_mb"]),
        "受け皿の増分_MB": round(turbo["受け皿"]["total_mb"] - nt["受け皿"]["total_mb"], 1),
        "CPU_masters_MB": (turbo["CPU_masters"], nt["CPU_masters"]),
        "落ちたときの予約（割り当て＋予約済みの空き）_MiB": round(tn["割り当て"] + tn["予約済みの空き"]),
        "落ちたときの割り当て_MiB": tn["割り当て"], "要求_MiB": tn["要求"], "許可_MiB": tn["許可"],
        "Turbo なしの同じ形": {"判定": nt["判定"], "予約": nt["予約_denoise"], "割当": nt["割当_denoise"], "余裕": nt["余裕"]},
        "1 ステップ秒（log）": (turbo["秒_ステップ_log"], nt["秒_ステップ_log"]),
    }
    result = {"作成": datetime.now().strftime("%Y-%m-%d %H:%M:%S"), "点": rows, "点をまたぐ検査": cross,
              "違反": [{"点": L, **c} for L, c in violations], "検査の数": n_checks,
              "線": concl, "印": mk, "仮説": hyp, "10Eros": e10_same, "Turbo": turbo_info}
    json.dump(result, io.open(os.path.join(OUT, "results.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    tbl = ["# 点ごとの表と検査（check_results_bf16.py の出力。%s）\n\n" % result["作成"], md_rows(rows),
           "\n## 点をまたぐ検査\n\n"]
    for c in cross:
        tbl.append("- %s %s%s\n" % ({True: "合格", False: "**違反**", None: "（記録）"}[c["合否"]], c["検査"],
                                    ("：" + c["詳細"]) if c["詳細"] else ""))
    tbl.append("\n## 違反 %d 件（検査 %d 件）\n\n" % (len(violations), n_checks))
    for L, c in violations:
        tbl.append("- %s: %s %s\n" % (L, c["検査"], c["詳細"]))
    io.open(os.path.join(OUT, "results_table.md"), "w", encoding="utf-8").write("".join(tbl))
    write_results_md(result, rows)
    print("points %d  checks %d  violations %d" % (len(rows), n_checks, len(violations)))
    for L, c in violations:
        print("  VIOLATION %s: %s %s" % (L, c["検査"], c["詳細"]))
    print("line:", json.dumps(concl, ensure_ascii=False))
    return 1 if violations else 0


def write_results_md(res, rows):
    by = {p["label"]: p for p in rows}
    c = res["線"]
    f = lambda v: format(v, ",") if isinstance(v, int) else str(v)
    L = []
    a = L.append
    a("# 台帳 1-291 MiniMax H3 の BF16 のブロックを含む重みの快適上限の較正 — 結果（2026-12-16）\n\n")
    a("この文書の数は、`check_results_bf16.py` が `runs/<ラベル>/run.json` などから組み直した値です（%s に作成）。"
      "点ごとの表は `analysis/results_table.md`、機械可読は `analysis/results.json` にあります。"
      "計画の正本は scratchpad の `plan_1-291.md`（案 B）、点ごとの記録は `progress.md` です。\n\n" % res["作成"])
    a("## 1. 結論\n\n")
    a("- **集計の検査: 違反 %d 件**（検査 %d 件）。\n" % (len(res["違反"]), res["検査の数"]))
    a("- **線（Sulphur-3）: %s の形。線の候補は S %s**。\n" % (c["形"], f(c["線の候補"])))
    a("  - 根拠: 快適だった S の最大は %s（%s。%d 回快適）。OOM だった S の最小は %s（%s）。\n"
      % (f(c["快適だった S の最大"]), "・".join(c["その点"]), c["その点の快適の回数"], f(c["OOM だった S の最小"]),
         "・".join(c["その OOM の点"])))
    a("  - 暫定の線 %s との差は %s（上）。記述子と文書は変えていない（計画 §10）。\n" % (f(LINE_PROVISIONAL),
                                                              format(c["暫定の線 %d との差" % LINE_PROVISIONAL], "+,")))
    a("- **2 本の重み: %s**。10Eros は測った 4 点（c と U・2 つの解像度）で Sulphur-3 と同じ判定。\n"
      % ("同" if res["10Eros"]["同"] else "違う"))
    t = res["Turbo"]
    a("- **Turbo の点**（1920×1088×260・強さ 1.0）: %s（%d ステップ目・%s）。線は Turbo なしで定義する（裁定 89）ので記録だけ。\n\n"
      % (t["判定"], t["落ちたステップ"], t["場所"]))
    a("## 2. 解像度ごとの境界（Sulphur-3。10Eros も同じ）\n\n")
    a("| 解像度・K | c（快適の上端） | U（1 段上） | 見込み（計画 §5）の c／U |\n|---|---|---|---|\n")
    for (lab_c, lab_u, exp) in (("s1080_260_s3", "s1080_277_s3", "243／260"), ("s1440_141_s3", "s1440_158_s3", "124／141")):
        pc, pu = by[lab_c], by[lab_u]
        a("| %d×%d・K=1 | %d（S %s・余裕 %d MiB・2 回快適） | %d（S %s・OOM・%d ステップ目） | %s |\n"
          % (pc["W"], pc["H"], pc["F"], f(pc["S"]), pc["余裕"], pu["F"], f(pu["S"]), pu["OOM"]["落ちたステップ"], exp))
    k0 = by["s1080_277_k0_s3"]
    a("| 1920×1088・K=0 | 277（S %s・余裕 %d MiB・2 回快適） | —（K=0 の点は U と同じフレーム数で 1 点。計画 §6.2） | 境目（余裕約 130） |\n"
      % (f(k0["S"]), k0["余裕"]))
    p7 = by["s720_481_s3"]
    a("| 1280×768・K=1 | 481（S %s・余裕 %d MiB・1 回。481 は上限のフレーム数） | — | 481 は快適（余裕約 800〜1,300） |\n\n"
      % (f(p7["S"]), p7["余裕"]))
    a("## 3. 線の候補での印の位置（S %s 以下の最大のフレーム数。較正台と同じ行数の計算・プロンプト 30 行込み）\n\n" % f(c["線の候補"]))
    a("| 解像度 | K=1 | K=0 |\n|---|---|---|\n")
    for W, H in ((1920, 1088), (2560, 1472), (1280, 768)):
        m1 = next(m for m in res["印"] if (m["W"], m["H"], m["K"]) == (W, H, 1))
        m0 = next(m for m in res["印"] if (m["W"], m["H"], m["K"]) == (W, H, 0))
        meas = {(1920, 1088, 1): 260, (2560, 1472, 1): 141, (1280, 768, 1): 481, (1920, 1088, 0): 277}
        cell = lambda m: "%d（S %s）%s" % (m["フレーム数"], f(m["S"]), "・実測で快適" if meas.get((W, H, m["K"])) == m["フレーム数"] else "・計算だけ（その点は打っていない）")
        a("| %d×%d | %s | %s |\n" % (W, H, cell(m1), cell(m0)))
    a("\n## 4. 仮説の照合（計画 §5）\n\n")
    a("### 仮説 1 — 受け皿の増分 +2,204MiB\n\n| 点 | 比べる int8 | int8 の割り当て | 割り当て | 増分 |\n|---|---|---|---|---|\n")
    for h in res["仮説"]["仮説1"]:
        a("| %s | %s | %s | %s | %s |\n" % (h["点"], h["比べる int8"], f(h["int8_割当"]), f(h["割当"]), format(h["増分_割当"], "+,")))
    rg = res["仮説"]["受け皿"]
    a("\n- 受け皿の行: int8 %s・BF16 %s・Turbo つき %s（6 枠 × MB）。\n" % tuple(
        "%sx%s" % (rg[k]["slots"], rg[k]["slot_mb"]) for k in ("warm__default", "warm__" + S3, "t1080_260_s3")))
    a("- 復号の段の山は int8 と同じ（例: 1920×1088×56 の予約 %s／int8 %s）。\n\n" % (f(by["b1080_s3"]["予約_decode"]), f(by["b1080_int8"]["予約_decode"])))
    a("### 仮説 2 — 1 行あたりの上乗せ +5,376 バイト\n\n| 2 点 | S の差 | 割り当ての差（MiB） | 割り当ての傾き（バイト／行） | 予約の傾き（バイト／行） |\n|---|---|---|---|---|\n")
    for h in res["仮説"]["仮説2"]:
        a("| %s | %s | %d | %s | %s |\n" % (h["点"], f(h["S の差"]), h["割当の差_MiB"], f(h["割当の傾き_B"]), f(h["予約の傾き_B"])))
    a("\n- 見込みの傾きは int8 の %s ＋ 上乗せ %s ＝ %s バイト／行。割り当ての傾きはこれとほぼ同じ（2 点ずつの傾きなので参考）。\n\n"
      % (f(FIT_PER_ROW_B), f(PER_ROW_EXTRA_B), f(FIT_PER_ROW_B + PER_ROW_EXTRA_B)))
    a("### 見込み（中央）と実測の山（快適だった Sulphur-3 の点）\n\n"
      "見込みは計画 §5 の 4 項の和: 11-04 の int8 の当てはめ（%s MiB ＋ S×%s ＋ text×%s バイト）＋ 受け皿 %s MiB ＋ S×%s バイト ＋ 断片化の余裕 %s MiB。"
      "「断片化なし」は最後の 1 項を除いた値。\n\n"
      "| 点 | S | 見込み（断片化なし） | 割り当ての実測 | 割り当て−見込み（断片化なし） | 見込み（中央） | 予約の実測 | 予約−見込み（中央） | 予約−割り当て | 見込みの余裕 | 余裕の実測 |\n|---|---|---|---|---|---|---|---|---|---|---|\n"
      % (f(int(FIT_INTERCEPT_MIB)), f(FIT_PER_ROW_B), f(FIT_PER_TEXT_B), f(int(ARENA_INC_MIB)), f(PER_ROW_EXTRA_B), f(int(FRAG_MIB))))
    for h in res["仮説"]["見込みと実測"]:
        a("| %s | %s | %s | %s | %+d | %s | %s | %+d | %s | %s | %s |\n" % (
            h["点"], f(h["S"]), f(h["見込み_断片化なし"]), f(h["割当の実測"]), h["割当−見込み_断片化なし"],
            f(h["見込み_中央（+900）"]), f(h["予約の実測"]), h["実測−見込み_中央"], f(h["予約−割当"]), f(h["見込みの余裕"]), f(h["余裕"])))
    a("\n## 5. Turbo の点の増分\n\n")
    a("- 受け皿: %s 枠 × %s MB（計 %s MB）。Turbo なしより %+.1f MB。CPU 側の元の重み %s MB（Turbo なし %s MB）。\n"
      % (t["受け皿_MB"][0], t["受け皿_MB"][1], format(t["受け皿_MB"][2], ",.1f"), t["受け皿の増分_MB"],
         f(int(t["CPU_masters_MB"][0])), f(int(t["CPU_masters_MB"][1]))))
    a("- OOM の文: 要求 %s MiB・落ちたときの割り当て %s MiB・割り当て＋予約済みの空き %s MiB・許可 %s MiB。\n"
      % (f(int(round(t["要求_MiB"]))), f(int(round(t["落ちたときの割り当て_MiB"]))),
         f(t["落ちたときの予約（割り当て＋予約済みの空き）_MiB"]), f(int(round(t["許可_MiB"])))))
    a("- 落ちたときの「割り当て＋予約済みの空き」は、Turbo なしの同じ形の予約の山より %+d MiB 大きく、まだ 3 ステップ目の途中だった。\n"
      % (t["落ちたときの予約（割り当て＋予約済みの空き）_MiB"] - t["Turbo なしの同じ形"]["予約"]))
    a("- Turbo なしの同じ形は %s（予約 %s・割り当て %s・余裕 %d MiB）。1 ステップの秒（log）は Turbo %s・なし %s。\n\n"
      % (t["Turbo なしの同じ形"]["判定"], f(t["Turbo なしの同じ形"]["予約"]), f(t["Turbo なしの同じ形"]["割当"]),
         t["Turbo なしの同じ形"]["余裕"], t["1 ステップ秒（log）"][0], t["1 ステップ秒（log）"][1]))
    write_readings(a, res, by, f)
    a("## 7. 検査\n\n- 違反 %d 件（検査 %d 件）。一覧は `analysis/results_table.md` の末尾。\n" % (len(res["違反"]), res["検査の数"]))
    for v in res["違反"]:
        a("  - %s: %s %s\n" % (v["点"], v["検査"], v["詳細"]))
    a("- 点をまたぐ記録（合否にしない）:\n")
    for cc in res["点をまたぐ検査"]:
        if cc["合否"] is None or cc["検査"].startswith("（記録）"):
            a("  - %s：%s\n" % (cc["検査"], cc["詳細"]))
    io.open(os.path.join(HERE, "RESULTS.md"), "w", encoding="utf-8").write("".join(L))


def write_readings(a, res, by, f):
    """読み（推測を含む）。数は results の値から入れる。"""
    pr = {h["点"]: h for h in res["仮説"]["見込みと実測"]}
    main = [pr[k] for k in ("s1080_243_s3", "s1080_260_s3", "s1080_277_k0_s3", "s1440_124_s3", "s1440_141_s3")]
    d_alloc = [h["割当−見込み_断片化なし"] for h in main]
    gap = [h["予約−割当"] for h in main]
    d_res = [h["実測−見込み_中央"] for h in main]
    p7 = pr["s720_481_s3"]
    int8_alloc_fit_720 = round(FIT_INTERCEPT_MIB + p7["S"] * FIT_PER_ROW_B / MiB + p7["text"] * FIT_PER_TEXT_B / MiB)
    a("## 6. 読み（推測を含む）\n\n")
    a("### 6.1 見込みより甘く出た理由\n\n")
    a("- 事実: 1920×1088 と 2560×1472 の快適の点 5 つで、割り当ての山は見込み（断片化なし）と %+d〜%+d MiB の差で一致した。"
      "予約の山は見込み（中央）より %d〜%d MiB 低かった。予約−割り当て（返しきれない空き）は %d〜%d MiB で、見込みの断片化の余裕 %d MiB の半分以下だった。\n"
      % (min(d_alloc), max(d_alloc), -max(d_res), -min(d_res), min(gap), max(gap), int(FRAG_MIB)))
    a("- 読み: 仮説 1（受け皿 +%s MiB）と仮説 2（1 行あたり +%s バイト）は割り当ての側でそのまま当たり、ずれは断片化の余裕の見積もりだけにある。"
      "900MiB は w4a8 の前例（一時確保の二重化で予約が 360〜1,040MiB 高く出た）から取った値で、"
      "BF16 の素の線形層にはその二重化が無い（計画 §5 仮説 4 の推測）ことと矛盾しない。仕組みは測っていないので、ここは推測。\n\n"
      % (format(int(ARENA_INC_MIB), ","), f(PER_ROW_EXTRA_B)))
    a("### 6.2 1280×768×481 の余裕が薄かった理由\n\n")
    a("- 事実: 割り当ての山 %s は見込み（断片化なし）%s と %+d MiB で一致した。予約−割り当ては %s MiB で、ほかの点（%d〜%d）の約 4 倍だった。"
      "そのため予約の山 %s が見込み（中央）より %+d MiB 高く、余裕は %d MiB だった。\n"
      % (f(p7["割当の実測"]), f(p7["見込み_断片化なし"]), p7["割当−見込み_断片化なし"], f(p7["予約−割当"]), min(gap), max(gap),
         f(p7["予約の実測"]), p7["実測−見込み_中央"], p7["余裕"]))
    a("- 参考: 11-04 の int8 の同じ点の予約の山は %s MiB（11-13 の check_results_quant.py の INT8_REF）。int8 の当てはめから出る割り当ての見込みは %s MiB なので、"
      "int8 でも予約−割り当ては約 %s MiB あったことになる（当てはめの値との差なので推定）。\n"
      % (f(INT8_720_481_RES), f(int8_alloc_fit_720), f(INT8_720_481_RES - int8_alloc_fit_720)))
    a("- 読み: この形（画面が小さく、フレーム数が 481 と長い）では、BF16 か int8 かによらず、確保の大きさの組み合わせのせいで返しきれない空きが大きく残る。"
      "計画の見込みは断片化を形によらず 900MiB と置いていたので、この点だけ甘く見積もっていた。確保の履歴は取っていないので、仕組みは推測。\n\n")


if __name__ == "__main__":
    sys.exit(main())
