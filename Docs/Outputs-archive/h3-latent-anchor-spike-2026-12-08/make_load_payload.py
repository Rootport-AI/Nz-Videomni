r"""【提案・未実行】adapter の ``_build_load_payload``（services/engines/h3/adapter.py:1145）そのもので load メッセージを作る。

エンジンの venv（.venv-engine-h3）には pydantic が無く adapter を import できないため、app の venv で動かす前提の
小さな補助。**監督の承認があるまで実行しない**（このスパイクの実行環境の取り決めは .venv-engine-h3 のみ）。
GPU・モデルの読み込みは一切しない（パス解決と純関数の呼び出しだけ）。

    .venv\Scripts\python.exe -I Docs\Outputs-archive\h3-latent-anchor-spike-2026-12-08\make_load_payload.py

入力: config.yaml、記述子（scripts/manifests）、基準ジョブの選択（server.log の「Model-management overrides」と
同じ ``{"transformer": <絶対パス>}``。metadata.json の models.selection.transformer.file から組む）。
出力: ``load_payload.json``（anchor_run の ``--load-payload``）と ``sol_vae_path.json``（adapter の ``sol_vae_path``）。
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(REPO))


def main() -> int:
    from config import load_config  # noqa: PLC0415
    from services.base_models import load_base_models  # noqa: PLC0415
    from services.engines.h3 import adapter as h3  # noqa: PLC0415
    from services.low_vram import build_low_vram_settings  # noqa: PLC0415

    meta = json.loads((REPO / "outputs" / "5778d4e9-f350-47f7-8bcf-5c601b5bf932" / "metadata.json")
                      .read_text(encoding="utf-8"))
    cfg = load_config(REPO / "config.yaml")
    descriptor = load_base_models(cfg._abs(cfg.model.manifest_dir))[meta["models"]["base_model"]]
    sel_file = meta["models"]["selection"]["transformer"]["file"]
    selection = {"transformer": str(cfg._abs((Path(cfg.model.models_dir) / "MiniMaxH3" / "Weights" / sel_file)
                                             .as_posix()))}
    backend = h3._RealBackendH3(cfg, build_low_vram_settings(cfg), descriptor)
    payload = backend._build_load_payload(selection)
    (HERE / "load_payload.json").write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")
    (HERE / "sol_vae_path.json").write_text(json.dumps({"path": h3.sol_vae_path(cfg, descriptor)}, ensure_ascii=False,
                                                       indent=1), encoding="utf-8")
    print(json.dumps({"selection": selection, "payload": payload}, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
