# Stage 0（確認R）: 読み込みの色の行列

- 実行: 2026-12-14T01:25:41+0900。ffmpeg（tools）: `ffmpeg version 9.0.1-essentials_build-www.gyan.dev Copyright (c) 2000-2026 the FFmpeg developers`。PyAV 18.1.0（{'libavutil': '60.26.102', 'libavcodec': '62.28.102', 'libavformat': '62.12.102', 'libavdevice': '62.3.102', 'libavfilter': '11.14.102', 'libswscale': '9.5.102', 'libswresample': '6.3.102'}）。
- 判定: **interp**。D3a: 数字を残し、Stage 1 の P1pyav で潜在への影響を見る。
- A−B の平均の差の最大（絶対値）: 1.461 コード値（境目 0.5）。P1pyav: 足す。

| 対象 | 元の印（space / range / primaries / transfer） | 切ったあと | 印が残る | A−B 平均 (R, G, B) | |A−B| p99 | C−B 平均 (R, G, B) | |C−B| p99 | 平均 |A−B| | 平均 |A−C| | D |
|---|---|---|---|---|---|---|---|---|---|---|
| a_h3_v2_marine_k0 | bt709 / tv / bt709 / bt709 | bt709 / tv / bt709 / bt709 | はい | -0.972, -1.339, -0.925 | 4 | -2.309, -2.193, +0.332 | 10 | 1.177 | 1.672 | 読んだ |
| b_apex_live | bt709 / tv / unknown / unknown | bt709 / tv / unknown / unknown | はい | -0.956, -1.452, -0.980 | 8 | -0.481, -0.316, +0.201 | 13 | 1.426 | 2.732 | 読んだ |
| c_ltx25 | bt709 / tv / unknown / unknown | bt709 / tv / unknown / unknown | はい | -0.939, -1.461, -0.981 | 3 | +1.170, +1.172, -0.264 | 4 | 1.184 | 1.938 | 読んだ |
- a_h3_v2_marine_k0 の D−B 平均: -0.972, -1.339, -0.925、|D−B| p99 4
- b_apex_live の D−B 平均: -0.956, -1.452, -0.980、|D−B| p99 8
- c_ltx25 の D−B 平均: -0.939, -1.461, -0.981、|D−B| p99 3

- A: 本番の `read_source_tail`（PyAV `to_image()`）。B: ffmpeg BT.709・limited 明示（bicubic・full_chroma_int）。C: 同じく BT.601 明示。D: PyAV で ITU709・MPEG を明示（A−B が 0.5 以上のときだけ）。
- 対象 (c) の LTX 2.5 の出力は、アプリの `crop_output` で切り抜いた（ffmpeg で再エンコードした）もの。Stage 2 で LTX の素材を作ったら、そちらの印も ffprobe で見直す（§3.2）。
