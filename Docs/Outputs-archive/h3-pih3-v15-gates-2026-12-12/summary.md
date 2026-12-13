# pi-H3 v1.5 の実機の確認（記録）

台本 `outputs/h3-pih3-v15-gates-2026-12-12/h3_pih3_v15_gates.py`。作成 2026-12-13T11:24:14+09:00。

## 判定

| 項目 | 内容 | 判定 | 要点 |
|---|---|---|---|
| B0 | v1.0 4steps の基準（P1 と同じ要求・C2 の前のコード） | **合格** | B0: completed・全体 176.43 秒・MD5 映像 `2cc810ce…` 音声 `3c7985c3…`・vs P1: 映像 ≠ 音声 ≠・pi_checks 全部 ✓ |
| R | 常駐 on の 1 セッションで 4steps → v15_4steps → 4steps | **合格** | R1_4steps: completed・全体 163.08 秒・MD5 映像 `2cc810ce…` 音声 `3c7985c3…`・vs B0: 映像 = 音声 =・pi_checks 全部 ✓・resident_checks 全部 ✓<br>R2_v15_4steps: completed・全体 146.01 秒・MD5 映像 `a85e78d9…` 音声 `6e3f779a…`・v15_checks 全部 ✓・resident_checks 全部 ✓<br>R3_4steps: completed・全体 140.24 秒・MD5 映像 `2cc810ce…` 音声 `3c7985c3…`・vs B0: 映像 = 音声 =・pi_checks 全部 ✓・resident_checks 全部 ✓ |
| A2 | v15_2steps の単発（B0 と同じ要求） | **合格** | A2: completed・全体 89.21 秒・MD5 映像 `d13a2ded…` 音声 `95658c5e…`・v15_checks 全部 ✓ |

- B0 の「vs P1」は参考の記録で、合否に入れません。

## オーナーの視聴（最小の組。見比べを含めて約 3 分）

同じプロンプト・seed の 2 本を見比べます。A2 は任意です。

- R の 1 本目（v1.0 4s）: `S:\30_OriginalApps\12_Nz-Videomni\Nz-Videomni\outputs\h3-pih3-v15-gates-2026-12-12\runs\R\R1_4steps.mp4`
- R の 2 本目（v1.5 4s）: `S:\30_OriginalApps\12_Nz-Videomni\Nz-Videomni\outputs\h3-pih3-v15-gates-2026-12-12\runs\R\R2_v15_4steps.mp4`
- 任意: A2（v1.5 2s）: `S:\30_OriginalApps\12_Nz-Videomni\Nz-Videomni\outputs\h3-pih3-v15-gates-2026-12-12\runs\A2\output.mp4`

## 検査の内訳

### B0 / B0

- 出力: フレーム数 ✓・画角 ✓・音声 ✓
- pi_checks: pi_h3_used ✓・record_choice_steps ✓・lora_pairs_138 ✓・adapter_counts ✓・sigmas_lengths ✓・dwd_chunks_recorded ✓・decode_by_dwd ✓・steps_shift ✓
- 参考: 要求が P1 と同じ ✓・シグマが P1 と同じ ✓（差の最大 {'video': 0.0, 'audio': 0.0}）

### R / R1_4steps

- 出力: フレーム数 ✓・画角 ✓・音声 ✓
- pi_checks: pi_h3_used ✓・record_choice_steps ✓・lora_pairs_138 ✓・adapter_counts ✓・sigmas_lengths ✓・dwd_chunks_recorded ✓・decode_by_dwd ✓・steps_shift ✓
- resident_checks: rebuilt_from_file ✓・keep_resident_on ✓
- 常駐: dit_source file・resident_dropped （記録なし）。セッションの最初のジョブ。常駐の本体がまだ無いので、エンジンは resident_dropped を書かない（判定に入れない）

### R / R2_v15_4steps

- 出力: フレーム数 ✓・画角 ✓・音声 ✓
- v15_checks: pi_h3_used ✓・record_choice ✓・record_steps ✓・steps_shift ✓・sigmas_video_closed_form ✓・sigmas_audio_closed_form ✓・sigma0_video_1 ✓・sigma0_audio_1 ✓・lora_pairs_138 ✓・adapter_counts_12_50_4_7 ✓・dwd_chunks_recorded ✓・decode_by_dwd ✓
- resident_checks: rebuilt_from_file ✓・keep_resident_on ✓・resident_dropped ✓
- 常駐: dit_source file・resident_dropped "4steps"（期待 "4steps"）
- シグマ（記録）: 映像 [1.0, 0.9677419662475586, 0.9000000357627869, 0.6666666865348816, 0.0]・音声 [1.0, 0.8823529481887817, 0.692307710647583, 0.3333333432674408, 0.0]（閉じた式との差の最大: 映像 3.5762786843029915e-08・音声 1.8339890717200547e-08、許容 1e-06）
- sigma0: {'sigma0_video': 1.0, 'sigma0_audio': 1.0, 'partial_rows': {'video': 0, 'audio': 0}}・差分の数 {'quant_layers': 12, 'adaln_weights': 50, 'adaln_biases': 4, 'final_tensors': 7}・LoRA 138 組・DWD の塊 1

### R / R3_4steps

- 出力: フレーム数 ✓・画角 ✓・音声 ✓
- pi_checks: pi_h3_used ✓・record_choice_steps ✓・lora_pairs_138 ✓・adapter_counts ✓・sigmas_lengths ✓・dwd_chunks_recorded ✓・decode_by_dwd ✓・steps_shift ✓
- resident_checks: rebuilt_from_file ✓・keep_resident_on ✓・resident_dropped ✓
- 常駐: dit_source file・resident_dropped "v15_4steps"（期待 "v15_4steps"）

### A2 / A2

- 出力: フレーム数 ✓・画角 ✓・音声 ✓
- v15_checks: pi_h3_used ✓・record_choice ✓・record_steps ✓・steps_shift ✓・sigmas_video_closed_form ✓・sigmas_audio_closed_form ✓・sigma0_video_1 ✓・sigma0_audio_1 ✓・lora_pairs_138 ✓・adapter_counts_12_50_4_7 ✓・dwd_chunks_recorded ✓・decode_by_dwd ✓
- シグマ（記録）: 映像 [1.0, 0.8571428656578064, 0.0]・音声 [1.0, 0.6000000238418579, 0.0]（閉じた式との差の最大: 映像 8.514949301208219e-09・音声 2.384185793236071e-08、許容 1e-06）
- sigma0: {'sigma0_video': 1.0, 'sigma0_audio': 1.0, 'partial_rows': {'video': 0, 'audio': 0}}・差分の数 {'quant_layers': 12, 'adaln_weights': 50, 'adaln_biases': 4, 'final_tensors': 7}・LoRA 138 組・DWD の塊 1

## 合格の条件

- B0: 完了し、フレーム数・画角・音声が期待どおりで、記録（pi_h3_used・h3.pi_h3）が揃う。ストリームの MD5 を保存する。P1 の MD5 と同じかどうかは参考の記録で、合否に入れない
- R: 3 本とも完了し、1 本目と 3 本目のストリームの MD5 が B0 と一致。毎回、本体をファイルから組み直し（dit_source file）、2 本目と 3 本目の h3.pi_h3.resident_dropped が前のジョブの選択。2 本目は v1.5 の記録の検査（pi_h3_used・choice・ステップ数 4・shift 12/3・シグマが閉じた式・sigma0 が 1.0・LoRA 138 組・12/50/4/7・DWD の塊）に合格
- A2: 完了し、フレーム数・画角・音声が期待どおりで、v1.5 の記録の検査（ステップ数 2・シグマは映像 [1, 6/7]・音声 [1, 0.6]、ほかは R の 2 本目と同じ）に合格
