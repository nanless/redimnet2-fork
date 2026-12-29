# 24 · V4 全系统红队修复与 B6-vNext 发布总账（2026-12-17）

> 本总账汇总 2026-12-17 完成的 ReDimNet2 V4 全系统红队修复（Route 2A 数据与增强、Route 2B 评测与标定、Route 3 `B6-vNext` 架构与训练物理），以及 `v4_b6vnext_soup_60ep4_40ep3_exactbn` 晋升为统一主冠军（`v4_b6vnext_ep4` 为纯单点次军，V3.2 降格为归档回退）的实测证据与发布边界。易变仓库状态（HEAD、权限位、测试计数）见自动生成的 [STATUS.md](STATUS.md)；历史 V3.1/V3.2 总账见 [23 号](23-变长V32训练评测与发布总账.md)。

---

## 1. Route 2A：数据提纯、去重与增强升级

V4 在 `varlen_v3_index`（六域 `13,817,977` 行、`154,279` 活跃类）之上叠加油漆级只读清洗层（`varlen_v4_clean/` 与 `varlen_v4_prep_8gpu_v2/`），不原地覆盖旧索引：

- **增强资产升级（`aug_file_lists_v4.json`）**：构建自 `tools/varlen_data/build_v4_aug_lists.py`（seed=`20261217`），共含 `60,000` 条 `1:1:1` 均衡 OpenSLR-28 仿真 RIR（`smallroom` / `mediumroom` / `largeroom` 各 `20,000`，整体 Eyring RT60 p50=`0.2484 s`）、`325` 条实测 RIR（REVERB2014 `36` + RWCP `182` + AIR `107`，其中 `315` 条远场）、`12,315` 条远场 RIR 池（`315` 实测远场 + `12,000` 条 RT60 `0.4–1.2 s` 仿真中大房）、`30,000` 条教室 RIR（`9,835` 近场 + `20,165` 远场，p50 距离 `0.34 m` / RT60 `0.47 s`）及 `2,016` 条 MUSAN（`noise 930` / `music 660` / `speech 426`）。训练端新增 `--enable-v4-augs`（含长段 `RTC-50%`、重叠语音、AEC/回声与远场增强）。
- **小学 C1 提纯（`elem_c1_purified_v4.parquet`）**：输入 `79,862` 条 / `1,530` 人，剔除多人段 `2,142` 条（纯 RTTM 挽救 `735` 条）、回声低频能量 `<0.08` 剔除 `24,027` 条、高龄单条（`>22` 岁）剔除 `23,323` 条、高龄中位数说话人（`>20` 岁）剔除 `757` 人及低条数说话人 `53` 人，保留 **`19,400` 条 / `703` 名小学生**（保留率 `24.29%`）。
- **Domain 3/4 全量 FireRedVAD 与 RMS/SNR（`t-20261217032957-ggkrj`，8×A800）**：运行 `tools/varlen_data/launch_v4_data_prep_8gpu.sh`，产出 `dom34_fireredvad_v4.parquet`，覆盖 **`2,703,533`（`2.70M`）条** Domain 3/4 音频（含 `>30 s` CN-Celeb1 长录音，吞吐 `405.0 clips/s`，耗时 `6,675.0 s`）；同时清除 **`1,985` 条重复 PCM**（`dup_pcm_excluded_rows_v4.npy`）并屏蔽 **`192,417` 条 ASR 幻觉行**（`asr_hallucination_rows_v4.npy`）。
- **154k 类统一双空间去重与 11 评测集零泄漏**：
  - `soup50` 空间（`excluded_dup_classes_v4.json`）排除 `1,947` 类（含 V3 原有 `1,169` + 新增重复 `581` + 11 评测集 `5,908` 说话人跨集泄漏 `217` + 小学评测泄漏 `3`）；
  - `v32_soup_55_30_e1_15_s2` 统一空间（`global_v32_centroids_153k.pt`，`154,279` 类，耗时 `5,509.15 s`）检出 `1,978` 对 `cos>=0.85` 重复对与 `158` 类评测泄漏，排除 `1,806` 类（`excluded_dup_classes_v4_v32space.json`）；
  - **两空间取并集共屏蔽 `2,517` 个重复/泄漏类**，由 `load_excluded_dup_classes` 在训练期自动合并生效。
- **采样器与有效语音裁剪（`dataset_varlen.py`）**：新增轻量级帧 RMS 有效区间裁剪 `_trim_active_span`（`20 ms` 窗 / `10 ms` 步、`0.08 * p95` 门限、左右扩边 `100 ms`，短于 `0.25 s` 回退整段）；显式设定 **Domain 3/4 子语料配额**（Domain 3：BAAI 中文童声 `30%`、King 英文童声 `26%`、SpeechOcean `6%`、韩语 `14%`、冰岛语 `24%`，保证中英童声合计 `62%`；Domain 4：3D-Speaker `26%`、KeSpeech `26%`、CN-Celeb1 `22%`、SeniorTalk `13%`、TidyVoiceX `12%`、SpeechOcean 成人 `1%`）与长桶 `b7`/`b8` 小人头域上限（Dom 3 `6%/4%`、Dom 5 `5%/4%`）。

---

## 2. Route 2B：评测基准修复与 5 模式标定体系

- **5-Tier 评测红队修复（`tools/varlen_eval/varlen_benchmark_suite.py`）**：
  - `whisper_minus15db` 改为**真实物理 `-15 dB` 衰减**并附加 `noop_check_passed: true` 校验（杜绝被前端归一化静默抵消）；
  - `3DSpk` 变长切分严格遵循 `<=4 s` 真实长度上限（`3DSpk_Fullx3.5s` 为最长有效桶，`5.0s`/`8.0s` 置 `null`，不再用填充伪造长句）；
  - `50kids` 拆分 `50kids_full`（`2,006` 条）与 `50kids_clean`（`1,799` 条，去除 `207` 条脏/空标注），单列 `en_only` / `zh_only` / `code_switch` 子集；
  - `nf_0928_clean` 区分 `raw`（裸波）与 `trim65` 两种口径，并保留 `insufficient_speech_rescue`（`n=22`）与 `reject_correct_rescue`（`n=13`）专项挽救指标。
- **无偏跨课评测集 `Elem-CrossLesson-v2`**：位于 `/root/group-shared/voiceprint/experiments/redimnet2/elem_crosslesson_v2/`（`zero_leakage_passed: true`、`zero_soup50_gating: true`、`acoustic_leak_threshold=0.70`），彻底剔除 `soup50` 筛选偏置并应用全时长成人/男声过滤，含 `40` 名小学生（`120` 注册 / `2,657` 测试）及 7 条轨道：Track A 无偏跨课、Track C 跨家庭（童声/家长/回声 FAR@95）、Track D 重叠（真实 RTTM `235` 条 + 合成 SIR `0/5/10 dB` 各 `79` 条）、Track E 回声混叠（SIR `0/5/10 dB` 各 `79` 条）、Track F 同家庭干扰（同户家长 `184` + 同堂回声 `65`）、Track G 跨月老化（`30–59d` `1,168` 条、`>=60d` `355` 条，最大间隔 `74` 天）与亚秒短句（`0.35s` 短语 `118` 条、自然亚秒 `3` 条含低样本告警）。
- **零泄漏 2,400 条匹配 Cohort 与 5 模式标定（`eval_calibration_and_znorm.py`）**：Cohort 由 `elementary_c1_train 500 + public_child_train 500 + voxceleb2_dev 400 + cnceleb2_train 300 + cn_multi_train 700` 构成，与 `Elem-CrossLesson-v1`（`19,052` 路径 / `1,187` UID）及 `v2`（`11,452` 路径 / `1,177` UID）均实测 **`0` 路径、`0` realpath、`0` UID 重叠**。同套脚本统一对照 `bare_cosine`、`mixed_asnorm2400`、`enroll_only_znorm`、`domain_matched_asnorm` 以及基于 5 折说话人互斥 CV 拟合的 **`DurationCalibrator`**（`duration_cal_on_bare_cosine` / `duration_cal_on_enroll_only_znorm`）。

---

## 3. Route 3：`B6-vNext` 架构与训练物理（`t-20261217071410-j2zvd`）

- **零冲击热启动架构（`redimnet2/v4_configs.py`）**：保持 `F=72, C=64, embed_dim=192`（`C×F≡4,608`）与 B6 键位 1:1 对齐，从 `varlen_v32_adult_child_lm/model_ep3.pt` 热启动；实测总参数量 **`12,580,936`**（`12.581 M`），相对 Official B6（`12,459,296`）精确新增 **`+121,640`（`+0.98%`，`55` 张量）**，包含 4 项原生可导出改进：
  1. `gated_cmn`（`cmn_half_frames=40.0` + 可学习全局均值 `spec.cmn_global_mean`，`+72` / 1 张量，避免极短窗减均值抹掉声道静态特征）；
  2. `fix_mel_grid`（修正 Mel 滤波器频带边界，消除 `31.25 Hz` Nyquist 频格漂移，零新增参数）；
  3. `use_freq_pos_enc="zero_init"`（6 级 `MaskedTo2d` 内置 `ZeroInitFreqEncoder`，`+28,544` / 12 张量，零初始化门控保证热启动第 0 步零扰动）；
  4. `adaptive_tcm`（6 级 `TimeContextBlock1d` 并联 `AdaptiveLocalContext1d`，`+93,024` / 42 张量，`stt=1/2/4` 分别取 `k=9/5/3` 缓解短句深层 `k=59` 的 `89.8%` 补零）及原生 `nn.LayerNorm` 导出兼容（ONNX opset 17 直接生成 19 个原生 `LayerNormalization` 节点）。
  - 完整端到端与单 Stage Mermaid 架构图、Official B6 / `B6-vNext` / `B6-Large`（`29,929,136`）分模块实测参数表与四档时长（`0.25s/1.0s/3.0s/5.0s`）张量流见 [02 号架构文档第 3 节](02-architecture.md#3-第-0-层redimnet2-模型库)。
- **分类头与域不变物理**：清除 `218k` 速度扰动幽灵子中心，启用 `K=2` LSE Soft-SubCenter（`subcenter_tau=0.10`、`subcenter_div_weight=0.05`）、解析平衡点 `--auto-init-bias`、渐进间隔 `--margin-start 0.25 -> --margin-base 0.35`（`margin_ramp_frac=0.20`）+ `v4_bucket` 分桶间隔，以及 **Domain GRL（`0.05`）+ Domain-Mean Orthogonalization（`1.5`）**（保护 `Vox1-B` / 跨语种鲁棒性）。
- **16×A800 正式训练观测（`launch_v4_b6vnext_16gpu.sh`，任务 `t-20261217071410-j2zvd`）**：
  - 4 epoch × 2,000 steps = **`8,000` 步**，`peak_lr=4e-4 -> min_lr=1e-5`（`warmup=400`，`head_lr_mult=2.0`），分体梯度裁剪（backbone `8.0` / head `12.0`）、`SyncBN 1D`、`grad_accum=2`、`--no-bn-freeze`、`ema_v4`（`decay=0.9975` 直接拷贝 BN buffer）、六域配比 `0.22,0.38,0.12,0.08,0.15,0.05`；
  - `train_metrics.jsonl`（164 条 all-reduced 记录）全程 **`clip_rate_bb = 0.0%`、`clip_rate_head = 0.0%`**，峰值显存 `51.07 GiB`，末步 `loss_sf2=5.2916`、`pos_cos=0.7166`、`grad_norm=4.175`；
  - **精确 BN 方差融合（`model_soup_v4.py`）**：`v4_b6vnext_soup_60ep4_40ep3_exactbn = 0.60 * v4_b6vnext_ep4 + 0.40 * v4_b6vnext_ep3`，按混合分布公式 $\sigma^2 = \sum w_i (\sigma_i^2 + (\mu_i - \mu)^2)$ 合并 BN `running_var`，无需且严禁执行 `bn_recalibrate.py`。

---

## 4. 五模型全量对决总账（`t-20261217161500-2ptq4`）

数据源：
- 5-Tier 全量对决：`/root/group-shared/voiceprint/artifacts/redimnet2/eval_varlen_v4_b6vnext_shootout/e0_four_tier_results.json`（8×A800 任务 `t-20261217161500-2ptq4`，`launch_v4_b6vnext_shootout_8gpu.sh`）
- 无偏跨课 `Elem-CrossLesson-v2`：`/root/group-shared/voiceprint/experiments/redimnet2/elem_crosslesson_v2/elem_crosslesson_v2_v4_vs_v32_eval.json`
- 标定与 `Elem-CrossLesson-v1`：`/root/group-shared/voiceprint/models/a800_2gpus/redimnet2_varlen_v4/v4_calibration_and_znorm_report.json`

### 4.1 成人整段与统一变长池（Tier 1 / Tier 2 / Tier 3，裸余弦 EER %，越低越好）

| 指标 | `v4_b6vnext_soup`（主冠军） | `v4_b6vnext_ep4`（单点次军） | `v4_b6vnext_ep4_ema` | `v32_soup_55_30_e1_15_s2` | `official_b6_lm` |
|---|---:|---:|---:|---:|---:|
| **Tier 1** `Vox1-O` / `Vox1-E` / `Vox1-H` | `0.271` / `0.421` / `0.790` | `0.266` / `0.420` / `0.788` | `0.271` / `0.421` / `0.788` | `0.287` / `0.408` / `0.764` | `0.255` / `0.409` / `0.790` |
| **Tier 1** `Vox1-B` / `VOICES` / `CN-Celeb.E` | `1.280` / **`2.772`** / `2.955` | `1.286` / `2.780` / **`2.951`** | `1.287` / `2.778` / `2.955` | `1.249` / `3.312` / `3.033` | `1.153` / `3.030` / `3.610` |
| **Tier 1** `3DSpk` Dev / Dia / Dis | `5.194` / `8.586` / `5.818` | `5.193` / **`8.573`** / `5.814` | `5.197` / `8.581` / `5.814` | **`5.140`** / `8.757` / **`5.655`** | `8.907` / `12.303` / `9.214` |
| **Tier 2** `Vox1E` VAD `0.25s` / `0.5s` / `1.0s` | `16.933` / **`10.200`** / **`2.800`** | **`16.900`** / `10.233` / `2.800` | `16.900` / `10.244` / `2.800` | `19.467` / `11.133` / `2.878` | `21.244` / `11.633` / `3.044` |
| **Tier 2** `CNC 0.5s` / `3DSpk 0.5s` / `3DSpk 3.5s` | **`10.701`** / **`16.542`** / `3.958` | `10.701` / `16.639` / `3.958` | `10.701` / `16.556` / `3.958` | `11.225` / `16.778` / **`3.667`** | `13.315` / `22.958` / `5.722` |
| **Tier 3** `BAAI_Child` VAD `0.25s` / `0.5s` / `1.0s` | **`9.708`** / **`5.417`** / `3.083` | `9.875` / `5.458` / **`3.042`** | `9.833` / `5.458` / `3.083` | `13.000` / `7.167` / `3.500` | `20.250` / `12.917` / `7.000` |
| **Pooled** `Vox1-E` / `BAAI_Child` / `50kids`（`sustained`） | **`6.27`** / `5.29` / **`18.70`** | `6.30` / **`5.27`** / `18.73` | `6.30` / `5.28` / `18.73` | `7.35` / `7.13` / `20.51` | `8.42` / `16.05` / `28.45` |

### 4.2 课堂核心业务与 `Elem-CrossLesson-v2` / `v1`（裸余弦）

| 指标 | `v4_b6vnext_soup`（主冠军） | `v4_b6vnext_ep4`（单点次军） | `v4_b6vnext_ep4_ema` | `v32_soup_55_30_e1_15_s2` | `official_b6_lm` |
|---|---:|---:|---:|---:|---:|
| **Tier 4** `50kids_full` EER / FAR@95 | **`11.91`** / **`40.47`** | `11.92` / `40.62` | `11.96` / `40.59` | `12.68` / `50.26` | `14.61` / `62.50` |
| **Tier 4** `50kids_clean` EER / FAR@95 | **`10.12`** / `36.06` | **`10.12`** / **`35.73`** | `10.13` / `35.78` | `10.78` / `45.63` | `12.78` / `57.77` |
| **Tier 4** `50kids` VAD `0.25s` / `0.5s` / `1.0s` | **`27.60`** / **`24.78`** / `19.84` | `27.71` / `24.83` / `19.84` | `27.67` / `24.83` / **`19.79`** | `29.16` / `26.67` / `20.94` | `34.90` / `31.37` / `24.29` |
| **Tier 5** `16s_concat` EER / FAR@95 | **`9.14`** / `26.29` | `9.18` / `26.37` | `9.22` / **`26.20`** | `10.00` / `26.57` | `14.00` / `43.47` |
| **Tier 5** `RTC-50%` / `whisper_-15dB` EER | `12.66` / **`20.18`** | **`12.56`** / `20.20` | `12.59` / `20.24` | `13.86` / `20.84` | `15.90` / `21.04` |
| **`Elem-v2`** Track A 无偏 EER / FAR@95 | **`3.23`** / **`1.62`** | `3.24` / `1.65` | **`3.23`** / `1.65` | `3.38` / `1.90` | `5.80` / `7.15` |
| **`Elem-v2`** Track C Child / Parent / Echo FAR@95 | **`1.62`** / `0.27` / **`0.76`** | `1.65` / `0.28` / `0.79` | `1.65` / `0.27` / `0.79` | `1.90` / **`0.24`** / `0.86` | `7.15` / `0.94` / `2.47` |
| **`Elem-v2`** Track D 真实重叠 EER / FAR@95 | **`11.06`** / `32.60` | **`11.06`** / `32.50` | **`11.06`** / **`32.33`** | `12.77` / `42.27` | `14.89` / `50.27` |
| **`Elem-v2`** Track E 回声 SIR 0 dB EER | **`3.80`** | **`3.80`** | **`3.80`** | **`3.80`** | `7.59` |
| **`Elem-v2`** Track F 同户家长 FAR@95 / EER | `35.87` / `15.28` | `36.41` / `15.36` | `36.41` / `15.36` | `32.61` / `14.13` | `27.17` / `11.33` |
| **`Elem-v2`** Track G 老化 `>=60d` / `0.35s` 短语 EER | **`2.54`** / `12.41` | `2.56` / **`12.34`** | `2.55` / `12.47` | `2.82` / `15.25` | `6.26` / `23.73` |

### 4.3 `v4_b6vnext_soup` 标定与 `nf_0928` / `nf_0913` 关键指标

- **`Elem-CrossLesson-v1` 标定增益**：裸余弦 Track A EER `4.637%`（Cross-Month `4.641%`、Track B `5.584%`、Child/Parent/Echo FAR@95 `4.253 / 0.786 / 2.118%`）→ `enroll_only_znorm`（Track A `4.651%`、Track B `5.065%`）→ **`DurationCalibrator` 叠加 `enroll_only_znorm` 后 Track A EER 降至 `3.853%`（`-0.784 pp`）**、Track B 降至 `4.724%`、Child FAR@95 降至 **`2.736%`**（`<0.5s` 桶在全局 FAR=1% 下的 FRR 由 `94.44%` 降至 `72.22%`，`0.5–1.0s` 桶由 `37.04%` 降至 `23.23%`）。
- **`50kids_clean` 域匹配 AS-Norm**：EER `10.12% -> 9.63%`，FAR@95 `36.06% -> 27.90%`（`-8.16 pp`）。
- **`nf_0928_clean` 专项**：`raw` 口径 pooled EER **`4.21%`** / FAR@95 **`3.82%`**，`trim65` 口径 `4.67%`；`insufficient_speech_rescue`（`tau=0.40`）通过 **`21/22`（`95.45%`）**，`reject_correct_rescue` 通过 **`13/13`（`100.0%`）**。
- **`nf_0913` 儿童注册防劫持闸门**：`AUC = 0.819`；Youden-J 最优工作点 `tau_delta = +0.03`（即 `guard_margin = -0.03`，`Youden J = 0.6681`）下学生放行 `23/29`（`79.31%`）、非学生拦截 `7/8`（`87.5%`，其中家长 `4/5 = 80.0%`、回声 `3/3 = 100.0%`）。

---

## 5. 官方发布产物、A800 TRT、E2E DER 与 L4 边界

权威清单：`/root/group-shared/voiceprint/experiments/redimnet2/CHAMPION_MANIFEST.json`（`schema: redimnet2_champion_manifest/v3`，更新于 `2026-12-21T06:30:00+0000`）。产物目录：`/root/group-shared/voiceprint/models/a800_2gpus/redimnet2_varlen_v4/`。

| 角色 | 产物文件 | SHA256（前 16 位） | 2026-12-17 实测结论 |
|---|---|---|---|
| **主冠军** `v4_b6vnext_soup_60ep4_40ep3_exactbn` | `v4_b6vnext_soup_60ep4_40ep3_exactbn.pt` | `699bfcd16c09d283` | 5-Tier + `Elem-v1/v2` 综合第一，精确合并 BN 方差 |
| 同上（ONNX opset 17） | `v4_b6vnext_soup_60ep4_40ep3_exactbn.waveform.onnx` | `bd75728825229c99` | 19 个原生 `LayerNormalization` 节点，7 档 `min_cos=0.99999994` |
| 同上（**A800 FP32 TRT，生产严格推荐**） | `a800_sm80_fp32/v4_b6vnext_soup_60ep4_40ep3_exactbn_fp32_a800.plan` | `c9dba8906e70e93b` | **4/4 严格门禁全过**：`min_cos=1.0`、`max\|Δ\|=1.77e-6`、3s p50 `7.682 ms` |
| 同上（A800 TF32 TRT，高速选项） | `a800_sm80_tf32/v4_b6vnext_soup_60ep4_40ep3_exactbn_tf32_a800.plan` | `1c93b7f6b70c2931` | 3/4 通过：`min_cos=0.999921`、3s p50 `5.664 ms`；单条 `9.13` 分差 `0.002283 > 0.0020` |
| 同上（零泄漏 2,400 Cohort） | `v4_b6vnext_soup_60ep4_40ep3_exactbn.matched_cohort.npz` | `0d8b51f8764c8c88` | file sha `0d8b51f8...` / cal sha `59ffe384...`，与 v1 & v2 零重叠 |
| 同上（`DurationCalibrator`） | `...duration_calibrator_elem.json` / `..._50kids.json` | `75fbbaa8107f7f17` / `969d23136a50b6af` | 5 折说话人互斥 CV 拟合 |
| **单点次军** `v4_b6vnext_ep4` | `v4_b6vnext_ep4.pt` / `.waveform.onnx` | `56571d64af4567c9` / `c6dbe2f5f24c4851` | 纯单 checkpoint 无 soup；7 档 ONNX `min_cos=0.99999988` |
| 同上（A800 TF32 TRT） | `a800_sm80_tf32_ep4/v4_b6vnext_ep4_tf32_a800.plan` | `c13d419c8e693c1e` | `min_cos=0.99993327`、`max\|Δ\|=0.0023325`、3s p50 `5.771 ms` |
| 同上（Cohort & DurationCal） | `v4_b6vnext_ep4.matched_cohort.npz` / `.duration_calibrator_{elem,50kids}.json` | `e6c6dec4a2195efc` / `4258742f...` / `935ffae2...` | 与主冠军同口径零泄漏构建 |

- **A800 FP16-v3 审计结果（拒绝作为严格生产精度）**：即使采用原生 `LayerNormalization`（opset 17），A800 TRT `10.10.0.31` FP16-v3 仍未通过严格精度门禁（`global_min_cos=0.999895 < 0.9999`、`50kids max|Δscore|=0.003805 > 0.0020`、3s p50 `6.566 ms`）；严格零漂生产须选用 **FP32 TRT**，对延迟更敏感且接受 `0.0023` 极值分差时可选 **TF32 TRT**（适配器预热后 0.25/0.5/1.0/3.0/5.0/8.0s p50 分别为 `4.800 / 4.159 / 4.458 / 5.732 / 8.259 / 11.609 ms`）。
- **端到端分离 DER 标定（`v4_e2e_diar_der_report.json`）**：在 `speaker_diarize.py` 8 条真实多人 GT 课堂录音上扫参 `--ahc-threshold`，`v4_b6vnext_soup` 在 **`--ahc-threshold 0.85`** 取得最优 `DER@0.25s = 65.90%`（`Confusion = 8.04%`、`Miss = 57.13%`、`FA = 0.73%`、`DER@0s = 68.33%`、均值预测人数 `3.62`、精确匹配 `2/8`），优于 `v32_soup` 同阈值 `66.23%`（`Confusion = 8.38%`）；在 16 条 `>16 s` 长音频稳定性检查中 `0.85` 相对旧基线 `0.70` 仅偏移 `0.60%`。
- **真机 L4 `sm_89` 边界（2026-12-21 已显式暂停/延后）**：上述已验收 `.plan` 均为 A800（`sm_80`）产物；因当前暂无多余 L4 机器，真机 1×NVIDIA-L4（`ml.gni3.3xlarge`）TRT 构建与验证实验（历史排队任务 `t-20261217035010-s4545`）已**显式暂停/延后**（状态码 `deferred_no_l4_capacity_20261221`），**A800 `sm_80` FP32 TRT 为现行唯一已验收严格生产引擎**，严禁冒充真机 L4 验收通过。
- **2026-12-21 单卡开发机与脚本收口更新**：当前开发主机为单卡 `dev_a800_1gpus`（vePFS 物理目录 `models/a800_2gpus/` 保持不改名）；已完成 `build_v32_balanced_asnorm_and_verify.py` 默认 `CUDA_VISIBLE_DEVICES=0`、`collect_sample_audio.py` 默认 `--host dev_a800_1gpus`、`launch_v4_data_prep_8gpu.sh` / `run_v4_vad_and_dedup_8gpu.py` 默认输出对齐 `varlen_v4_prep_8gpu_v2`、`eval_calibration_and_znorm.py` 可选 `--release-dir` / `--out-json` / `--v4` / `--model-specs` CLI 化，以及 `CHAMPION_MANIFEST.json` L4 延后状态同步与下游 `speaker_diarize_infer` 侧 opt-in `--use-champion-manifest` / `--champion-manifest` 接线（`speaker_diarize_infer` 已推送公司 GitLab `origin/main`，基线提交 `e5bf553`，截至 2026-12-21 实测 `159 passed, 1 skipped`）；同日主测试套实测 `470 passed`（复核：`/root/miniforge3/envs/redimnet2/bin/python -m pytest -q tests/`）。

复核清单：`cat /root/group-shared/voiceprint/experiments/redimnet2/CHAMPION_MANIFEST.json`

---

## 6. 2026-12-21 战略方向收口与共享盘清理台账

- **战略方向收口（2026-12-21 起）**：后续不再开展小学/儿童专项声纹数据采集、配额倾斜、微调、标定或儿童注册守卫优化。本文第 1–5 节与 [23 号](23-变长V32训练评测与发布总账.md) 中的小学/儿童与课堂指标严格作为带日期的历史实测证据保留，不删除也不改写。下一阶段研发重点聚焦通用/成人变长、跨语种、远场鲁棒性与 `B6-Large 256D`。
- **共享盘清理实绩（2026-12-21）**：安全清理累计释放 **105.92 GB** 实际块占用——ReDimNet2 相关目录总计降至 **11.8 GB**（`artifacts 8.5G + experiments 2.3G + models 0.98G`），`annotation_v2` 由 **194 GB** 降至 **150 GB**（`models_v80`、`models_v11`、`models_v12` 均完整留存受保护）；vePFS 物理目录 `models/a800_2gpus/` 保持原名不变。
- **清盘后留存与已删路径边界（2026-12-22 核实）**：
  - **已清理/退役（勿再按旧路径查找）**：`artifacts/redimnet2/varlen_v2_index/varlen_index.{arrow,parquet}`（仅保留元数据与 `lm1_loo_centroids/`）、V2/V3.1 过程训练目录及各训练目录下的中间 `model_ep1/ep2.pt` 与 `last_state.pt`；旧仓库内标注目录 `/root/group-shared/voiceprint/open_annotation/` 亦已退役清空。
  - **现存保留**：`experiments/redimnet2/CHAMPION_MANIFEST.json`、`varlen_v4_b6vnext_192d/{model_ep3,model_ep4}.pt`、`varlen_v4_candidates/`、`varlen_v32_adult_child_lm/model_ep3.pt`、`varlen_v32_candidates/`、`varlen_v2_e4_candidates/`、`elem_crosslesson_v2/`；`artifacts/redimnet2/{varlen_v3_index,varlen_v4_clean,varlen_v4_prep_8gpu_v2,varlen_v3_public,varlen_eval_ledger.jsonl,eval_*}/`；以及 `models/a800_2gpus/redimnet2_varlen_{v4,v32}/`。

---

## 7. 已知缺口与最终模型反查（2026-12-17）

1. **各项改进没有单独消融。** 数据提纯与去重、混响池、B6-vNext 7 处架构改动、清幽灵子中心 + K=2、语言去相关（GRL）、训练稳定化都在 V3.2 到 V4 的同一次训练里一起改动，目前只有合计效果。已单独验证的只有：精确方差 BN Soup、校准方式、TensorRT 精度、AHC 阈值、轻声测试修复、EMA/Soup 对比；课堂增强开关是跨代对照（V3.1 开、V3.2 关、V4 开）。
2. **K=2 子中心实际重合。** 反查 V4 最终分类头（328,190 个向量 = 164,095 类 x 2）：两个子中心余弦相似度中位数 0.989，100% 的类大于 0.95，小于 0.85 的为 0%。K=2 LSE 在实际上等价于 K=1；V4 的收益应归因于“删除 218,532 个变速幽灵子中心”，而不是“多子中心带来多样性”。
3. **新增架构分支的门控数值很小。** 最终权重里频域位置编码门控 `fpe.gate` 约 +-0.001 到 0.005，局部卷积缩放 `local_tcm.res_scale` 约 +-0.001 到 0.004。新分支对输出的贡献有限，V4 的收益更可能主要来自数据、增强与训练配方，需消融确认。
4. **梯度裁剪饱和 78.9% 到 0% 受阈值调整影响。** 同时把骨干/分类头裁剪阈值放宽到 8.0/12.0（V3.2 为 5.0），V4 梯度范数约 3.3 到 4.6，因此不再触发裁剪。
5. **Vox1-B。** V4 soup 为 1.280%，优于 v32_ep3（1.362%），但略差于 v32_soup（1.249%）与官方（1.153%）。
6. **建议的留一法消融：** 每组 8xA800、2,000 步（约 2 小时/组，由 16 卡 8,000 步总耗时折算，未实测）：A 旧数据清洗、B 长段增强关闭、C 旧架构、D 保留幽灵子中心、E 关闭 GRL、F 旧训练配方。尚未启动。
