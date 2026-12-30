# 02 · 架构：分层、模块职责、数据流与外部边界

上一篇：[背景与动机](01-background.md) · 下一篇：[代码走读](03-code-walkthrough.md)

这篇文档回答一组问题：这个仓库里有哪些块、它们之间的依赖方向、数据从哪进哪出、哪些部分已经冻住。目标是三个月后接手的人能凭这篇文档找到文件，知道改哪个文件会影响哪条链路，不必靠目录名去猜。

核对口径：仓库分层与外部边界按 2026-11-09 源码结构核对，第 3 节 ReDimNet2 模型架构、参数量与四档时长张量流按 2026-12-29 在 `dev_a800_1gpus:/root/code/github_repos/redimnet2-fork` 上的 PyTorch 真实实例化与前向运行实测更新。**仓库状态不写死**——HEAD 与未提交改动数用 `git rev-parse --short HEAD`、`git status --porcelain | wc -l` 查，或看自动生成的 [STATUS 第 1 节](STATUS.md)。本文引用行号的地方只对当时的提交成立，改动后按函数名重新定位。没有实际读到的内容，本文标注“未验证”，不按目录名推断。

---

## 1. 仓库体量实测

这一节看仓库有多大、力气该花在哪。数字全部来自本次 `find ... -name "*.py" | xargs wc -l` 的实测。

| 目录 | py 文件数 | 总行数 | 里面是什么 |
|---|---:|---:|---|
| `tools/` | 243 | 50,051 | 标注系统、接续包、诊断与对照工具；**行数占全仓约 64%**，是维护重心 |
| `applications/speaker_rec/` | 32 | 12,012 | 训练栈（精简 WeSpeaker）、VAD 标注、云端启动脚本、示例配方 |
| `tests/` | 20 | 4,003 | 仓库级回归测试（变长掩码、调度与启动门、词级与时长微调） |
| `redimnet2/` | 12 | 3,674 | 模型本体：声学前端、骨干、池化 |
| `scripts/` | 20 | 2,673 | 权重导出、Vox1/域外评测、词级/时长微调入口 |
| `word_ft/`、`word_ft_v3/`、`duration_ft/` | 8 / 4 / 8 | 2,153 / 808 / 1,867 | 完整字微调（v1、v3）与整数秒裁片微调两条旁线 |
| `docs/`、`.agents/`、仓库根 | 7 / 3 / 1 | 630 / 518 / 26 | 文档自检脚本、技能脚本、`hubconf.py` |
| **合计** | **358** | **78,415** | |

`tools/` 内部再拆：

| 子目录 | py 文件数 | 行数 | 说明 |
|---|---:|---:|---|
| `tools/open_annotation/` | 191 | 39,317 | 其中顶层 90 个（21,623 行）、`tests/` 78 个（13,707 行）、`gpu_vendor/` 3 个（298 行）、`legacy_snapshots/` 20 个（3,689 行） |
| `tools/ptn_resume/` | 27 | 6,700 | 主训练 47→48 接续包构建、状态门、三段证据检查、LM 冻结包与启动门 |
| `tools/lm_continuation/` | 6 | 1,293 | 历史两段接续的 CPU 准备判据（仍保留原判据，见 `readiness.py`） |
| `tools/ptn_reference/` | 11 | 1,252 | 旧参考源码的只读归档与字节身份核对（`archive/` 下 10 个旧启动文件、1,090 行） |
| `tools/ptn_diagnostics/` | 3 | 330 | 检查点量级 CPU 扫描等只读诊断 |
| `tools/` 根 | 5 | 1,159 | `task_names.py`（任务命名）、`ptn_forward_probe.py`（前向探针）、`gen_status.py`（生成 STATUS）、`annotation_progress.py`、`annotation_dashboard_server.py` |

行数最大的 10 个 py 文件（`wc -l` 排序，全仓 358 个文件里）：

| 行数 | 文件 | 一句话 |
|---:|---|---|
| 1,529 | `applications/speaker_rec/wespeaker_lite/dataset/processor.py` | 样本清单逐条取样、切窗、变速、按语音活动取段 |
| 1,470 | `applications/speaker_rec/scripts/vad/annotate_firered_offline.py` | FireRedVAD 离线逐条标注，写 RTTM 侧车 |
| 1,334 | `tools/ptn_resume/three_segment_lm_check.py` | 三段主训练 + LM 冷启动的证据合同生成与检查 |
| 1,276 | `applications/speaker_rec/examples/vox2/scripts/prepare_data.py` | 只练 VoxCeleb2 的数据准备（下载→解压→转码→清单） |
| 944 | `applications/speaker_rec/wespeaker_lite/dataset/dataset.py` | `Dataset()` 拼装、变长补零、按长度分桶 |
| 886 | `applications/speaker_rec/wespeaker_lite/bin/train.py` | 训练主程序 |
| 778 | `tools/open_annotation/union_coverage.py` | 旧结果与剩余输入的联合覆盖核对 |
| 757 | `applications/speaker_rec/scripts/vad/firered_rttm_common.py` | RTTM 读写与校验的共用件 |
| 720 | `tools/open_annotation/bounded_speed_runtime.py` | 新提速生产者的运行准入（锁、密封证明、租约） |
| 697 | `tools/ptn_resume/tests/test_three_segment_lm_check.py` | 上表的正反例测试 |

---

## 2. 五层结构与依赖方向

这一节说明谁可以 import 谁。仓库没有按包安装，靠 `PYTHONPATH` 与目录约定拼接；**依赖方向反了会在导入期直接报错**，所以先看方向。

```text
L4 文档与证据    docs/  checkpoints/reports/  docs/plans/  docs/reviews/
                 （只描述，不参与运行）
                        ▲
L3 运维与接续    tools/open_annotation/   tools/ptn_resume/   tools/lm_continuation/
                 （合同、冻结、GPU 父进程、队列、侧车、接续包、状态门）
                        ▲ 只读调用
L2 旁线实验      word_ft/  word_ft_v3/  duration_ft/  scripts/
                 （完整字微调、整数秒裁片、导出与评测）
                        ▲
L1 训练栈        applications/speaker_rec/
                 launch.sh → torchrun → wespeaker_lite/bin/train.py
                 → utils/executor.py → dataset/ → models/ → 配方 yaml
                        ▲ import
L0 模型库        redimnet2/  （只依赖 torch / torchaudio / numpy，不认识训练栈）
```

导入事实（读代码得到，不是文档约定）：

| 事实 | 证据 |
|---|---|
| `redimnet2/` 不 import 任何 `applications/` 或 `tools/` 下的东西 | `redimnet2/__init__.py:1-4` 只 import torch 与本包；`redimnet2/redimnet2.py:1-48` 只 import torch 与 `layers.*` |
| 训练栈靠 `import redimnet2` 拿到骨干 | `applications/speaker_rec/wespeaker_lite/models/speaker_model.py:17-24`：`get_speaker_model()` 只接受以 `ReDimNet2` 开头的名字，用 `getattr(redimnet2, name)` 反射 |
| 标注系统的父进程与队列代码不 import torch，也不 import 训练栈（torch 只在 worker 子进程里被 `qwen_backend` 用到） | `tools/open_annotation/contracts.py:1`（“stdlib-only helpers”）、`gpu_launch.py:116` 注释“No torch import in this parent” |
| 接续包构建器不 import 训练器 | `tools/ptn_resume/build.py:116-166` 只做文件复制与摘要，不导入 `train.py`；`build_lm_package.py:16-27` 写明 “never imports the trainer” |
| 标注系统唯一接触 torch 的地方在 worker 进程内部 | `worker.py:335` 才 `from qwen_backend import QwenBackend`；GPU 父进程与队列代码都是纯 CPU |

依赖方向的实用含义：**改 `redimnet2/` 会同时影响推理、训练、评测和所有冻结包**；改 `tools/open_annotation/` 里被合同钉住的文件会作废既有准入（见第 8 节），但不影响训练。

---

## 3. 第 0 层：`redimnet2/` 模型库

这一节把 ReDimNet2 拆开讲透：一段 `16 kHz` 语音怎样经过声学前端、6 级 2D↔1D 维度重塑骨干和注意力统计池化变成固定维度的说话人向量，Official B6、现役主冠军 V4 `B6-vNext` 与下一代 `B6-Large` 各自精确有多少参数，为什么极短语音（`0.25 s`）在深层会遇到大核补零问题，以及变长批处理为什么必须把掩码一路传到池化层。

### 3.1 对外入口与模型配置

| 入口 | 位置 | 输入 | 输出 | 说明 |
|---|---|---|---|---|
| `load_custom(model_name, train_type, dataset)` | `redimnet2/__init__.py` | 型号/阶段/数据集三字符串 | 已 `eval()` 的 `ReDimNet2Wrap` | 从 GitHub Release 下载 `{model}-{dataset}-{train_type}.pt`，用文件里的 `model_config` 自描述实例化，`missing_keys`/`unexpected_keys` 非空即抛错 |
| `from_pretrained(...)` / `redimnet2(...)` / `hubconf.redimnet2(...)` | `redimnet2/__init__.py`、`hubconf.py` | 同上 | 同上 | 三个名字同一行为；`hubconf.py` 是 `torch.hub` 的入口壳 |
| `ReDimNet2Wrap(**model_config)` | `redimnet2/redimnet2.py` | 配置字典 | `nn.Module` | 训练与自定义实验的正式入口，`ReDimNet2Custom` 是它的别名 |
| `b6_legacy_config()` / `b6_vnext_config()` / `b6_large_config()` | `redimnet2/v4_configs.py` | 可选覆写参数 | `model_config` 字典 | 仓库内置的 B6 三代权威配置构造器（对应 Official B6、`B6-vNext`、`B6-Large`） |
| `load_warmstart_b6_vnext(model, ckpt_or_sd, ...)` | `redimnet2/v4_configs.py` | 目标模型与旧 B6 权重 | 加载统计字典 | 将传统 B6/V3.2 权重无损热启动到 `B6-vNext`（见第 3.6.5 节） |

**外部边界**：`load_custom` 的权重来源是硬编码的 GitHub Release 地址，离线机器上必然失败；这是对“公开权重”的边界，不是故障。仓库内训练、导出和评测直接用 `ReDimNet2Wrap(**cfg)` 构造并加载本地权重。另外，历史小规格型号 `B0–B5` 不在 `redimnet2/` 包内内置字典，仍只在训练配方 YAML 或检查点的 `model_config` 中定义；现役 B6 三代配置统一收口在 `redimnet2/v4_configs.py`。

### 3.2 端到端数据流与训练/推理分流

ReDimNet2 的核心思路并不复杂：语音频谱是一张二维图（频率轴 × 时间轴），**2D 卷积**擅长提取局部频带纹路和共振峰结构，**1D 序列模块**擅长跨很长时间捕捉说话人的整体韵律与长期声道特征。传统网络往往把 2D 和 1D 简单串成前后两半，而 ReDimNet2 维护一个统一时间基准 `T₀` 的**共享 1D 公共特征池 `outputs_1d`**（每个元素形状均为 `[B, 4608, T₀]`）。`stage0` 到 `stage5` 之间**没有直接的 2D 前向直连**，而是顺序循环 6 轮：每级通过 `weigth1d` 从 `outputs_1d` 读入此前全部特征，在 2D 降采样后的紧凑时间轴上完成卷积与 1D 上下文建模，再用 `MaskResample` 还原回 `T₀` 追加进 `outputs_1d`，最后由 `fin_wght1d` 一次性融合全部 7 路（`stem` 与 6 个 Stage）。

下面这张图展示现役主冠军 **V4 `B6-vNext`** 从原始波形到 192 维向量的完整路径，以及训练期附加头与推理期导出的清晰边界：

```mermaid
flowchart TD
    WAV["16 kHz 单声道波形 [B, T_wav]"]
    MEL["TFMelBanks: 72-Mel + Gated CMN"]
    ALIGN["截断时间维至 time_stride=4 整数倍 T0"]
    STEM["Stem: 3x3 卷积 + LN + to1d + MaskedGN"]
    POOL["共享 1D 特征池 outputs_1d [B, 4608, T0]"]
    STAGE["Stage i=0..5 顺序循环 (2D↔1D，无 2D 直连)"]
    FINW["fin_wght1d: 融合全部 7 路 [B, 4608, T0]"]
    HEAD["fin_to2d -> head 1x1 -> [B, 2016, T0]"]
    ASTP["ASTP 全局上下文池化 -> [B, 4032]"]
    EMB["MaskedBN1d -> Linear -> 192D 向量"]

    WAV --> MEL --> ALIGN --> STEM
    STEM -->|"初始写入第 1 路"| POOL
    POOL -->|"weigth1d 读前 i+1 路"| STAGE
    STAGE -->|"还原至 T0 后 append (6 轮)"| POOL
    POOL -->|"读齐 7 路 (Stem+stage0..5)"| FINW
    FINW --> HEAD --> ASTP --> EMB

    subgraph TRAIN_BRANCH["训练期分支 (推理导出时完全卸载)"]
        direction TB
        SF2["SphereFace2 K=2 (328,190 子中心)"]
        GRL["Domain GRL (0.05) + 域正交化 (1.5)"]
    end

    subgraph INFER_BRANCH["推理期导出路径"]
        direction TB
        ONNX["ONNX opset 17 (纯骨干，19 个原生 LN)"]
        TRT["A800 FP32 TRT (3s p50 = 7.682 ms)"]
        ONNX --> TRT
    end

    EMB -. "仅训练期" .-> SF2
    EMB -. "仅训练期" .-> GRL
    EMB --> ONNX
```

前端与主干的关键超参：声学前端采用 `win=400`（`25 ms`）、`hop=160`（`10 ms`）、`nfft=512`、`72-Mel`（`20–7600 Hz`），V4 开启 `fix_mel_grid` 与 `gated_cmn`（`T_half=40`）；骨干末尾 `fin_to2d` 将 `[B, 4608, T₀]` 还原为 `[B, 512, 9, T₀]` 后经 `head`（`Conv2d(512→224, 1×1)`）展平为 `[B, 2016, T₀]` 送入 `ASTP`（拼接全局均值与标准差得 `6,048` 维再打注意力权重）。

配置默认值位于 `ReDimNet2Wrap.__init__` 签名（`redimnet2/redimnet2.py`）：`F=72`、`C=24`、`embed_dim=192`、`pooling_func=ASTP`、`feat_type=pt`、`global_context_att=True`、`hop_length=160`。正式 B6 配方将其覆盖为 `C=64`、`out_channels=224`、`return_2d_output=True`、`agg_gnorm=True`、`feat_type=tf`；V4 `B6-vNext` 在此基础上以可选开关启用 `fix_mel_grid=True`、`gated_cmn=True`、`use_freq_pos_enc=zero_init` 与 `adaptive_tcm=True`。

### 3.3 单个 Stage 内部微解剖：2D↔1D 变身与 `TimeContextBlock1d`

骨干里的 `stage0` 到 `stage5` 遵循同一套 7 步结构。每个 Stage 的入口都会从公共特征池 `outputs_1d` 读取之前所有阶段（含 `stem`）保留在 `T₀` 分辨率上的 1D 特征，完成一轮“2D 降采样与残差提取 → 1D 多尺度时间建模 → 上采样回到 `T₀`”，再把结果追加进 `outputs_1d` 供后续 Stage 与最终 `fin_wght1d` 读取：

```mermaid
flowchart TD
    IN["共享 1D 特征池 outputs_1d: 前 N 路 [B, 4608, T0]"]
    S1["1. weigth1d: 沿路径维 Softmax 逐通道加权求和 -> [B, 4608, T0]"]
    S2["2. MaskedTo2d (+ V4 ZeroInitFreqEncoder): 重塑 [B, c, f, T0]，加 gate*freq_emb"]
    S3["3. MaskDownConv2d: kernel=stride=(sf, stt)，输出 [B, sf*c*exp, f/sf, T0/stt]"]
    S4["4. N 个 ResBasicBlock (use_fwSE=False) + exp!=1 时 1x1+BN 压回 c"]
    S5["5. MaskedTo1d: 无损展平回 1D [B, 4608, T0/stt] (恒有 c*f=4608)"]

    subgraph S6["6. TimeContextBlock1d (外层 4608 维残差跳跃)"]
        direction TB
        RED["red_dim_conv: Conv1d(4608->hC, 1) + LayerNorm(hC)"]
        MAIN["主路 tcm: 4x ConvNeXt(k=7,19,31,59) + 4H TransformerEncoderLayer"]
        V4B["V4 旁路 AdaptiveLocalContext1d: DWConv(k=9/5/3)->MaskedBN1d->GELU->PWConv*res_scale"]
        ADD_HC["hC 维并联相加: tcm + local_tcm (热启动第 0 步 res_scale=0)"]
        EXP["exp_dim_conv: Conv1d(hC->4608, 1)"]
        ADD_SKIP["4608 维残差相加 (+): skip + exp_dim_conv"]
        RED --> MAIN --> ADD_HC
        RED --> V4B --> ADD_HC
        ADD_HC --> EXP --> ADD_SKIP
    end

    S7["7. MaskResample(stt) + MaskedGroupNorm: 还原 [B, 4608, T0]，append 回 outputs_1d"]

    IN --> S1 --> S2 --> S3 --> S4 --> S5
    S5 --> RED
    S5 -->|"外层 4608 维 skip 残差"| ADD_SKIP
    ADD_SKIP --> S7
```

单 Stage 内部 7 步的关键实现细节（对应 `redimnet2/redimnet2.py`、`redimnet2/layers/redim_structural.py`、`redimnet2/layers/blocks.py` 与 `redimnet2/layers/resblocks.py`）：

1. **`weigth1d` 多尺度读取**：`weigth1d` 为上游源码保留的类名拼写（非笔误）。它把可学习参数 `w`（形状 `[1, N, 4608, 1]`）沿路径维做 `softmax`，再对 `outputs_1d` 中前 `N` 路历史特征逐通道加权求和；随着 Stage 推进，输入路数 `N` 依次为 `1, 2, 3, 4, 5, 6`（`stage0` 仅读 `stem` 1 路，不学习权重；`stage1..5` 对 4,608 个通道分别学习路径权重）。
2. **`MaskedTo2d` 与 `ZeroInitFreqEncoder`**：将 `[B, 4608, T₀]` 重塑为进入本级时的 `[B, c, f, T₀]`。V4 把频域位置编码直接挂在 `MaskedTo2d` 内部作为子属性 `fpe`，执行 `x + gate * freq_emb`，从而不改变外层 `stage{i}` 的顺序键位。
3. **`MaskDownConv2d` 时频联合下采样**：因为入口特征的时间长度恒为 `T₀`，卷积核与步长直接取 `(sf, stt)`（`sf` 是本级频域增量步长，`stt` 是截至本级的**累积时间步长**），一步把时间降到 `T₀ / stt`、频率降到 `f / sf`，同时把通道数映射到 `sf × c × conv_exp`。
4. **`ResBasicBlock` 与 `conv_exp` 通道回收**：每个 Stage 串联 `3, 4, 5, 5, 4, 3` 个 `ResBasicBlock`。B6 采用 `block_2d_type=basic_resnet`（`use_fwSE=False`，无频率维 SE 模块）和 `group_divisor=1`（`3×3` 卷积为深度卷积 `groups=outc`），块内真实前向顺序为 **`DW 3×3 → PW 1×1 → ReLU → MaskedBN2d(bn1) → DW 3×3 → PW 1×1 → MaskedBN2d(bn2) → (+skip) → ReLU`**（注意第一段是**先 `ReLU` 后 `bn1`**）。当 `conv_exp != 1` 时，块尾追加一层 `Conv2d(int(c*conv_exp)→c, 1×1) + MaskedBatchNorm2d(c)`，把通道数准确压回 `c`。
5. **`MaskedTo1d` 无损展平**：把 `[B, c, f, T₀/stt]` 展平为 `[B, c×f, T₀/stt]`，准备送入 1D 时间建模模块。
6. **`TimeContextBlock1d`（及 V4 旁路与 `B6-Large` 对比）**：入口 4,608 维特征先保留外层残差 `skip`，同时经 `red_dim_conv`（`Conv1d(4608→hC, 1) + LayerNorm(hC)`）压到低维瓶颈 `hC`（`[72, 72, 96, 96, 144, 192]`）。主路 `tcm`（`block_1d_type=conv+att`）依次过 4 个多尺度 `ConvNeXtLikeBlock`（核长固定 `k=7, 19, 31, 59`）与 1 个 4 头 **`TransformerEncoderLayer`**（Post-LN，无 RoPE、无 QK-Norm）；V4 并联接入 `AdaptiveLocalContext1d`（`DWConv → MaskedBN1d → GELU → PWConv * res_scale`）短窗分支，在 `hC` 维相加后经 `exp_dim_conv`（`Conv1d(hC→4608, 1)`）升回 4,608 维，并与外层 `skip` 相加。作为对照，**`B6-Large`** 使用 `v2_conv+att`（`TimeContextBlock1dV2`），主路卷积核按步幅原生缩放（`[7,19,31,59] → [5,11,17,31] → [3,5,9,15]`，物理感受野恒定约 `0.60 s`），注意力层同步换用带时间维旋转位置编码（RoPE）的 **`TransformerEncoderLayerV2`**。
7. **`MaskResample(stt) + MaskedGroupNorm`**：把 `[B, 4608, T₀/stt]` 的时间维沿最近邻放大 `stt` 倍回到 `T₀`，经带掩码组归一化后追加进 `outputs_1d`。

### 3.4 三代配置与实测精确参数表

以下全部参数量均由 `dev_a800_1gpus` 上 `/root/miniforge3/envs/redimnet2/bin/python` 真实构造 `ReDimNet2Wrap(**cfg)` 后逐模块精确统计得出（不含训练期分类头）。

#### 3.4.1 Official B6、V4 `B6-vNext` 与 V4 `B6-Large` 全量参数对照

| 模块 / 配置项 | Official B6 (`b6_legacy_config`) | V4 `B6-vNext` (`b6_vnext_config`，现役主冠军) | V4 `B6-Large` (`b6_large_config`) |
|---|---:|---:|---:|
| 核心规格 `(F, C, out_channels, embed_dim)` | `(72, 64, 224, 192)` | `(72, 64, 224, 192)` | `(80, 96, 256, 256)` |
| 1D 守恒通道数 `C × F` | `4,608` | `4,608` | `7,680` |
| 1D 时序块类型 `block_1d_type` | `conv+att` | `conv+att` + `adaptive_tcm` | `v2_conv+att` (`TimeContextBlock1dV2`) |
| 前端 `spec` (`TFMelBanks`) | `0` | `72` | `80` |
| `backbone.stem` | `768` | `768` | `1,152` |
| `backbone.stem_gnorm` | `9,216` | `9,216` | `15,360` |
| `backbone.stage0` | `992,136` | `1,003,000` (`+10,864`) | `2,590,008` (`2.590 M`) |
| `backbone.stage1` | `1,331,656` | `1,342,520` (`+10,864`) | `3,342,744` (`3.343 M`) |
| `backbone.stage2` | `1,738,464` | `1,753,376` (`+14,912`) | `4,378,528` (`4.379 M`) |
| `backbone.stage3` | `1,710,432` | `1,725,344` (`+14,912`) | `4,312,672` (`4.313 M`) |
| `backbone.stage4` | `1,958,736` | `1,985,488` (`+26,752`) | `5,154,384` (`5.154 M`) |
| `backbone.stage5` | `2,753,984` | `2,797,248` (`+43,264`) | `7,248,960` (`7.249 M`) |
| 6 个 Stage 参数小计 | `10,485,408` | `10,606,976` (`+121,568`) | `27,027,296` |
| `backbone.fin_wght1d` | `32,256` | `32,256` | `53,760` |
| `backbone.head` | `114,912` | `114,912` | `196,864` |
| **骨干 `backbone` 合计** | **`10,642,560`** | **`10,764,128`** | **`27,294,432`** |
| 池化 `pool` (`ASTP`) | `1,034,336` | `1,034,336` | `1,313,408` |
| 池化后 `bn` (`MaskedBatchNorm1d`) | `8,064` | `8,064` | `10,240` |
| 线性头 `linear` (`4032→192` / `5120→256`) | `774,336` | `774,336` | `1,310,976` |
| **模型总参数量** | **`12,459,296` (`12.459 M`)** | **`12,580,936` (`12.581 M`)** | **`29,929,136` (`29.929 M`)** |

#### 3.4.2 V4 `B6-vNext` 精确新增参数拆解（`+121,640` / `+0.98%` / `55` 张量）

相对 Official B6，V4 `B6-vNext` 仅多出 **55 个可训练张量、共 `121,640` 个参数**（增幅 `+0.98%`），且全部采用零冲击热启动设计：

| 新增组件 | 挂载位置 | 张量数 | 精确参数量 | 参数组成与热启动初值 |
|---|---|---:|---:|---|
| `spec.cmn_global_mean` | `TFMelBanks`（`gated_cmn=True`, `T_half=40`） | `1` | `+72` | 72 维可学习全局 Log-Mel 均值向量，热启动前用真实语料均值初始化 |
| `ZeroInitFreqEncoder` | 6 个 `stage{0..5}` 各自的 `MaskedTo2d.fpe` | `12` | `+28,544` | 6 组正弦初始化 `freq_emb`（`6 × 4,608 = 27,648`）+ 6 组零初始化门控 `gate`（`64+64+128+128+256+256 = 896`） |
| `AdaptiveLocalContext1d` | 6 个 `stage{0..5}` 各自的 `TimeContextBlock1d.local_tcm` | `42` | `+93,024` | 每级 7 张量（`dwconv` 权偏 + `MaskedBN1d` 权偏 + `pwconv` 权偏 + 零初始化 `res_scale`）；6 级依次为 `6,192 + 6,192 + 10,176 + 10,176 + 21,888 + 38,400` |
| **新增总计** | — | **`55`** | **`+121,640`** | 占总参 `+0.98%`，零键位平移 |

> **与最终权重反查的边界说明**：按 [24 号总账第 7 节](24-V4全系统红队修复与B6vNext发布总账.md) 及主冠军权重 `v4_b6vnext_soup_60ep4_40ep3_exactbn.pt` 的实测反查，训练结束后全部 6 级 `fpe.gate` 满足 `|gate| <= 0.0046`（实测极值 `0.00456`）、`local_tcm.res_scale` 满足 `|res_scale| <= 0.0041`（实测极值 `0.00408`），幅度很小；因此 V4 相对 V3.2 的整体性能提升为架构、数据提纯、增强与训练配方的联合收益，新分支的独立架构净贡献仍待单变量消融确认。

### 3.5 6-Stage 逐层配置与四档时长实测张量流

#### 3.5.1 B6 / `B6-vNext` 6-Stage 逐层参数与步幅配置

| Stage | `stages_setup` 局部 `(sf, st)` | `MaskDownConv2d` 实际 `(sf, stt)` | 入口 `(c, f)` (`MaskedTo2d`) | 降采样后 `(c, f)` | `ResBasicBlock` 块数 × `conv_exp` | 1D 瓶颈 `hC` (`4608 / red`) | V4 `local_tcm` 核长与物理窗长 |
|---|---|---|---|---|---:|---:|---|
| `stage0` | `(1, 1)` | `(1, 1)` | `(64, 72)` | `(64, 72)` | `3 × 3.0` (`192ch`) | `72` (`/64`) | `k=9`（`90 ms`） |
| `stage1` | `(2, 1)` | `(2, 1)` | `(64, 72)` | `(128, 36)` | `4 × 2.0` (`256ch`) | `72` (`/64`) | `k=9`（`90 ms`） |
| `stage2` | `(1, 2)` | `(1, 2)` | `(128, 36)` | `(128, 36)` | `5 × 2.0` (`256ch`) | `96` (`/48`) | `k=5`（`100 ms`） |
| `stage3` | `(2, 1)` | `(2, 2)` | `(128, 36)` | `(256, 18)` | `5 × 1.0` (`256ch`) | `96` (`/48`) | `k=5`（`100 ms`） |
| `stage4` | `(1, 2)` | `(1, 4)` | `(256, 18)` | `(256, 18)` | `4 × 0.75` (`192ch`) | `144` (`/32`) | `k=3`（`120 ms`） |
| `stage5` | `(2, 1)` | `(2, 4)` | `(256, 18)` | `(512, 9)` | `3 × 0.5` (`256ch`) | `192` (`/24`) | `k=3`（`120 ms`） |

#### 3.5.2 四档真实时长（`0.25 s` / `1.0 s` / `3.0 s` / `5.0 s`）端到端张量流实测

下表由 `ReDimNet2Wrap(**b6_vnext_config()).eval()` 在 `batch=1`、`16 kHz` 下实际前向测得：

| 流水线节点 | `0.25 s`（`4,000` 点） | `1.0 s`（`16,000` 点） | `3.0 s`（`48,000` 点） | `5.0 s`（`80,000` 点） |
|---|---|---|---|---|
| `TFMelBanks` 输出 | `(1, 72, 24)` | `(1, 72, 99)` | `(1, 72, 299)` | `(1, 72, 499)` |
| `Stem` 输出（对齐 `time_stride=4` 得 `T₀`） | `(1, 4608, 24)` | `(1, 4608, 96)` | `(1, 4608, 296)` | `(1, 4608, 496)` |
| `stage0` 降采样后 2D 形状（`stt=1`） | `(1, 192, 72, 24)` | `(1, 192, 72, 96)` | `(1, 192, 72, 296)` | `(1, 192, 72, 496)` |
| `stage1` 降采样后 2D 形状（`stt=1`） | `(1, 256, 36, 24)` | `(1, 256, 36, 96)` | `(1, 256, 36, 296)` | `(1, 256, 36, 496)` |
| `stage2` 降采样后 2D 形状（`stt=2`） | `(1, 256, 36, 12)` | `(1, 256, 36, 48)` | `(1, 256, 36, 148)` | `(1, 256, 36, 248)` |
| `stage3` 降采样后 2D 形状（`stt=2`） | `(1, 256, 18, 12)` | `(1, 256, 18, 48)` | `(1, 256, 18, 148)` | `(1, 256, 18, 248)` |
| `stage4` 降采样后 2D 形状（`stt=4`） | `(1, 192, 18, 6)` | `(1, 192, 18, 24)` | `(1, 192, 18, 74)` | `(1, 192, 18, 124)` |
| `stage5` 降采样后 2D 形状（`stt=4`） | `(1, 256, 9, 6)` | `(1, 256, 9, 24)` | `(1, 256, 9, 74)` | `(1, 256, 9, 124)` |
| `fin_wght1d`（7 路聚合） | `(1, 4608, 24)` | `(1, 4608, 96)` | `(1, 4608, 296)` | `(1, 4608, 496)` |
| `fin_to2d` → `head` (`1×1` 卷积) | `(1, 224, 9, 24)` | `(1, 224, 9, 96)` | `(1, 224, 9, 296)` | `(1, 224, 9, 496)` |
| `ASTP` 输出（加权均值 + 标准差） | `(1, 4032)` | `(1, 4032)` | `(1, 4032)` | `(1, 4032)` |
| `MaskedBN1d` → `Linear` 最终向量 | `(1, 192)` | `(1, 192)` | `(1, 192)` | `(1, 192)` |

### 3.6 关键设计原理拆解

#### 3.6.1 `C × F ≡ 4,608` 守恒定律

观察第 3.5.1 节的 `(c, f)` 演变：每当频率维减半（`sf=2`），通道数就翻倍（`c ← 2c`），因此 6 个 Stage 全程严格满足：

`64 × 72 = 128 × 36 = 256 × 18 = 512 × 9 = 4,608`

（在 `B6-Large` 中则是 `96 × 80 = 192 × 40 = 384 × 20 = 768 × 10 = 7,680`。）正是因为这个乘积守恒，所有 Stage 展平回 1D 后通道数完全一致，无需任何投影就能直接装进同一个 `outputs_1d` 特征池里做跨层 `weigth1d` 加权求和；也无需额外计算就能在下一级里无损折回对应的 2D 频带网格。

#### 3.6.2 为什么 `0.25 s` 短句在 `stage4/5` 会遇到 `89.8%` 补零，以及 V4 怎么解决

从第 3.5.2 节的实测张量形状可以直接算出这个问题：
- 一段 `0.25 s` 语音经过 `TFMelBanks` 得到 `24` 帧，到了 `stage4` 和 `stage5`（累积时间步长 `stt=4`，每帧代表 `40 ms`）时，整个时间序列**只剩 `6` 帧**。
- 原版 `TimeContextBlock1d` 主路里的第 4 个 `ConvNeXtLikeBlock` 卷积核长度固定为 `k=59`（且 `padding=same`），在 `stt=4` 时对应 `2.36 s` 的物理窗口。把这个 `59` 格长的卷积核居中压在只有 `6` 帧的序列上，每帧有效采样只有 `6` 个位置，其余 `53` 个位置全是补零，**补零占比高达 `53 / 59 = 89.8%`**。
- **V4 `B6-vNext` 的解法（热启动兼容）**：在不改动原有 4 个大核键位的前提下，在每个 `TimeContextBlock1d` 里并联一条 `AdaptiveLocalContext1d`（`local_tcm`）深度可分离短窗分支，按累积步幅 `stt` 动态定核——`stt=1 → k=9 (90 ms)`、`stt=2 → k=5 (100 ms)`、`stt=4 → k=3 (120 ms)`。这样哪怕在 `0.25 s` 的 `stage4/5`（6 帧）上，局部核 `k=3` 也能完整落在真实语音帧内。
- **V4 `B6-Large` 的解法（从头训练）**：启用 `block_1d_type=v2_conv+att`，直接进入 `TimeContextBlock1dV2`，通过 `_scale_kernels_by_stride(time_stride)` 将主路 4 个卷积核按步幅原生缩放为奇数核：`stt=1` 保持 `[7, 19, 31, 59]`（最大物理窗 `0.59 s`）、`stt=2` 缩至 `[5, 11, 17, 31]`（`0.62 s`）、`stt=4` 缩至 `[3, 5, 9, 15]`（`0.60 s`），在三级步幅下把最长物理感受野恒定在约 `0.60 s`，不再需要额外短窗旁路（`b6_large_config` 默认 `adaptive_tcm=False`）；同时主路注意力层由不带位置编码的 `TransformerEncoderLayer` 换为带时间维旋转位置编码（RoPE）的 `TransformerEncoderLayerV2`。

#### 3.6.3 前端 `fix_mel_grid` 与 `Gated CMN`

- **`fix_mel_grid=True`**（`redimnet2/layers/features_tf.py`）：旧实现用 `np.linspace(0, sr // 2, nfft)` 估算 DFT 频点，导致相邻频格偏大、在 Nyquist 边界产生 `31.25 Hz` 漂移；开启后改为精确物理频点 `k × sr / (2 × nfft)`，消除高频滤波错位。
- **`gated_cmn=True`**（`T_half=40` 帧，即 `0.40 s`）：常规 CMN 直接减去整句自身均值，句子够长（`>=3 s`）时能去信道偏置，但遇到 `0.25 s` 单音节短句时会把说话人本身的静态共振峰包络一并减掉。门控 CMN 用权重 `g = T / (T + 40)` 把句内均值与可学习全局语料均值 `cmn_global_mean` 混合：短句更多减去全局基线以保留静态声道特征，长句自动平滑过渡到常规 CMN。

#### 3.6.4 `ASTP` 全局上下文注意力机制

`head` 输出 `[B, 224, 9, T₀]`，进入 `ASTP`（`redimnet2/layers/poolings.py`）先展平为 `[B, 2016, T₀]`。在开启 `global_context_att=True` 时，每一帧不是孤立打分，而是先在真实有效帧上计算整句的全局均值与无偏标准差，与当前帧特征沿通道维拼成 **`3 × 2,016 = 6,048` 维**，再依次通过 `Conv1d(6048→128, 1) → Tanh → Conv1d(128→2016, 1) → Softmax` 为每个通道的每一帧生成注意力权重。最后在 FP32 下用两遍中心方差公式算出加权均值与加权标准差并拼接成 `[B, 4032]`，避免半精度下 `E[x²] - E[x]²` 引起的数值抵消。

#### 3.6.5 零冲击热启动契约（`load_warmstart_b6_vnext`）

从已训好的旧 B6 或 V3.2 权重热启动到 V4 `B6-vNext` 时，必须保证第 0 步前向输出不发生剧烈跳变：
- **零键位平移**：`ZeroInitFreqEncoder` 挂在 `MaskedTo2d.fpe` 内部、`AdaptiveLocalContext1d` 挂在 `TimeContextBlock1d.local_tcm` 内部，原有 `stage{0..5}` 的顺序层编号完全不变。
- **零初值门控**：`ZeroInitFreqEncoder.gate` 与 `AdaptiveLocalContext1d.res_scale` 均初始化为全 `0`，热启动第 0 步两条新分支对隐状态贡献严格为 `0`。
- **严格校验与维数扩展**：`load_warmstart_b6_vnext(..., strict_check=True)` 会校验旧权重没有多余键，且缺失键**只能**属于 `spec.cmn_global_mean`、`.fpe.`、`.local_tcm.`（以及 `keep_new_mel_grid=True` 时保留新频格的 `spec.torchfbank.2.melbanks_pt`）；若目标 `embed_dim` 从 `192` 扩到 `256`，则前 192 行原样拷贝、多出的 64 行按极小幅度（默认 `1e-3`）初始化。

### 3.7 掩码契约：三处要同时成立

这是全仓最容易改错的地方。传 `lengths` 之后，掩码要一路穿到池化，任何一处漏掉都会静默改变结果（不是报错）。

| 环节 | 位置 | 职责 |
|---|---|---|
| 生成 | `layers/masking.py` `make_sample_mask` | `(B,)` 真实采样点数 → `(B, 1, T)` 的 0/1 掩码 |
| 前端 | `layers/features.py`、`layers/features_tf.py` 的 `forward(x, mask=None)` | 归一化、预加重、均值与门控 CMN 统计都只在真实样本上算 |
| 骨干入口 | `redimnet2/redimnet2.py` `ReDimNet2.forward` | 时间维统一**截断**到 `time_stride` 整数倍；掩码同步截（用 `...` 保留最后一维） |
| 下采样与上采样 | `layers/masking.py` `downsample_frame_mask`、`MaskDownConv2d`、`MaskResample` | 每次时间步长变化时掩码同步缩放 |
| 归一化 | `layers/masking.py` `MaskedBatchNorm{1,2}d`、`MaskedGroupNorm` | 批归一化与组归一化只统计真实帧 |
| 池化 | `layers/poolings.py` `ASTP.forward` | 上下文均值/方差、注意力 logits（补零处置 `-inf`）、加权矩都排除补零帧 |
| 截断一致性 | `redimnet2/redimnet2.py` `ReDimNet2Wrap.forward` | 提前把 `(x, mask)` 一起截到 `time_stride` 整数倍，避免骨干里两条分支帧数不同 |

代码注释与回归测试记录了两条重要边界：

1. **“传了 `lengths`”不等于“和逐条推理逐位相同”**。只要批里有补零，边界帧会进入卷积感受野，余弦会落在 `0.92–0.98`（`redimnet2/redimnet2.py` 实测记录与 `tests/test_varlen_masking.py` 下限），不能写成 `1.0`。
2. **补零却不传 `lengths`** 是错误用法，同一说话人的余弦会掉到 `0.325` 量级（`tests/test_varlen_masking.py`）。

### 3.8 池化、训练分类头与推理导出边界

| 模块 | 位置 | 作用与阶段边界 |
|---|---|---|
| `ASTP` | `redimnet2/layers/poolings.py` | 默认注意力统计池化，支持 `mask_aware=True` 与 FP32 两遍中心方差，有/无掩码两路均按无偏方差对齐 |
| `TAP`/`TMAP`/`TSDP`/`TSTP`/`MHASTP`/`MQMHASTP` | `redimnet2/layers/poolings.py` | 其它可选池化，配方可替换 |
| 训练期分类头与域约束 | `applications/speaker_rec/wespeaker_lite/models/projections.py` 与 `tools/varlen_train/` | 不属于 `redimnet2/`。三语料官方配方使用 `SphereFace2`；V4 `B6-vNext` 正式训练使用 `SphereFace2` + `K=2` LSE Soft-SubCenter（`328,190` 有效子中心模板）+ `Domain GRL (0.05)` + `类心域均值正交化 (1.5)`（训练栈亦支持 `SubCenter ArcFace` 等其他投影头） |
| 推理期导出产物 | `scripts/export_onnx_v4.py` | **完全卸载训练分类头与域对抗分支**，只导出 `TFMelBanks + ReDimNet2 + ASTP + MaskedBN1d + Linear`；产出 ONNX opset 17（含 19 个原生 `LayerNormalization` 节点）并编译为 A800 `sm_80` FP32 TensorRT 引擎（3 s 推理 `p50 = 7.682 ms`，4/4 严格数值验收通过，详见 [24 号总账](24-V4全系统红队修复与B6vNext发布总账.md)） |

这条边界的作用很明确：`redimnet2/` 到 embedding 为止，**“embedding 之后算什么损失”属于训练栈**。导出的推理权重、ONNX 与 TensorRT 引擎里不含 `projection.*` 或域判别器，训练检查点里才有。

---

## 4. 第 1 层：`applications/speaker_rec/` 训练栈

这一节说明一次训练从执行命令到写出 `model_N.pt` 中间经过哪些环节。

### 4.1 启动与进程模型

```text
applications/speaker_rec/launch.sh <config.yaml> [num_gpus] [overrides...]
  ├─ 解析 Python 解释器：REDIMNET2_PYTHON → REDIMNET2_ENV → 名为 redimnet2 的 conda 环境 → PATH   (launch.sh:34-60)
  ├─ 从同一环境取 torchrun（避免 python 与 torchrun 来自两个环境）                              (launch.sh:107-113)
  └─ torchrun --nproc_per_node=N wespeaker_lite/bin/train.py --config <yaml> ...                  (launch.sh:162)
        └─ train.py 读 RANK / WORLD_SIZE / LOCAL_RANK → dist.init_process_group('nccl')            (train.py:176-186)
```

要点：

- **卡数不由配置决定**。`launch.sh` 第二个参数是唯一来源；配方里写 `gpus:` 不会被读（`official_repro_ptn.yaml:81-82` 的注释就是这么写的）。
- 每个 rank 各自读同一份样本清单，`spk2id()` 在**每个 rank 上分别**从 `utt2spk` 重建（`train.py:226-232`）——`utt2spk` 的行序决定各 rank 的类别编号，行序变了编号就不一致。
- `models/` 的创建与恢复判定之间有 `dist.barrier`（`train.py:195-207`），防止非 0 rank 先列目录、误判“没有可恢复检查点”而从第 1 轮重新开始。

### 4.2 数据面

| 步骤 | 位置 | 输入 | 输出 |
|---|---|---|---|
| 读样本清单 | `train.py:224-232` | `train_label`（`utt2spk`） | `(utt, spk)` 列表 + `spk2id_dict` |
| 组装数据集 | `dataset/dataset.py:325-510` `Dataset()` | `data_type='raw_fast'`、`data.list`、`dataset_args` | `IterableDataset` 链 |
| 逐条取样 | `dataset/processor.py:550-651`（定长）或 `:652-760`（变长） | 一行 JSON + 配置 | 波形片段 + 说话人 |
| 增强 | `dataset/augs.py:227-525`（噪声/混响/低通/编解码）、`models/mix_augs.py:27-236`（Cutmix/Mixup/MixCutUp/OverlapMix） | 波形 | 增强波形 |
| 合批 | `dataset/dataset.py:511-515`（定长）、`:600-681` `collate_varlen`（变长） | 样本列表 | `{'key','label','wav'[,'lengths']}` |
| 分桶（可选） | `dataset/dataset.py:723-898` `BucketedLengthDataset` | 数据集 | 同一长度桶内的整批 |

`collate_varlen` 产出的 batch 字典键就是训练器读取的契约：`key`（语句名）、`label`（整数类别）、`wav`（右侧补零后的波形）、以及**仅变长时存在**的 `lengths`。`executor.run_epoch` 用 `batch.get('lengths', None)` 判断走哪条路（`utils/executor.py:225-231`），所以**老配方不加这个键就完全走旧路径**。

代码里的几条硬约束（违反即抛错）：

- 打开按语音活动取段（`dataset_args.vad_segments.enable`）而不打开变长（`dataset_args.varlen.enable`）时，`Dataset()` 直接抛错（`dataset/dataset.py:353-357`），因为按语音活动取出的片段长度本来就是变的。
- 分桶打开时，`DataLoader` 的 `batch_size` 置 `None`、`drop_last` 关掉才能正常工作；留着原值会把已经成批的数据再乘一次批大小（`train.py:333-357`）。
- 每轮结束的步数上限来自 `sample_num_per_epoch // world_size // batch_size`，为 0 时直接断言失败（`train.py:371-390`），因为训练循环用 `if (i+1) == epoch_iter: break` 收尾，为 0 会永不结束。

### 4.3 优化面

| 组件 | 位置 | 关键事实 |
|---|---|---|
| 模型 + 分类头 | `train.py:448` | `SpeakerModel(backbone, projection)`；`SpeakerModel.forward` 直接转发给骨干（`models/speaker_model.py:26-36`） |
| 损失 | `train.py:596` | `getattr(torch.nn, configs['loss'])`。三语料 B6 配方用 `project_type: sphereface2`，该投影头自己算损失并返回 `(logits, loss)`（`models/projections.py:201-211`），训练器见元组就取第二项（`utils/executor.py:263-268`）。因此配方里的 `loss: CrossEntropyLoss` 在这条路上**不生效**（见 03 的可疑点清单） |
| 参数组 | `train.py:602-609` | 两组：骨干用 `optimizer_args.weight_decay`，投影头用 `loss_weight_decay_mult × weight_decay` |
| 学习率调度 | `utils/schedulers.py:97-320`；装配在 `train.py:616-640` | 纯 Python 类，不是 `torch.optim.lr_scheduler`；由**绝对迭代数**驱动（`executor.py:213-220` 每步 `scheduler.step(cur_iter)`），所以续训能自行复现轨迹 |
| 学习率缩放 | `train.py:619-633` | 默认 `lr_scaling: legacy`：配方峰值学习率会被 `world_size × batch_size / 64` 乘一遍。八卡每卡 96 条时倍率 12，配方写 0.06 实际跑 0.72（`official_repro_ptn.yaml:192` 有同样注释）。要“写多少跑多少”就写 `lr_scaling: base_lr` |
| 间隔调度 | `utils/schedulers.py:20-94` `MarginScheduler`；装配在 `train.py:641-647` | 三段式：`increase_start_epoch` 前固定 `initial_margin`，之后按 `exp` 或线性升到 `final_margin`，`fix_start_epoch` 之后固定 |
| 混合精度 | `train.py:664`、`executor.py:249-275` | `torch.cuda.amp.GradScaler(enabled=enable_amp)`；反向/更新都在 scaler 下 |
| 分布式 | `train.py:593` | `DistributedDataParallel(find_unused_parameters=False)` |
| 数值故障取证 | `executor.py:244-269` 调 `utils/numerical_failure.py` | 只在检测到非有限值时导出私有取证材料；这是 47 轮接续包替换/新增的两个文件之一（见第 6.6 节） |

### 4.4 磁盘产物

一次训练在 `exp_dir` 下写出这些东西，**外部工具（接续包、评测脚本、LM 启动门）都按这个布局读取**：

| 路径 | 内容 | 谁写 | 谁读 |
|---|---|---|---|
| `<exp_dir>/config.yaml` | 实际生效的完整配置（含推导值） | `train.py:650-654` | `scripts/eval_vox1_checkpoints.py:161`、`scripts/export_checkpoint.py:19`、LM 启动门 |
| `<exp_dir>/models/model_N.pt` | 训练检查点：`{'epoch','model','optimizer','scaler'}` 或纯 `state_dict` | `utils/checkpoint.py:141-199` | 续训扫描（`:31-56`）、LM 冷启动 |
| `<exp_dir>/models/final_model.pt` | 指向最后一轮的 12 字节软链 | 训练末尾 `train.py:778-782` | 评测脚本 |
| `<exp_dir>/spk2id.json` | 说话人名 → 类别号 | `train.py:566` 调用（定义在 `utils/utils.py:116-129`） | LM 重组分类头（`utils/utils.py:130-203`） |
| `<exp_dir>/val_log.csv` | 每轮 `vox1-eer-8s` 等指标 | 训练循环 `train.py:849`（读取在 `:394-400`） | 选轮、报告、三段证据检查 |

检查点写入是**原子**的：先写同目录 `model_N.pt.tmp.<pid>` 再 `os.replace`（`utils/checkpoint.py:186-197`），并且临时名刻意不匹配 `model_(\d+)\.pt`，免得被续训扫描当成最新轮。

### 4.5 评测面

训练过程中的验证是**每轮两次**：8 秒快评（`Vox1TestEvalDatasetSimple`，`eval_dur=8.0`）与整段全评（`Vox1TestEvalDataset`），见 `train.py:404-430`；指标计算在 `utils/executor.py:331-341`（`EER` 用 `roc_curve` + `brentq`）。

仓库级评测脚本（不训练）：

| 脚本 | 作用 |
|---|---|
| `scripts/eval_vox1_checkpoints.py` | 用给定权重在 VoxCeleb1 的 O/E/H 试验清单上算等错误率，与官方表对比 |
| `scripts/eval_ood_checkpoints.py` | 域外试验（Vox1-B、VOICES、CN-Celeb） |
| `scripts/export_checkpoint.py:19-43` | 把训练检查点剥成推理权重（只留骨干，附 `model_config`） |
| `applications/speaker_rec/scripts/cloud/evaluate_b6_mix_reproduction.sh` | 三语料复现的正式评测包装（训练权重 + 官方参考权重对比） |

**口径纪律**：`val_log.csv` 里的 `vox1-eer-8s` 只读前 8 秒，与官方整段协议的 0.26% **不是同一口径，直接相减没有意义**（AGENTS.md 第 9.1 节已写明）。要做同口径比较，只能用整段评测脚本重跑。

### 4.6 配方家族

`applications/speaker_rec/examples/` 下 32 个 yaml，按用途分三类：

| 家族 | 路径 | 用途 |
|---|---|---|
| 只练 VoxCeleb2 | `examples/vox2/recipes/redimnet2/{b0..b6}/{ptn,lm}.yaml` | 公开权重口径，b0 是冒烟首选 |
| 三语料（VB2+Vox2+CNC2） | `examples/vb2_vox2_cnc2/recipes/redimnet2/{b3,b6}/*.yaml` | 复现论文主表；`official_repro_ptn.yaml` / `official_repro_lm.yaml` 是本次正式实验的依据 |
| 变体 | 同目录 `varlen_*.yaml`、`vadseg_*.yaml` | 变长训练、按语音活动取段训练；两类开关成对打开（见 4.2） |

三语料 B6 主训练配方的关键取值（`official_repro_ptn.yaml`，行号为该文件内行号）：`data_type: raw_fast`（:16）、每卡 96 条（:18）、200 帧定长裁剪（:71）、`compile_backbone: null`（:15，本次明确关闭 `torch.compile`）、`num_epochs: 120`（:173）、`SGD lr 0.06 momentum 0.9 nesterov`（:174-179）、`project_type: sphereface2 scale 32 t 3 lanbuda 0.7`（:180-188）、`save_epoch_interval: 1`（:189）、间隔 `0.0→0.2`、第 15 轮开始升、第 30 轮固定（:87-94）。

三语料 B6 大间隔微调配方（`official_repro_lm.yaml`）：`do_lm: true`（:17）、`num_epochs: 1`（:187）、`model_ckpt: .../ptn_ha/models/model_115.pt`（:24）、`spk2id_map_path: .../ptn_ha/spk2id.json`（:25）、间隔固定 0.3（:177-183）、`save_epoch_interval: 1`（:206）。**从第 115 轮而不是第 120 轮起步**来自官方 `lm.yaml`，目录名里的 `100ep` 不是轮数依据（`official_repro_ptn.yaml:8-9` 已写明这处冲突）。

---

## 5. 第 2 层：标注系统 `tools/open_annotation/`

这一节说明逐音频标注怎么组织：谁持有 GPU、谁写盘、什么条件下才允许正式跑。这是全仓最复杂的部分，有 90 个顶层模块，但结构只有六层。

### 5.1 六层划分

| 层 | 模块 | 职责 | 是否碰 GPU |
|---|---|---|---|
| ① 来源 | `source_registry.py`、`manifest_builder.py`、`source_filter.py`、`source_clock.py` | 登记来源路径与角色、把大清单切成分片、筛出三个训练域、把十进制秒换成精确采样点 | 否 |
| ② 合同 | `contracts.py`、`engine_protocol.py`、`schema.py`、`sidecar.schema.json` | 冻结的身份与字段校验；引擎模块清单；侧车记录结构与交叉校验 | 否 |
| ③ 执行 | `gpu_launch.py`、`gpu_bootstrap.py`、`gpu_challenge.py`、`gpu_common.py`、`gpu_vendor/`、`worker.py` | 资源快照与双探针、物理卡锁、七阶段显存挑战、子进程身份、单个 worker 的主循环 | 是（仅 worker 与 bootstrap） |
| ④ 模型 | `qwen_backend.py`、`alignment_observer.py`、`normalization.py`、`native_transformers_batch.py`、`native_b1_feature_padding.py` | Qwen ASR + 强制对齐的离线封装；原生合批的文件事务；官方 B1 特征逐条取再合批 | 是（被 ③ 调用） |
| ⑤ 证据 | `sidecar.py`、`work_queue.py`、`report.py`、`audit_outputs.py`、`quality_axes.py`、`union_coverage.py`、`readonly_progress.py`、`bounded_metadata_progress.py` | 侧车不可覆盖发布、分片领取与完成位图、跑后核对、联合覆盖、只读进度 | 否 |
| ⑥ 准入与交接 | `cloud_gate.py`、`make_admission_spec.py`、`make_cloud_launcher.py`、`native_batch_admission.py`、`queue_handoff.py`、`bounded_speed_*`、`run_portable_successor.py` | 两卡证据重读、八卡启动件生成、挂载核对、正式准入判定、排队后新鲜观察交接 | 否 |

### 5.2 冻结与成员清单

`freeze_contract.py:32-107` 是唯一的冻结入口，做四件事：

1. 校验外部基础合同的 SHA 与用途（`:36-40`：只接受 `pilot_validation` / `silver_annotation`，且 `model_API_calls_allowed == 0`、`release_training_labels == False`）。
2. 把当前维护源码复制到**仓库之外**的新目录，只复制 `.py` 与 `sidecar.schema.json`，跳过 `tests/` 与 `__pycache__`（`:67-74`）。
3. 生成两份合同（试验 / 全量）并重算 `engine_source_files`（`:87-97`）。
4. 生成成员清单 `bundle_files.json` 与冻结收据 `freeze_receipt.json`（`:99-105`）。成员清单覆盖“复制目录里除 `contracts/` 外的所有文件”，所以**新增一个 .py 文件也会改变包身份**。

### 5.3 一次运行的目录布局与互斥规则

`gpu_launch.py:69-82` 的 `validate_output_paths()` 把规则写成了断言：

| 参数 | 断言要求 |
|---|---|
| `--run-root` | 已存在的目录，且不等于代码目录、也不是代码目录的祖先（`:73`） |
| `--device-lock-root` | 与 `run-root` 互不包含（`:75`）——所有协作任务共用一套卡锁，不能每个任务自造 |
| `--output` / `--queue-root` / `--output-root` | 都在 `run-root` 之内、都在代码目录之外，三者两两互不包含（`:76-82`） |
| `--output` | 已存在即拒绝（`:79`）；失败后换新目录，旧目录留证 |

运行期还会在 `queue_root` 下放一把 `.parent.lock`（`gpu_launch.py:129-138`，`work_queue.py:61-67` 同名实现），保证同一队列只有一个父进程；worker 通过 `pass_fds` 继承这把锁与各卡锁的 fd，并在 `authenticate_resource()` 里核对 fd 指向的 inode（`worker.py:116-117`）。

### 5.4 单个来源的处理顺序（worker）

`worker.py:147-306` 的 `process_group()` 是标注系统的主循环体，处理顺序固定：

```text
来源行 (source dict: source_id / dataset / relative_path / audio_path)
  ├─ ① 查上一代生产者回执 → 有就保留、不重算             worker.py:156-171
  ├─ ② 查本轮侧车缓存 → 有就复用、只记账                   :157
  ├─ ③ inspect_source：整文件 SHA + 逐帧解码 PCM SHA      worker.py:173
  ├─ ④ reuse_vad：严格复用旧语音活动结果，异常留证          :175
  ├─ ⑤ plan_windows：按源时钟切「核心窗 + 上下文窗」        :177
  ├─ ⑥ read_window：按采样点 seek、下混单声道、重采样 16k   :257
  ├─ ⑦ ASR（可合批）→ 强制对齐                            :217-246
  ├─ ⑧ units_from_windows：原生时间 → 采样点区间，按拥有区过滤  :275
  └─ ⑨ 发布前复查源文件 stat → build_record → 侧车不可覆盖发布 → 记日志  :278-303
```

三处容易忽略的细节：

- **窗口是“拥有区 + 上下文”两段**：`owned_start/end` 决定一个字属于哪个窗，`context_start/end` 是实际送模型的音频；跨窗重复的字按中点归属（`audio_windows.py:245-250`）。
- **时间不是浮点乘采样率**：v2 映射把十进制秒当有理数处理（`source_clock.py:16-27`），避免“恰好共享边界”被算成 1 个采样点的重叠。
- **发布前会复查源文件**：`worker.py:278-281` 在发布前重读 stat，变了就把该源降级为 `decode_failed` 且不产出字单元——这是“音频在跑的过程中被替换”的唯一防线。

### 5.5 队列、侧车与质量轴

| 组件 | 位置 | 机制 |
|---|---|---|
| 分片领取 | `work_queue.py:156-192` `claim_next()` | `broker.json` 记游标与租约，`claims/<shard>.lock` 用 `flock` 独占；每个分片一个代次号（`attempt_state/*.json` 的 `generation`） |
| 完成位图 | `work_queue.py:21-37,140-155` | 固定长度二进制位图，每分片一个槽位，写入后立即 `pread` 回读比对 |
| 分片回执 | `work_queue.py:114-139` `receipt()` | 逐条核对 `schema`、索引 SHA、合同 SHA、分片 SHA、来源数与来源 ID 集合 |
| 侧车发布 | `sidecar.py:56-69` `publish()` | 路径镜像源目录（`dataset/relative_path + '.annotation.json'`），`atomic_new` 不可覆盖，写完回读比对，再补 `.commit.json` |
| 侧车查找 | `sidecar.py:32-54` `lookup()` | 语义回读 + 源 stat 复核；只有“侧车已写、commit 未写”这一种崩溃可以修 commit，其余情况都拒绝 |
| 阶段缓存 | `sidecar.py:79-108` `StageCache` | 按输入摘要寻址，命中时重新校验输入与输出摘要；已有胜者永不被覆盖 |
| 质量轴 | `quality_axes.py:113-160`、`schema.py:130-219` | 机器可重建的分轴计数 + 保守的“为什么还不能当候选”的原因列表 |
| 判定 | `schema.py:220-234` `build_record()` | `decision.state` 只有三种：`failed`（源解码失败）、`unknown`（有原因）、`candidate`（无原因）；**三者都写 `usable_for_training=False`** |

`schema.py:130-219` 的原因列表是这套系统的“契约条文”，例如：源未完整解码、stat 前后不一致、窗口没有铺满整段、ASR 未观测到结束符、对齐目标与 ASR 文本不一致、对齐文本覆盖不上、源单位重叠或乱序。**改判定条件等于改数据资格**，所以这类改动按合同变更处理：换版本，不就地改。

### 5.6 原生合批的文件事务

`native_transformers_batch.py:100-240` `NativeTransformersBatchStore` 解决“一次生成多行、但只有整批落盘后单行才可用”：

```text
固定来源组（≤256 行）
  → identity.json（生产者/合同/模型 SHA + 批大小 1/4/8）      :102-120
  → plan.json（把行切成 cohort，每 cohort 一份意图摘要）        :134-160
  → 每个 cohort 一个批次文件 batches/<cohort_sha>.json（内容+摘要）  :174-184
  → 单行结果只能从已落盘批次里读，并带 durable_native_batch 引用  :192-238
```

规则写在 `:196-214` 的 `need` 里：未提交的 cohort 要带原来的全部行与原顺序，“拿剩下的缓存未命中行另起一批”会被拒绝；失败会把整批原样写成 `attempts/*.json` 再抛出（`:185-190`）。

### 5.7 准入链

```text
两卡小批/3000 条基线（validate_two_gpu.py）
  → cloud_gate.py（纯 CPU 重读两卡证据）
  → make_admission_spec.py / make_cloud_launcher.py（生成八卡启动件，不提交）
  → native pilot（批 1/4/8 三轨，run_native_batch_pilot.py）
  → native_batch_admission.py：check_quality → check_formal_bundle → _full_check_native_selected_pilot
  → 正式八卡（gpu_launch.py --target-uuids auto8）
```

规模门是硬条件：正式用途要求 `n ≥ 3000` 且恢复轨 `rc == 512`（`native_batch_admission.py:248`，AGENTS.md 第 9.3 节同款表述）。300 条 pilot 不算准入。

### 5.8 交接与提速族

外部平台会排队，排队期间拿到的“资源空闲”证据会过期，所以有一族**只读交接**模块：先固定输入，再等真实的平台新观察，最后原子发布一份 `runtime-spec.json` + `reply.json` 给下一个环节。四个近亲模块（`queue_handoff.py`、`bounded_speed_queue_handoff.py`、`bounded_speed_handoff.py`、`native_batch_queue_handoff.py`）是同一模式的不同阶段变体，函数名高度重名，改动时要看清目标文件（见 03 的可疑点清单）。

---

## 6. 第 3 层：接续与 LM `tools/ptn_resume/`

这一节看主训练中断后怎么受控接上，以及 LM 凭什么能启动。

```text
build.py（47→48 接续包）
  ├─ 读私有 spec：旧 16 成员包、原 189 文件树、model_47 与说话人表、两个终态观察、新输出目录
  ├─ 逐份核旧成员字节 → 复制成新 190 成员树（只允许两处变化：换 executor.py、加 numerical_failure.py）  build.py:30-52 核源树、`:116-166` 组装新包
  ├─ 生成 resume.yaml（只用 safe_dump 写、再读回比对类型）                                              :103-115
  ├─ 复制本仓 state_gate.py / contracts.py 为 runtime/                                                INTERFACE.md:21
  └─ 写 resume-contract.json / source_delta.json / source_manifest.json / bundle_files.json            :116-166

state_gate.verify_restored()（真实执行前调用；不调用会跳过恢复校验）
  ├─ verify_package：成员集合、逐文件摘要、源树 190 成员、两处差异                              state_gate.py:35-63
  ├─ 重读 model47（大小、SHA、只允许 4 个键、823 状态 / 584 动量）                              :82
  ├─ 逐张量精确比较 model / optimizer / scaler                                                  :91-100
  ├─ 用冻结调度器与间隔推进到 705047，核 lr=0.72、margin=0.2                                    :107
  └─ 返回证明，但 `runtime_admission` 恒为 false                                               :113

three_segment_lm_check.py（三段证据合同）
  ├─ build：读三段真实任务/run/CSV/检查点/异常/来源身份 → 合同                          :913-1073
  └─ check：按合同重读原件并逐项判定，输出 17/18 项计数与退出码                        :1111-1134

build_lm_package.py（LM 冻结包）
  └─ 与 build.py 同规矩，但方向相反：单轮、重算分类头、冷优化器/冷缩放器          build_lm_package.py:1-27

lm_launch/（启动门，容器内执行）
  ├─ run_lm.sh：7 项前置 + 真跑 LM 初始化门 + 冻结身份 → 交给既有云端训练脚本      lm_launch/README.md:21-33
  └─ lm_stage_gate.py：核 clock/批大小/margin/说话人表/配方/日志标记                    :37-51,119-279
```

两个“设计上就该是 false / 就该校验”的点，不是故障：

- `ready_for_lm_execution` 恒 `false`（AGENTS.md 第 9.4 节）：它是“准备情况”检查器的输出，不是执行许可。
- `verify_restored` 返回的 `runtime_admission: false`（`state_gate.py:113`）：单份精确状态不证明锁、资源、八 rank 一致。

---

## 7. 外部系统边界

这一节解决“哪些东西不在这个仓库里，但链路依赖它”。接手时如果这些边界变了，症状通常不是报错而是“数字变了”。

| 外部系统 | 接触点 | 边界性质 |
|---|---|---|
| GitHub Release 权重 | `redimnet2/__init__.py:6` | 硬编码 URL；离线环境必然失败，训练/评测不走这里 |
| 共享盘挂载 | `/root/group-shared/...`（配方、标注来源）；`gpu_launch.py:59-66` 建立 `/shared/group-shared` 到 `/root/group-shared` 的别名并要求两者同源 | 路径写死在配方与合同里；别名不成立就直接拒绝 |
| 训练语料（VoxCeleb2 / VoxBlink2 / CN-Celeb2 / MUSAN / RIRS） | 配方 `dataset_dir`、`train_data`、`train_label` | 只读；不在仓库内，也不该进仓库 |
| conda 环境 | `launch.sh:34-60` 按 `REDIMNET2_PYTHON`/`REDIMNET2_ENV` 解析 | 解释器选错会静默跑在别的 torch 上 |
| 火山引擎机器学习平台 | `applications/speaker_rec/scripts/cloud/*.sh`、`tools/ptn_resume/lm_launch/submit.conf.yaml` | 仓库只生成提交件与启动门，不提交；任务名统一 `zhounan_` 前缀 |
| Qwen ASR / 强制对齐模型与推理源码 | `qwen_backend.py:193-336`、合同里的 `models` / `source_files` / `decoder` | 模型文件、第三方源码、解码库三者都由外部合同逐项钉住 SHA；`worker.py:332` 在跑前重核 |
| 物理 GPU | `gpu_vendor/resources.py:36-109`（快照与双探针）、`worker.py:107-112`（只认同一个 UUID） | 只接受 A800、≥80 GB；未知进程占卡时拒绝共享 |
| 审核控制面（任务终态） | `queue_handoff.py`、`state_gate.py:77`、`three_segment_lm_check.py:894-912` | 只读外部观察文件；不接受布尔值代替原件 |

---

## 8. 三条数据流（文字版）

### 8.1 主训练（PTN）

```text
data.list（训练清单）+ utt2spk（语句→说话人）
  → Dataset()/Processor 依次：读样本清单并全局洗牌 → raw_fast 解析（逐条读音频）→ 样本级洗牌 → spk_to_id → 重采样 16k → [可选] 按语音活动取段 → [可选] 变速 → 定长裁剪或变长取段 → [可选] 噪声/混响/低通/编解码增强
  → collate → batch{'key','label','wav'[,'lengths']}
  → SpeakerModel(ReDimNet2Wrap + 投影头)
  → 前向出 embedding → 投影头出 logits（及自带损失）→ AMP 反向 → SGD 更新
  → 每轮：8 秒快评 + 整段全评 → val_log.csv；按 save_epoch_interval 写 models/model_N.pt
  → exp_dir 留下 config.yaml / spk2id.json / models/
  → scripts/export_checkpoint.py 或 cloud/evaluate_b6_mix_reproduction.sh 导出/评测
```

### 8.2 大间隔微调（LM）

```text
PTN 的 models/model_115.pt（650,778,662 B，sha 65497b6a…）
  → 门 1：spk2id 门（存在 → sha256 → 非空 → 整数编号 → len==119,274 → LM 标签 115,362 → 全覆盖）
  → 门 2：分类头按说话人名字重组（utils/utils.py:130-203），不是按索引切
  → 冷启动：只载模型参数，优化器与缩放器从零开始（train.py:450-473 的注释与分支）
  → 1 轮训练（official_repro_lm.yaml:187），间隔固定 0.3
  → models/model_1.pt + config.yaml
  → evaluate_b6_mix_reproduction.sh：与官方参考权重在同口径下对比
```

### 8.3 逐音频标注

```text
源清单（三个训练域）→ source_filter/source_registry 固定来源与角色 → manifest_builder 切成不可变分片
  → 合同（外部 JSON + 引擎源 SHA）→ freeze_contract 复制出冻结副本（成员清单 + 收据）
  → gpu_launch：资源双探针 → 物理卡锁 → 逐卡子进程（gpu_bootstrap → 显存挑战 → worker）
  → worker 领取分片 → 解码/切窗 → Qwen ASR（默认单窗；原生合批走固定 cohort 文件事务）
  → 强制对齐 → 文字规范化 → 质量轴与判定
  → 侧车不可覆盖发布 + 分片回执 + 完成位图
  → report/audit_outputs 跑后核对 → union_coverage 核“旧结果 + 剩余输入”的联合覆盖
  → 下一位接续者（queue_handoff 一族）等真实平台观察后再发下一段运行说明
```

---

## 9. 冻结与可改

这一节说明哪些文件可以改。判断标准是它的 SHA 有没有被别人当作身份钉住，而不是看起来重不重要。

### 9.1 已冻结、不可改（改了就要重新打包、重新准入）

| 对象 | 范围 | 证据 |
|---|---|---|
| 冻结包成员 | 冻结目录下所有 `.py` + `sidecar.schema.json` + 自动补入的 `task_names.py` | `freeze_contract.py:67-77,99-101` |
| 引擎文件（14 个基础） | `contracts.py`、`audio_windows.py`、`qwen_backend.py`、`worker.py`、`schema.py`、`sidecar.py`、`work_queue.py`、`report.py`、`source_registry.py`、`manifest_builder.py`、`normalization.py`、`alignment_observer.py`、`quality_axes.py`、`source_clock.py` | `contracts.py:16-19` |
| 引擎文件（+2） | 走原生合批时加 `native_transformers_batch.py`；走 B1 特征协议时再加 `native_b1_feature_padding.py`，合计 16 | `contracts.py:68-71` |
| 正式准入的等式 | `check_formal_bundle()` 对 16 个引擎文件做**无条件相等比较** | `native_batch_admission.py:210-232` |
| `REVIEWABLE_CONTROL` 四文件 | `native_batch_admission.py`、`native_batch_readback.py`、`native_batch_queue_handoff.py`、`bounded_speed_runtime.py`——**只有引擎文件全等之后**才有资格走“可审阅替换”，且要附独立审阅原件 | `native_batch_admission.py:207,219,446,462` |
| 模型 47 身份 | SHA `91c1b76a…`、650,777,251 B、823/584/585、头形状 `[357822,192]`、时钟 705047/lr 0.72/margin 0.2 | `tools/ptn_resume/contracts.py:11-28`、`state_gate.py:11-15` |
| 三段证据合同 | `build` 出的合同一旦被启动门钉住，只能换版本，不能改旧件 | `three_segment_lm_check.py:913-1073`、AGENTS.md 第 9.2 节 |
| 已发布的历史身份 | 旧 95/189 成员清单、`model_47`、失败任务的终态观测 | `INTERFACE.md:13-16,29` |

### 9.2 可改（改完按对应链路自测即可）

| 对象 | 影响面 | 自测方式 |
|---|---|---|
| `redimnet2/` 新增可选参数 | 推理一致性；已发布权重依赖的默认路径**逐位不变**，改了就不再可比 | `tests/test_mask_input_contract.py`、`tests/test_varlen_masking.py` |
| 训练栈新增可选配置项 | 老配方不写就走老路径 | `tests/test_schedule_and_launch_guards.py`、`tests/test_training_numeric_sampling.py` |
| 新增配方 yaml | 只影响该实验 | 短测（`make_b6_smoke_recipe.py` 一类） |
| `tools/open_annotation/` 的非引擎工具（绘图、只读进度、对照审计） | 不影响合同身份 | `python3 -m unittest discover -s tools/open_annotation/tests` |
| `tools/ptn_resume/tests/`、`engineering_two_gpu.py` 等证据工具 | 不影响已冻结包 | `python3 -m unittest discover -s tools/ptn_resume/tests` |
| 文档 `docs/*.md` | 无运行时影响 | `docs/reviews/check_document_links.py`、`check_report_tables.py` |

判定顺序：**先看它是不是 `engine_source_files` 里的一员，再看它是不是某个包里被 SHA 钉住的一员，最后看它是不是公式本身。** 三者都不是，才是普通代码。

---

## 10. 三个月后接手：按问题找文件

| 你想知道 | 先看 |
|---|---|
| 模型怎么从波形出向量、三代参数与张量流 | 本文第 3 节、`redimnet2/redimnet2.py`、`redimnet2/v4_configs.py`、`layers/poolings.py` |
| 变长批处理为什么结果不完全一致 | `redimnet2/redimnet2.py:444-453`、`docs/08-变长训练与长度分桶.md` |
| 训练为什么卡住/不收敛 | `train.py:371-390`（步数断言）、`:616-647`（学习率与间隔）、`executor.py:213-289` |
| 检查点能不能续训 | `utils/checkpoint.py:31-101`；**四键齐不齐**比 SHA 更重要 |
| 某个配方到底跑的是哪套数据 | 配方 `train_data`/`train_label` 指向的 `data.list`/`utt2spk`；`exp_dir` 目录名不能作为依据 |
| 标注为什么停了 | `docs/reviews/` 里最近一份、`worker.py:367-372` 的 `chunk_committed` 事件、`report.py:41-175` |
| 标注能不能改代码 | 第 9.1 节；改了引擎文件，需要重新打包、重跑 pilot、重新准入 |
| LM 能不能启动 | `lm_launch/README.md`、`tools/ptn_resume/三段LM准备协议.md`、AGENTS.md 第 9.2 节 |
| 三段证据从哪来 | `three_segment_lm_check.py` 的 `build` 子命令与它读的原件清单 |

---

## 11. 未验证与已知限制

这一节列出本文没有证明的事，避免被当成结论引用。

| 项 | 状态 |
|---|---|
| B0–B6 及 V4 各自参数量 | **B6 三代已实测精确复算**（Official B6 `12,459,296`、V4 `B6-vNext` `12,580,936`、V4 `B6-Large` `29,929,136`，见第 3.4 节）；历史旧档 `B0–B5` 未逐一实例化复算，仍沿用上游论文表 |
| 训练能否在本机复跑 | 未验证。本次只读代码与静态结构，没有启动训练 |
| 标注系统的 GPU 行为 | 未验证。本文依据源码、合同与仓库内报告，没有执行 GPU |
| `tools/open_annotation/legacy_snapshots/production_20261025/` 的 23 个文件与当前模块的差异原因 | 只确认“有差异”（17 个同名文件中 9 个字节不同），没有逐个溯源；该目录 README 说四个部署差异是 `ENGINE.md`、`gpu_launch.py`、`gpu_vendor/resources.py`、`gpu_vendor_provenance.json` |
| `docs/` 旧文档与代码的一致性 | 本次重写 02/03；其余文档（04/05/08/09/10/12/13/15/16）未逐条复核 |
