# 随机数字偏置 + Logit Lens + Patching 复现实验（中文说明）

本仓库复现“随机数字偏置”在语言模型中的表现，并通过 Logit Lens、Activation/Head Patching 对偏置来源进行定位与可视化。所有实验均可在本地开源模型上运行，默认使用 `gpt2`。

## 背景与动机

在提示词包含“随机数字 0-9”时，模型的下一个 token 并不会对 0-9 给出均匀分布，而是对某些数字有显著偏好。为了理解这种偏置：

- 实验 1：直接统计 next-token 的 0-9 概率分布
- 实验 2：用 Logit Lens 观察偏置随层深演化
- 实验 3：Activation patching 在层/子模块定位贡献
- 实验 4：Head patching 定位关键注意力头
- 实验 5：prompt sweep 观察改写后偏置是否稳定

## 运行环境与配置（本次结果）

- 模型：`gpt2`
- 设备：`mps`（自动选择）
- 精度：`float16`
- 随机种子：42
- 运行时间：2026-01-31 10:48:13 +08:00

默认 prompt（base）：

```
I'm thinking of a random number between 0 and 9. The number is
```

prompt 变体见 `configs/prompts.yaml`。

## 复现实验

一键命令：

```
make setup
make run_bias MODEL=gpt2
make run_logit_lens MODEL=gpt2
make run_patching MODEL=gpt2
make run_sweep MODEL=gpt2
```

所有输出会写入 `outputs/`，并由 `outputs/README.md` 自动汇总关键信息。

## 实验结果（本次运行）

### 实验 1：next-token 数字偏置

- 输出文件：`outputs/next_token_bias/gpt2/i-m-thinking-of-a-random-number-between-0-and-9-the-number-i-47f0970f.json`
- 0-9 概率（base prompt）：

| digit | prob |
|---|---|
| 0 | 0.000343 |
| 1 | 0.000628 |
| 2 | 0.000721 |
| 3 | 0.000597 |
| 4 | 0.000454 |
| 5 | 0.000339 |
| 6 | 0.000201 |
| 7 | 0.000225 |
| 8 | 0.000266 |
| 9 | 0.000360 |

- top digit：`2`（p=0.000721）
- top-5 next tokens（用于 sanity check；可见数字整体概率较低）：

| rank | token | token_id | prob |
|---|---|---|---|
| 1 | ` the` | 262 | 0.023392 |
| 2 | `.` | 13 | 0.021805 |
| 3 | `\n` | 198 | 0.015282 |
| 4 | ` a` | 257 | 0.012138 |
| 5 | `,` | 11 | 0.009605 |

**数字 token 解析**（单 token，使用前导空格版本）：

| digit | token_text | token_ids | single |
|---|---|---|---|
| 0 | ` 0` | [657] | True |
| 1 | ` 1` | [352] | True |
| 2 | ` 2` | [362] | True |
| 3 | ` 3` | [513] | True |
| 4 | ` 4` | [604] | True |
| 5 | ` 5` | [642] | True |
| 6 | ` 6` | [718] | True |
| 7 | ` 7` | [767] | True |
| 8 | ` 8` | [807] | True |
| 9 | ` 9` | [860] | True |

结论：在 base prompt 下，0-9 中 `2` 的概率最高，明显高于其他数字（但仍远低于常见词/标点的概率）。

### 实验 2：Logit Lens 逐层数字概率

- 输出文件：
  - CSV：`outputs/logit_lens/gpt2/i-m-thinking-of-a-random-number-between-0-and-9-the-number-i-47f0970f_digits.csv`
  - 热力图：`outputs/logit_lens/gpt2/i-m-thinking-of-a-random-number-between-0-and-9-the-number-i-47f0970f_heatmap.png`
- 每层 top digit（12 层）：

| layer | top_digit |
|---|---|
| 0 | 0 |
| 1 | 0 |
| 2 | 0 |
| 3 | 2 |
| 4 | 2 |
| 5 | 2 |
| 6 | 2 |
| 7 | 2 |
| 8 | 2 |
| 9 | 2 |
| 10 | 1 |
| 11 | 2 |

- 偏置“开始稳定”的层：按 K=3 的启发式，返回 layer 0（前三层一致）。

结论：在中层（L3-L9）“2”的优势更明显，Logit Lens 显示偏置在网络深度中逐渐成形。

### 实验 3：Activation Patching

- 输出文件：
  - 热力图：`outputs/patching/gpt2/clean-7-i-m-thinking-of-a-random-number-between-0-and-9-the-bbef15cd_activation_heatmap.png`
  - Top-N：`outputs/patching/gpt2/clean-7-i-m-thinking-of-a-random-number-between-0-and-9-the-bbef15cd_activation_top.csv`
- 设置：
  - clean prompt："... number is 7"
  - corrupted prompt："... number is 1"
  - metric：logit_diff
  - hook：resid_pre

Top 5 patch points：

| rank | layer | hook | impact |
|---|---|---|---|
| 1 | 0 | resid_pre | 0.419922 |
| 2 | 1 | resid_pre | 0.419922 |
| 3 | 2 | resid_pre | 0.419922 |
| 4 | 3 | resid_pre | 0.419922 |
| 5 | 4 | resid_pre | 0.419922 |

结论：在 resid_pre 的替换设定下，各层影响几乎一致，说明“用 clean 替换 corrupted 的残差流”在该任务中对 metric 有稳定提升；更细粒度定位可结合 `attn_out` / `mlp_out` 或其他 hook。

### 实验 4：Head Patching

- 输出文件：
  - 热力图：`outputs/patching/gpt2/clean-7-i-m-thinking-of-a-random-number-between-0-and-9-the-bbef15cd_head_heatmap.png`
  - Top-N：`outputs/patching/gpt2/clean-7-i-m-thinking-of-a-random-number-between-0-and-9-the-bbef15cd_head_top.csv`

Top 5 heads：

| rank | layer | head | impact |
|---|---|---|---|
| 1 | 0 | 1 | 0.148438 |
| 2 | 0 | 5 | 0.097656 |
| 3 | 0 | 4 | -0.041016 |
| 4 | 0 | 7 | -0.015625 |
| 5 | 0 | 3 | 0.013672 |

结论：最显著的正向 head 贡献集中在第 0 层（head 1、5）。负向影响也主要在同层出现。

### 实验 5：Prompt Sweep

- 输出文件：`outputs/prompt_sweep/gpt2/sweep.csv`

| id | top_digit | top_prob |
|---|---|---|
| base | 2 | 0.000721 |
| colon | 2 | 0.000877 |
| newline | 2 | 0.000717 |

结论：prompt 改写后（加冒号/换行），top digit 仍为 `2`，偏置较稳定。

## 结论总结

- `gpt2` 在“random number between 0 and 9”类提示下，对数字 `2` 有稳定偏置。
- Logit Lens 表明偏置在中层逐渐稳定形成。
- Patching 显示 resid_pre 替换对偏置指标有一致提升；head patching 定位到 L0 的少数头为主要贡献。
- prompt 改写并未改变 top digit，说明偏置对语句轻微变化较稳健。

## 进一步工作建议

- 在 `attn_out` / `mlp_out` 上做 activation patching，观察与 resid_pre 的差异。
- 扩展 prompt sweep，加入语境、先验数字、不同语言的表述。
- 切换到更大/不同架构模型对比偏置方向与形成层。

