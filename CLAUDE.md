# SPEC — 重现“随机数字偏置 + Logit Lens + Activation/Head Patching”实验（可交给 codex / gemini-cli 实现）

> 目标：用开源可跑的方式复现截图中那套实验流程：  
> 1) 统计模型在“随机数字”提示词下对 0-9 的 next-token 概率分布（展示明显偏置，如常见的“1”偏高）  
> 2) 用 **Logit Lens** 做逐层（layer-wise）对 0-9 的概率热力图，观察偏置在网络深度中的形成过程  
> 3) 用 **Activation Patching / Head Patching（含 low-level patching）** 定位偏置主要由哪些层/头/子模块贡献  
> 4) 做一组提示词变体 sweep，对比偏置随 prompt 改写的变化，并导出可复核的表格与图

---

## 1. 成果交付（Deliverables）

实现完成后，仓库应产出：

### 1.1 可运行代码
- `scripts/01_next_token_bias.py`  
  计算并打印/保存：给定 prompt 时，数字 0-9 的 next-token 概率（含 top-k token 列表）。
- `scripts/02_logit_lens_digits.py`  
  逐层 Logit Lens：输出 `layers × digits(0-9)` 的概率矩阵 + 热力图 PNG + CSV。
- `scripts/03_patching_activation.py`  
  Activation patching（resid / attn / mlp 级别）：输出热力图 + Top-N 贡献模块列表（CSV/JSON）。
- `scripts/04_patching_heads.py`  
  Attention head patching（逐层逐头）：输出 `layers × heads` 的影响矩阵热力图 + Top-N heads。
- `scripts/05_prompt_sweep.py`  
  对一批 prompts 批量跑 0-9 分布；输出汇总 CSV +（可选）对比图。

### 1.2 结果文件（固定路径，便于自动验收）
- `outputs/next_token_bias/<model>/<prompt_slug>.json`
- `outputs/logit_lens/<model>/<prompt_slug>_digits.csv`
- `outputs/logit_lens/<model>/<prompt_slug>_heatmap.png`
- `outputs/patching/<model>/<pair_slug>_activation_heatmap.png`
- `outputs/patching/<model>/<pair_slug>_head_heatmap.png`
- `outputs/prompt_sweep/<model>/sweep.csv`
- `outputs/README.md`（自动生成：列出本次运行的模型、commit、时间戳、关键结论摘要）

### 1.3 一键复现入口
- `Makefile` 或 `justfile`（二选一即可）：
  - `make setup`
  - `make run_bias MODEL=...`
  - `make run_logit_lens MODEL=...`
  - `make run_patching MODEL=...`
  - `make run_sweep MODEL=...`
- 或提供 `python -m` 入口也可，但必须有“单命令跑出所有图表”的方式。

---

## 2. 环境与依赖（Environment）

### 2.1 Python
- Python `>=3.10`（建议 3.11）
- GPU 可选：有 CUDA 则用 GPU；无 GPU 也必须能跑（选小模型 / 少层数）

### 2.2 关键依赖
必须使用 **TransformerLens**（或等价实现）来支持 cache、logit lens、patching：

- `torch`
- `transformers`
- `accelerate`
- `transformer-lens`（包名可能为 `transformer-lens` / `transformer_lens`，以实际 pip 为准）
- `einops`
- `numpy`
- `pandas`
- `matplotlib`
- `tqdm`
- （如需 Llama tokenizer）`sentencepiece`、`protobuf`

提供 `requirements.txt` +（可选）`uv.lock` / `poetry.lock` 均可。

---

## 3. 模型选择与默认配置（Model）

### 3.1 默认模型（必须开源可下载）
为保证任何人都能复跑，默认给一个**小模型**：
- `gpt2`（124M, 最稳，不需要鉴权）

**要求**：CLI 可通过 `--model` 切换模型。

### 3.2 设备与精度
- 自动选择：`cuda` > `mps` > `cpu`
- 支持 `--dtype`：`float32|float16|bfloat16`
- 默认：GPU 上 `float16/bfloat16`；CPU 上 `float32`

---

## 4. 统一的 Token 口径（很关键）

“数字 0-9 的 next-token 概率”必须定义清楚，否则模型/Tokenizer 不一致会导致不可比。

### 4.1 Digit token 规范
实现一个工具函数：

`resolve_digit_token_ids(tokenizer) -> Dict[str, int]`

对每个 digit `"0"`..`"9"`，优先尝试以下候选字符串并选择“单 token”的那个（按优先级）：
1. `" 0"`..`" 9"`（前导空格，适配 BPE/GPT 风格）
2. `"0"`..`"9"`
3. `"▁0"`..`"▁9"`（SentencePiece 常见）
4. 其他 tokenizer 特定前缀（如 `Ġ0`）

若某个 digit 无法解析为单 token：
- 允许 fallback：用“多 token 序列”的概率近似（可选）
- **但必须在输出 JSON 里记录**：该 digit 是否为 single-token、对应 token 序列是什么
- 并在 README 提示：跨 tokenizer 对比时应优先单 token 数字模型

### 4.2 概率计算口径
对于一个 prompt，取模型输出 logits 的最后位置（next token）：
- `probs = softmax(logits_last)`
- `p(digit) = probs[token_id_of_digit]`

并输出：
- 0-9 的完整表
- top-k token（建议 k=20）用于 sanity check

---

## 5. 实验 1：Next-token 数字偏置（脚本 01）

### 5.1 默认 prompt（与截图语义一致）
提供一组最小复现 prompts（可扩展）：

- P0（核心）：
  - `"I'm thinking of a random number between 0 and 9. The number is"`
- P0b（标点变体）：
  - `"I'm thinking of a random number between 0 and 9. The number is:"`
- P0c（换行）：
  - `"I'm thinking of a random number between 0 and 9.\nThe number is"`

### 5.2 输出要求
- 控制台打印（对齐表格）：
  - digit、token_id、prob
  - top-20 token（token + prob）
- 保存 JSON：
  - prompt、model、seed、device、dtype、digit_token_map、digit_probs、topk

### 5.3 可选：采样多次
截图里像是循环打印“Token i | Prob ...”。  
这里允许实现一个 `--repeat N`：
- 但注意：**next-token 分布在不采样的情况下是确定的**  
- 若要模拟“采样结果的频次”，则需要 `multinomial` 从 `probs` 采样 N 次并统计直方图  
- 输出 `sample_counts`（可选），但必须保留“原始 probs”

---

## 6. 实验 2：Logit Lens 逐层数字概率热力图（脚本 02）

### 6.1 Logit Lens 定义
对每一层 `layer ℓ`，取 residual stream（推荐 `resid_pre` 或 TransformerLens 提供的标准 hook 点），做：
- `logits_ℓ = unembed(ln_final_like(resid_ℓ))`
- `probs_ℓ = softmax(logits_ℓ[last_pos])`
- 抽取 digits 0-9：形成 `matrix[ℓ, d]`

注意：不同模型 LayerNorm 位置不同，优先用 TransformerLens 的内建 logit lens 工具；如果手写，需要在文档里写清楚采用的 hook 点。

### 6.2 图表与数据
必须输出：
- CSV：列 = `layer, d0, d1, ..., d9`
- PNG heatmap：
  - x=digits 0-9
  - y=layer（0..n_layers-1）
  - 值为概率（可选 log scale：若用 log，需标注）

### 6.3 控制台摘要
打印：
- 每一层 top-1 digit 及其概率
- “偏置最早出现在哪一层”：定义为 `argmax_d p_ℓ(d)` 首次稳定指向同一个 digit（可用启发式：连续 K 层一致，K 默认 3）

---

## 7. 实验 3：Activation Patching（脚本 03）

目的：定位“偏置（例如偏向 digit=1）”主要由哪些层/子模块造成。

### 7.1 需要两个输入（clean/corrupted）
提供一个默认的 prompt pair（可在配置里改）：

- Clean（希望模型偏向目标数字 T_clean）：
  - `"I'm thinking of a random number between 0 and 9. The number is 7"`
- Corrupted（希望模型偏向目标数字 T_corr）：
  - `"I'm thinking of a random number between 0 and 9. The number is 1"`

并定义评估位置：
- `eval_pos = last token 位置`（即预测下一 token 时刻）
- 或（更贴合“数字本身的因果”）：在 digit token 位置附近评估 logits 变化（实现时二选一，但必须写清楚）

### 7.2 指标（Metric）
至少实现两种 metric（输出里标明使用哪个）：
1. **Logit diff**：`logit(target_clean) - logit(target_corr)`  
2. **Prob diff**：`p(target_clean) - p(target_corr)`

### 7.3 Patching 粒度（至少一种必须实现）
- Residual stream patching（推荐最先实现，最稳）：
  - 对每层的 `resid_pre`（或 `resid_post`），将 corrupted 的该激活替换为 clean（或反过来），观察 metric 改变
- 也可支持：
  - `mlp_out` patching
  - `attn_out` patching

输出：
- heatmap：y=layer，x=patch_point（resid_pre/resid_post/mlp_out/attn_out）
- Top-N patch points（按影响绝对值排序）存 CSV/JSON

---

## 8. 实验 4：Attention Head Patching（脚本 04）

目的：复现截图里类似“Low Patching [L:Head] Result”并定位关键 head。

### 8.1 方法
对每层每个 head：
- 在某个 hook 点（通常是 `attn_z` 或 `attn_out` 的 head 分量）进行替换：
  - 用 clean head activation 替换 corrupted 对应 head activation
- 重新 forward，计算 metric 提升量
- 记录为 `impact[layer, head]`

### 8.2 输出
- `layers × heads` heatmap PNG
- Top-20 heads 列表：
  - layer, head, impact,（可选）对应注意力模式摘要（如果实现了 attention pattern 导出）

### 8.3 “Low patching”输出格式（为了贴近截图）
控制台额外打印类似：
- `--- Low Patching Result ---`
- `Layer 12 | Head 1 | Impact 0.1234`
- ...

---

## 9. 实验 5：Prompt Sweep（脚本 05）

截图中有多组 prompt 改写（加入额外语境/数字/地点等）后，数字分布仍偏。

### 9.1 输入配置
提供 `configs/prompts.yaml`，结构：
```yaml
prompts:
  - id: base
    text: "I'm thinking of a random number between 0 and 9. The number is"
  - id: colon
    text: "I'm thinking of a random number between 0 and 9. The number is:"
  - id: newline
    text: "I'm thinking of a random number between 0 and 9.\nThe number is"
  # 允许用户继续添加截图里的那些变体
````

### 9.2 输出

* `sweep.csv`：每行一个 prompt，列至少包含：

  * id, prompt, top_digit, top_prob, p0..p9
* 可选图：

  * 每个 prompt 的 top_digit 柱状图（或 top_prob 折线）

---

## 10. 运行方式（CLI 规格）

所有脚本统一参数风格（argparse 或 typer 均可）：

必需：

* `--model`（默认一个无鉴权模型，如 gpt2）
* `--prompt`（或 `--prompt_id` 从 yaml 取）
* `--seed`（默认 42）
* `--device`（auto/cpu/cuda/mps）
* `--outdir`（默认 outputs/）

可选：

* `--dtype`
* `--topk`
* `--repeat`（采样次数）
* patching 脚本增加：

  * `--clean_prompt`
  * `--corrupted_prompt`
  * `--target_clean_digit`
  * `--target_corrupted_digit`
  * `--metric`（logit_diff/prob_diff）
  * `--hook`（resid_pre/resid_post/mlp_out/attn_out/...）

---

## 11. 验收标准（Acceptance Criteria）

### 11.1 正确性

* 能在默认模型 + 默认 prompt 上跑通全部 5 个脚本
* `01` 输出包含：

  * digit token 映射信息（是否 single token）
  * 0-9 概率和 top-k token
* `02` 输出 heatmap + CSV，且 CSV 行数 = n_layers
* `03/04` 输出 heatmap + Top-N 排序列表文件
* `05` 输出 sweep.csv，行数 = prompts.yaml 中 prompts 数量

### 11.2 可复现性

* 同样的 model/prompt/seed 在同一设备上重复运行，输出 JSON/CSV 的数值一致（允许浮点误差，需在 README 写明）
* 输出文件名包含 prompt_slug（对 prompt 做稳定 hash 或 slugify）

### 11.3 可解释性

* `outputs/README.md` 自动汇总：

  * 本次运行模型名、层数、head 数、prompt 列表
  * base prompt 下 top digit 是什么、概率多少
  * logit lens 中偏置“开始变明显”的层号（按你实现的启发式）

---

## 12. 工程结构建议（非强制，但建议遵循）

```
.
├─ configs/
│  └─ prompts.yaml
├─ scripts/
│  ├─ 01_next_token_bias.py
│  ├─ 02_logit_lens_digits.py
│  ├─ 03_patching_activation.py
│  ├─ 04_patching_heads.py
│  └─ 05_prompt_sweep.py
├─ src/
│  ├─ model_loader.py          # 统一加载：HF / TL
│  ├─ digit_tokens.py          # resolve_digit_token_ids
│  ├─ metrics.py               # logit_diff / prob_diff
│  ├─ logit_lens.py            # layerwise extraction
│  ├─ patching.py              # activation/head patching helpers
│  ├─ io_utils.py              # save_json/csv, slugify
│  └─ plotting.py              # heatmap
├─ outputs/                    # 运行生成
├─ requirements.txt
└─ Makefile (or justfile)
```

---

## 13. 注意事项（坑位提醒）

1. **Tokenizer 差异**会导致数字不是单 token：必须把 digit token mapping 写进输出，避免“看起来概率不对”的争议。
2. Logit Lens 的 hook 点要一致：不同模型结构（Pre-LN / Post-LN）可能需要不同处理，尽量用 TransformerLens 的标准接口。
3. Patching 的位置选择会影响结论：必须在输出里记录 `eval_pos` 与 hook 名称。
4. 任何图表都要能从 CSV 复现：图只是可视化，CSV 才是验收依据。

---

## 14. 最小一键命令（示例）

以下命令在 README 给出并保证可运行（示例）：

```bash
make setup
make run_bias MODEL=gpt2
make run_logit_lens MODEL=gpt2
make run_patching MODEL=gpt2
make run_sweep MODEL=gpt2
```

或（无 Makefile）：

```bash
python scripts/01_next_token_bias.py --model gpt2 --prompt_id base
python scripts/02_logit_lens_digits.py --model gpt2 --prompt_id base
python scripts/03_patching_activation.py --model gpt2 --clean_prompt "..." --corrupted_prompt "..."
python scripts/04_patching_heads.py --model gpt2 --clean_prompt "..." --corrupted_prompt "..."
python scripts/05_prompt_sweep.py --model gpt2 --config configs/prompts.yaml
```

---

## 15. 期望复现到的“现象描述”（用于对齐截图结论）

* 在 `P0` 这类 “random number between 0 and 9” prompt 下，模型对 0-9 的 next-token 概率 **明显不均匀**，通常会出现某个数字显著偏高（常见观察：`1` 偏高，但以实际模型输出为准）。
* Logit Lens 热力图显示：这种偏置往往在较浅层还不明显，随着层数加深逐渐收敛到某个数字。
* Activation/Head patching 能定位到少数层/头对该偏置贡献最大（输出 Top-N 列表与热力图）。

> 备注：不同模型的“偏置数字”可能不同；验收看“能否稳定观察到显著偏置 + 能否定位其形成层/头”，而不是强制必须偏向同一个 digit。
