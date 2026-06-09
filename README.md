# Chinese Text Denoising Lab

> **规则加噪 + 评分标注框架** — typo-diffusion / text denoising 的实验基础设施

## 项目目的

本项目用于探索中文离散文本去噪（denoising language experiment）。不是训练大模型，而是建立**可控、可复现的加噪-评估管线**：

- **阶段一**（已完成）：规则加噪 — 5 种噪声类型，支持 seed 复现
- **阶段二**（已完成）：评分与标注框架 — 自动指标 + 人工标注 + 噪声强度扫描
- **阶段三**（已完成）：Noise Calibration — 校准设定噪声率 vs 实际噪声率
- **阶段四**（已完成）：Human Readability Annotation — 人工标注可读性、可恢复性、歧义度
- **阶段五**（已完成）：Baseline Denoiser — copy / rule_based / oracle_map 去噪基线
- **阶段六**（已完成）：Context-Aware MLM Denoiser — 用 masked language model 做上下文感知纠错
- **阶段七**（已完成）：Iterative Denoising Loop — 多轮逐步去噪
- **阶段八**（已完成）：Sentence-Level Accept/Reject — 用 pseudo-likelihood 做整句级别 accept/reject
- **阶段九**（已完成）：Deletion Infilling — 用 MLM 预测并插入被删除的字符
- **阶段十**（已完成）：Unified Edit Denoiser — replace/insert/skip 统一竞争决策
- **阶段十一**（已完成）：Candidate Pruning + Threshold Sweep — 优化候选生成，扫描最佳配置
- **阶段十二**（已完成）：Policy Gate + Research Report — 噪声类型路由 + 论文级报告生成
- **阶段十三**（已完成）：Dataset Expansion + Annotation Reliability — 扩展数据集 + 多标注者一致性分析
- **阶段十四**（已完成）：Round 2 Pipeline + Quality Gate — 执行 Round 2 流水线 + 质量门控
- **阶段十五**（当前）：Confusion Set Expansion + Resweep — 扩展混淆集到 180+ key + 重新扫描

## 为什么这是 typo-diffusion 的第一步

在图像领域，Diffusion 模型先加噪（forward process）再去噪（reverse process）。类比到文本：

1. **加噪**（阶段一）：用规则把正确文本变成带错误的文本
2. **评估**（阶段二）：量化噪声的影响，建立人工标注基准
3. **去噪**（阶段三）：训练模型把带错误的文本恢复成正确文本
4. **多轮去噪**（远期）：像 diffusion 一样迭代去噪，逐步提升质量

## 安装

```bash
cd chinese-text-denoising-lab

# 创建虚拟环境（推荐）
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate

# 安装（开发模式 + 测试依赖）
pip install -e ".[dev]"
```

---

## 阶段一：规则加噪

### 生成带噪声数据集

```bash
python -m denoise_lab.cli build \
  --input data/raw/seed_sentences.jsonl \
  --output data/processed/noisy_dataset.jsonl \
  --noise mixed \
  --rate 0.15 \
  --seed 42
```

支持的 noise 类型：`homophone`、`visual`、`random_char`、`deletion`、`shuffle`、`mixed`

也支持别名：`homophone_like`、`visual_like`、`local_shuffle` 等

### 预览带噪声数据

```bash
python -m denoise_lab.cli preview \
  --input data/processed/noisy_dataset.jsonl \
  --limit 10
```

### 5 种噪声类型

| 类型 | 别名 | 说明 | 改变长度？ |
|------|------|------|-----------|
| `homophone` | `homophone_like` | 同音/近音字替换 | 否 |
| `visual` | `visual_like` | 形近字替换 | 否 |
| `random_char` | — | 从常用字池随机替换 | 否 |
| `deletion` | — | 随机删除汉字（保留标点） | **是** |
| `shuffle` | `local_shuffle` | 局部窗口内交换相邻字 | 否 |
| `mixed` | — | 随机组合 2-3 种噪声 | 视组合而定 |

---

## 阶段二：评分与标注框架

### 噪声强度扫描（sweep）

对多种噪声类型 × 多种噪声强度进行系统扫描，自动计算指标：

```bash
python -m denoise_lab.cli sweep \
  --input data/raw/seed_sentences.jsonl \
  --output-dir data/reports/noise_sweep \
  --noise-types homophone,visual,random_char,deletion,shuffle,mixed \
  --rates 0.05,0.10,0.20,0.30 \
  --seed 42
```

输出两个文件：

**`sweep_items.jsonl`** — 每条样本的详细指标：

| 字段 | 说明 |
|------|------|
| `exact_match` | original 和 noisy 是否完全一致 |
| `normalized_edit_distance` | 归一化编辑距离（0=完全相同，1=完全不同） |
| `corruption_rate` | 字符级损坏率（等长时为精确值，不等长时用编辑距离近似） |

**`sweep_summary.csv`** — 每组配置的汇总：

| 字段 | 说明 |
|------|------|
| `noise_type` | 噪声类型 |
| `rate` | 噪声强度 |
| `num_items` | 样本数 |
| `avg_normalized_edit_distance` | 平均归一化编辑距离 |
| `avg_corruption_rate` | 平均损坏率 |
| `exact_match_rate` | 完全一致的比例（噪声越强，此值越低） |

### 生成人工标注模板

```bash
python -m denoise_lab.cli make-annotation \
  --input data/processed/noisy_dataset.jsonl \
  --output data/annotations/annotation_template.jsonl \
  --limit 50
```

### 三个标注维度

| 维度 | 含义 | 评分范围 |
|------|------|---------|
| **human_readability** | 仅看 noisy 句子，能读懂多少？ | 1-5 |
| **human_recoverability** | 对照 original 后，能恢复多少？ | 1-5 |
| **semantic_ambiguity** | noisy 句子有多少种合理还原？ | 1-5 |

详细评分标准见 [data/annotations/annotation_guidelines.md](data/annotations/annotation_guidelines.md)。

### 自动评估指标（evaluate.py）

| 函数 | 说明 |
|------|------|
| `char_accuracy(orig, pred)` | 字符级准确率 |
| `edit_distance(a, b)` | Levenshtein 编辑距离 |
| `normalized_edit_distance(a, b)` | 归一化编辑距离 |
| `exact_match(a, b)` | 完全匹配 |
| `char_precision_recall_f1(a, b)` | 字符级 P/R/F1 |
| `changed_positions(orig, corr)` | 变化位置列表 |
| `corruption_rate(orig, corr)` | 损坏率估计 |

---

## 当前阶段

**阶段三：Noise Calibration。** 校准设定噪声率 vs 实际噪声率，分析替换表覆盖率。

---

## 阶段三：Noise Calibration

### 核心问题：requested_rate ≠ actual_corruption_rate

当 `homophone` 的 `rate=0.30` 时，我们期望 30% 的字符被替换。但实际上，只有出现在替换表 key 中的字符才可能被替换。如果一个句子里没有"天"、"课"、"画"等 key，那么无论 rate 设多高，都不会有任何变化。

**阶段二的 sweep 结果证实了这一点：**

| 噪声类型 | rate=0.30 时 exact_match_rate | 原因 |
|----------|------|------|
| `homophone` | 0.45 | 替换表覆盖不足，很多字符不在 key 中 |
| `visual` | **1.00** | 替换表太小，几乎没有命中 |
| `random_char` | 0.00 | 所有 CJK 字符都 eligible，效果符合预期 |
| `deletion` | 0.00 | 同上 |
| `shuffle` | 0.00 | 同上 |

**注意**：`visual` 的 exact_match_rate=1.0 **不是好消息** — 它说明替换表覆盖不足，而不是噪声无效。

### 为什么 homophone 和 visual 容易低命中率

1. 替换表是手写的，只包含有限的 key（阶段二：~24 个）
2. 种子句只有 20 条，字符多样性有限
3. 很多常用字（"学"、"音"、"数"、"写"）不在旧替换表中

**解决方案**：阶段三将替换表扩展到 80+ 个 key，并引入 calibration 分析工具。

### 运行 calibration

```bash
python -m denoise_lab.cli calibrate \
  --input data/raw/seed_sentences.jsonl \
  --output data/reports/noise_calibration.json \
  --noise-types homophone,visual,random_char,deletion,shuffle
```

输出 JSON 包含每种噪声的覆盖率分析：
- `coverage`：eligible chars / total non-punct chars
- `top_eligible_chars`：在文本中高频出现且在替换表中的字
- `missing_common_chars`：在文本中高频出现但**不在**替换表中的字（提示需要扩展）

### 重新运行 sweep

```bash
python -m denoise_lab.cli sweep \
  --input data/raw/seed_sentences.jsonl \
  --output-dir data/reports/noise_sweep \
  --noise-types homophone,visual,random_char,deletion,shuffle,mixed \
  --rates 0.05,0.10,0.20,0.30 \
  --seed 42
```

sweep 现在使用 `apply_noise_with_metadata`，summary CSV 新增字段：

| 新增字段 | 说明 |
|---------|------|
| `avg_actual_corruption_rate` | 平均实际损坏率（调用 corruption_rate 计算） |
| `avg_eligible_chars` | 平均可被处理的字符数 |
| `avg_changed_chars` | 平均实际被改变的字符数 |
| `effective_noise_ratio` | `avg_actual_corruption_rate / requested_rate`，越接近 1.0 说明噪声越有效 |

### 解读 effective_noise_ratio

- `effective_noise_ratio ≈ 1.0`：requested rate 和 actual rate 一致，噪声有效
- `effective_noise_ratio ≈ 0`：噪声完全无效（替换表没命中任何字符）
- `0 < effective_noise_ratio < 1`：部分有效，eligible chars 不足

### apply_noise_with_metadata

新增的 metadata-aware API，返回详细的噪声应用信息：

```python
from denoise_lab.noise import apply_noise_with_metadata

result = apply_noise_with_metadata(
    "今天我们在音乐课上学习了节奏。",
    noise_type="homophone",
    rate=0.3,
    seed=42,
)
# result["actual_corruption_rate"]  # 实际损坏率
# result["num_eligible_chars"]       # 可被处理的字符数
# result["changed_positions"]        # 详细变化位置
```

### 替换表说明

`HOMOPHONE_MAP` 和 `VISUAL_MAP` 是 **toy confusion set**，用于实验目的。它们不是正式的中文拼写纠正（CSC）词典。表中的替换可能存在轻微不自然，但足以支撑噪声校准实验。

## 当前阶段

**阶段四：Human Readability Annotation Round 1。** 人工标注已完成，进入 baseline denoiser 评估。

---

## 阶段四：Human Readability Annotation

### 为什么要做人类可读性标注

自动指标（edit distance, corruption rate）只能衡量"改了多少字"，但无法衡量"改了之后人还能不能读懂"。人类可读性标注是连接噪声参数和实际语义损失的桥梁。

### 生成 Round 1 标注集

```bash
python -m denoise_lab.cli sample-annotation \
  --input data/reports/noise_sweep/sweep_items.jsonl \
  --output data/annotations/human_annotation_round1.jsonl \
  --noise-types homophone,visual_like,random_char,deletion,mixed \
  --min-actual-cr 0.05 \
  --max-actual-cr 0.20 \
  --max-per-noise-type 10 \
  --seed 42
```

### 为什么 local_shuffle 暂时不进入主实验

`shuffle` 的 `corruption_rate` 计算有特殊性：它只改变字符顺序，不改变字符集合。这导致 `char_precision_recall_f1` 会返回 1.0，而 `corruption_rate` 可能 > 1.0（因为位置偏移被放大）。为了避免混淆评分标准，Round 1 先排除 shuffle。

### Round 1 推荐噪声区间

选择 `actual_corruption_rate` 在 **0.05-0.20** 之间的样本：
- 太低（<0.05）：几乎没有噪声，标注无意义
- 太高（>0.20）：句子破碎严重，难以区分不同噪声类型的效果差异

### 填写标注

打开 `data/annotations/human_annotation_round1.jsonl`，按以下顺序填写：

1. **先只看 `noisy` 字段** → 填 `human_readability`（1-5）
2. **再看 `original` 字段** → 填 `human_recoverability`（1-5）
3. **判断歧义** → 填 `semantic_ambiguity`（1-5）
4. 可选：填 `human_recovered_text`（你认为的原句）和 `notes`

详细评分标准见 [data/annotations/annotation_guidelines.md](data/annotations/annotation_guidelines.md)。

### 生成 Annotation Summary

填写完成后：

```bash
python -m denoise_lab.cli annotation-summary \
  --input data/annotations/human_annotation_round1.jsonl \
  --output-csv data/reports/human_annotation_round1_summary.csv \
  --output-md data/reports/human_annotation_round1_notes.md
```

输出：
- **summary.csv**：每种噪声类型的平均分
- **summary.md**：可读的 Markdown 报告

## 当前阶段

**阶段五：Baseline Denoiser。** 用三个非训练基线建立去噪基准。

---

## 阶段五：Baseline Denoiser

### 为什么先做 baseline

在接入模型之前，先用三个简单的 baseline 建立基准线：
1. **copy**：什么都不做，直接返回 noisy — 衡量噪声本身的影响
2. **rule_based**：用 confusion map 的反向表尝试恢复 — 测试规则恢复能力
3. **oracle_map**：用 ground-truth 的 changed_positions 恢复 — 估计替换型噪声的恢复上限

### 三个 baseline 的意义

| Baseline | 用途 | 局限 |
|----------|------|------|
| `copy` | 下界：noisy 本身离 original 多远 | 不做任何恢复 |
| `rule_based` | 测试 confusion map 反向恢复 | 可能过纠正（把正确字也改了） |
| `oracle_map` | 上界：知道错误位置和原字时最多恢复多少 | 只对 replace 型噪声有效，deletion 无法恢复 |

### 为什么 deletion/random_char 不适合 rule baseline

- **deletion**：信息已丢失，无法用字表恢复被删除的字
- **random_char**：随机替换不遵循 confusion map 的模式，反向查找无意义
- **mixed**：包含多种噪声，rule baseline 只能处理替换部分

### 运行三个 baseline

```bash
# Copy baseline
python -m denoise_lab.cli eval-baseline --input data/annotations/human_annotation_round1.jsonl --output data/reports/baseline_copy_results.jsonl --summary data/reports/baseline_copy_summary.csv --denoiser copy

# Rule-based baseline
python -m denoise_lab.cli eval-baseline --input data/annotations/human_annotation_round1.jsonl --output data/reports/baseline_rule_results.jsonl --summary data/reports/baseline_rule_summary.csv --denoiser rule_based

# Oracle map baseline
python -m denoise_lab.cli eval-baseline --input data/annotations/human_annotation_round1.jsonl --output data/reports/baseline_oracle_results.jsonl --summary data/reports/baseline_oracle_summary.csv --denoiser oracle_map
```

### 解读 summary

每个 summary CSV 包含：

| 字段 | 说明 |
|------|------|
| `exact_match_rate` | predicted 与 original 完全一致的比例 |
| `avg_char_accuracy` | 字符级准确率 |
| `avg_normalized_edit_distance` | 归一化编辑距离 |
| `avg_human_readability` | 人工可读性评分（来自 annotation） |

- **copy baseline** 的 exact_match_rate 应该接近 0（除非 noise rate 很低）
- **oracle_map** 对 homophone/visual 应该有较高的 exact_match_rate
- **rule_based** 如果 exact_match_rate > copy 但 < oracle，说明规则恢复有效但不完美
- **rule_based** 的 char_accuracy 可能 < copy — 这意味着过纠正

## 当前阶段

**阶段十五：Confusion Set Expansion + Resweep。** 扩展混淆集到 180+ key，提升 visual/homophone 覆盖率，重新运行 Round 2 pipeline。

---

## 阶段十三：Dataset Expansion + Annotation Reliability

### 为什么现在不继续加算法

Round 1 的主要短板不是算法，而是：
- **数据太小**：只有 20 条种子句，48 条标注样本
- **单人标注**：所有人工评分来自一个人，一致性未知
- **统计信效度不足**：每种噪声只有 8-10 条样本

### Round 2 Seed Sentences

```bash
# 查看 Round 2 种子句统计
python -m denoise_lab.cli seed-summary \
  --input data/raw/seed_sentences_round2.jsonl \
  --output data/reports/seed_round2_summary.md
```

Round 2 种子句：200 条，覆盖 6 个 domain（music_class, art_class, school_life, reading_class, science_class, classroom_instruction），每个 domain 至少 25 条。

### Round 2 Noise Sweep

```bash
python -m denoise_lab.cli sweep \
  --input data/raw/seed_sentences_round2.jsonl \
  --output-dir data/reports/noise_sweep_round2 \
  --noise-types homophone,visual,random_char,deletion,mixed \
  --rates 0.05,0.10,0.15,0.20 \
  --seed 123
```

### Round 2 Annotation Sampling

```bash
python -m denoise_lab.cli sample-annotation \
  --input data/reports/noise_sweep_round2/sweep_items.jsonl \
  --output data/annotations/human_annotation_round2.jsonl \
  --noise-types homophone,visual,random_char,deletion,mixed \
  --min-actual-cr 0.05 --max-actual-cr 0.20 \
  --max-per-noise-type 30 --seed 123
```

目标：最多 150 条，每类噪声最多 30 条。

### 多标注者支持

```bash
# 1. 标注者各自填写 annotation file 后，添加 annotator_id
python -m denoise_lab.cli normalize-annotations \
  --input data/annotations/human_annotation_round2_a1.jsonl \
  --annotator-id a1 \
  --output data/annotations/human_annotation_round2_a1_norm.jsonl

# 2. 合并多个标注者的文件
python -m denoise_lab.cli merge-annotations \
  --inputs data/annotations/human_annotation_round2_a1_norm.jsonl \
           data/annotations/human_annotation_round2_a2_norm.jsonl \
  --output data/annotations/human_annotation_round2_merged.jsonl

# 3. 计算一致性
python -m denoise_lab.cli annotation-agreement \
  --input data/annotations/human_annotation_round2_merged.jsonl \
  --agreement-output data/reports/round2_pairwise_agreement.csv \
  --variance-output data/reports/round2_score_variance.csv
```

### 一致性指标

- **Pairwise exact agreement**：两个标注者对同一 item 的评分完全相同的比例
- **Score variance**：每个 item 的评分均值、最小、最大、范围
- 当前使用 simple exact agreement，后续可加入 weighted Cohen's kappa

### 把一致性写入 Research Report

```bash
python -m denoise_lab.cli generate-report \
  --annotation-summary data/reports/human_annotation_round1_summary.csv \
  --baseline-summaries copy=data/reports/baseline_copy_summary.csv \
  --output data/reports/research_report.md \
  --seed-summary data/reports/seed_round2_summary.md \
  --agreement-summary data/reports/round2_pairwise_agreement.csv
```

### 下一阶段计划

1. **Policy-gated full eval on Round 2**：在 200 条上运行完整 pipeline
2. **Weighted kappa**：实现 Cohen's weighted kappa for ordinal scales
3. **Automatic noise-type detection**：训练 classifier
4. **Larger public benchmark comparison**

---

## 阶段十二：Policy Gate + Research Report

### 为什么需要 policy gate

前几个阶段证明：没有一种 denoiser 对所有噪声类型都最优。例如：
- `mlm_conservative` 对 homophone/visual 效果好，但对 deletion 无效
- `mlm_unified_limited` 对 deletion 有效，但可能对 homophone 过插入
- `copy` 对 random_char 最安全（不做可能错误的修改）

**Policy gate** 根据 `noise_type` 自动路由到最佳策略。

### 默认 Policy Mapping

| 噪声类型 | Policy | 原因 |
|----------|--------|------|
| homophone | mlm_conservative | MLM 利用上下文纠正同音字 |
| visual | mlm_conservative | MLM 利用上下文纠正形近字 |
| mixed | mlm_conservative | 保守策略最安全 |
| deletion | mlm_unified_limited | 需要 insert 操作恢复缺失字 |
| random_char | copy | 随机替换难以可靠恢复 |
| shuffle | copy | 乱序需要专门处理，暂不做 |

### 运行 eval-policy-gated

```bash
python -m denoise_lab.cli eval-policy-gated \
  --input data/annotations/human_annotation_round1.jsonl \
  --output data/reports/policy_gated_results.jsonl \
  --summary data/reports/policy_gated_summary.csv \
  --model hfl/chinese-macbert-base \
  --max-items 48
```

### 运行 generate-report

```bash
python -m denoise_lab.cli generate-report \
  --annotation-summary data/reports/human_annotation_round1_summary.csv \
  --baseline-summaries \
    copy=data/reports/baseline_copy_summary.csv \
    rule=data/reports/baseline_rule_summary.csv \
    heuristic=data/reports/mlm_heuristic_summary.csv \
    conservative=data/reports/mlm_iterative_conservative_summary.csv \
    policy=data/reports/policy_gated_summary.csv \
  --output data/reports/research_report.md
```

缺失的 baseline 文件不会报错，报告中标注 "Missing"。

### 下一步计划

1. **更大种子集**：扩展到 100+ 条句子
2. **多人标注**：收集 inter-annotator agreement
3. **自动噪声类型检测**：训练 classifier
4. **微调 MLM**：在噪声-原文对上 fine-tune
5. **真正的 discrete diffusion**：实现迭代去噪训练目标

---

## 阶段十一：Candidate Pruning + Threshold Sweep

### 为什么 unified edit 很慢

每个 insert/replace 候选都需要 pseudo-likelihood 评分（O(n) 次 MLM 调用）。原始实现中 insert 候选位置可达 20+ 个，每轮都需要完整评分，导致单句评估需要数十秒。

### Candidate Pruning

`rank_insertion_positions` 通过轻量规则筛选插入位置：
- 优先选择汉字和汉字之间的位置
- 降低句首/句尾/标点两侧的优先级
- 可选偏好句子中部位置

将 insert 候选从 20+ 降到 5 个，显著减少 MLM 调用次数。

### Threshold Sweep

`run_unified_threshold_sweep` 在多个配置上运行 unified edit denoiser，输出对比 summary。

### 运行 sweep-unified-mlm

```bash
python -m denoise_lab.cli sweep-unified-mlm \
  --input data/annotations/human_annotation_round1.jsonl \
  --output-dir data/reports/unified_sweep \
  --model hfl/chinese-macbert-base \
  --max-items 48
```

默认 4 个配置（可自定义）：
- conf=0.2, delta=0.0, round=2, ins_pos=5, score_pos=8
- conf=0.35, delta=0.0, round=2, ins_pos=5, score_pos=8
- conf=0.2, delta=0.05, round=2, ins_pos=5, score_pos=8
- conf=0.35, delta=0.05, round=2, ins_pos=5, score_pos=8

### 如何选择配置

- **deletion ca 要高于 copy**（.216 以上）
- **homophone/visual ca 不应明显低于 conservative**（.933/.914）
- **avg_num_inserts 不宜太高**（>1.5 说明过插入）
- **avg_num_scoring_calls_estimate 要可接受**

### 下一阶段计划

1. **Paper-style report**：汇总所有实验结果
2. **Per-noise-type policy**：不同噪声类型用不同参数
3. **项目阶段性结论**：总结 11 个阶段的发现

---

## 阶段十：Unified Edit Denoiser

### 为什么 infilling 单独运行会伤害非 deletion 样本

阶段九发现 infilling 对 deletion 有效（ca .216→.379），但对 homophone/visual 严重恶化（.912→.109）。原因是 infilling 无条件往句子里插入字符，即使句子本来不缺字。

### 核心思想：replace / insert / skip 统一竞争

每轮同时生成：
- **replace candidates**：在可疑位置 mask 并预测替换
- **insert candidates**：在间隙位置 mask 并预测插入

按 `score_delta`（sentence-level pseudo-likelihood 变化）排序，只接受最好的一个操作。如果没有候选超过 `min_score_delta` 阈值，停止。

### 运行 eval-unified-mlm

```bash
python -m denoise_lab.cli eval-unified-mlm \
  --input data/annotations/human_annotation_round1.jsonl \
  --output data/reports/mlm_unified_results.jsonl \
  --summary data/reports/mlm_unified_summary.csv \
  --model hfl/chinese-macbert-base \
  --min-confidence 0.2 --min-score-delta 0.0 --max-rounds 3
```

### 解读结果

- `num_replaces`：替换操作次数
- `num_inserts`：插入操作次数
- `num_edits` = num_replaces + num_inserts
- trace 记录每轮选择的操作和 score_delta

### 当前限制

- **仍依赖 pseudo-likelihood**：不是真正的语义判断
- **没有训练专门的 detector**：suspicious positions 仍来自 confusion map
- **insertion search 成本较高**：每个间隙位置都要尝试
- **random_char 仍难处理**：没有 suspicious replace positions

### 下一阶段计划

1. **Threshold sweep**：系统测试不同 min_confidence / min_score_delta 的效果
2. **Per-noise-type policy**：不同噪声类型用不同参数
3. **Report generation**：生成 paper-style 分析报告

---

## 阶段九：Deletion Infilling

### 为什么 deletion 无法被替换型 denoiser 处理

前面所有 denoiser（copy, rule_based, oracle_map, mlm_oracle, mlm_heuristic, mlm_iterative）都只能**替换**字符，不能**插入**新字符。deletion 噪声删除了字符，导致句子变短，需要在正确位置插入缺失字符。

### Insertion Position Search

1. 对句子中每个可能的插入位置（两个字符之间），构造 `xxx[MASK]xxx` 形式
2. 用 MLM 预测该位置最可能的字符
3. 如果 confidence 和 sentence-level delta 都达标，接受插入
4. 每轮最多插入一个字符

### 运行 eval-infilling-mlm

```bash
python -m denoise_lab.cli eval-infilling-mlm \
  --input data/annotations/human_annotation_round1.jsonl \
  --output data/reports/mlm_infilling_results.jsonl \
  --summary data/reports/mlm_infilling_summary.csv \
  --model hfl/chinese-macbert-base \
  --min-confidence 0.2 --min-score-delta 0.0 --max-insertions 2
```

### 解读 trace

```json
{
  "round": 1, "position": 2,
  "inserted_char": "的", "score": 0.72,
  "before_score": -3.1, "after_score": -2.8,
  "score_delta": 0.3, "accepted": true
}
```

- `position`: 插入位置（在 text[position-1] 和 text[position] 之间）
- `inserted_char`: MLM 预测应插入的字符
- `score_delta`: 插入后句子 pseudo-likelihood 的变化

### 当前限制

- **搜索空间大**：每个位置都要尝试，比替换更慢
- **可能多插字**：max_insertions 限制了插入数量，但仍可能插入不需要的字
- **目前只插入单字**：不处理连续缺字（如删除了"的"和"纸"）
- **pseudo-likelihood 是近似**：不等于真正的语义判断

### 下一阶段计划

1. **Unified edit denoiser**：combine replacement + infilling in one pass
2. **Joint denoising policy**：同时决定是替换还是插入
3. **Full pipeline**：copy → replacement → infilling → conservative accept/reject

---

## 阶段八：Sentence-Level Accept/Reject

### 为什么 greedy iterative 会在 visual 上下降

阶段七的 greedy 策略只看单个位置的 MLM confidence。如果 MLM 对某个位置的错误候选也给了高分（因为局部上下文不够区分），greedy 就会接受错误修改。例如把"今"改成"一"，MLM 可能觉得"一"在该位置也合理。

### 什么是 masked pseudo-likelihood

对句子中每个 CJK 字符位置，逐个 mask 并预测。如果原字符在 top-k 候选中，取其概率；否则用 epsilon。所有 log(prob) 的平均值就是句子的 pseudo-likelihood score。分数越高，说明 MLM 认为句子越"自然"。

### Conservative Strategy 流程

```
for each suspicious position:
    if MLM score >= threshold:
        candidate_text = apply change
        delta = pseudo_likelihood(candidate) - pseudo_likelihood(current)
        if delta >= min_score_delta:
            accept change
        else:
            reject (sentence didn't improve enough)
```

### 运行 conservative iterative

```bash
python -m denoise_lab.cli eval-iterative-mlm \
  --input data/annotations/human_annotation_round1.jsonl \
  --output data/reports/mlm_iterative_conservative_results.jsonl \
  --summary data/reports/mlm_iterative_conservative_summary.csv \
  --model hfl/chinese-macbert-base \
  --strategy conservative \
  --min-confidence 0.2 --min-score-delta 0.0 \
  --max-rounds 3 --max-positions 5 --score-max-positions 20
```

### 解读 score_delta

- `score_delta > 0`：修改后句子更自然 → accept
- `score_delta ≈ 0`：几乎没变化 → 取决于 min_score_delta 阈值
- `score_delta < 0`：修改后句子更不自然 → reject（避免过纠正）

### 当前限制

- **pseudo-likelihood 计算慢**：每个句子要 mask 每个位置并预测，O(n) 次 MLM 调用
- **评分来自 MLM**：不是真正的人类语义判断
- **deletion 仍不处理**
- **score_max_positions 可限制成本**：只评分前 N 个 CJK 位置

### 下一阶段计划

1. **Deletion infilling**：用 MLM 预测被删除位置应该插入什么字
2. **Compare greedy vs conservative**：系统对比两种策略
3. **Analyze rejected changes**：分析被 conservative 拒绝的修改是否确实是过纠正

---

## 阶段七：Iterative Denoising Loop

### 为什么从一次性 MLM 进入多轮去噪

阶段六的 `mlm_heuristic_mask` 一次性处理所有可疑位置，容易在某些位置做出错误修改（过纠正）。多轮去噪每次只改一个位置，更保守，更像 diffusion 的逐步去噪过程。

### 每轮只接受一个修改的原因

1. **保守策略**：每次只改最有把握的一个位置，减少累积错误
2. **类比 diffusion**：图像 diffusion 每步只去一点噪声，文本也应该逐步修正
3. **可追溯**：trace 记录每轮的决策，便于分析

### Greedy Strategy 流程

```
current = noisy
for round in 1..max_rounds:
    positions = find_suspicious(current)
    for pos in positions:
        candidates = MLM(mask current at pos)
        if best_candidate != current[pos] and score >= threshold:
            apply change → current
            break  # one change per round
    if no change this round:
        break  # converged
```

### 运行 eval-iterative-mlm

```bash
python -m denoise_lab.cli eval-iterative-mlm \
  --input data/annotations/human_annotation_round1.jsonl \
  --output data/reports/mlm_iterative_results.jsonl \
  --summary data/reports/mlm_iterative_summary.csv \
  --model hfl/chinese-macbert-base \
  --top-k 5 --min-confidence 0.2 --max-rounds 3 --max-positions 5
```

### 解读 trace

每条结果包含 `trace` 字段，记录每轮每个位置的决策：

```json
{
  "round": 1, "index": 1,
  "before_char": "添", "after_char": "天",
  "score": 0.91, "accepted": true,
  "reason": "score>=threshold"
}
```

- `accepted: true` → 该位置被修改
- `accepted: false` → 跳过（score 不足或候选与当前相同）
- `reason: "candidate_same"` → MLM 认为当前字已经正确

### 当前限制

- **没有 sentence-level accept/reject**：每轮只看单个位置的 score，不评估整句是否变好
- **deletion 暂不处理**：信息已丢失，无法恢复
- **suspicious positions 依赖 confusion map**：只检查已知的 homophone/visual value 字符

### 下一阶段计划

1. **Pseudo-likelihood scoring**：用整句 MLM score 评估修改是否让句子更"自然"
2. **Accept only if sentence score improves**：整句级别 accept/reject
3. **Compare one-shot vs iterative**：系统对比阶段六和阶段七的效果差异

---

## 阶段六：Context-Aware Masked LM Denoiser

### 为什么 rule baseline 会过纠正

第五阶段发现 `rule_based` denoiser 在 visual 噪声上把 char_accuracy 从 0.927 降到 0.739 — 它把正确的字也改错了。原因是反向 confusion map 不知道"这个字到底有没有错"。例如"老师"中的"老"碰巧也是某个 value，rule baseline 会把它改成别的字。

### 为什么 MLM 能利用上下文

Masked language model 看到 `[MASK]师教我们画画`，会根据"师"和"教"的语义预测 `MASK` 位置最可能是"老"。它**不会**把已经正确的"老"改成别的字。

### 两种 MLM denoiser

| Denoiser | 用途 | 输入 |
|----------|------|------|
| `mlm_oracle_mask` | 上限估计：已知错误位置，只 mask 那些位置 | changed_positions |
| `mlm_heuristic_mask` | 真实场景：用 confusion map 识别可疑字符 | noise_type |

- **oracle_mask**：只给错误位置，不给正确答案。MLM 自己预测。比 oracle_map 更接近真实场景。
- **heuristic_mask**：模拟真实去噪。可能过纠正（和 rule_based 类似），但 MLM 的上下文判断应该比纯字表好。

### 安装可选依赖

```bash
pip install transformers torch
# 或
pip install -e ".[mlm]"
```

### 运行 eval-mlm

```bash
# Oracle mask (已知错误位置)
python -m denoise_lab.cli eval-mlm \
  --input data/annotations/human_annotation_round1.jsonl \
  --output data/reports/mlm_oracle_results.jsonl \
  --summary data/reports/mlm_oracle_summary.csv \
  --denoiser mlm_oracle_mask \
  --model hfl/chinese-macbert-base \
  --top-k 5 --min-confidence 0.0 --max-items 20

# Heuristic mask (基于 confusion map 识别可疑字符)
python -m denoise_lab.cli eval-mlm \
  --input data/annotations/human_annotation_round1.jsonl \
  --output data/reports/mlm_heuristic_results.jsonl \
  --summary data/reports/mlm_heuristic_summary.csv \
  --denoiser mlm_heuristic_mask \
  --model hfl/chinese-macbert-base \
  --top-k 5 --min-confidence 0.2 --max-items 20
```

### 离线环境

首次运行会从 HuggingFace 下载模型。离线环境请：
1. 提前下载模型到本地目录
2. 传本地路径：`--model /path/to/local/chinese-macbert-base`

### 为什么这一步仍然不是训练模型

`eval-mlm` 只做**推理**，不微调。我们用预训练 MLM 做 zero-shot 纠错，建立"不做任何训练"的基线。如果这个基线已经比 rule_based 好，说明上下文信息本身就很有价值。

## 下一阶段计划

1. **比较所有 denoiser**：copy vs rule vs oracle vs MLM，按噪声类型对比
2. **一次性 vs 多轮纠错**：iterative denoising 是否能提升效果
3. **微调 MLM**：在噪声-原文对上微调，看是否能进一步提升

## 项目结构

```
chinese-text-denoising-lab/
├── README.md
├── pyproject.toml
├── data/
│   ├── raw/
│   │   └── seed_sentences.jsonl          # 20 条中文种子句
│   ├── processed/
│   │   └── noisy_dataset.jsonl           # 生成的带噪声数据
│   ├── annotations/
│   │   ├── annotation_template.jsonl     # 标注模板
│   │   ├── annotation_guidelines.md      # 标注指南（含 5 条示例）
│   │   └── human_annotation_round1.jsonl # Round 1 标注集
│   └── reports/
│       ├── noise_sweep/                  # sweep 输出
│       │   ├── sweep_items.jsonl
│       │   └── sweep_summary.csv
│       └── noise_calibration.json        # 校准报告
├── src/
│   └── denoise_lab/
│       ├── __init__.py
│       ├── noise.py                      # 5 种噪声函数 + 别名映射 + metadata API
│       ├── dataset.py                    # JSONL 读写 + 数据集构建
│       ├── evaluate.py                   # 评估指标（P1 + P2）
│       ├── annotation.py                # 人工标注模板生成
│       ├── annotation_stats.py          # 标注统计汇总
│       ├── calibration.py               # 噪声覆盖率分析
│       ├── experiment.py                # 噪声扫描流水线
│       ├── sampling.py                  # 标注样本抽样
│       ├── denoisers.py                 # 三个 baseline denoiser
│       ├── baseline_eval.py             # baseline 评估流水线
│       └── cli.py                       # 命令行入口
└── tests/
    ├── test_noise.py                     # 噪声函数测试
    ├── test_evaluate.py                  # 评估指标测试
    ├── test_experiment.py               # 标注 + 实验流水线测试
    ├── test_calibration.py              # 校准测试
    ├── test_sampling.py                 # 抽样测试
    └── test_annotation_stats.py         # 标注统计测试
```

## 运行测试

```bash
pip install pytest  # 如果还没装
python -m pytest -v
```

## Troubleshooting

- **pytest 找不到模块**：确保用 `pip install -e ".[dev]"` 安装，或设置 `PYTHONPATH=src`
- **Windows 编码问题**：确保终端使用 UTF-8（`chcp 65001`）
- **当前环境不能运行测试**：需要 Python 3.9+ 和 pytest，运行 `pip install pytest` 安装
