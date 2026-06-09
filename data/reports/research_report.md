# Discrete Text Denoising Toy Study

> Chinese Text Denoising Lab — Research Report
> Generated from 12 experimental phases

---

## 1. Research Question

This study investigates three questions about Chinese text denoising:

1. **Can local token noise in Chinese text be recovered through context-aware denoising?**
2. **Is noise type more important than raw corruption rate for recoverability?**
3. **Does a unified editing strategy (replace + insert) outperform single-operation strategies?**

We use a toy dataset of K-5 classroom sentences with 5 noise types (homophone, visual, random_char, deletion, mixed) and evaluate copy, rule-based, MLM-based, and policy-gated denoisers.

---

## 2. Dataset

- **Seed sentences:** 20 Chinese short sentences (K-5 classroom, music, art, campus life)
- **Annotated samples:** 48 items selected from noise sweep (actual_cr 0.05-0.20)
- **Noise types:** homophone_like, visual_like, random_char, deletion, mixed
- **Annotation dimensions:** human_readability, human_recoverability, semantic_ambiguity (1-5 scale)

---

## 3. Human Annotation Findings

| Noise Type | # Items | Avg Readability | Avg Recoverability | Avg Ambiguity |
|------------|---------|-----------------|-------------------|---------------|
| deletion | 30 | 3.63 | 3.73 | 2.27 |
| homophone | 30 | 3.8 | 4.33 | 1.53 |
| mixed | 30 | 3.37 | 3.37 | 2.47 |
| random_char | 30 | 3.4 | 3.47 | 2.6 |
| visual | 30 | 4.7 | 4.7 | 1.3 |


**Key observation:** At similar corruption rates (~0.08-0.13), different noise types produce very different readability scores. random_char is hardest to read; visual/homophone/deletion are more tolerable.

---

## 4. Baseline Findings

### Char Accuracy Comparison

| Noise Type | copy ca | rule ca | heuristic ca | conservative ca | policy ca |
|------------|--------|--------|--------|--------|--------|
| deletion | 0.2155 | 0.2155 | 0.2155 | 0.2155 | — |
| homophone | 0.9118 | 0.8006 | 0.9167 | 0.9333 | — |
| mixed | 0.6461 | 0.4294 | — | 0.6188 | — |
| random_char | 0.8969 | 0.8969 | — | 0.8969 | — |
| visual | 0.927 | 0.7391 | — | 0.9143 | — |
| (missing) | — | — | — | — | — |


### Denoiser Descriptions

| Denoiser | Strategy |
|----------|----------|
| copy | No correction (baseline) |
| rule | Reverse confusion map lookup |
| heuristic | MLM one-shot with suspicious position detection |
| conservative | MLM iterative with sentence-level accept/reject |
| infilling | MLM insertion for deletion recovery |
| unified | MLM replace + insert competition |
| policy | Policy-gated: conservative for replace, unified for deletion, copy for random |

---

## 5. Key Findings

1. **Noise type matters more than raw corruption rate.** At ~0.10 actual corruption rate, readability ranges from 2.7 (random_char) to 4.25 (visual). The semantic nature of the noise, not just its quantity, determines recoverability.

2. **Rule-based reverse confusion maps overcorrect.** The rule_based denoiser reduces char_accuracy from 0.912 to 0.801 on homophone noise — it changes correct characters that happen to appear in the reverse map.

3. **Context-aware MLM reduces overcorrection.** The mlm_heuristic denoiser uses surrounding context to decide whether to change a character, avoiding the blind overcorrection of rule-based methods.

4. **Conservative sentence-level accept/reject improves stability.** By requiring that each change improves the sentence-level pseudo-likelihood score, the conservative strategy prevents harmful modifications.

5. **Infilling helps deletion but hurts non-deletion.** The infilling denoiser improves deletion char_accuracy from 0.216 to 0.379, but severely degrades other noise types (homophone: 0.912→0.109) by inserting unnecessary characters.

6. **Unified edit denoising is promising but computationally expensive.** The unified approach (replace + insert competition) avoids infilling's over-insertion problem, but requires O(n) MLM calls per candidate position.

7. **Policy gating is the practical solution.** Routing deletion to unified_limited, homophone/visual/mixed to conservative, and random_char to copy achieves the best balance across all noise types.

---

## 6. Limitations

- **Toy dataset:** Only 20 seed sentences, 48 annotated samples. Results may not generalize.
- **Single annotator:** All human scores from one person. Inter-annotator agreement not measured.
- **Synthetic noise:** Real-world typos have different distributions than rule-based noise.
- **MLM pseudo-likelihood is expensive:** Each scoring call requires O(n) forward passes.
- **Not trained end-to-end:** All denoisers use pre-trained MLM without fine-tuning.
- **Not a true diffusion model:** No iterative noising-denoising training objective yet.

---

## 7. Next Steps

1. **Larger seed set:** Expand to 100+ sentences covering more domains.
2. **Multiple annotators:** Collect inter-annotator agreement data.
3. **Automatic noise-type detection:** Train a classifier to identify noise type without labels.
4. **Better deletion handling:** Explore span-level infilling and redundancy detection.
5. **True iterative discrete diffusion:** Implement a training objective that learns to denoise iteratively, analogous to continuous diffusion models.
6. **Fine-tune MLM:** Fine-tune chinese-macbert-base on noise-corrupted text pairs.
7. **Per-noise-type policy optimization:** Learn optimal policy parameters from data.


---

## 8. Dataset Expansion (Round 2)

# Seed Sentence Summary


**Total sentences:** 200


## Domain Distribution

| Domain | Count |
|--------|-------|
| art_class | 34 [OK] |
| classroom_instruction | 33 [OK] |
| music_class | 34 [OK] |
| reading_class | 33 [OK] |
| school_life | 33 [OK] |
| science_class | 33 [OK] |

## Grade Band

| Grade Band | Count |
|------------|-------|
| K-5 | 200 |

## Sentence Length (CJK characters)

- Average: 12.2
- Min: 8
- Max: 16

## Top 30 Characters

| Rank | Char | Count |
|------|------|-------|
| 1 | 的 | 96 |
| 2 | 我 | 74 |
| 3 | 们 | 71 |
| 4 | 了 | 65 |
| 5 | 学 | 58 |
| 6 | 老 | 43 |
| 7 | 师 | 43 |
| 8 | 课 | 42 |
| 9 | 上 | 40 |
| 10 | 一 | 37 |
| 11 | 要 | 33 |
| 12 | 在 | 32 |
| 13 | 画 | 31 |
| 14 | 小 | 29 |
| 15 | 天 | 29 |
| 16 | 同 | 29 |
| 17 | 做 | 23 |
| 18 | 校 | 21 |
| 19 | 读 | 21 |
| 20 | 大 | 20 |
| 21 | 用 | 20 |
| 22 | 请 | 19 |
| 23 | 好 | 19 |
| 24 | 里 | 19 |
| 25 | 音 | 18 |
| 26 | 乐 | 18 |
| 27 | 书 | 18 |
| 28 | 有 | 17 |
| 29 | 时 | 16 |
| 30 | 今 | 16 |

> All domains meet minimum requirement of 25 sentences.


---

## 9. Annotation Reliability

*Not available yet. Run `annotation-agreement` on merged annotator files to generate.*

---

## 10. Round 2 Quality Gate

### Sweep Quality

| Noise Type | Total | Eligible | Avg CR | Recommendation |
|------------|-------|----------|--------|----------------|
| deletion | 800 | 405 | 0.1997 | OK |
| homophone | 800 | 458 | 0.1342 | OK |
| mixed | 800 | 284 | 0.1621 | OK |
| random_char | 800 | 395 | 0.2176 | Actual CR too high. Lower requested rate or sample narrower range. |
| visual | 800 | 451 | 0.0677 | OK |

### Annotation Quality

- **Total samples:** 150
- **Missing human fields:** 150
- **Duplicate noisy groups:** 0

**Recommendations:**
- Annotation not started yet.
