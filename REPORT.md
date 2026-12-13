# Min-Llama: Advanced Implementation Report

All numbers are accuracies. Finetuning results are **mean (std) over 3 seeds** (1337, 1, 2), with the
same hyper-parameters as the reference commands (5 epochs, lr 2e-5, batch 80 for SST / 10 for CFIMDB,
our own AdamW). The CFIMDB test file has placeholder labels, so CFIMDB test accuracy is meaningless and is
not reported. All runs were on one Kaggle T4 GPU. Code: `advanced.py`. Kaggle driver: `kaggle/advanced/run_advanced.py`.
Logs: `kaggle/logs/advanced/` and `kaggle/logs/sst_round2/`.

## 1. Two problems in the baseline pipeline

1. **No attention mask.** The reference attention (the one that produced `sanity_check.data`) has no mask.
   Every position attends to future tokens, which the causal LM never saw during pretraining.
   We checked this directly: in `sanity_check.data`, the two sequences begin with the same token but have
   different hidden states at position 0. That can only happen without a causal mask.
2. **Reading the prediction at a padding position.** Batches are right-padded. Both the zero-shot and the
   finetuning classifiers read position `-1`, which is a `<pad>` token for every sequence shorter than the
   longest one in its batch. The zero-shot prompt also ends in a trailing space (`"This movie is "`).
   The tokenizer turns it into a lone `▁` token, so the label word is predicted in an unnatural context.

We made the mask switchable (`config.use_causal_mask` / `set_causal`), so the required outputs and
`sanity_check.py` are unchanged.

## 2. Zero-shot prompting: more principled inference

The labels are scored as `log P(label word | prompt)`, renormalised over the label set, and read at the
**last real token**. On top of that we test two calibrations:
* **Contextual calibration** (Zhao et al., 2021): divide by the label distribution of the content-free
  inputs `N/A`, `""` and `[MASK]`.
* **Batch calibration** (Zhou et al., 2023): divide by the mean label distribution over the unlabeled
  inputs of the split being evaluated.

| Zero-shot variant (dev accuracy)                          | SST   | CFIMDB |
|-----------------------------------------------------------|-------|--------|
| Original `run_llama.py --option prompt` (reproduced exactly) | 0.213 | 0.502  |
| + causal mask                                             | 0.156 | 0.490  |
| + read the last *real* token                              | 0.157 | 0.571  |
| + no trailing-space token                                 | **0.255** (test 0.289) | 0.539 |
|   + contextual calibration                                | 0.241 | 0.502  |
|   + batch calibration                                     | 0.252 | **0.620** |

Fixing the inference raises SST from 0.213 to 0.255 (test: 0.224 to 0.289). With batch calibration,
CFIMDB rises from 0.502 to 0.620. The individual fixes only help in combination: masking without moving
the read-out position makes things worse, because a pad token then sees only a prefix.
The model was pretrained only on children's stories, so zero-shot SST stays near the majority-class rate
(0.262 dev / 0.286 test). This is the motivation for the finetuning methods below.

## 3. Finetuning

* **A, baseline.** Linear head on position −1, no mask. This reproduces `--option finetune`.
* **B, causal mask + last real token.** Same linear head and hyper-parameters, with a correct
  causal-LM representation of the whole sentence.
* **C, prompt-based finetuning + WiSE-FT.**
  * The input is wrapped in the zero-shot prompt.
  * The classifier is `h·W_vᵀ + b`, where `W_v` is **initialised from the LM-head rows of the label
    words** (Gao et al., 2021, LM-BFF).
  * At initialisation this model *is* the zero-shot classifier: we verified the logits are identical.
    Finetuning therefore starts from the pretrained knowledge, not from a random head.
  * After finetuning we apply **WiSE-FT** (Wortsman et al., 2022):
    `θ = (1−α)·θ_zero-shot + α·θ_finetuned`, with α ∈ {0, 0.1, …, 1} chosen on dev.

| Finetuning (3 seeds)                 | SST dev | SST test | CFIMDB dev |
|--------------------------------------|---------|----------|------------|
| Reference implementation (10 seeds)  | 0.414 (0.014) | 0.418 (0.017) | 0.800 (0.115) |
| A: baseline (ours)                   | 0.410 (0.006) | **0.426** (0.003) | 0.869 (0.027) |
| B: causal mask + last real token     | 0.401 (0.004) | 0.413 (0.018) | 0.932 (0.002) |
| C: prompt-based FT, before WiSE-FT   | 0.417 (0.011) | 0.416 (0.007) | 0.929 (0.008) |
| **C: prompt-based FT + WiSE-FT**     | **0.423** (0.008) | 0.418 (0.006) | **0.933** (0.004) |

**Findings.**

* **CFIMDB: large and very stable gain.** Dev accuracy rises from 0.869 ± 0.027 (ours) and
  0.800 ± 0.115 (reference) to **0.933 ± 0.004**.
  * With the baseline, dev accuracy is stuck at about 0.50 for the first 2–3 epochs. The classifier only
    sees the pad position, so it has to learn to route information to it through unmasked attention.
  * With the fixes, CFIMDB reaches 0.91–0.94 **after the first epoch**.
  * The variance across seeds drops by an order of magnitude, compared with both our baseline and the
    reference.
* **SST: small dev gain, no test gain.** Method C improves dev from 0.410 to 0.423 (+1.3 points). Test is
  essentially unchanged: 0.418 vs. 0.426 for our baseline and 0.418 for the reference.
  * With the causal mask, SST converges in 1–2 epochs and then overfits: training loss reaches 0.09
    while dev accuracy falls in the last epoch.
  * The fixed 5-epoch, lr 2e-5 schedule is therefore too aggressive once the representation is right.
  * WiSE-FT recovers part of this, with chosen α = 0.8–0.9.
* **Prompt-based initialisation** gives the best first-epoch accuracy on SST: 0.40 on average, against
  0.27 for A and 0.35 for B.

## 4. Regularising SST finetuning (round 2)

Method C overfits SST, so we compared three remedies on top of it. All use 3 seeds and WiSE-FT:

* **D, lower learning rate:** lr 1e-5.
* **E, transformer dropout + R-Drop** (Liang et al., 2021):
  * We turn on dropout 0.1 inside the transformer. The checkpoint was trained with dropout 0.0.
  * Each batch goes through the model twice, and we add a symmetric KL term (weight 1.0) between the two
    predictive distributions.
* **F, LoRA** (Hu et al., 2021):
  * We freeze the backbone and add rank-16 adapters to every attention and FFN projection.
  * Together with the label head this trains about 1.25M parameters instead of 41.7M; lr 5e-4.

| SST finetuning (3 seeds)            | dev           | test          |
|-------------------------------------|---------------|---------------|
| Reference implementation (10 seeds) | 0.414 (0.014) | 0.418 (0.017) |
| A: baseline (ours)                  | 0.410 (0.006) | 0.426 (0.003) |
| C: prompt-based FT + WiSE-FT        | 0.423 (0.008) | 0.418 (0.006) |
| D: C with lr 1e-5                   | 0.419 (0.003) | 0.434 (0.002) |
| **E: C + dropout 0.1 + R-Drop**     | **0.451 (0.002)** | **0.466 (0.010)** |
| F: C with LoRA r=16                 | 0.418 (0.004) | 0.427 (0.008) |

**R-Drop is clearly the best fix.** Compared with the reference it adds **+3.7 points on dev and
+4.8 points on test**, with lower variance.
* Unlike C, its dev accuracy keeps rising through epoch 4: 0.35 → 0.39 → 0.42 → 0.44 → 0.45.
  So the consistency regulariser turns the fast over-fitting into steady learning.
* A lower learning rate (D) and LoRA (F) only stabilise the result. They do not raise its level.
* Cost: R-Drop doubles the forward and backward passes (84 s/epoch vs. 44 s/epoch on a T4).
* We did not re-run CFIMDB with R-Drop. CFIMDB is already at 0.933 dev with C.

## 5. Submitted outputs

Each `*-advanced-output.txt` comes from the best configuration on **mean dev accuracy** for its dataset,
using seed 1337:

| Dataset | Configuration | dev | test |
|---------|---------------|-----|------|
| SST     | E (prompt-based FT + R-Drop + WiSE-FT) | 0.451 | 0.453 |
| CFIMDB  | C (prompt-based FT + WiSE-FT)          | 0.931 | n/a (placeholder labels) |

## 6. How to reproduce

```
python advanced.py --task sst    --mode zeroshot --use_gpu
python advanced.py --task cfimdb --mode zeroshot --use_gpu
python advanced.py --task sst    --mode finetune --head prompt --causal --wise --llama_dropout 0.1 --rdrop 1.0 --use_gpu --write_outputs
python advanced.py --task cfimdb --mode finetune --head prompt --causal --wise --use_gpu --write_outputs
# ablations: A: --head linear --pool last_pos | B: --head linear --causal | C: --head prompt --causal --wise
#            D: C + --lr 1e-5 | F: C + --lora_r 16 --lora_alpha 32 --lr 5e-4 | any: --seed N
```

## References

Hu et al. (2021), *LoRA: Low-Rank Adaptation of Large Language Models*.
Liang et al. (2021), *R-Drop: Regularized Dropout for Neural Networks*.
Gao, Fisch & Chen (2021), *Making Pre-trained Language Models Better Few-shot Learners* (LM-BFF).
Wortsman et al. (2022), *Robust fine-tuning of zero-shot models* (WiSE-FT).
Zhao et al. (2021), *Calibrate Before Use*.
Zhou et al. (2023), *Batch Calibration*.
