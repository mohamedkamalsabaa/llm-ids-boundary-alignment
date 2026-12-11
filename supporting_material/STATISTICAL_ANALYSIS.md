# Final follow-up statistical audit (N-BaIoT)

## Scope and reproducibility
This audit uses the user-supplied `IDS_Analysis_Only.tar.gz`, the available copy of `IDS_Trained_Adapters_42.tar.gz`, and `setup_verify_4090.pyz`. The baseline manuscript is `Main (9).tex` / `_TOBESUBMITTED__IoT_ML_vs__LLM_Energy (38).pdf` (8 pages). It recomputes clean and adversarial metrics from predictions and labels, checks predictions against finite logits, recomputes token/mask equivalence and changed-input counts from the fingerprint-matched plan, checks split membership, and checks stored file digests. It does not execute neural inference or regenerate attacks. Historical results from the manuscript's two 5090 sweeps are retained as reported, not independently re-audited here.

Run with Python, NumPy, pandas and SciPy:
```
python recompute_audit.py --results IDS_Analysis_Only.tar.gz --adapters IDS_Trained_Adapters_42.tar.gz --setup setup_verify_4090.pyz --out audit
```

## Integrity
- 42 completed trainings, 2 historical adapter evaluations, 616 attack evaluations (14 per evaluated artifact); 44 clean evaluations. The attack evaluations are dependent, not 616 independent trials.
- 49,030 assertion comparisons passed, including 424 digest comparisons (some repeated through DONE/TRAINED manifests); both prepared NPZ hashes match the archived plan/extension.
- The available adapter archive is **truncated** (182,059,008 bytes, gzip EOF). Only 14/42 weight files can be read and checked. 28 weight files are unverified; their paths are in `audit.json`. All available weights checked against their recorded hashes matched. No conclusion about the missing weights' integrity is justified. The results archive is complete for this analysis. Preserve the original local weight archive and verify it independently. No rerun is required to calculate the paper's statistics.
- All 42 trainings completed in 6.696 hours of summed recorded training+evaluation runtime; 22,219/22,392 recorded optimizer attempts successful, 173 skipped (0.773%). This is not total billed wall time.
- One recorded 4090 environment across runs; torch 2.8.0+cu128, driver 595.112.07. The prepared CPU plan recorded a different scikit-learn version (1.8.0) from the 4090 runtime (1.9.1). The evaluated arrays are frozen and fingerprint-matched; do not claim the CPU RF fits were newly performed under 1.9.1.

## Main result (historical full-space reference at epsilon=0.01)
| Arm | n | Accuracy % | Recall % | Mean ASR % | Nonzero runs | Group-macro accuracy % | Outside-cluster recall % | Cluster detection |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Original | 10 | 99.895 | 99.800 | 9.018 | 3/10 | 99.8760 | 99.7143 | 300/300 in every run |
| Group | 10 | 84.875 | 69.750 | 0 | 0/10 | 99.7933 | 99.6429 | 0/300 in every run |
| Matched | 6 | 99.883 | 99.783 | 20.045 | 4/6 | 99.8622 | 99.6905 | 300/300 in every run |
| Context512 | 10 | 99.805 | 99.610 | 15.057 | 5/10 | 99.7706 | 99.4429 | 300/300 in every run |
| FP16 LoRA | 6 | 99.900 | 99.800 | 5.010 | 1/6 | 99.8819 | 99.7143 | 300/300 in every run |

All 616 attack evaluations have either 0 or exactly 300 successful targeted evasions: 460 zero, 156 nonzero; none outside the historical cluster. These are repeated evaluations, not independent samples. Group conditional ASR for the cluster itself is undefined (no originally detected cluster records); the overall row ASR is zero among the eligible records. Report the unconditional malicious miss rate alongside conditional ASR; mean clean miss rate for group is 30.25%, and attacked miss rate at this reference is also 30.25%.

## Split control and paired inference
Original train/val/test: 6000/2000/2000. Purged group arm: 5134/1704/2000; fixed test set. Matched: 5134/2000/2000; train class counts (2952 benign, 2182 malicious) equal group, but training content and validation size differ. The group purge is based on connected components of both original and alternative token representations, and disjointness also holds at 512 tokens. Matched retains overlap. Thus the matched control rules out training sample count and class counts alone, not all content effects.

Paired original→group accuracy change across 10 seeds: -15.020 pp (all 10 negative), exact two-sided sign p=0.001953. Group→matched across 6 common seeds: +14.9917 pp (all six positive), p=0.03125. These are nominal conditional, exploratory tests, not evidence from independent traffic datasets; seed set and test set fixed. Group-macro accuracy gap original versus group 0.0827 pp, outside-cluster recall gap 0.0714 pp. The 300 records account for 15 pp of the 15.02 pp row-accuracy gap.

Context512 at the original reference: 4 seeds switch from zero to nonzero, 2 reverse, 4 unchanged, exact discordant-pair p=0.6875. Matched six FP16-versus-original seeds: 1 switch each way, 4 unchanged, p=1.0. These are nominal two-sided exact binomial tests on discordant paired seed outcomes, not equivalence tests or causal proof. Do not use differences in unpaired 3/10 vs 1/6 as proof of quantization benefit.

Exact binomial 95% intervals for nonzero-run fractions (illustrative under exchangeable independent seed-run assumption): original 3/10 [6.67%,65.25%]; context512 5/10 [18.71%,81.29%]; FP16 1/6 [0.42%,64.12%]; matched 4/6 [22.28%,95.67%]; group 0/10 [0%,30.85%]. For group this is not a robustness interval because cluster clean detection fails. These intervals do not quantify generalization to other datasets or sessions. Do not pool the 30 training executions as independent Bernoulli trials; descriptive pooled count 17 zero/13 nonzero across three sessions.

## Budget sensitivity (nonzero runs)
| Arm | Full .01/.02/.05/.10 | Window .01/.02/.05/.10 |
|---|---|---|
| Original | 3/2/3/8 of 10 | 4/8/10/10 of 10 |
| Group | 0/0/0/0 of 10 | 0/0/0/0 of 10 |
| Matched | 4/2/4/5 of 6 | 4/5/5/6 of 6 |
| Context512 | 5/9/9/9 of 10 | 1/1/1/3 of 10 |
| FP16 | 1/1/3/4 of 6 | 2/4/6/5 of 6 |

No exact boundary distance is inferred; these discrete transferred perturbations are not a nested worst-case search. Nonmonotonic results are explicitly retained. Fixed historical window/full arrays are reference stress tests, not newly fitted group-disjoint surrogates. Group-fitted attacks fail the surrogate guard and alter no clean-eligible inputs at 128 tokens in these evaluations.

## Margins and RF agreement
Exploratory signed margin = logit(attack) minus logit(benign); global absolute margin and mean historical-cluster clean signed margin are computed before attack. Original clean cluster margins overlap: zero runs 10.172–12.977; nonzero runs 10.053–12.230. Exact rank-test nominal p=0.5167 for this comparison; neither diagnostic separates those groups. Group cluster clean margins are negative for every run (-18.820 to -10.352). The attacked margins describe outcomes and are not a pre-attack predictor or geometric boundary distance. FP16 is a comparison of recipes with different base preparation, not a pure precision-only causal intervention.

Archived reconstructed window RF predictions are compared only with matching token arrays (128-token arms; 34 evaluations including the two historical adapters). Original trained clean agreement 99.95–100%; group clean agreement 84.85–85%; group attacked agreement 99.85–100% on this reference. High attacked agreement does not imply robust detection. No new RF training or inference is performed here.

## Manuscript action map (not a compiled revision)
- Abstract (p.1): update 20 historical to 20 historical + 10 new original trainings, then distinguish 32 follow-up control/ablation runs (10 group, 6 matched, 10 context, 6 FP16). Replace a purely RF-based group-ASR description with direct LLaMA evaluation. Add group-disjoint/matched result and limit scope.
- Introduction contribution paragraph (p.2): distinguish response multiplicity, row weighting, baseline detection loss, and attack-construction effects.
- Method II-A/E (pp.2–4): describe 5090 historical vs 4090 follow-up, group purge and matched counts, fixed historical test, original vs new surrogate conditions, 512 context using same 40 features, unquantized FP16 LoRA, conditional ASR and group-macro accuracy. Add paired-seed analysis, exact counts, and limitations. Do not silently treat all runs as same hardware or independent samples.
- Results III-A (p.4): retain historical 4/6 and 6/4, add 4090 7/3 and qualify repeatability across environments. Update Fig.2 or move run counts to compact table.
- III-B (pp.4–5): replace the sentence saying 1/699 is only RF-based with direct LLaMA measurement at 128 tokens; denominators change across context/clean predictions. Add group-disjoint and matched results, and group-macro vs row accuracy.
- III-C (p.5): incorporate budget counts, including 0.02; distinguish fixed reference from weak group-fitted attacks, state nonmonotonicity.
- III-F (pp.6–7): preserve all 11 historical preregistered outcomes, label the new margin screen exploratory. Include context/FP16 results as evidence that truncation and NF4 are not necessary, not that larger context/FP16 are beneficial.
- Discussion/Conclusion (pp.7–8): remove statements describing completed group-disjoint and larger-budget tests as future work. Explicitly state missing causal mechanism, no independent device/corpus generalization, no packet-realizability, no strong group-fitted attack. Retain feature-order and stronger cross-corpus/device evaluation as future work.
- Page budget: replace or compact overlapping Fig.2/paragraphs and Table V presentation rather than append an extra page. Preserve historical test outcomes and factual limits. No bibliography additions are essential for these new original calculations. The existing 35 cited keys are present in the retained references.bib; reference bibliographic accuracy is a separate task.

## Proposed paper-ready paragraph
On the fixed N-BaIoT test set, ten additional 128-token QLoRA trainings on an RTX 4090 yielded seven zero-evasion and three 300-row-evasion adapters at epsilon=0.01 under the historical full-space reference. Removing representation overlap reduced mean clean accuracy from 99.895% to 84.875% and malicious recall from 99.80% to 69.75%; none of the ten purged models detected the 300-row cluster before perturbation. Six training-size- and class-count-matched controls retaining overlap detected all 300 rows and achieved 99.883% mean accuracy. Group-macro accuracies of 99.876% and 99.793% for original and purged models, respectively, show that the row-level gap is concentrated in one input group. The zero targeted-evasion rate of the purged models is therefore not evidence of robust detection. With the same 40-feature serialization, 512-token QLoRA and FP16-base LoRA still exhibited the 300-row outcome (five of ten and one of six runs, respectively, under the same reference). Neither truncation nor 4-bit quantization is necessary for the observed phenomenon; the comparisons do not identify the internal mechanism or establish a general improvement in robustness.
