# Revision record: Main (9).tex / PDF (38) to follow-up revision

## Build and source
- Main.tex derives directly from Main (9).tex; title, authors, IEEEtran class, existing font and spacing settings retained.
- Compiled locally with pdfLaTeX, using the retained 35-entry Main.bbl; 8 pages. No undefined citation/reference, LaTeX warning or overfull box on final run. All 35 cited keys occur in references.bib and Main.bbl. The bibliography is unchanged (selected recent references were spot-checked online; not a new full bibliographic audit).
- The archive includes the two revised vector PDF figures; Figure 1 is TikZ inside Main.tex. No figure-generation scripts are included.
- The figures and tables are renumbered in order of their first source placement. The final manuscript contains three figures and five tables, with the follow-up table numbered IV.
- The full old Table V is provided as a separate, uncompiled TeX fragment in supporting material. It must accompany the revised public repository or supplementary submission; it has not been uploaded to GitHub.

## Changes
| Location | Revision |
|---|---|
| Abstract, p.1 | 205 whitespace-delimited words; 20 historical + 42 new trainings, direct LLaMA group metrics, disjoint/matched and context/precision findings. |
| Introduction, pp.1–2 | Update contribution paragraph without replacing the original related work. |
| Methodology, pp.2–4 | Historical versus follow-up environment, fixed test, component purge, matched-size control, reference attacks, conditional group ASR, paired exploratory tests. |
| Fig.1, p.3 | Original pipeline layout retained; updated run counts and representation analysis. |
| Fig.2, p.4 | Three sweep counts and full-space budget sensitivity. |
| Results A–B, pp.4–5 | Add 4090 replication, direct LLaMA group metric and failure concentration across 616 dependent evaluations; combine guided/random controls with provenance. |
| Results C, pp.5–6 | Preserve absolute/proportional and visibility results; remove redundant old measurement figure; add budget sensitivity and weak-surrogate limitation. |
| Fig.3, p.6 | Original heatmap reused as vector content; replace redundant panel with 300-to-2-to-1 provenance and cluster detection under original/matched vs disjoint. |
| Results D–E, p.6; Table IV, p.7 | New group-disjoint and matched analyses, context/precision ablation, paired comparisons, illustrative exact intervals; include group-macro accuracy. |
| Results F, p.7 | Preserve cross-corpus comparisons, historical null tests, summarized pre-specified outcomes; add exploratory 73-feature weight screen. |
| Discussion and conclusion, pp.7–8 | Distinguish detection loss, conditional evasion, repeated inputs, scope of transfer attacks, and unresolved mechanism. |

## Data and verification scope
- New results are based on the earlier statistical audit from stored predictions/logits (not fresh neural inference). Weight screen recomputed using the exact embedded numbers in Astra's supplied HTML; 78/120 permutations show at least one perfect separator among 73 statistics.
- 42 newly trained adapters and two historical adapter evaluations; 14 attack configurations per adapter. The 616 evaluations are dependent.
- Group-fitted surrogates fail their guard; zero evasion is not a general robustness conclusion. The group/matched arms differ in training content and validation size. Neither the FP16 comparison nor hardware/session comparison isolates a single causal factor.
- Group-macro accuracy uses the corresponding arm's effective input groups, so 512-token group denominators differ.
- Available earlier weight archive was truncated in this environment; full raw-weight verification is not claimed. Astra reports all weights and hashes checked, and the exported statistics are used as provided. Preserve original weights locally. No new GPU training or inference was performed during manuscript revision.
- No new external references added. Existing cited keys checked; selected recent titles verified online. Full independent bibliographic/content verification of all 35 references and a full repository-to-manuscript execution audit remain outside this revision.
- Existing public GitHub URL retained. Upload the supporting data, audit code, preserved eleven-test table, and the follow-up experiment package to the research repository before submission. The remote repository was not modified.


## 2026-12-06 correction
See FINAL_CORRECTIONS.md and WEIGHT_VERIFICATION_UPDATE.md for updated verification and scope. Earlier statements describe the earlier audit.
