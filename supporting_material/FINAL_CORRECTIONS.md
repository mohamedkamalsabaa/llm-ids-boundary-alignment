# Final correction record — 2026-12-06

Compared with Main_Followup_Revised.tex. Original results, tables, figures and historical scripts retained.

- RF five-seed summary retained unchanged. The CPU replay helper uses full source-corpus hashes and the verified seed-42 split as gates; the raw corpus was not replayed in this correction. The separate fixed-split RF recalculation is retained as supplied.
- II/III-A: historical deterministic-algorithm requests with warn_only=True described accurately; historical source unchanged.
- III-C: the 36 paired VIS/HID contrasts were independently reconstructed from the archived E1 CSVs. Nominal Wilcoxon p-values and standardized differences retained in supporting material, not used as independent inference.
- III-F: single-feature and omission tests described without a causal interaction claim.
- III-D/E: clarify matched validation/content differences and that no equivalence is established.
- Introduction: distinguish provenance-linked adversarial evaluation and matched/disjoint tests from prediction-multiplicity and contamination studies.
- Discussion: explicitly scope device-disjoint and alternative feature-order training as untested.
- Weight verification: dated full-archive report and 42 recorded hash matches; preserve earlier partial audit, no claim of reloading the full raw archive here.
- Reference source check: 35 cited records matched to title/identifier or corroborating source. Not an exhaustive full-text or field-by-field audit.
- Build: pdfLaTeX twice, 8 pages, 3 figures, 5 tables, 35 bibliography items, no undefined citation/reference or overfull boxes. Nonfatal underfull layout notices remain. Visual contact sheet inspected.
- CPU verification: historical 113 checks, follow-up 48,973 checks, 616 evaluations, 42 training runs and two historical adapter evaluations, seven CSV matches, family-wise p=0.65. No new neural inference/training. GitHub remote not modified.
