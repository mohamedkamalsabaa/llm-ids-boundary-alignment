# Adapter evidence and verification scope

The earlier partial-archive audit (`provenance/prior_partial_weight_audit.json`) remains an immutable historical record of a truncated upload (14/42 raw weight files checked). It is not the status of the later full archive.

A separate extraction report dated 2026-12-05, supplied by the authors, records the full archive `IDS_Trained_Adapters_42.tar(1).gz` with SHA-256 `f58b7d8cc5ce6d0686a2af2415359ecafd2e1ba77cfb71b8f09a2ed4b1127d03`. It reports 42/42 matched trained adapters, 462 successful hash comparisons, 27,882 metric comparisons with no mismatch, 5,418 tensor statistics and 2,688 LoRA-update statistics. The results-only archive hash is `688c8ff770f391f361e26946a0c23823f56fc481546f6d6b41b0c711a643ba1e`.

The recorded verification matched all 42 **reported** adapter hashes to the archived DONE.json records and verified the results-only archive hash. Extracted statistics and reported checks are retained in `results/followup/weight_statistics.json`. The full raw-weight archive was not reloaded in this release; this update distinguishes the supplied full-archive verification from the current cross-check of recorded hashes. No new neural inference was performed. Raw weight files are not distributed. To independently recheck raw tensors, use `statistical_analysis/check_weight_statistics.py` with an authorized copy of the full archive.
