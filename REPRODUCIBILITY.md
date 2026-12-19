# Reproducibility record

Verified locally on 20 December 2026 using fresh Python 3.12.3 virtual environments on Linux (AMD Ryzen 7 7435HS, 8 cores / 16 threads). Each repository was installed from its own pinned `requirements.txt`. The later original search ran on Python 3.8.10; this package does not claim bitwise-identical retraining across Python/NumPy versions.

The host exports ROS paths through `PYTHONPATH`. Unsetting `PYTHONPATH` and `PYTHONHOME`, as shown in the README, prevents unrelated host packages from entering the virtual environment. No host ROS packages were changed.

## Verified evidence

| Check | Result |
|---|---|
| Table 4 and mixed-layout counts | Matched |
| Table 5, trials 837/353 and shared-cue counts | Matched |
| Figure 1 | Regenerated from saved cycle-by-cycle positions and frozen geometry |
| Table 6 | Pilot, final-tree and repeat rows matched |
| Single-pivot diagnostic | Original tree refit from saved outcomes; 387/2,000 hindsight benefits and +11.6-cycle result matched |
| Pilot validation | 640/640 escapes for each reported method; all three interval statements matched |
| Quick replay | 20 exact saved outcomes across four policies and five families |

Table 6’s final-tree and repeat data are copied from the full-journey evolutionary study, with source hashes. They are not additional independent experiments. Full branch generation and the complete pilot were **not** rerun during packaging. The pilot’s final-test split remained unused. The single-pivot tree refit is an analysis of frozen data, explicitly distinguished from a new policy-search run.

## Verification procedure

`python run_experiment.py --quick` compares outcomes against frozen records and fails on a mismatch. `python reproduce_results.py` rebuilds report tables/figures and checks reported values at their printed precision; original saved confidence limits are checked where supplied. Exact replay checks include cycles, path and terminal coordinates, not just success totals.

`configs/packaging_verification.json` records final commands, exit codes and measured runtimes. Commands were launched from outside the repository to check path independence. Detailed numerical checks are under `results/reproduced/*verification.json`. The expensive `--full` command is provided but is not presented as fully rerun during packaging.

## Data and source integrity

Frozen release assets have an archive SHA-256 and per-file hashes in `configs/assets.json`; the downloader validates both and refuses conflicting overwrites. Smoke/unit-test maps, redundant populations and caches are excluded. `configs/source_manifest.json` records original source hashes and packaged-file hashes; package reconstruction scripts are identified in `configs/packaging_changes.json`.

The original experimental workspaces were read only. A before/after inventory of 88,175 original files found no content, size, modification-time or file-list changes. Virtual environments, Git internals, caches and duplicate archive directories were outside that inventory. No original Git history was imported.

## Interpretation limits

Escape and arrival are different outcomes. Means conditioned on paired successes exclude failures and must be read alongside failure counts. Control cycles are not calibrated seconds. The authors’ original seeds were unavailable, whole-rover clearance is unverified, and the upstream code’s public redistribution licence remains unresolved. See README and NOTICE.

The first simulator run downloads pinned upstream files. If GitHub’s raw-file endpoint fails, the downloader uses GitHub’s contents API for the same commit and verifies the same SHA-256. This addresses connection resets observed during clean-folder installation checks; it does not change experimental code.

Final distribution checks also passed in separate clean folders containing only the Git payload and the downloader patch, using the already-verified dependency environments. Quick demonstrations and table/figure regeneration required neither the original workspace nor the full frozen-input archive. The API fallback was independently exercised for all four upstream files and all checksums matched.
