# Blind-Wayfarer: adaptation analysis

## 1. Research question

When does adaptation help or hurt, and can the rover distinguish those situations from its observations?

## 2. Motivation

Separate whole-journey associations, hindsight opportunities and deployable feedback rules. Similar local observations need not imply the same best turn.

## 3. Experimental setup

Tables 4–5 reuse the fixed-30° and Repeated-10° trials. The single-pivot study uses 9,987 encounters on training layouts, with 2,000 encounters from held-out layouts for its diagnostic. The later pilot uses 240 training, 80 selection and 160 validation forests; validation has four noise trials per layout (640 journeys). Its reserved final test was not used because the pilot gate failed.

**Escape:** crossing the destination line or another boundary. **Destination success (arrival):** crossing the goal line, y < 0. **Wrong-boundary exit:** leaving through a side or the bottom; an escape, but not an arrival. **Timeout:** reaching 8,100 controller iterations; the separate 20,000-pixel path cap is also a failure. **Control cycle:** one controller iteration, not measured physical time. Larger recovery angles cost no extra cycles in this simulator. **Paired comparison:** same forest and trial seed; efficiency includes only pairs satisfying the success criterion stated below. A new failure is a trial the baseline completed but the candidate did not.

Tables 4–5 use boundary-adjusted escape paths. Table 6 uses actual travel: paired escapes for the pilot and paired destination arrivals for the final tree and repeat. Each final-tree test has 4,000 trials.

## 4. Methods and controller logic

The retry analysis groups complete journeys by forward-cycle count before their first 10° retry. It does not isolate that turn’s causal effect. Trials 837 and 353 were selected after testing as contrasting examples.

The single-pivot diagnostic tries alternative angles from saved states, then resumes fixed 30°. Its hindsight selector can inspect outcomes; the fitted feedback tree cannot. The pilot learns angle-outcome estimates from branched continuations and then evaluates frozen policies over complete journeys. It is a limited pilot, not the later full evolutionary search.

**Rover inputs:** measured heading error/change, forward commands, elapsed cycles, blockage, previous angle and turn counter as specified in `src/pilot/engine.py`. **Offline-only inputs:** position, forest geometry, configuration labels, branch outcomes and final journey lengths. Forest labels never enter the tested selector.

## 5. Installation

Tested on Linux with Python 3.12.3. Dependencies are pinned in `requirements.txt`.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
unset PYTHONPATH PYTHONHOME  # prevent unrelated ROS/system packages entering this environment
python -m pip install -r requirements.txt
```

The quick demonstration uses included frozen inputs. On its first run it downloads four unchanged simulator files from the pinned upstream commit and checks their SHA-256 hashes. Numerical table regeneration needs no upstream download. Full simulations use the release asset:

```bash
python download_assets.py
# Alternatively, download frozen-inputs.zip from Releases, then:
python download_assets.py --archive /path/to/frozen-inputs.zip
```

Automatic private-release downloading uses an authenticated GitHub CLI (`gh`); manual download needs only your browser. Both routes check the archive and every extracted file against `configs/assets.json`. No original workspace or sibling repository is required.

## 6. Quick start

```bash
python run_experiment.py --quick
```

This replays four saved pilot policies on one frozen layout from each forest family: 20 exact outcome checks.

## 7. Reproducing the reported results

```bash
python reproduce_results.py
python run_experiment.py --full --workers 4
```

The first command regenerates Tables 4–6, Figure 1 and both counterfactual/pilot summaries. It refits the original small single-pivot diagnostic tree from saved branch labels; it does not rerun simulator branches or train a new full-journey policy. The second reruns the single-pivot diagnostic and then the original pilot with its original stopping gate.

| Report item | Saved evidence | Output in `results/reproduced/` |
|---|---|---|
| Table 4 and shared cues | `repeated_10_decisions.csv`, paired outcome CSVs | `table_4.csv`, `retry_cues.json` |
| Table 5 and Figure 1 | `trajectory_353.csv`, `trajectory_837.csv`, heading CSV | `table_5.csv`; `figures/figure_1.png` |
| Table 6 | `pilot/episodes/`, `evolved/` | `table_6.csv` |
| Single pivot, pilot | `single_pivot/`, `pilot/` | `single_pivot.json`, `pilot_comparisons.json` |

Inputs are under `results/reference/`. Table 6’s tree outcomes are exact copies of the evolved-turning repository’s final and independent-repeat outcomes; provenance hashes identify them. No sibling checkout is needed.

## 8. Main quantitative results

| Paired journeys | Shorter with Repeated 10° | Same | Longer | Mean path change |
|---|---:|---:|---:|---:|
| 894 journeys with a retry | 324 | 4 | 566 | +1.88 m |
| Same second-blockage cue, 60 arrivals | 23 | 0 | 37 | See per-trial data |

Trial 837 saved 55.35 m and 767 cycles; trial 353 added 40.00 m and 571 cycles despite the similar second-blockage cue. All pilot methods escaped in 640/640 trials. Their mean changes (+9.0, +11.8 and −2.6 cycles) had intervals including zero. The final extracted tree saved mean cycles in clustered trunks, narrow passages and original-generator forests, but added cycles in isolated trunks and concave pockets; the repeat showed the same signs.

## 9. Representative figures

![Reported trajectory comparison](figures/figure_1.png)

## 10. Limitations and known discrepancies

The authors’ original seeds and trial-level results were unavailable. “Original” layouts here mean the saved local reproduction layouts, not verified published scenarios. The 8×8-pixel rover represents 0.4×0.4 m at 0.05 m/pixel. The simulator’s point-based collision checks do not certify whole-body clearance. No result establishes a universal reliability guarantee or a reduction in measured robot travel time.

A cue’s association with a whole-journey outcome is not a reliable local turn-selection rule. Hindsight branch benefits do not establish that limited sensing can identify those opportunities. The pilot’s repeated continuations are not independent learning situations. Forest-type comparisons and selected trajectories are exploratory.

## 11. Repository structure

`src/` contains controllers and analysis; `configs/` contains protocols, seeds and provenance; `results/reference/` contains frozen evidence and models; `results/reproduced/` contains regenerated summaries; `figures/` contains plots; `data/` contains small frozen demonstrations. Fresh simulations write to ignored `results/reruns/`. Virtual environments, runtime caches and full input assets are excluded from Git.

## 12. References and acknowledgements

Xu, Y., Zauner, K.-P. and Tarapore, D. (2025). *Blind-Wayfarer: A Minimalist, Probing-Driven Framework for Resilient Navigation in Perception-Degraded Environments.* [Paper](https://arxiv.org/abs/2503.07492); [upstream simulator](https://github.com/Xu-Yanran/blind_wayfarer), commit `ecd1764bcbc4888c280a1c62b4cf1b4c4bb1ab62`.

Research and report: Khushi Mhamane, *Adaptive Recovery Turning in Blind-Wayfarer*, December 2026. Upstream attribution and the unresolved licensing status are recorded in `NOTICE.md` and `LICENSE`. `configs/source_manifest.json` maps archived source files to this package; `configs/identifier_mapping.json` preserves historical experiment names.

## 13. Related experiment repositories

- [Blind-wayfarer-reproduction](https://github.com/Ishwaltz/Blind-wayfarer-reproduction)
- [Blind-wayfarer-feedback-rules](https://github.com/Ishwaltz/Blind-wayfarer-feedback-rules)
- [Blind-wayfarer-adaptation-analysis](https://github.com/Ishwaltz/Blind-wayfarer-adaptation-analysis)
- [Blind-wayfarer-evolved-turning](https://github.com/Ishwaltz/Blind-wayfarer-evolved-turning)
