"""Resumable CPU pilot. No final-test access until frozen candidates pass validation."""
from __future__ import annotations

import argparse
import csv
import fcntl
import hashlib
import importlib.metadata
import itertools
import json
import os
import pickle
import platform
import random
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

from engine import (ACTIONS, CONFIG, GROUPS, HORIZON, RESULTS, ROOT, Constant, atomic_json,
                    continue_snapshot, environment_directory, layouts, prepare_environment,
                    run_episode, seed_for, snapshot)
import numpy as np
from scipy.stats import beta
from learning import export_simple, shortlist, train_candidates

_POLICIES = {}


def load_policy(path):
    if path not in _POLICIES:
        with open(path, "rb") as stream:
            _POLICIES[path] = pickle.load(stream)
    return _POLICIES[path]


def capture_layout(job):
    spec, source, repeats, limit = job["spec"], job.get("source"), job["repeats"], job["limit"]
    saved, seen, originals = [], 0, []
    rng = random.Random(seed_for("sample-pivots", spec["layout_id"], job["round"]))
    def capture(agent, collision):
        nonlocal seen
        seen += 1
        position = seen-1 if seen <= limit else rng.randrange(seen)
        if position < limit:
            event = snapshot(agent, collision)
            event["capture_trial"] = current_trial
            event["pivot_index"] = agent.pivot_count
            if position == len(saved):
                saved.append(event)
            else:
                saved[position] = event
    for current_trial in range(CONFIG["counterfactual"]["capture_trials"]):
        policy = load_policy(source) if source else Constant()
        originals.append(run_episode(spec, current_trial, policy, capture))
    events = []
    for index, state in enumerate(saved):
        outcomes = {str(int(a)): [] for a in ACTIONS}
        for repeat in range(repeats):
            future = seed_for("future", spec["layout_id"], job["round"], index, repeat)
            for angle in ACTIONS:
                result = continue_snapshot(spec, state, int(angle), future)
                outcomes[str(int(angle))].append({k: result[k] for k in
                    ("success", "destination_success", "termination", "control_cycles", "budgeted_cycles", "raw_path_px")})
        events.append(dict(event_id="%s_r%d_e%d" % (spec["layout_id"], job["round"], index),
                           layout_id=spec["layout_id"], family=spec["family"],
                           history=state["history"], capture_trial=state["capture_trial"],
                           pivot_index=state["pivot_index"], cycle=state["sim"]["_cycle"],
                           outcomes=outcomes))
    return dict(layout_id=spec["layout_id"], source_policy=source,
                encounters_seen=seen, events=events, original_episodes=originals)


class RandomAngles:
    def __init__(self, probabilities, seed):
        self.probabilities = probabilities
        self.rng = random.Random(seed)
    def choose(self, history):
        return self.rng.choices(list(map(int, ACTIONS)), weights=self.probabilities, k=1)[0]


def evaluate_job(job):
    description = job["policy"]
    if description["kind"] == "fixed":
        policy = Constant(description["angle"])
    elif description["kind"] == "random":
        policy = RandomAngles(description["probabilities"], seed_for("random-actions", job["spec"]["layout_id"], job["trial"]))
    else:
        policy = load_policy(description["file"])
    return run_episode(job["spec"], job["trial"], policy)


def benchmark_job(spec):
    started = time.perf_counter()
    for trial in range(2):
        for angle in ACTIONS:
            run_episode(spec, trial, Constant(int(angle)))
    return time.perf_counter()-started


def interval_summary(rows, baseline, bootstrap=2000):
    paired = []
    for row in rows:
        b = baseline[(row["layout_id"], row["trial"])]
        both = row["success"] and b["success"]
        paired.append(dict(layout_id=row["layout_id"], family=row["family"], trial=row["trial"],
            baseline_success=b["success"], policy_success=row["success"],
            new_failure=bool(b["success"] and not row["success"]),
            rescue=bool(not b["success"] and row["success"]),
            baseline_cycles=b["control_cycles"], policy_cycles=row["control_cycles"],
            jointly_successful=both,
            cycle_change=row["control_cycles"]-b["control_cycles"] if both else None,
            path_change_px=row["raw_path_px"]-b["raw_path_px"] if both else None,
            budgeted_cycle_change=row["budgeted_cycles"]-b["budgeted_cycles"],
            success_change=int(row["success"])-int(b["success"]),
            substantial_slowdown=bool(both and row["control_cycles"] > b["control_cycles"]+max(90, .1*b["control_cycles"]))))
    by_layout = {}
    for p in paired:
        by_layout.setdefault(p["layout_id"], []).append(p)
    aggregate = np.asarray([[sum(p["cycle_change"] or 0 for p in group),
                             sum(p["jointly_successful"] for p in group),
                             sum(p["success_change"] for p in group), len(group)]
                            for group in by_layout.values()], float)
    jointly = [p for p in paired if p["jointly_successful"]]
    ci, success_ci = [None, None], [None, None]
    if len(aggregate):
        rng = np.random.RandomState(77291)
        indices = rng.randint(0, len(aggregate), size=(bootstrap, len(aggregate)))
        draws = aggregate[indices].sum(axis=1)
        valid = draws[:, 1] > 0
        if valid.any():
            ci = np.quantile(draws[valid, 0]/draws[valid, 1], [.025, .975]).tolist()
        success_ci = np.quantile(draws[:, 2]/draws[:, 3], [.025, .975]).tolist()
    k = sum(any(p["new_failure"] for p in group) for group in by_layout.values())
    n = len(by_layout)
    upper = float(beta.ppf(.95, k+1, n-k)) if k < n else 1.0
    counts = {key: sum(p[key] for p in paired) for key in
              ("baseline_success", "policy_success", "new_failure", "rescue", "substantial_slowdown")}
    summary = dict(scenarios=len(rows), layouts=n, **counts,
        mean_cycle_change=float(np.mean([p["cycle_change"] for p in jointly])) if jointly else None,
        cycle_change_95_interval=ci,
        mean_path_change_px=float(np.mean([p["path_change_px"] for p in jointly])) if jointly else None,
        mean_budgeted_cycle_change=float(np.mean([p["budgeted_cycle_change"] for p in paired])) if paired else None,
        completion_difference_95_interval=success_ci,
        upper95_fraction_layouts_with_any_new_failure=upper,
        baseline_destination_completions=sum(baseline[(r["layout_id"], r["trial"])]["destination_success"] for r in rows),
        policy_destination_completions=sum(r["destination_success"] for r in rows))
    summary["passes_empirical_gate"] = bool(counts["new_failure"] == 0 and ci[1] is not None and ci[1] < 0)
    return summary, paired


class Pilot:
    def __init__(self, workers, run_name, smoke=False):
        self.workers = workers
        self.directory = RESULTS / run_name
        self.directory.mkdir(parents=True, exist_ok=True)
        self.smoke = smoke
        self.started = time.time()
        self.lock = (self.directory / "process.lock").open("a+")
        fcntl.flock(self.lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        source = {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                  for p in list((ROOT/"src/pilot").glob("*.py"))+list((ROOT/"src/pilot/vendor").glob("*.py"))+[ROOT/"configs/pilot.json", ROOT/"requirements.txt"]}
        manifest = self.directory / "run_manifest.json"
        if manifest.exists():
            previous = json.loads(manifest.read_text())
            if previous["source_hashes"] != source:
                raise RuntimeError("Source/config changed; use a new run name, do not mix results")
        else:
            atomic_json(manifest, dict(source_hashes=source, config=CONFIG, python=sys.version,
                platform=platform.platform(), runtime_versions={p: importlib.metadata.version(p) for p in
                    ("numpy", "scipy", "Pillow", "matplotlib", "scikit-learn")},
                started_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), smoke=smoke))
        self.status("starting")

    def status(self, stage, **extra):
        record = dict(stage=stage, pid=os.getpid(), workers=self.workers,
                      updated_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                      elapsed_this_process_s=time.time()-self.started, **extra)
        atomic_json(self.directory / "status.json", record)
        print(json.dumps(record), flush=True)

    def specs(self, split):
        all_specs = layouts(split)
        if self.smoke:
            return [dict(s, layout_id="smoke_"+s["layout_id"], geometry_seed=s["geometry_seed"]+1000000)
                    for s in all_specs if s["index"] < 2]
        return all_specs

    def execute_cached(self, jobs, worker, directory, stage):
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        pending = [j for j in jobs if not (directory / (j["key"]+".json")).exists()]
        self.status(stage, completed=len(jobs)-len(pending), total=len(jobs))
        with ProcessPoolExecutor(max_workers=self.workers) as pool:
            futures = {pool.submit(worker, j): j["key"] for j in pending}
            for count, future in enumerate(as_completed(futures), 1):
                result = future.result()
                atomic_json(directory / (futures[future]+".json"), result)
                if count % max(1, min(10, len(pending)//10)) == 0 or count == len(pending):
                    self.status(stage, completed=len(jobs)-len(pending)+count, total=len(jobs))
        return [json.loads((directory / (j["key"]+".json")).read_text()) for j in jobs]

    def prepare(self):
        self.status("prepare frozen training/selection/validation environments")
        specs = [s for split in ("training", "selection", "validation") for s in self.specs(split)]
        with ProcessPoolExecutor(max_workers=self.workers) as pool:
            for _ in pool.map(prepare_environment, specs):
                pass
        self.status("environments prepared", environments=len(specs), final_environments_accessed=False)

    def verify(self):
        self.status("baseline equivalence")
        checks = []
        for spec in [s for s in self.specs("training") if s["index"] < 2]:
            for trial in range(2):
                original = run_episode(spec, trial, original=True)
                instrumented = run_episode(spec, trial, Constant())
                fields = ("success", "termination", "control_cycles", "raw_path_px", "final_x", "final_y", "final_angle", "turn_counter")
                if any(original[k] != instrumented[k] for k in fields):
                    raise AssertionError((spec, original, instrumented))
                checks.append(dict(layout_id=spec["layout_id"], trial=trial, exact=True))
        atomic_json(self.directory / "baseline_equivalence.json", checks)

    def benchmark(self):
        if self.smoke:
            return
        path = self.directory / "worker_benchmark.json"
        if path.exists():
            self.workers = json.loads(path.read_text())["selected_workers"]
            return
        specs = [s for s in self.specs("training") if s["index"] <
                 (16 if s["family"] == "public_generator" else 8)]
        records = []
        for workers in sorted(set(min(os.cpu_count() or 1, w) for w in (12, 20, 24, 28))):
            self.status("worker benchmark", candidate_workers=workers)
            started = time.perf_counter()
            with ProcessPoolExecutor(max_workers=workers) as pool:
                list(pool.map(benchmark_job, specs))
            elapsed = time.perf_counter()-started
            records.append(dict(workers=workers, elapsed_s=elapsed, episodes=len(specs)*18,
                                episodes_per_s=len(specs)*18/elapsed))
        self.workers = min(records, key=lambda r: r["elapsed_s"])["workers"]
        atomic_json(path, dict(results=records, selected_workers=self.workers))

    def collect(self, split, round_number=0, source=None):
        specs = self.specs(split)
        if round_number and not self.smoke:
            limit = 40 if split == "training" else 20
            specs = [s for s in specs if s["index"] < (limit if s["family"] == "public_generator" else limit//4)]
        jobs = [dict(key=s["layout_id"], spec=s, round=round_number, source=source,
                     repeats=2 if self.smoke else CONFIG["counterfactual"]["future_noise_repeats"],
                     limit=2 if self.smoke else CONFIG["counterfactual"]["events_per_layout"]) for s in specs]
        rows = self.execute_cached(jobs, capture_layout,
            self.directory / ("counterfactual_round%d" % round_number) / split,
            "counterfactual %s round %d" % (split, round_number))
        if source is None:
            cache = self.directory / "episodes" / "fixed30"
            for row in rows:
                for episode in row["original_episodes"]:
                    atomic_json(cache / ("%s_t%d.json" % (episode["layout_id"], episode["trial"])), episode)
        return [event for row in rows for event in row["events"]]

    def evaluate(self, description, split):
        count = 2 if self.smoke else CONFIG["splits"][split]["trials"]
        jobs = [dict(key="%s_t%d" % (s["layout_id"], trial), spec=s, trial=trial, policy=description)
                for s in self.specs(split) for trial in range(count)]
        return self.execute_cached(jobs, evaluate_job, self.directory / "episodes" / description["name"],
                                   "%s %s" % (split, description["name"]))

    def summarize(self, rows, baseline, name, split):
        mapping = {(r["layout_id"], r["trial"]): r for r in baseline}
        summary, pairs = interval_summary(rows, mapping, CONFIG["bootstrap_replicates"])
        summary["families"] = {}
        for family in CONFIG["families"]:
            summary["families"][family] = interval_summary([r for r in rows if r["family"] == family], mapping,
                                                           CONFIG["bootstrap_replicates"])[0]
        # Predefined geometric parameters are analysis-only, never policy inputs.
        summary["configuration_parameters"] = {}
        for family, parameters in {"narrow_passages": ("gap_px", "stagger_px"),
                                   "concave_pockets": ("mouth_px", "depth_px")}.items():
            family_rows = [r for r in rows if r["family"] == family]
            geometry = {s["layout_id"]: prepare_environment(s)["parameters"] for s in self.specs(split) if s["family"] == family}
            for parameter in parameters:
                for value in sorted(set(g[parameter] for g in geometry.values())):
                    subset = [r for r in family_rows if geometry[r["layout_id"]][parameter] == value]
                    summary["configuration_parameters"]["%s:%s=%s" % (family, parameter, value)] = interval_summary(
                        subset, mapping, CONFIG["bootstrap_replicates"])[0]
        out = self.directory / "comparisons" / split
        atomic_json(out / (name+".json"), summary)
        if pairs:
            with (out / (name+"_paired.csv")).open("w", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=list(pairs[0]))
                writer.writeheader()
                writer.writerows(pairs)
        return summary

    def select(self, candidates, baseline, split="selection"):
        evaluated = []
        for candidate in candidates:
            rows = self.evaluate(candidate, split)
            score = self.summarize(rows, baseline, candidate["name"], split)
            evaluated.append(dict(candidate=candidate, score=score))
        def key(item):
            s = item["score"]
            return (s["new_failure"], -s["policy_success"],
                    s["mean_cycle_change"] if s["mean_cycle_change"] is not None else float("inf"))
        return sorted(evaluated, key=key)

    def run(self):
        self.prepare()
        self.verify()
        self.benchmark()
        train = self.collect("training")
        selection_events = self.collect("selection")
        self.status("fit outcome predictors and simple rules", training_events=len(train), selection_events=len(selection_events))
        manifest = train_candidates(train, selection_events, self.directory / "models_round0")
        candidates = shortlist(manifest)
        fixed = [dict(name="fixed%d" % a, kind="fixed", angle=int(a)) for a in ACTIONS]
        baseline = self.evaluate(next(m for m in fixed if m["angle"] == 30), "selection")
        fixed_results = self.select(fixed, baseline)
        ranked = self.select(candidates, baseline)
        # Collect additional training encounters reached by a promising current policy.
        # Validation and final layouts are not involved in this iteration.
        if ranked and ranked[0]["score"]["new_failure"] == 0 and ranked[0]["score"]["mean_cycle_change"] is not None and ranked[0]["score"]["mean_cycle_change"] < 0:
            source = ranked[0]["candidate"]["file"]
            train += self.collect("training", 1, source)
            selection_events += self.collect("selection", 1, source)
            self.status("refit using encounters reached by the candidate")
            manifest = train_candidates(train, selection_events, self.directory / "models_round1")
            candidates = shortlist(manifest)
            # Names are prefixed so no first-round episode cache can be reused.
            for m in candidates:
                m["name"] = "round1_"+m["name"]
            ranked = self.select(candidates, baseline)
        simple = next((r for r in ranked if r["candidate"]["kind"] == "simple"), None)
        learned = next((r for r in ranked if r["candidate"]["kind"] == "forest"), None)
        current_only = next((r for r in ranked if r["candidate"]["kind"] == "forest" and r["candidate"]["history"] == 1), None)
        with_history = next((r for r in ranked if r["candidate"]["kind"] == "forest" and r["candidate"]["history"] > 1), None)
        reduced = None
        # Information search is conditional on selection evidence for a useful
        # complex controller and no passing simple rule. All models are retrained.
        if learned and learned["score"]["passes_empirical_gate"] and not (simple and simple["score"]["passes_empirical_gate"]) and not self.smoke:
            self.status("conditional minimum-information retraining")
            ablations = train_candidates(train, selection_events, self.directory / "information_models", ablation=True)
            ablations = shortlist(ablations, ablation=True)
            for m in ablations:
                m["name"] = "information_"+m["name"]
            reduced_ranked = self.select(ablations, baseline)
            passing = [r for r in reduced_ranked if r["score"]["passes_empirical_gate"]]
            if passing:
                reduced = min(passing, key=lambda r: (r["candidate"]["input_fields"], r["candidate"]["history"], r["score"]["mean_cycle_change"]))
            atomic_json(self.directory / "information_search.json", dict(results=reduced_ranked,
                interpretation="Smallest tested subset; proxy screening means this is not an exhaustive proof of a minimum. Selectors are reduced; underlying Forest-Pledge still uses its original sensing."))
        chosen = list({r["candidate"]["name"]: r for r in
                       (simple, learned, current_only, with_history, reduced) if r}.values())
        atomic_json(self.directory / "frozen_selection.json", dict(candidates=chosen, fixed=fixed_results,
            selection_only=True, final_accessed=False))
        if simple:
            export_simple(load_policy(simple["candidate"]["file"]), self.directory / "candidate_simple_rule")
        validation_baseline = self.evaluate(dict(name="fixed30", kind="fixed", angle=30), "validation")
        validation = []
        tuned = fixed_results[0]["candidate"]
        to_check = [r["candidate"] for r in chosen]
        if tuned["name"] != "fixed30":
            to_check.append(tuned)
        if learned:
            teacher_rows = self.evaluate(learned["candidate"], "selection")
            counts = np.asarray([sum(r["angle_counts"].get(str(int(a)), 0) for r in teacher_rows) for a in ACTIONS], float)
            counts = counts / counts.sum() if counts.sum() else np.asarray([float(a == 30) for a in ACTIONS])
            to_check.append(dict(name="frequency_matched_random", kind="random", probabilities=counts.tolist()))
        for candidate in to_check:
            rows = self.evaluate(candidate, "validation")
            validation.append(dict(candidate=candidate, score=self.summarize(rows, validation_baseline, candidate["name"], "validation")))
        if current_only and with_history:
            self.summarize(self.evaluate(with_history["candidate"], "validation"),
                           self.evaluate(current_only["candidate"], "validation"),
                           "history_vs_current_record", "validation")
        if tuned["name"] != "fixed30":
            tuned_rows = self.evaluate(tuned, "validation")
            for candidate in to_check:
                if candidate["kind"] in ("simple", "forest", "random"):
                    self.summarize(self.evaluate(candidate, "validation"), tuned_rows,
                                   candidate["name"]+"_vs_tuned_fixed", "validation")
        passing = [r for r in validation if r["candidate"]["kind"] in ("simple", "forest") and r["score"]["passes_empirical_gate"]]
        final_results = []
        if passing and not self.smoke:
            # Evaluate the already frozen selection candidates, not a newly
            # optimized winner on validation. Final data never update policies.
            self.status("pilot gate passed; frozen final evaluation")
            final_baseline = self.evaluate(dict(name="fixed30", kind="fixed", angle=30), "final")
            for candidate in to_check:
                rows = self.evaluate(candidate, "final")
                final_results.append(dict(candidate=candidate, score=self.summarize(rows, final_baseline, candidate["name"], "final")))
            if current_only and with_history:
                self.summarize(self.evaluate(with_history["candidate"], "final"),
                               self.evaluate(current_only["candidate"], "final"),
                               "history_vs_current_record", "final")
            if tuned["name"] != "fixed30":
                tuned_rows = self.evaluate(tuned, "final")
                for candidate in to_check:
                    if candidate["kind"] in ("simple", "forest", "random"):
                        self.summarize(self.evaluate(candidate, "final"), tuned_rows,
                                       candidate["name"]+"_vs_tuned_fixed", "final")
        result = dict(smoke=self.smoke, training_events=len(train), selection_events=len(selection_events),
                      selection=ranked, fixed_selection=fixed_results, validation=validation, final=final_results,
                      gate_passed=bool(passing),
                      interpretation="No large evolutionary search is launched automatically. A non-passing pilot does not establish that sensing is insufficient.")
        atomic_json(self.directory / "summary.json", result)
        self.report(result)
        self.status("complete", gate_passed=bool(passing), final_test_accessed=bool(final_results),
                    report=str(self.directory / "REPORT.md"))

    def report(self, result):
        lines = ["# Adaptive rule discovery — pilot results", "",
            "This is a diagnostic run, not a guaranteed-safe controller or an exact reproduction of published trial seeds.", "",
            "Primary metric: control cycles. Original escape and destination-line completion are reported separately.",
            "The simulator retains the original collision and compass dynamics. Physical time is not calibrated.", "",
            "| Set | Controller | Completion | New failures | Mean cycle change | 95% interval | Gate |",
            "|---|---|---:|---:|---:|---|---|"]
        for split in ("validation", "final"):
            for record in result[split]:
                c, s = record["candidate"], record["score"]
                lines.append("| %s | %s | %s/%s | %s | %s | %s | %s |" % (split, c["name"], s["policy_success"],
                    s["scenarios"], s["new_failure"], s["mean_cycle_change"], s["cycle_change_95_interval"], s["passes_empirical_gate"]))
        lines += ["", "## Forest configurations", "",
            "Public-generator forests and controlled isolated, clustered, passage and concave-pocket environments are reported separately.",
            "Families differ in more than one property; between-family differences alone are not causal attribution to shape.",
            "Gap widths/stagger and pocket mouth/depth are prespecified diagnostic subgroups. Small subgroups and multiple intervals are exploratory.",
            "See comparisons/ for family-level results, geometry-parameter results and scenario-level paired CSVs.", "",
            "## Learning and information", "",
            "Targets retain all repeated outcomes per angle rather than one lucky winning angle. Full-journey validation checks repeated intervention.",
            "Models use only the explicit observation history. Geometry is used to generate training outcomes and to explain results, never as selector input.",
            "Reduced-input models are trained separately. A smallest-tested information set is reported only when it retains a measured improvement; this is not a proof of a theoretical minimum.",
            "The underlying Forest-Pledge controller retains its own original sensing even when the selector is ablated.", "",
            "## Interpretation", "", result["interpretation"],
            "Zero observed additional failures is not proof of zero risk. The report includes a one-sided upper bound for the fraction of independent layouts with any new failure across their tested noise trials.",
            "No final-test layout was used for training, hyperparameter tuning or rule extraction."]
        (self.directory / "REPORT.md").write_text("\n".join(lines)+"\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=20)
    parser.add_argument("--run-name", default="pilot")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if not args.run_name.replace("_", "").replace("-", "").isalnum():
        raise ValueError("run name must contain letters, digits, underscores or hyphens")
    pilot = Pilot(args.workers, args.run_name, args.smoke)
    try:
        pilot.run()
    except BaseException:
        pilot.status("failed", traceback=traceback.format_exc())
        raise


if __name__ == "__main__":
    main()
