"""Action-outcome learners and directly executable short decision rules."""
from __future__ import annotations

import hashlib
import itertools
import json
import pickle
from pathlib import Path

import numpy as np
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.tree import DecisionTreeRegressor

from engine import ACTIONS, CONFIG, GROUPS, HORIZON, atomic_json, encode_history, feature_names


class OutcomePolicy:
    """A fitted model predicts action costs from observations, without rollouts."""
    def __init__(self, model, history_length, groups, saving_threshold, description=None):
        self.history_length = int(history_length)
        self.groups = list(groups)
        self.saving_threshold = float(saving_threshold)
        self.description = description or {}
        estimators = model.estimators_ if hasattr(model, "estimators_") else [model]
        maximum = max(e.tree_.node_count for e in estimators)
        count = len(estimators)
        self.features = np.zeros((count, maximum), dtype=int)
        self.thresholds = np.zeros((count, maximum), dtype=float)
        self.left = np.zeros((count, maximum), dtype=int)
        self.right = np.zeros((count, maximum), dtype=int)
        self.values = np.zeros((count, maximum, len(ACTIONS)*2), dtype=float)
        for i, estimator in enumerate(estimators):
            tree = estimator.tree_
            n = tree.node_count
            self.features[i, :n] = tree.feature
            self.thresholds[i, :n] = tree.threshold
            self.left[i, :n] = tree.children_left
            self.right[i, :n] = tree.children_right
            self.values[i, :n] = tree.value[:, :, 0]
        self.depth = max(e.tree_.max_depth for e in estimators)
        self.n_trees = count
        self.leaves = int(sum(e.get_n_leaves() for e in estimators))
        self.rows = np.arange(count)

    def predictions(self, history):
        x = encode_history(history, self.history_length, self.groups)
        nodes = np.zeros(self.n_trees, dtype=int)
        for _ in range(self.depth):
            f = self.features[self.rows, nodes]
            active = f >= 0
            go_right = x[np.maximum(f, 0)] > self.thresholds[self.rows, nodes]
            child = np.where(go_right, self.right[self.rows, nodes], self.left[self.rows, nodes])
            nodes = np.where(active, child, nodes)
        return self.values[self.rows, nodes].mean(axis=0)

    def choose(self, history):
        return choose_from_costs(self.predictions(history), self.saving_threshold)


def choose_from_costs(prediction, saving_threshold):
    risks = prediction[:len(ACTIONS)] / HORIZON
    delta = prediction[len(ACTIONS):]
    eligible = [i for i, angle in enumerate(ACTIONS)
                if angle != 30 and risks[i] <= 1e-12 and delta[i] < -saving_threshold]
    if not eligible:
        return 30
    best = min(eligible, key=lambda i: (delta[i], abs(int(ACTIONS[i])-30), int(ACTIONS[i])))
    return int(ACTIONS[best])


def target(row):
    risks, deltas = [], []
    baseline = row["outcomes"]["30"]
    for angle in ACTIONS:
        outcomes = row["outcomes"][str(int(angle))]
        risks.append(HORIZON*np.mean([b["success"] and not a["success"] for b, a in zip(baseline, outcomes)]))
        deltas.append(np.mean([a["budgeted_cycles"]-b["budgeted_cycles"] for b, a in zip(baseline, outcomes)]))
    return np.asarray(risks+deltas, dtype=float)


def proxy_score(policy, rows):
    new_failures = 0
    deltas = []
    choices = []
    for row in rows:
        angle = policy.choose(row["history"])
        choices.append(angle)
        baseline = row["outcomes"]["30"]
        action = row["outcomes"][str(angle)]
        new_failures += sum(b["success"] and not a["success"] for b, a in zip(baseline, action))
        deltas.extend(a["budgeted_cycles"]-b["budgeted_cycles"] for b, a in zip(baseline, action))
    return dict(new_failures=int(new_failures), mean_budgeted_cycle_change=float(np.mean(deltas)) if deltas else 0,
                interventions=sum(a != 30 for a in choices),
                action_signature=hashlib.sha256(bytes(choices)).hexdigest())


def model_specs(ablation=False):
    groups = list(GROUPS)
    settings = CONFIG["learning"]
    if ablation:
        subsets = [list(x) for size in range(1, len(groups)) for x in itertools.combinations(groups, size)]
        for subset in subsets:
            for h in settings["history_lengths"]:
                for seed in settings["independent_seeds"]:
                    yield dict(kind="forest", history=h, groups=subset, depth=settings["forest_depth"], seed=seed)
        return
    for h in (1, 2):
        for depth in settings["simple_depths"]:
            yield dict(kind="simple", history=h, groups=groups, depth=depth, seed=73103)
    for h in settings["history_lengths"]:
        for seed in settings["independent_seeds"]:
            yield dict(kind="forest", history=h, groups=groups, depth=settings["forest_depth"], seed=seed)


def train_candidates(training, selection, directory, ablation=False):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    if not training or not selection:
        raise RuntimeError("No recovery events available for training or selection")
    y = np.asarray([target(row) for row in training])
    manifest = []
    min_leaf = max(2, min(CONFIG["learning"]["minimum_leaf_events"], len(training)//10))
    for number, spec in enumerate(model_specs(ablation)):
        x = np.asarray([encode_history(row["history"], spec["history"], spec["groups"]) for row in training])
        args = dict(max_depth=spec["depth"], min_samples_leaf=min_leaf, random_state=spec["seed"])
        estimator = DecisionTreeRegressor(**args) if spec["kind"] == "simple" else ExtraTreesRegressor(
            n_estimators=CONFIG["learning"]["forest_trees"], n_jobs=1, **args)
        estimator.fit(x, y)
        for threshold in CONFIG["learning"]["minimum_predicted_saving_cycles"]:
            name = "%s_%03d_h%d_s%d" % (spec["kind"], number, spec["history"], threshold)
            policy = OutcomePolicy(estimator, spec["history"], spec["groups"], threshold, spec)
            score = proxy_score(policy, selection)
            path = directory / (name+".pkl")
            with path.open("wb") as stream:
                pickle.dump(policy, stream)
            manifest.append(dict(name=name, file=str(path), **spec, saving_threshold=threshold,
                                 leaves=policy.leaves,
                                 input_fields=len(set(i for g in spec["groups"] for i in GROUPS[g])),
                                 proxy=score))
        if number % 12 == 0:
            print("fitted candidate families", number+1, "ablation", ablation, flush=True)
    atomic_json(directory / "manifest.json", manifest)
    return manifest


def shortlist(manifest, ablation=False):
    # Select with selection-label outcomes, never with validation/final data.
    ranked = sorted(manifest, key=lambda m: (m["proxy"]["new_failures"],
        m["proxy"]["mean_budgeted_cycle_change"], len(m["groups"]), m["history"], m["leaves"]))
    selected, signatures = [], set()
    for m in ranked:
        # Equal action signatures on sampled encounters need not imply identical
        # closed-loop policies. Preserve one per architecture/history/input set.
        signature = (m["proxy"]["action_signature"], m["kind"], m["history"], tuple(m["groups"]))
        if signature in signatures:
            continue
        signatures.add(signature)
        selected.append(m)
    if ablation:
        selected.sort(key=lambda m: (m["proxy"]["new_failures"] > 0,
            m["proxy"]["mean_budgeted_cycle_change"] >= 0, m["input_fields"],
            m["history"], m["proxy"]["mean_budgeted_cycle_change"]))
        return selected[:CONFIG["learning"]["information_ablation_full_journey_limit"]]
    # Include each simple-rule architecture and each memory length where possible.
    kept, keys = [], set()
    for m in selected:
        key = (m["kind"], m["history"], m["depth"] if m["kind"] == "simple" else m["seed"])
        if key not in keys:
            kept.append(m)
            keys.add(key)
    return kept[:CONFIG["learning"]["max_full_journey_models"]]


def export_simple(policy, directory):
    if policy.n_trees != 1 or policy.depth > 3:
        raise ValueError("Only small single-tree policies qualify as simple rules")
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    names = feature_names(policy.history_length, policy.groups)
    lines = []
    def visit(node, indent):
        feature = int(policy.features[0, node])
        if feature < 0:
            angle = choose_from_costs(policy.values[0, node], policy.saving_threshold)
            lines.append("    "*indent+"return %d" % angle)
            return
        threshold = float(policy.thresholds[0, node])
        lines.append("    "*indent+"if %s <= %.8g:" % (names[feature], threshold))
        visit(int(policy.left[0, node]), indent+1)
        lines.append("    "*indent+"else:")
        visit(int(policy.right[0, node]), indent+1)
    visit(0, 0)
    (directory / "rule.txt").write_text("\n".join(lines)+"\n")
    tree = dict(history_length=policy.history_length, groups=policy.groups,
                features=policy.features[0].tolist(), thresholds=policy.thresholds[0].tolist(),
                left=policy.left[0].tolist(), right=policy.right[0].tolist(),
                actions=[choose_from_costs(v, policy.saving_threshold) for v in policy.values[0]])
    atomic_json(directory / "rule.json", tree)
    (directory / "rule.py").write_text('''"""Pure-Python recovered angle rule; history entries use the documented fields."""
import json
import struct
from pathlib import Path

GROUPS = {"heading": [0, 1], "progress": [2, 3], "contact_stage": [4, 7],
          "previous_action": [5], "turn_counter": [6]}
RULE = json.loads(Path(__file__).with_name("rule.json").read_text())

def choose_angle(history):
    indices = sorted(i for g in RULE["groups"] for i in GROUPS[g])
    x = []
    for lag in range(RULE["history_length"]):
        if lag < len(history):
            x.extend(struct.unpack("f", struct.pack("f", float(history[-1-lag][i])))[0] for i in indices)
            x.append(1.0)
        else:
            x.extend([0.0] * (len(indices)+1))
    node = 0
    while RULE["features"][node] >= 0:
        f = RULE["features"][node]
        node = RULE["left"][node] if x[f] <= RULE["thresholds"][node] else RULE["right"][node]
    return RULE["actions"][node]
''')
