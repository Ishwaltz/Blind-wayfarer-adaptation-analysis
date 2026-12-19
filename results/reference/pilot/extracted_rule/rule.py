"""Pure-Python recovered angle rule; history entries use the documented fields."""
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
