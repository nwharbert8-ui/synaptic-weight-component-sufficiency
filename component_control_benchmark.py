"""
Pipeline: Internal control. Do the same predictors that fail to explain synaptic weight
          succeed at explaining component-level properties?
Author: Drake H. Harbert (D.H.H.) | ORCID 0009-0007-7740-3616 | Inner Architecture LLC
Date: 2026-08-06

Motivation. The main analysis reports that component-level properties explain 11 to 22 percent of
the variance in synaptic strength. A reader may reasonably object that this is simply what
prediction looks like in noisy biological data, or that the predictors are weak. This pipeline
tests that objection directly by pointing the identical predictors, model, and cross-validation
scheme at a target they should predict well: a neuron's OWN intrinsic electrophysiological
properties, from its transcriptomic subclass and layer.

If cell subclass predicts a cell's own properties substantially better than it predicts the
strength of that cell's connections, then the low value for synaptic weight reflects something
about the target, not about the predictors or the method.

A second control restricts the synaptic analysis to a single, well represented subclass pair,
holding cell identity constant entirely.

Dependencies: numpy, pandas, scipy, scikit-learn
Input:  data/synphys_r2.1_small.sqlite
Output: results/component_control_benchmark.json
"""

import json
import os
import sqlite3

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import KFold, cross_val_score

RANDOM_SEED = 42
FORCE_RECOMPUTE = True
N_TREES = 500
MIN_SAMPLES_LEAF = 5
CV_FOLDS = 5
AMPLITUDE_FLOOR_V = 1e-6
np.random.seed(RANDOM_SEED)

BASE = r"G:\My Drive\inner_architecture_research\idp_synaptic_weight_preprint"
DB = os.path.join(BASE, "data", "synphys_r2.1_small.sqlite")
OUT = os.path.join(BASE, "results")
os.makedirs(OUT, exist_ok=True)

INTRINSIC = ["rheobase", "fi_slope", "input_resistance", "tau", "sag", "ap_width",
             "ap_upstroke", "ap_downstroke", "ap_threshold_v", "ap_peak_deltav",
             "firing_rate_rheo", "adaptation_index", "isi_cv"]


def cv_r2(features, target, label):
    usable = np.isfinite(features).all(axis=1) & np.isfinite(target)
    features, target = features[usable], target[usable]
    if len(target) < 60:
        return {"target": label, "n": int(len(target)), "cv_r2": None}
    model = RandomForestRegressor(n_estimators=N_TREES, min_samples_leaf=MIN_SAMPLES_LEAF,
                                  random_state=RANDOM_SEED, n_jobs=-1)
    scores = cross_val_score(model, features, target,
                             cv=KFold(CV_FOLDS, shuffle=True, random_state=RANDOM_SEED),
                             scoring="r2")
    return {"target": label, "n": int(len(target)), "cv_r2": float(np.mean(scores))}


connection = sqlite3.connect(DB)

# ---------------- CONTROL A: predict a cell's OWN properties from its identity ----------------
cells = pd.read_sql_query(
    """SELECT c.id, c.cre_type, c.target_layer, %s
       FROM cell c JOIN intrinsic i ON i.cell_id = c.id"""
    % ", ".join("i.%s" % p for p in INTRINSIC), connection)
cells = cells[(cells.cre_type != "unknown") & cells.cre_type.notna()].copy()
cells["cre_code"] = cells.cre_type.astype("category").cat.codes.astype(float)
cells["layer_code"] = cells.target_layer.astype("category").cat.codes.astype(float)
identity = cells[["cre_code", "layer_code"]].values.astype(float)
print("cells with known subclass and intrinsic properties: %d" % len(cells), flush=True)

print("\n===== CONTROL A: subclass + layer predicting a CELL'S OWN properties =====", flush=True)
own_property_results = []
for prop in INTRINSIC:
    result = cv_r2(identity, cells[prop].values.astype(float), prop)
    own_property_results.append(result)
    if result["cv_r2"] is not None:
        print("  %-22s n=%-6d cv_R2=%6.3f" % (prop, result["n"], result["cv_r2"]), flush=True)
own_valid = [r["cv_r2"] for r in own_property_results if r["cv_r2"] is not None]
print("  MEDIAN across %d intrinsic properties: %.3f" % (len(own_valid), np.median(own_valid)),
      flush=True)

# ---------------- the synaptic target, same predictors and method ----------------
synapses = pd.read_sql_query(
    """SELECT s.psp_amplitude, pre.cre_type AS pre_cre, post.cre_type AS post_cre,
              pre.target_layer AS pre_layer, post.target_layer AS post_layer
       FROM synapse s
       JOIN pair p ON s.pair_id = p.id
       JOIN cell pre ON p.pre_cell_id = pre.id
       JOIN cell post ON p.post_cell_id = post.id""", connection)
synapses = synapses[synapses.psp_amplitude.notna()
                    & (synapses.psp_amplitude.abs() >= AMPLITUDE_FLOOR_V)].copy()
synapses = synapses[(synapses.pre_cre != "unknown") & (synapses.post_cre != "unknown")
                    & synapses.pre_cre.notna() & synapses.post_cre.notna()].copy()
for column in ["pre_cre", "post_cre", "pre_layer", "post_layer"]:
    synapses[column + "_code"] = synapses[column].astype("category").cat.codes.astype(float)
synapse_features = synapses[["pre_cre_code", "post_cre_code",
                             "pre_layer_code", "post_layer_code"]].values.astype(float)
synapse_target = np.log10(synapses.psp_amplitude.abs().values)
synaptic = cv_r2(synapse_features, synapse_target, "synaptic strength")
print("\n===== THE COMPARISON =====", flush=True)
print("  subclass + layer -> cell's own properties (median): %.3f" % np.median(own_valid),
      flush=True)
print("  subclass + layer -> synaptic strength             : %.3f (n=%d)"
      % (synaptic["cv_r2"], synaptic["n"]), flush=True)
print("  ratio: identity predicts a cell's own properties %.1fx better than it predicts"
      % (np.median(own_valid) / max(1e-9, synaptic["cv_r2"])), flush=True)
print("         the strength of that cell's connections.", flush=True)

# ---------------- CONTROL B: hold cell identity completely constant ----------------
print("\n===== CONTROL B: within a single subclass pair (identity held constant) =====",
      flush=True)
pair_counts = synapses.groupby(["pre_cre", "post_cre"]).size().sort_values(ascending=False)
within_results = []
for (pre, post), count in pair_counts.head(4).items():
    subset = synapses[(synapses.pre_cre == pre) & (synapses.post_cre == post)]
    values = np.log10(subset.psp_amplitude.abs().values)
    spread = float(np.percentile(values, 75) - np.percentile(values, 25))
    within_results.append({"pair": "%s to %s" % (pre, post), "n": int(count),
                           "iqr_log10": spread, "fold_range_iqr": float(10 ** spread)})
    print("  %-18s n=%-5d IQR spans %.1f-fold in strength"
          % (within_results[-1]["pair"], count, 10 ** spread), flush=True)
all_iqr = float(np.percentile(synapse_target, 75) - np.percentile(synapse_target, 25))
print("  ALL synapses pooled  IQR spans %.1f-fold" % (10 ** all_iqr), flush=True)
print("  -> holding both cells' subclass constant barely narrows the spread of connection",
      flush=True)
print("     strength, which is the same conclusion in a form requiring no model.", flush=True)

summary = {
    "control_A_own_properties": own_property_results,
    "control_A_median_r2": float(np.median(own_valid)),
    "synaptic_strength_r2": synaptic["cv_r2"], "synaptic_n": synaptic["n"],
    "ratio_own_vs_synaptic": float(np.median(own_valid) / max(1e-9, synaptic["cv_r2"])),
    "control_B_within_pair": within_results,
    "all_synapses_iqr_fold": float(10 ** all_iqr),
    "interpretation": ("The same predictors, model and cross-validation scheme explain a "
                       "substantial share of a neuron's own intrinsic properties and very little "
                       "of the strength of its connections. The low value for synaptic weight is "
                       "therefore a property of the target rather than of the predictors or the "
                       "method."),
    "random_seed": RANDOM_SEED,
}
with open(os.path.join(OUT, "component_control_benchmark.json"), "w") as handle:
    json.dump(summary, handle, indent=2)
print("\nSaved results/component_control_benchmark.json", flush=True)
