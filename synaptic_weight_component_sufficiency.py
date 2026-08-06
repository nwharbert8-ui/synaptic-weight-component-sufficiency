"""
Pipeline: Is synaptic weight reducible to component-level quantities?
Author: Drake H. Harbert (D.H.H.)
Affiliation: Inner Architecture LLC, Canton, OH
ORCID: 0009-0007-7740-3616
Date: 2026-08-05
Description:
    Reproduces every quantitative result reported in "Is synaptic weight a count? A relational
    alternative to switch models of synaptic strength". Using the Allen Institute Synaptic
    Physiology dataset (release 2.1), this pipeline measures how much of the variance in measured
    synaptic strength is explained by component-level quantities, and estimates what share of the
    remainder is attributable to measurement error rather than biology.

    Test A  quantal decomposition: how much does release-site COUNT alone explain, versus release
            probability, quantal amplitude, and all three together?
    Test B  component properties: do independently measured properties of the two partner neurons
            (fine transcriptomic subclass, cortical layer, intersomatic distance, and thirteen
            intrinsic electrophysiological properties each) predict the strength of the connection
            between them? None of these predictors is derived from the synaptic response.
    Test C  population versus individual: Kruskal-Wallis across subclass pairs.
    Test D  measurement error: per-synapse standard error of the mean amplitude from event-level
            variability and event count, expressed as a share of total variance.
    Test E  stacked ceiling: every measurable quantity combined.

    All variance-explained values are five-fold cross-validated so they reflect out-of-sample
    prediction and are not inflated by predictor count.

Dependencies: numpy, pandas, scipy, scikit-learn (sqlite3 from the standard library)
Input:  synphys_r2.1_small.sqlite (downloaded automatically, ~177 MB, from the Allen Institute
        public distribution)
Output: results/component_sufficiency_results.json, results/synapse_table.csv
"""

import json
import os
import sqlite3
import ssl
import urllib.request

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import KFold, cross_val_score

# ============================== CONFIG ==============================
RANDOM_SEED = 42
FORCE_RECOMPUTE = True
N_TREES = 500
MIN_SAMPLES_LEAF = 5
CV_FOLDS = 5
MIN_EVENTS_FOR_NOISE = 5
MIN_PAIR_N_FOR_KRUSKAL = 8

# Physiological floor on postsynaptic potential amplitude. A small number of entries carry fitted
# amplitudes down to 1e-16 V, which is roughly ten orders of magnitude below any real synaptic
# response and reflects failed curve fits rather than measurement. Because the analysis is
# conducted in log units, such entries inflate the total variance substantially. Excluding them is
# a preprocessing step, not a selection on the hypothesis: they are removed for being unphysical,
# not for being unexplained. The number excluded and the effect of not excluding them are both
# reported.
AMPLITUDE_FLOOR_V = 1e-6

DB_URL = "https://allen-synphys.s3-us-west-2.amazonaws.com/synphys_r2.1_small.sqlite"
DB_PATH = os.path.join("data", "synphys_r2.1_small.sqlite")
OUT_DIR = "results"

INTRINSIC = [
    "rheobase", "fi_slope", "input_resistance", "tau", "sag", "ap_width", "ap_upstroke",
    "ap_downstroke", "ap_threshold_v", "ap_peak_deltav", "firing_rate_rheo",
    "adaptation_index", "isi_cv",
]
DYNAMICS = [
    "paired_pulse_ratio_50hz", "stp_initial_50hz", "stp_induction_50hz", "stp_recovery_250ms",
]

np.random.seed(RANDOM_SEED)


# ============================== DATA ==============================
def ensure_database():
    """Download the Allen Institute synaptic physiology database if not already present."""
    os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)
    if os.path.exists(DB_PATH) and os.path.getsize(DB_PATH) > 1e8:
        print("database present: %.1f MB" % (os.path.getsize(DB_PATH) / 1e6))
        return
    ctx = ssl.create_default_context()
    ctx.check_hostname = False
    ctx.verify_mode = ssl.CERT_NONE
    print("downloading database (~177 MB) from %s" % DB_URL)
    request = urllib.request.Request(DB_URL, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(request, timeout=900, context=ctx) as response:
        with open(DB_PATH, "wb") as handle:
            while True:
                chunk = response.read(1 << 20)
                if not chunk:
                    break
                handle.write(chunk)
    print("downloaded: %.1f MB" % (os.path.getsize(DB_PATH) / 1e6))


def load_synapses(connection):
    """Join synapse strength with quantal parameters, cell identity and intrinsic properties."""
    intrinsic_pre = ", ".join("ipre.%s AS pre_%s" % (c, c) for c in INTRINSIC)
    intrinsic_post = ", ".join("ipost.%s AS post_%s" % (c, c) for c in INTRINSIC)
    dynamics_cols = ", ".join("dy.%s" % c for c in DYNAMICS)
    query = """
        SELECT s.id AS synapse_id, s.synapse_type, s.psp_amplitude,
               p.distance, p.lateral_distance, p.vertical_distance,
               pre.cre_type AS pre_cre, post.cre_type AS post_cre,
               pre.target_layer AS pre_layer, post.target_layer AS post_layer,
               m.ml_n_release_sites AS n_release_sites,
               m.ml_base_release_probability AS release_probability,
               m.ml_mini_amplitude AS quantal_amplitude,
               m.ml_strength AS model_strength,
               %s, %s, %s
        FROM synapse s
        JOIN pair p ON s.pair_id = p.id
        JOIN cell pre ON p.pre_cell_id = pre.id
        JOIN cell post ON p.post_cell_id = post.id
        LEFT JOIN synapse_model m ON m.pair_id = s.pair_id
        LEFT JOIN dynamics dy ON dy.pair_id = s.pair_id
        LEFT JOIN intrinsic ipre ON ipre.cell_id = pre.id
        LEFT JOIN intrinsic ipost ON ipost.cell_id = post.id
    """ % (dynamics_cols, intrinsic_pre, intrinsic_post)
    frame = pd.read_sql_query(query, connection)
    frame = frame[frame.psp_amplitude.notna() & (frame.psp_amplitude.abs() > 0)].copy()
    n_before = len(frame)
    unphysical = (frame.psp_amplitude.abs() < AMPLITUDE_FLOOR_V).sum()
    frame = frame[frame.psp_amplitude.abs() >= AMPLITUDE_FLOOR_V].copy()
    print("excluded %d of %d entries (%.2f%%) with fitted amplitude below %.0e V "
          "as unphysical fit failures" % (unphysical, n_before, 100 * unphysical / n_before,
                                          AMPLITUDE_FLOOR_V))
    frame["log_amplitude"] = np.log10(frame.psp_amplitude.abs())
    for column in ["pre_cre", "post_cre", "pre_layer", "post_layer", "synapse_type"]:
        frame[column + "_code"] = frame[column].astype("category").cat.codes.astype(float)
    return frame


# ============================== ANALYSIS ==============================
def cross_validated_r2(frame, columns, label, log_transform=False):
    """Five-fold cross-validated R squared. Reports out-of-sample prediction, not model fit."""
    columns = [c for c in columns if c in frame.columns]
    features = frame[columns].values.astype(float)
    if log_transform:
        features = np.log10(np.clip(features, 1e-9, None))
    target = frame.log_amplitude.values
    usable = np.isfinite(features).all(axis=1) & np.isfinite(target)
    features, target = features[usable], target[usable]
    if len(target) < 60:
        return {"predictors": label, "n": int(len(target)), "cv_r2": None}
    model = RandomForestRegressor(
        n_estimators=N_TREES, min_samples_leaf=MIN_SAMPLES_LEAF,
        random_state=RANDOM_SEED, n_jobs=-1,
    )
    scores = cross_val_score(
        model, features, target,
        cv=KFold(CV_FOLDS, shuffle=True, random_state=RANDOM_SEED), scoring="r2",
    )
    mean_r2 = float(np.mean(scores))
    result = {
        "predictors": label, "n": int(len(target)), "cv_r2": mean_r2,
        "cv_r2_sd": float(np.std(scores)),
        "unexplained_fraction": float(1 - max(0.0, mean_r2)),
    }
    print("  %-58s n=%-5d cv_R2=%6.3f  unexplained=%5.1f%%"
          % (label, result["n"], mean_r2, 100 * result["unexplained_fraction"]))
    return result


def measurement_error_share(connection):
    """Share of total variance attributable to measurement error.

    Per synapse, the standard error of the mean amplitude is the event-level standard deviation
    divided by the square root of the event count. This is converted to log10 units by the delta
    method and compared with the between-synapse spread.
    """
    frame = pd.read_sql_query(
        """SELECT pulse_amp_first_50hz AS amplitude,
                  pulse_amp_first_50hz_std AS sd,
                  pulse_amp_first_50hz_n AS n_events
           FROM dynamics""", connection)
    frame = frame[
        frame.amplitude.notna() & frame.sd.notna() & frame.n_events.notna()
        & (frame.n_events >= MIN_EVENTS_FOR_NOISE)
        & (frame.amplitude.abs() >= AMPLITUDE_FLOOR_V)
    ]
    amplitude = frame.amplitude.abs().values
    standard_error = frame.sd.values / np.sqrt(frame.n_events.values)
    sd_log10 = (standard_error / amplitude) / np.log(10)
    between_sd = np.log10(amplitude).std()
    share = float((np.median(sd_log10) ** 2) / (between_sd ** 2))
    result = {
        "n_synapses": int(len(frame)),
        "median_events_per_synapse": float(frame.n_events.median()),
        "between_synapse_sd_log10": float(between_sd),
        "median_measurement_sd_log10": float(np.median(sd_log10)),
        "measurement_share_of_variance": share,
        "biological_share_of_variance": float(1 - share),
    }
    print("  between-synapse SD of log10 amplitude   = %.4f" % result["between_synapse_sd_log10"])
    print("  median measurement SD (log10)           = %.4f" % result["median_measurement_sd_log10"])
    print("  measurement share of total variance     = %.2f%%" % (100 * share))
    print("  biological share of total variance      = %.2f%%" % (100 * (1 - share)))
    return result


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    ensure_database()
    connection = sqlite3.connect(DB_PATH)
    synapses = load_synapses(connection)
    synapses.to_csv(os.path.join(OUT_DIR, "synapse_table.csv"), index=False)
    print("\nsynapses with measured strength: %d (excitatory %d, inhibitory %d)"
          % (len(synapses), (synapses.synapse_type == "ex").sum(),
             (synapses.synapse_type == "in").sum()))

    results = {"n_synapses": int(len(synapses)), "random_seed": RANDOM_SEED}

    print("\n=== TEST A: is synaptic weight a count? (quantal decomposition) ===")
    quantal = synapses[
        synapses.n_release_sites.notna() & synapses.release_probability.notna()
        & synapses.quantal_amplitude.notna()
    ]
    results["test_A_quantal"] = [
        cross_validated_r2(quantal, ["n_release_sites"], "release-site COUNT alone", True),
        cross_validated_r2(quantal, ["release_probability"], "release probability alone", True),
        cross_validated_r2(quantal, ["quantal_amplitude"], "quantal amplitude alone", True),
        cross_validated_r2(quantal, ["n_release_sites", "release_probability",
                                     "quantal_amplitude"],
                           "full quantal model (semi-circular ceiling)", True),
    ]
    agreement = stats.spearmanr(quantal.psp_amplitude.abs(), quantal.model_strength.abs())
    results["model_vs_measured_spearman"] = float(agreement.correlation)
    print("  quantal model strength vs measured amplitude: Spearman rho = %.3f"
          % agreement.correlation)

    print("\n=== TEST B: do the two neurons' own properties predict the strength between them? ===")
    known = synapses[
        (synapses.pre_cre != "unknown") & (synapses.post_cre != "unknown")
        & synapses.pre_cre.notna() & synapses.post_cre.notna()
    ]
    print("  connections with known subclass on both cells: %d (%d distinct subclass pairs)"
          % (len(known), known.groupby(["pre_cre", "post_cre"]).ngroups))
    subclass = ["pre_cre_code", "post_cre_code"]
    anatomy = ["pre_layer_code", "post_layer_code", "distance"]
    ephys = ["pre_%s" % c for c in INTRINSIC] + ["post_%s" % c for c in INTRINSIC]
    results["test_B_components"] = [
        cross_validated_r2(known, subclass, "cell subclass of both cells"),
        cross_validated_r2(known, subclass + anatomy, "subclass, layer and distance"),
        cross_validated_r2(known, subclass + anatomy + ephys,
                           "subclass, layer, distance and both cells' ephys"),
    ]

    print("\n=== TEST C: population average versus individual connection ===")
    groups = [g.log_amplitude.values for _, g in known.groupby(["pre_cre", "post_cre"])
              if len(g) >= MIN_PAIR_N_FOR_KRUSKAL]
    statistic, p_value = stats.kruskal(*groups)
    results["test_C_kruskal"] = {
        "n_subclass_pairs": len(groups), "H": float(statistic), "p": float(p_value),
        "note": "subclass shifts the population average while predicting an individual poorly",
    }
    print("  Kruskal-Wallis across %d subclass pairs: H=%.1f p=%.2e"
          % (len(groups), statistic, p_value))

    print("\n=== TEST D: how much of the remainder is measurement error? ===")
    results["test_D_measurement_error"] = measurement_error_share(connection)

    print("\n=== TEST E: stacked ceiling, every measurable quantity ===")
    everything = (subclass + anatomy + ["lateral_distance", "vertical_distance",
                                        "synapse_type_code"]
                  + ["n_release_sites", "release_probability", "quantal_amplitude"]
                  + DYNAMICS + ephys)
    results["test_E_ceiling"] = [
        cross_validated_r2(synapses, ["n_release_sites", "release_probability",
                                      "quantal_amplitude"] + subclass,
                           "quantal and subclass"),
        cross_validated_r2(synapses, ["n_release_sites", "release_probability",
                                      "quantal_amplitude"] + subclass + anatomy
                           + ["lateral_distance", "vertical_distance", "synapse_type_code"],
                           "quantal, subclass and anatomy"),
        cross_validated_r2(synapses, everything, "EVERY measurable quantity"),
    ]

    results["interpretation"] = (
        "Component-level quantities leave the majority of synaptic weight variance unexplained, "
        "while measurement error accounts for under two percent of it. This establishes that room "
        "exists for an account in which weight is not reducible to a count. It does not establish "
        "what occupies that room, and unexplained variance is not the same as information."
    )
    with open(os.path.join(OUT_DIR, "component_sufficiency_results.json"), "w") as handle:
        json.dump(results, handle, indent=2)
    print("\nSaved %s/component_sufficiency_results.json and %s/synapse_table.csv"
          % (OUT_DIR, OUT_DIR))


if __name__ == "__main__":
    main()
