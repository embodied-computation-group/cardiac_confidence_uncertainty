###############################################################################
# MetaCardio — Trial timing inspection
# 
# Computes inter-event intervals from trigger timestamps and behavioural data:
#   CueOn → FaceOn
#   FaceOn → RatingStart
#   RatingStart → RatingProvided
#
# Uses:
#   Data/Processed/MetaCardio_cwt_triggers.csv  — physio-based trigger times
#   Raw beh.tsv files                           — behavioural event times
#
# Output: printed summary + optional plots
###############################################################################

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use("Agg")
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config as cfg

# %% ── Load data ──────────────────────────────────────────────────────────────

triggers = pd.read_csv(cfg.triggers_path)
triggers["sID"] = triggers["sID"].apply(lambda x: f"{int(x):04d}")

# Load timing columns from raw beh files
timing_rows = []
for sid in cfg.sIDs:
    try:
        beh = pd.read_csv(cfg.beh_path(sid), sep="\t")
        beh["sID"] = f"{int(sid):04d}"
        timing_rows.append(beh[["sID", "TrialNumber", "CueOn", "FaceOn",
                                 "RatingStart", "RatingProvided", "RatingEnd"]])
    except Exception as e:
        print(f"  sub-{sid}: could not load beh — {e}")

beh_timing = pd.concat(timing_rows, ignore_index=True)
beh_timing["sID"] = beh_timing["sID"].apply(lambda x: f"{int(x):04d}")

# Merge triggers and beh timing on sID + trial number
triggers = triggers.rename(columns={"trial_id": "TrialNumber"})
df = beh_timing.merge(triggers[["sID", "TrialNumber",
                                 "cue_time_ms", "face_time_ms"]],
                      on=["sID", "TrialNumber"], how="left")

# %% ── Compute inter-event intervals (all in ms) ──────────────────────────────

# Behavioural timestamps are in seconds — convert to ms
df["CueOn_ms"]          = df["CueOn"]          * 1000
df["FaceOn_ms"]         = df["FaceOn"]          * 1000
df["RatingStart_ms"]    = df["RatingStart"]     * 1000
df["RatingProvided_ms"] = df["RatingProvided"]  * 1000
df["RatingEnd_ms"]      = df["RatingEnd"]       * 1000

# Inter-event intervals from behavioural log
df["cue_to_face"]          = df["FaceOn_ms"]         - df["CueOn_ms"]
df["face_to_rating_start"] = df["RatingStart_ms"]    - df["FaceOn_ms"]
df["rating_duration"]      = df["RatingProvided_ms"] - df["RatingStart_ms"]
df["trial_duration"]       = df["RatingEnd_ms"]      - df["CueOn_ms"]

# Photodiode-based cue-to-face interval (cross-check against beh)
df["cue_to_face_physio"]   = df["face_time_ms"]      - df["cue_time_ms"]
df["cue_face_discrepancy"] = df["cue_to_face_physio"] - df["cue_to_face"]

# %% ── Summary ────────────────────────────────────────────────────────────────

intervals = {
    "Cue → Face (beh, ms)":           "cue_to_face",
    "Cue → Face (physio trigger, ms)": "cue_to_face_physio",
    "Cue → Face discrepancy (ms)":     "cue_face_discrepancy",
    "Face → Rating start (ms)":        "face_to_rating_start",
    "Rating duration (ms)":            "rating_duration",
    "Trial duration (ms)":             "trial_duration",
}

print("=" * 65)
print("TRIAL TIMING SUMMARY")
print("=" * 65)
print(f"{'Interval':<40} {'Mean':>8} {'SD':>8} {'Min':>8} {'Max':>8}")
print("-" * 65)

for label, col in intervals.items():
    vals = df[col].dropna()
    print(f"{label:<40} {vals.mean():>8.1f} {vals.std():>8.1f} "
          f"{vals.min():>8.1f} {vals.max():>8.1f}")

print("=" * 65)

# Check how fixed vs variable each interval is
print("\nVariability check (SD < 10 ms = effectively fixed):")
for label, col in intervals.items():
    vals = df[col].dropna()
    tag  = "FIXED" if vals.std() < 10 else "VARIABLE"
    print(f"  {tag}    {label}: SD = {vals.std():.1f} ms")

# %% ── Per-subject summary ────────────────────────────────────────────────────

print("\nPer-subject mean cue → face interval (first 10 subjects):")
subj_means = (df.groupby("sID")["cue_to_face"]
                .agg(["mean", "std", "min", "max"])
                .round(1))
print(subj_means.head(10).to_string())

# Check whether any subjects have unusually variable timing
flagged = subj_means[subj_means["std"] > 50]
if len(flagged) > 0:
    print(f"\n  ⚠ Subjects with SD > 50 ms in cue → face: "
          f"{', '.join(flagged.index.tolist())}")
else:
    print("\n  ✓ All subjects have consistent cue → face timing (SD ≤ 50 ms)")

# %% ── Plots ──────────────────────────────────────────────────────────────────

fig, axes = plt.subplots(2, 2, figsize=(12, 8))
fig.suptitle("Trial timing distributions", fontsize=13)

plot_cols = [
    ("cue_to_face",          "Cue → Face (ms)"),
    ("face_to_rating_start", "Face → Rating start (ms)"),
    ("rating_duration",      "Rating duration (ms)"),
    ("trial_duration",       "Trial duration (ms)"),
]

for ax, (col, label) in zip(axes.flat, plot_cols):
    vals = df[col].dropna()
    ax.hist(vals, bins=60, color="#CD6574", edgecolor="white", linewidth=0.4)
    ax.axvline(vals.mean(), color="#8b0000", linewidth=1.5,
               label=f"Mean: {vals.mean():.0f} ms")
    ax.axvline(vals.mean() + vals.std(), color="#8b0000",
               linewidth=0.8, linestyle="--")
    ax.axvline(vals.mean() - vals.std(), color="#8b0000",
               linewidth=0.8, linestyle="--")
    ax.set_title(label)
    ax.set_xlabel("ms")
    ax.set_ylabel("Trials")
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3)

plt.tight_layout()
fig_path = cfg.figures_dir / "trial_timing_distributions.png"
plt.savefig(fig_path, dpi=150, bbox_inches="tight")
plt.close()
print(f"\nPlot saved → {fig_path}")