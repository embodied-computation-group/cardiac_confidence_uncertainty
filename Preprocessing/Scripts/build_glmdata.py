###############################################################################
# MetaCardio — Build GLM Data Tables
#
# Author: Kelly Hoogervorst
# Date:   17-03-2026
#
# Builds one GLM data table per locking event (RatingStart, RatingProvided,
# CueOn, FaceOn). Each table has one row per subject x trial x time bin.
#
# HR per bin: cubic spline interpolation of instantaneous HR,
#             sampled at each bin centre. The spline is only evaluated where
#             the flanking clean beats are <= MAX_GAP_MS apart; inside longer
#             gaps (artifact runs, breaks) HR is NaN.
# Baseline:   mean interpolated HR in the window before CueOn; NaN if fewer
#             than MIN_BASELINE_COVERAGE of its samples are supported.
# Alignment:  event times are shifted per trial by the residual clock drift
#             measured from the photodiode triggers (MetaCardio_cwt_triggers.csv)
#             on top of the global offset applied in preprocess_physio.py.
#
# Outputs:
#   Data/Processed/MetaCardio_cwt_glmdata_ratingstart.csv
#   Data/Processed/MetaCardio_cwt_glmdata_ratingprovided.csv
#   Data/Processed/MetaCardio_cwt_glmdata_cueon.csv
#   Data/Processed/MetaCardio_cwt_glmdata_faceon.csv
#
# Column order matches R glmdata spec:
#   sID, trial_number, timepoint, RatingStart,
#   HR_raw, HR_baseline, HR_baseline_corrected,
#   response, accuracy, RT_perception, confidence, RT_confidence,
#   cue_validity, condition, face_outcome, face_precision, precision,
#   prev_accuracy, trials_since_block_start, BlockType, BlockVolatility
###############################################################################

import numpy as np
import pandas as pd
import sys
import warnings
from pathlib import Path
from scipy.interpolate import CubicSpline

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config as cfg

# %% -- Parameters -------------------------------------------------------------

# Each entry: (event_col, window_start_s, window_end_s, output_suffix)
LOCKING_EVENTS = [
    ("RatingStart",    -4.0,  3.0, "ratingstart"),
    ("RatingProvided", -5.0,  2.0, "ratingprovided"),
    ("CueOn",          -1.0,  5.5, "cueon"),
    ("FaceOn",         -3.0,  3.5, "faceon"),
]

BIN_WIDTH_S      = 0.5    # 500 ms bins expressed in seconds
BASELINE_PRE_S   = -1.0   # baseline window relative to CueOn (s)
BASELINE_POST_S  =  0.0

# Gap guard for the HR spline: if the two clean beats flanking a query time are
# further apart than this, return NaN. 3 s = 2x the longest accepted RR
# interval (cfg.max_rr_interval = 1.5 s), so one dropped beat is still bridged.
MAX_GAP_MS             = 3000.0
MIN_BASELINE_COVERAGE  = 0.5     # fraction of baseline samples that must be supported

# Per-trial alignment (photodiode triggers)
TRIG_CUE_FACE_TOL_MS   = 50.0    # cue- and face-trigger drift must agree within this
TRIG_NEIGHBOUR_TOL_MS  = 100.0   # drift may not jump more than this from neighbours
TRIG_NEIGHBOUR_WIN     = 5       # trials either side used for the neighbour median
TRIG_MIN_USABLE_FRAC   = 0.8     # warn if fewer trials than this have a usable trigger

# Trial-level columns to carry into glmdata output.
# trials_since_block_start is included here so it flows through from
# triallevel.csv into every GLM table automatically.
TRIAL_COLS = [
    "sID",
    "trial_number",
    "response",
    "accuracy",
    "RT_perception",
    "confidence",
    "RT_confidence",
    "cue_validity",
    "condition",
    "face_outcome",
    "face_precision",
    "precision",
    "prev_accuracy",
    "trials_since_block_start",
    "BlockType",
    "BlockVolatility",
]

# Timing columns needed from the raw beh.tsv (not in trial-level CSV)
TIMING_COLS = ["RatingStart", "RatingProvided", "CueOn", "FaceOn"]


# %% -- Helpers ----------------------------------------------------------------

class GapAwareSpline:
    """
    Cubic spline through clean HR anchor points that returns NaN wherever
    the query time falls in a gap between anchors wider than max_gap_ms,
    or outside the anchor range. A plain CubicSpline bridges gaps of any
    length and produces physiologically impossible values inside long
    artifact runs and break periods.
    """

    def __init__(self, t, hr, max_gap_ms=MAX_GAP_MS):
        self.t          = np.asarray(t, dtype=float)
        self.max_gap_ms = max_gap_ms
        self._cs        = CubicSpline(self.t, hr, extrapolate=False)

    def __call__(self, t_query):
        t_query = np.asarray(t_query, dtype=float)
        tq      = np.atleast_1d(t_query)
        out     = np.atleast_1d(self._cs(tq)).astype(float)

        # Flanking anchors: t[idx-1] <= tq <= t[idx]
        idx = np.clip(np.searchsorted(self.t, tq), 1, len(self.t) - 1)
        gap = self.t[idx] - self.t[idx - 1]
        out[~np.isfinite(tq) | (gap > self.max_gap_ms)] = np.nan

        return out.reshape(t_query.shape) if t_query.ndim else float(out[0])


def build_hr_interpolator(peak_times_ms, rri_ms, artifact_flag):
    """
    Fit a gap-aware cubic spline through clean instantaneous HR values.
    Only artifact_flag == 0 beats are used as anchor points; the spline
    is not evaluated across gaps > MAX_GAP_MS between anchors.
    """
    clean = (artifact_flag == 0) & np.isfinite(rri_ms) & (rri_ms > 0)
    t     = peak_times_ms[clean]
    hr    = 60000.0 / rri_ms[clean]
    if len(t) < 4:
        return None
    _, idx = np.unique(t, return_index=True)
    return GapAwareSpline(t[idx], hr[idx])


def sample_baseline_hr(interpolator, cue_on_ms):
    """
    Sample mean HR in the baseline window (BASELINE_PRE_S to BASELINE_POST_S
    relative to CueOn). Returns NaN if fewer than MIN_BASELINE_COVERAGE of
    the samples are supported by the spline (e.g. baseline inside a break).
    """
    if not np.isfinite(cue_on_ms):
        return np.nan
    t_query = np.arange(
        cue_on_ms + BASELINE_PRE_S  * 1000,
        cue_on_ms + BASELINE_POST_S * 1000,
        10.0
    )
    if len(t_query) == 0:
        return np.nan
    hr_vals = interpolator(t_query)
    valid   = np.isfinite(hr_vals)
    if valid.sum() < MIN_BASELINE_COVERAGE * len(t_query):
        return np.nan
    return float(np.mean(hr_vals[valid]))


def compute_trial_drift(trials, trig):
    """
    Per-trial residual clock drift (ms) between the behavioural log and the
    photodiode triggers, on top of the global offset used in
    preprocess_physio.py (which is exact for trial 1 by construction).

        drift_cue  = cue_time_ms  - CueOn  * 1000
        drift_face = face_time_ms - FaceOn * 1000

    A trial's cue-trigger drift is accepted when:
      1. |drift_cue - drift_face| <= TRIG_CUE_FACE_TOL_MS (internal consistency)
      2. it lies within TRIG_NEIGHBOUR_TOL_MS of the median drift of the
         consistent neighbouring trials (+/- TRIG_NEIGHBOUR_WIN trials)
    Rejected / missing trials get a drift linearly interpolated (by CueOn
    time) from the accepted trials, holding the nearest value at the ends.

    Parameters
    ----------
    trials : DataFrame with trial_number, CueOn, FaceOn (seconds)
    trig   : DataFrame with trial_id, cue_time_ms, face_time_ms (may be empty)

    Returns
    -------
    drift_ms : np.ndarray, one per row of trials (all 0 if nothing usable)
    usable   : np.ndarray of bool, trigger accepted for that trial
    """
    n  = len(trials)
    # Everything below (neighbour windows, interpolation over CueOn) assumes
    # the trials are in task order; say so instead of silently misplacing them
    cue_on = trials["CueOn"].to_numpy(float)
    if n > 1 and not np.all(np.diff(cue_on) > 0):
        raise ValueError("compute_trial_drift(): trials must be in task order "
                         "(strictly increasing CueOn)")
    tr = trials[["trial_number", "CueOn", "FaceOn"]].merge(
        trig.rename(columns={"trial_id": "trial_number"})
            [["trial_number", "cue_time_ms", "face_time_ms"]],
        on="trial_number", how="left",
    )
    drift_cue  = (tr["cue_time_ms"]  - tr["CueOn"]  * 1000).to_numpy(float)
    drift_face = (tr["face_time_ms"] - tr["FaceOn"] * 1000).to_numpy(float)

    # 1. Cue/face consistency
    consistent = (np.isfinite(drift_cue) & np.isfinite(drift_face)
                  & (np.abs(drift_cue - drift_face) <= TRIG_CUE_FACE_TOL_MS))

    # 2. Continuity with neighbours (median of consistent neighbours)
    usable = consistent.copy()
    for i in np.where(consistent)[0]:
        lo, hi = max(0, i - TRIG_NEIGHBOUR_WIN), min(n, i + TRIG_NEIGHBOUR_WIN + 1)
        nb     = [j for j in range(lo, hi) if j != i and consistent[j]]
        if not nb or abs(drift_cue[i] - np.median(drift_cue[nb])) > TRIG_NEIGHBOUR_TOL_MS:
            usable[i] = False

    if not usable.any():
        return np.zeros(n), usable

    t_cue    = tr["CueOn"].to_numpy(float)
    drift_ms = drift_cue.copy()
    drift_ms[~usable] = np.interp(t_cue[~usable], t_cue[usable], drift_cue[usable])
    return drift_ms, usable


# %% -- Per-event builder ------------------------------------------------------

def build_glmdata_for_event(event_col, window_start_s, window_end_s,
                             triallevel, physio, beh_timing, triggers, sids):
    """
    Build the GLM data table for one locking event.
    """
    bin_centres_s = (
        np.arange(window_start_s, window_end_s, BIN_WIDTH_S) + BIN_WIDTH_S / 2
    )
    n_bins             = len(bin_centres_s)
    all_rows           = []
    n_missing_baseline = 0
    n_missing_interp   = 0

    for sid in sids:
        trials = triallevel[triallevel["sID"] == sid].copy()
        peaks  = physio[physio["sID"] == sid].copy()
        timing = beh_timing[beh_timing["sID"] == sid].copy()

        # Merge timing columns onto trials
        trials = trials.merge(
            timing[["sID", "trial_number"] + TIMING_COLS],
            on=["sID", "trial_number"],
            how="left"
        )

        peak_times = peaks["rpeak_time_ms"].values
        rri        = peaks["RRI_ms"].values
        artifact   = peaks["artifact_flag"].values
        break_flag = (peaks["break_flag"].values
                      if "break_flag" in peaks.columns
                      else np.zeros(len(peaks), dtype=int))

        # Exclude break-period beats from interpolation
        valid      = break_flag == 0
        peak_times = peak_times[valid]
        rri        = rri[valid]
        artifact   = artifact[valid]

        interpolator = build_hr_interpolator(peak_times, rri, artifact)
        if interpolator is None:
            warnings.warn(f"sub-{sid}: fewer than 4 clean peaks — skipped")
            n_missing_interp += 1
            continue

        # Per-trial clock-drift correction from photodiode triggers
        drift_ms, _ = compute_trial_drift(
            trials, triggers[triggers["sID"] == sid]
        )

        for i_trial, (_, trial) in enumerate(trials.iterrows()):
            event_ms    = trial[event_col] * 1000 + drift_ms[i_trial]   # s -> ms
            cue_on_ms   = trial["CueOn"]   * 1000 + drift_ms[i_trial]
            baseline_hr = sample_baseline_hr(interpolator, cue_on_ms)
            if np.isnan(baseline_hr):
                n_missing_baseline += 1

            for b_centre_s in bin_centres_s:
                bin_hr = float(interpolator(event_ms + b_centre_s * 1000))
                if not np.isfinite(bin_hr):
                    bin_hr = np.nan

                hr_bc = (
                    bin_hr - baseline_hr
                    if (np.isfinite(bin_hr) and np.isfinite(baseline_hr))
                    else np.nan
                )

                row = {c: trial[c] for c in TRIAL_COLS if c in trial.index}
                row["timepoint"]             = round(b_centre_s, 6)
                row["RatingStart"]           = trial.get("RatingStart", np.nan)
                row["HR_raw"]                = round(bin_hr,      4) if np.isfinite(bin_hr)      else np.nan
                row["HR_baseline"]           = round(baseline_hr, 4) if np.isfinite(baseline_hr) else np.nan
                row["HR_baseline_corrected"] = round(hr_bc,       4) if np.isfinite(hr_bc)       else np.nan
                all_rows.append(row)

        print(f"  sub-{sid}: {len(trials)} trials x {n_bins} bins")

    glmdata     = pd.DataFrame(all_rows)
    total       = len(glmdata)
    pct_missing = (
        100 * glmdata["HR_baseline_corrected"].isna().sum() / total
        if total > 0 else 0
    )

    print(f"  Subjects skipped (too few peaks) : {n_missing_interp}")
    print(f"  Missing baseline (trials)        : {n_missing_baseline}")
    print(f"  Missing HR_baseline_corrected    : "
          f"{glmdata['HR_baseline_corrected'].isna().sum()} ({pct_missing:.1f}%)")

    # Enforce R spec column order
    col_order = [
        "sID", "trial_number", "timepoint", "RatingStart",
        "HR_raw", "HR_baseline", "HR_baseline_corrected",
        "response", "accuracy", "RT_perception", "confidence",
        "RT_confidence", "cue_validity", "condition", "face_outcome",
        "face_precision", "precision", "prev_accuracy",
        "trials_since_block_start", "BlockType", "BlockVolatility",
    ]
    glmdata = glmdata[[c for c in col_order if c in glmdata.columns]]

    return glmdata


# %% -- Alignment QC -----------------------------------------------------------

def report_trial_alignment(triallevel, beh_timing, triggers, sids):
    """
    Print per-subject trigger usability and drift, warn for subjects with
    usable triggers on fewer than TRIG_MIN_USABLE_FRAC of trials, and save
    the per-trial drift table to Logs/ for QC.
    """
    print("Per-trial alignment (photodiode triggers):")
    rows = []
    for sid in sids:
        trials = triallevel.loc[triallevel["sID"] == sid, ["sID", "trial_number"]].merge(
            beh_timing[["sID", "trial_number", "CueOn", "FaceOn"]],
            on=["sID", "trial_number"], how="left",
        )
        drift_ms, usable = compute_trial_drift(trials, triggers[triggers["sID"] == sid])
        frac = usable.mean() if len(usable) else 0.0
        if frac < TRIG_MIN_USABLE_FRAC:
            warnings.warn(
                f"sub-{sid}: usable photodiode triggers on only {frac:.0%} of "
                f"trials ({usable.sum()}/{len(usable)}) - drift for the rest "
                f"interpolated from neighbouring trials"
            )
        if len(drift_ms):
            print(f"  sub-{sid}: usable {usable.sum()}/{len(usable)} ({frac:.0%}), "
                  f"max |drift| {np.max(np.abs(drift_ms)):.0f} ms")
        rows.append(pd.DataFrame({
            "sID":            sid,
            "trial_number":   trials["trial_number"].values,
            "drift_ms":       drift_ms,
            "trigger_usable": usable.astype(int),
        }))

    if rows:
        out = cfg.logs_dir / f"MetaCardio_{cfg.TASK}_trial_alignment.csv"
        pd.concat(rows, ignore_index=True).to_csv(out, index=False)
        print(f"  Saved per-trial drift -> {out}\n")


# %% -- Main -------------------------------------------------------------------

def main():
    print("MetaCardio — building GLM data tables")
    print(f"  Locking events : {[e[0] for e in LOCKING_EVENTS]}")
    print(f"  Bin width      : {BIN_WIDTH_S * 1000:.0f} ms ({BIN_WIDTH_S} s)")
    print(f"  Baseline       : {BASELINE_PRE_S} to {BASELINE_POST_S} s re: CueOn")
    print("-" * 60)

    triallevel = pd.read_csv(cfg.triallevel_path)
    physio     = pd.read_csv(cfg.physio_output_path)

    # Normalise all sID columns to zero-padded 4-digit strings up front
    triallevel["sID"] = triallevel["sID"].apply(lambda x: f"{int(x):04d}")
    physio["sID"]     = physio["sID"].apply(lambda x: f"{int(x):04d}")

    # Check trials_since_block_start is present in triallevel
    if "trials_since_block_start" not in triallevel.columns:
        warnings.warn(
            "trials_since_block_start not found in triallevel.csv — "
            "re-run preprocess_behaviour.py to generate it."
        )

    # Load timing columns from raw beh.tsv files
    print("Loading timing columns from raw beh files...")
    timing_rows = []
    for sid in cfg.sIDs:
        try:
            beh = pd.read_csv(cfg.beh_path(sid), sep="\t")
            beh = beh.rename(columns={"TrialNumber": "trial_number"})
            keep = ["trial_number"] + [c for c in TIMING_COLS if c in beh.columns]
            sub  = beh[keep].copy()
            sub["sID"] = f"{int(sid):04d}"
            timing_rows.append(sub)
        except Exception as e:
            warnings.warn(f"sub-{sid}: could not load timing from beh — {e}")

    if not timing_rows:
        raise RuntimeError("No timing data loaded — cannot build GLM tables.")

    beh_timing = pd.concat(timing_rows, ignore_index=True)

    missing_timing = [c for c in TIMING_COLS if c not in beh_timing.columns]
    if missing_timing:
        warnings.warn(
            f"Timing columns not found in raw beh files: {missing_timing}\n"
            f"Locking events that use these columns will be skipped."
        )

    # Subject intersection
    sids_trial  = set(triallevel["sID"].unique())
    sids_physio = set(physio["sID"].unique())
    sids        = sorted(sids_trial & sids_physio)

    only_trial  = sids_trial  - sids_physio
    only_physio = sids_physio - sids_trial
    if only_trial:
        warnings.warn(f"In triallevel but not physio (skipped): {sorted(only_trial)}")
    if only_physio:
        warnings.warn(f"In physio but not triallevel (skipped): {sorted(only_physio)}")

    print(f"  Subjects: {len(sids)} with both beh and physio data\n")

    # Photodiode triggers for per-trial alignment
    triggers = pd.read_csv(cfg.triggers_path)
    triggers["sID"] = triggers["sID"].apply(lambda x: f"{int(x):04d}")
    report_trial_alignment(triallevel, beh_timing, triggers, sids)

    # Build one table per locking event
    for event_col, win_start, win_end, suffix in LOCKING_EVENTS:

        if event_col not in beh_timing.columns:
            warnings.warn(
                f"Locking event '{event_col}' not found in beh timing data — "
                f"skipping '{suffix}' table."
            )
            continue

        n_bins = int((win_end - win_start) / BIN_WIDTH_S)
        print(f"\n{'--'*30}")
        print(f"Locking: {event_col}  ({win_start} to {win_end} s, {n_bins} bins)")

        glmdata     = build_glmdata_for_event(
            event_col, win_start, win_end,
            triallevel, physio, beh_timing, triggers, sids,
        )
        output_path = cfg.output_dir / f"MetaCardio_cwt_glmdata_{suffix}.csv"
        glmdata.to_csv(output_path, index=False)
        print(f"  Saved -> {output_path}  ({len(glmdata):,} rows)")


if __name__ == "__main__":
    main()