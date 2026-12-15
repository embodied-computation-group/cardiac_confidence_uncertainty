"""
Show what the unguarded HR spline produced, and what the support check
replaces it with.

build_glmdata.py fits one cubic spline per subject through clean beats and
samples it at every trial-locked bin. Before this fix the spline was also
evaluated inside breaks and inside runs of artifact-flagged beats, where
there are no anchor points for seconds or minutes, and it returned
extrapolated numbers there (down to -11 bpm in this dataset). It also
returned a "baseline" for post-break trials whose whole baseline window
sits inside the break.

This script rebuilds both versions of the spline from the committed
physio_raw.csv and evaluates them at the rating-locked bins of the committed
glmdata_ratingstart.csv. It changes nothing on disk.

Usage (from Preprocessing/):
    python checks/check_hr_spline_support.py [path/to/Analysis/Data]
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.interpolate import CubicSpline

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "Scripts"))
import build_glmdata as bg   # noqa: E402  (the fixed version)

DATA = Path(sys.argv[1]) if len(sys.argv) > 1 else \
    Path(__file__).resolve().parents[2] / "Analysis" / "Data"


def old_and_new(peaks):
    """Both interpolators from the same clean beats, as build_glmdata does."""
    ok    = (peaks["break_flag"].values == 0)
    t     = peaks["rpeak_time_ms"].values[ok]
    rri   = peaks["RRI_ms"].values[ok]
    art   = peaks["artifact_flag"].values[ok]
    clean = (art == 0) & np.isfinite(rri) & (rri > 0)
    _, idx = np.unique(t[clean], return_index=True)
    t_c, hr_c = t[clean][idx], (60000.0 / rri[clean])[idx]
    return CubicSpline(t_c, hr_c, extrapolate=False), bg.GapAwareSpline(t_c, hr_c)


def trials_with_drift(sid, trig):
    """
    Every trial of the raw beh.tsv in task order, with the per-trial clock
    drift that build_glmdata.compute_trial_drift() adds to each event time.
    Without the drift the spline would be queried up to ~1.4 s away from
    where build_glmdata actually samples it.
    """
    beh = pd.read_csv(bg.cfg.beh_path(sid), sep="\t")
    beh = beh.rename(columns={"TrialNumber": "trial_number"})
    beh = beh.sort_values("trial_number").reset_index(drop=True)
    drift_ms, _ = bg.compute_trial_drift(beh, trig)
    return beh, drift_ms


def main():
    physio = pd.read_csv(DATA / "MetaCardio_cwt_physio_raw.csv", dtype={"sID": str})
    glm    = pd.read_csv(DATA / "MetaCardio_cwt_glmdata_ratingstart.csv", dtype={"sID": str})
    trig   = pd.read_csv(DATA / "MetaCardio_cwt_triggers.csv", dtype={"sID": str})

    n_rows = n_impossible_old = n_nan_new = n_impossible_survive = 0
    n_trials = n_postbreak = n_postbreak_base_old = n_postbreak_base_new = 0

    for sid, g in glm.groupby("sID"):
        old, new = old_and_new(physio[physio["sID"] == sid])
        beh, drift_ms = trials_with_drift(sid, trig[trig["sID"] == sid])
        drift  = pd.Series(drift_ms, index=beh["trial_number"].values)
        q      = ((g["RatingStart"].values + g["timepoint"].values) * 1000
                  + drift.reindex(g["trial_number"].values).to_numpy())
        hr_old = old(q)
        hr_new = new(q)
        impossible = np.isfinite(hr_old) & ((hr_old < 30) | (hr_old > 200))
        n_rows               += len(q)
        n_impossible_old     += impossible.sum()
        n_nan_new            += (np.isnan(hr_new) & np.isfinite(hr_old)).sum()
        n_impossible_survive += (impossible & np.isfinite(hr_new)).sum()

        # Baseline: the window is -1..0 s before CueOn (drift-corrected, as
        # in build_glmdata.py). Breaks are gaps of more than 20 s between
        # consecutive trials of the raw file, so that trials removed by the
        # RT filter do not look like breaks.
        cue_ms = beh["CueOn"].values * 1000 + drift_ms
        gap    = np.diff(cue_ms, prepend=np.nan)
        for i, c in enumerate(cue_ms):
            n_trials += 1
            if not (gap[i] > 20000):
                continue
            n_postbreak += 1
            n_postbreak_base_old += np.isfinite(bg.sample_baseline_hr(old, c))
            n_postbreak_base_new += np.isfinite(bg.sample_baseline_hr(new, c))

    print(f"\nRating-locked bins evaluated:                {n_rows:>9,}")
    print(f"  old spline gave HR < 30 or > 200 bpm:      {n_impossible_old:>9,}")
    print(f"  of those still finite with support check:  {n_impossible_survive:>9,}")
    print(f"  bins the support check sets to NaN:        {n_nan_new:>9,}  "
          f"({100 * n_nan_new / n_rows:.2f} % of all bins)")
    print(f"\nTrials after a > 20 s gap (breaks):           {n_postbreak:>9,} of {n_trials:,}")
    print(f"  with a finite baseline, old spline:        {n_postbreak_base_old:>9,}")
    print(f"  with a finite baseline, support check:     {n_postbreak_base_new:>9,}")


if __name__ == "__main__":
    main()
