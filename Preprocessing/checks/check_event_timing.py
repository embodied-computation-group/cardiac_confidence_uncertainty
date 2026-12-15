"""
Show how far behavioural event times drift from the physio clock, and what
per-trial anchoring does about it.

physio_raw.csv and triggers.csv are on the physio recording's clock, shifted
once so that the first cue trigger equals the first behavioural CueOn. Until
this fix every trial's events were placed at behavioural time + that single
shift. The task PC and the recorder do not run at exactly the same rate, so
by the end of the session the two clocks disagree by up to seconds, and the
error differs in sign between subjects.

build_glmdata.compute_trial_drift() now measures the offset of every trial
from its own cue trigger. This script reports, per subject, the error that
the single shift left at the worst trial, the within-trial agreement of the
cue and face triggers after per-trial anchoring, and how many trials had
usable triggers. It changes nothing on disk.

Usage (from Preprocessing/):
    python checks/check_event_timing.py [path/to/Analysis/Data]
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "Scripts"))
import build_glmdata as bg   # noqa: E402

DATA = Path(sys.argv[1]) if len(sys.argv) > 1 else \
    Path(__file__).resolve().parents[2] / "Analysis" / "Data"


def main():
    trig = pd.read_csv(DATA / "MetaCardio_cwt_triggers.csv", dtype={"sID": str})
    rows = []
    for sid, t in trig.groupby("sID"):
        beh = pd.read_csv(bg.cfg.beh_path(sid), sep="\t")
        beh = beh.rename(columns={"TrialNumber": "trial_number"})
        beh = beh.sort_values("trial_number").reset_index(drop=True)
        _, ok = bg.compute_trial_drift(beh, t)

        # Same trial join as compute_trial_drift()
        tr = beh[["trial_number", "CueOn", "FaceOn"]].merge(
            t.rename(columns={"trial_id": "trial_number"})
             [["trial_number", "cue_time_ms", "face_time_ms"]],
            on="trial_number", how="left")
        cue_off  = (tr["cue_time_ms"]  - tr["CueOn"]  * 1000).to_numpy(float)
        face_off = (tr["face_time_ms"] - tr["FaceOn"] * 1000).to_numpy(float)

        # Error left by the single shift = offset at each trial minus offset
        # at the first usable trial (which the shift matched exactly).
        single = cue_off[ok] - cue_off[ok][0] if ok.any() else np.array([np.nan])
        qc = {"n_valid":  int(ok.sum()),
              "n_trials": len(ok),
              "max_within_trial_ms": float(np.max(np.abs(cue_off[ok] - face_off[ok])))
                                     if ok.any() else np.nan}

        rows.append({
            "sID":                         sid,
            "valid_trials":                f"{qc['n_valid']}/{qc['n_trials']}",
            "valid_frac":                  qc["n_valid"] / qc["n_trials"],
            "single_shift_max_err_ms":     float(np.nanmax(np.abs(single))),
            "single_shift_err_last_ms":    float(single[-1]),
            "per_trial_within_trial_ms":   qc["max_within_trial_ms"],
        })
    d = pd.DataFrame(rows)

    print("\nSingle-shift alignment (old): error at the worst trial")
    print(f"  median {d.single_shift_max_err_ms.median():.0f} ms, "
          f"90th pct {d.single_shift_max_err_ms.quantile(.9):.0f} ms, "
          f"max {d.single_shift_max_err_ms.max():.0f} ms")
    for thr in (250, 500, 1000):
        print(f"  subjects with error > {thr:>4} ms at the last valid trial: "
              f"{(d.single_shift_err_last_ms.abs() > thr).sum():>3} / {len(d)}")

    print("\nPer-trial anchoring (new): cue vs face trigger disagreement within a trial")
    print(f"  median {d.per_trial_within_trial_ms.median():.1f} ms, "
          f"max {d.per_trial_within_trial_ms.max():.1f} ms")

    print("\nTrials with usable triggers")
    print(f"  median {100 * d.valid_frac.median():.1f} % of trials; "
          f"{(d.valid_frac < bg.TRIG_MIN_USABLE_FRAC).sum()} subject(s) below "
          f"{100 * bg.TRIG_MIN_USABLE_FRAC:.0f} % (offsets interpolated, manual check):")
    low = d[d.valid_frac < bg.TRIG_MIN_USABLE_FRAC]
    if len(low):
        print(low[["sID", "valid_trials", "single_shift_max_err_ms"]].to_string(index=False))


if __name__ == "__main__":
    main()
