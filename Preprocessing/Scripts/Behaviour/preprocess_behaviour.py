###############################################################################
# MetaCardio — Behavioural Preprocessing
# Task: CWT
#
# Author: Kelly Hoogervorst
# Date:   14-04-2026
#
# Output: Data/Processed/MetaCardio_CWT_triallevel.csv
#   One row per trial per subject.
#
# Columns (in R spec order):
#   sID, trial_number, response, accuracy, RT_perception, confidence,
#   RT_confidence, cue_validity, condition, face_outcome, face_precision,
#   precision, prev_accuracy, trials_since_block_start, BlockType, BlockVolatility
###############################################################################

import warnings
import numpy as np
import pandas as pd
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config as cfg


# %% ── Processing ─────────────────────────────────────────────────────────────

def derive_precision(df: pd.DataFrame, sid: str) -> pd.DataFrame:
    """
    Derive face_precision and precision columns from StimulusLevel.

    StimulusLevel contains four unique values per subject:
      0   — fully angry   (high precision)
      200 — fully happy   (high precision)
      x   — low-precision angry threshold  (staircase, between 0 and 100)
      y   — low-precision happy threshold  (staircase, between 100 and 200)

    face_precision : renamed from StimulusLevel (numeric morph level, 0–200)
    precision      : "high" for 0 and 200, "low" for staircase values
    """
    if "face_precision" not in df.columns:
        raise ValueError(
            f"sub-{sid}: 'face_precision' column not found. "
            "Check that StimulusLevel is in TASK_CFG['extra_cols'] and "
            "renamed to face_precision in config.py."
        )

    fp = pd.to_numeric(df["face_precision"], errors="coerce")

    unique_vals = sorted(fp.dropna().unique())
    if len(unique_vals) != 4:
        warnings.warn(
            f"sub-{sid}: expected 4 unique face_precision values, "
            f"found {len(unique_vals)}: {unique_vals}"
        )
    if 0 not in unique_vals or 200 not in unique_vals:
        warnings.warn(
            f"sub-{sid}: face_precision does not contain expected endpoints "
            f"0 and 200. Found: {unique_vals}"
        )

    df["face_precision"] = fp
    df["precision"]      = np.where(fp.isin([0, 200]), "high", "low")
    df.loc[fp.isna(), "precision"] = np.nan

    return df


def process_cwt(df: pd.DataFrame, sid: str) -> pd.DataFrame:
    tcfg = cfg.TASK_CFG

    # Derive accuracy before rename map is applied
    face_outcome   = pd.to_numeric(df["FaceOutcome"], errors="coerce")
    decision       = pd.to_numeric(df["Decision"],    errors="coerce")
    df["accuracy"] = (decision == face_outcome).astype(float)
    df.loc[decision.isna() | face_outcome.isna(), "accuracy"] = np.nan
    df["response"] = decision

    # Apply column renames from config
    df = df.rename(columns=tcfg["rename"])

    for col in ["confidence", "RT_confidence", "RT_perception"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    # Derive precision columns
    df = derive_precision(df, sid)

    # prev_accuracy (lagged within condition if configured)
    df = df.sort_values("trial_number").reset_index(drop=True)
    df["prev_accuracy"] = np.nan
    if cfg.PREV_ACCURACY_WITHIN_CONDITION and "condition" in df.columns:
        for cond in df["condition"].unique():
            mask = df["condition"] == cond
            df.loc[mask, "prev_accuracy"] = (
                df.loc[mask, "accuracy"].shift(1).values
            )
    else:
        df["prev_accuracy"] = df["accuracy"].shift(1)

    # trials_since_block_start:
    df = df.sort_values("trial_number").reset_index(drop=True)
    df["block_change"] = (df["BlockType"] != df["BlockType"].shift(1)).astype(int)
    df.loc[df.index[0], "block_change"] = 1  # first trial always starts a block
    df["block_id"] = df["block_change"].cumsum()
    df["trials_since_block_start"] = df.groupby("block_id").cumcount() + 1
    df = df.drop(columns=["block_change", "block_id"])

    # Exclude fast-RT trials. This comes AFTER prev_accuracy and
    # trials_since_block_start so that those columns describe the trial's
    # real position in the session, not its position among retained trials.
    too_fast = df["RT_perception"] < cfg.RT_MIN_S
    if too_fast.any():
        warnings.warn(
            f"sub-{sid}: {too_fast.sum()} trial(s) excluded "
            f"(RT < {cfg.RT_MIN_S} s)"
        )
    df = df[~too_fast].reset_index(drop=True)

    # Output columns in R spec order
    core_cols = [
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
    ]
    missing = [c for c in core_cols if c not in df.columns]
    if missing:
        raise ValueError(
            f"sub-{sid}: missing core columns: {missing}. "
            "Check TASK_CFG rename in config.py."
        )

    skip       = set(core_cols)
    extra_cols = [
        c for c in tcfg.get("extra_cols", [])
        if c in df.columns and c not in skip
    ]

    return df[core_cols + extra_cols]


# %% ── Sanity check ───────────────────────────────────────────────────────────

def precision_sanity_check(triallevel: pd.DataFrame) -> None:
    """
    Print per-subject and overall proportion of high-precision trials.
    Flags any subject where high-precision proportion deviates > 5 pp from 0.5.
    """
    EXPECTED  = 0.50
    TOLERANCE = 0.05

    print(f"\n{'─'*60}")
    print("PRECISION SANITY CHECK (expect ~50% high-precision trials)")
    print(f"{'─'*60}")

    subject_stats = (
        triallevel
        .groupby("sID")["precision"]
        .apply(lambda x: (x == "high").sum() / x.notna().sum()
               if x.notna().sum() > 0 else np.nan)
        .rename("pct_high")
        .reset_index()
    )

    flagged = []
    for _, row in subject_stats.iterrows():
        pct  = row["pct_high"]
        flag = ""
        if np.isnan(pct):
            flag = "  ⚠ no valid precision data"
            flagged.append(row["sID"])
        elif abs(pct - EXPECTED) > TOLERANCE:
            flag = f"  ✗ FLAGGED (expected {EXPECTED:.0%} ± {TOLERANCE:.0%})"
            flagged.append(row["sID"])
        print(f"  sub-{row['sID']}: {pct:.1%} high-precision{flag}")

    overall_pct = (
        (triallevel["precision"] == "high").sum()
        / triallevel["precision"].notna().sum()
    )
    print(
        f"\n  Overall : {overall_pct:.1%} high-precision "
        f"({(triallevel['precision'] == 'high').sum()} / "
        f"{triallevel['precision'].notna().sum()} trials)"
    )

    if flagged:
        print(
            f"\n  ⚠ Flagged subjects ({len(flagged)}): "
            f"{', '.join(str(s) for s in flagged)}"
        )
    else:
        print("\n  ✓ All subjects within expected range")
    print(f"{'─'*60}")


# %% ── Main ───────────────────────────────────────────────────────────────────

def main():
    print("MetaCardio CWT behavioural preprocessing")
    print(f"BIDS root : {cfg.BIDS_ROOT}")
    print(f"Output    : {cfg.triallevel_path}")
    print(f"Subjects  : {len(cfg.sIDs)} with beh + physio files, "
          f"{len(cfg.EXCLUDE_SUBJECTS)} excluded at config level")
    print("-" * 60)

    # Read exclusion log so that triallevel.csv contains exactly
    # the same subjects as physio_raw.csv. Subjects dropped during physio
    # preprocessing or later exclusion steps will not be processed here.
    log             = cfg.load_exclusions()
    physio_excluded = set()
    for key in ["physio_load_error", "short_recording",
                "alignment_failed", "poor_signal_quality"]:
        physio_excluded.update(str(s) for s in log.get(key, []))

    if physio_excluded:
        print(f"  Also skipping {len(physio_excluded)} subjects excluded "
              f"during physio preprocessing")

    all_subjects = []
    exclusions   = {"beh_load_error": [], "missing_trials": []}

    for sid in cfg.sIDs:

        # Skip subjects that failed physio preprocessing
        if sid in physio_excluded:
            continue

        try:
            raw       = pd.read_csv(cfg.beh_path(sid), sep="\t")
            processed = process_cwt(raw, sid)

            n_original   = len(raw)
            n_retained   = len(processed)
            pct_retained = n_retained / n_original if n_original > 0 else 0.0

            if pct_retained < cfg.MIN_TRIAL_RETENTION:
                msg = (
                    f"sub-{sid}: only {n_retained}/{n_original} trials retained "
                    f"({pct_retained:.0%}) — below threshold "
                    f"({cfg.MIN_TRIAL_RETENTION:.0%}) — excluded"
                )
                warnings.warn(msg)
                print(f"  ✗ {msg}")
                exclusions["missing_trials"].append(sid)
                continue

            n_lost = n_original - n_retained
            if n_lost > 0:
                print(
                    f"  ⚠ sub-{sid}: {n_lost}/{n_original} trials lost "
                    f"to RT filter — kept"
                )

            all_subjects.append(processed)
            print(f"  sub-{sid}: {n_retained} trials retained")

        except Exception as e:
            warnings.warn(f"sub-{sid}: FAILED — {e}")
            exclusions["beh_load_error"].append(sid)
            import traceback; traceback.print_exc()

    if not all_subjects:
        print("\nNo subjects processed. Check BIDS_ROOT and TASK in config.py.")
        cfg.save_exclusions(exclusions)
        return

    triallevel = pd.concat(all_subjects, ignore_index=True)

    precision_sanity_check(triallevel)

    triallevel.to_csv(cfg.triallevel_path, index=False)
    print(f"\nSaved → {cfg.triallevel_path}")
    print(f"Combined : {triallevel['sID'].nunique()} subjects, "
          f"{len(triallevel)} trials")
    print(f"  Missing confidence : {triallevel['confidence'].isna().sum()}")
    print(f"  Overall accuracy   : {triallevel['accuracy'].mean():.3f}")

    _print_exclusion_summary(exclusions)
    cfg.save_exclusions(exclusions)


# %% ── Exclusion reporting ────────────────────────────────────────────────────

def _print_exclusion_summary(exclusions: dict) -> None:
    print(f"\n{'═'*60}")
    print("BEHAVIOURAL EXCLUSION SUMMARY")
    print(f"{'═'*60}")
    labels = {
        "beh_load_error": "Load / processing error",
        "missing_trials": f"Trials retained < {cfg.MIN_TRIAL_RETENTION:.0%}",
    }
    for key, label in labels.items():
        sids = exclusions.get(key, [])
        print(
            f"  {label} ({len(sids)}): "
            f"{', '.join(str(s) for s in sids) or 'none'}"
        )
    print(f"  {'─'*56}")
    print(
        f"  Total excluded this run: "
        f"{sum(len(v) for v in exclusions.values())}"
    )
    print(f"{'═'*60}")


if __name__ == "__main__":
    main()