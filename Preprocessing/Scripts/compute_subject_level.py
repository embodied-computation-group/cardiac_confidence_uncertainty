###############################################################################
# MetaCardio — Subject-Level Metrics
# Task: CWT
#
# Author: Kelly Hoogervorst
# Date:   14-04-2026
#
# Reads from already-processed output CSVs. Run after:
#   preprocess_behaviour.py  → MetaCardio_cwt_triallevel.csv
#   preprocess_physio.py     → MetaCardio_cwt_physio_raw.csv
#
# Output: Data/Processed/MetaCardio_cwt_subj_level.csv
#
# Columns produced (in R master spec order):
#   sID,
#   confidence_bias, confidence_SD,
#   confidence_bias_stable, confidence_SD_stable,
#   confidence_bias_volatile, confidence_SD_volatile,
#   env_adaptation_bias, env_adaptation_SD,
#   HRV_RMSSD_task, HRV_HF_task, HRV_LF_task, HRV_LFHF_task,
#   HRV_RMSSD_rest,
#   artifact_rate
#
# Resting state HRV is joined from a separate file recorded on a different
# day (resting-state fMRI session, PPG-derived, systole pipeline with manual
# R-peak correction — Banellis et al., PNAS 2026). It is included as a
# trait-level covariate, not a within-session baseline.
#
# Columns deferred to separate SDT script (TODO before SQ4):
#   d_prime, meta_d, m_ratio
###############################################################################

import warnings
import numpy as np
import pandas as pd
import neurokit2 as nk
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config as cfg

# Thresholds for RRI plausibility filtering.
# Bounds are read from config to stay consistent with the preprocessing pipeline.
RRI_MIN_MS        = cfg.min_rr_interval * 1000   # lower bound in ms (140 bpm max)
RRI_MAX_MS        = cfg.max_rr_interval * 1000   # upper bound in ms (40 bpm min)
RRI_MAX_DIFF_MS   = 200    # max physiologically plausible beat-to-beat change (ms)
RRI_DIFF_WARN_PCT = 0.20   # warn if > 20% of RRIs removed by successive diff filter

# Physiological ceiling for task-period RMSSD.
# Values above this are treated as residual artifact and set to NaN.
# 120 ms is a generous but defensible ceiling for a healthy seated adult
# sample performing a cognitive task.
RMSSD_CEILING_MS = 120.0

# ── Resting-state RMSSD outlier handling ────────────────────────────────────
# Matches the published pipeline this is now cited to (Banellis et al., PNAS
# 2026, Methods: "We log transformed the RMSSD heart rate variability metric
# to ensure an approximate normal distribution. Furthermore, we removed
# outliers from all physiological metrics as 3 SD from the mean.").
# RMSSD_rest is log-transformed, then values more than HRV_REST_OUTLIER_SD
# SDs from the mean of the log-transformed distribution are set to NaN.
# The old fixed 10-120 ms floor/ceiling is retained below (unused while this
# flag is True) only so the prior behaviour is easy to diff against.
HRV_REST_FLOOR_MS   = 10.0   # unused — retained for reference only
HRV_REST_CEILING_MS = 120.0  # unused — retained for reference only
HRV_REST_OUTLIER_SD = 3.0    # SDs from the mean of log(RMSSD_rest), per the citation
USE_PUBLISHED_REST_HRV_CONVENTION = True

# Resting state HRV file and column mapping.
# Source: systole-derived resting-state cardiac metrics (manual R-peak
# correction), matching the pipeline described in Banellis et al. (PNAS,
# 2026) — this is your collaborator's option 1, NOT the NeuroKit2
# re-estimate (option 2) used in the previous version of this script.
REST_HRV_PATH = Path(
    "/mnt/raid0/scratch/BIDS/derivatives/summaries/rest/physio_metrics/"
    "rest_cardiacmetrics_summary.tsv"
)

# Column names confirmed against the file header (2026-09-29).
REST_ID_COL    = "participant_id"
REST_RMSSD_COL = "RMSSD"          # was "HRV_RMSSD" in the NeuroKit2 file

REST_HRV_COLS = {
    REST_RMSSD_COL: "HRV_RMSSD_rest",
}


# %% ── Confidence metrics ─────────────────────────────────────────────────────

def compute_confidence_metrics(trial: pd.DataFrame) -> dict:
    """
    Compute subject-level confidence bias and SD, split by block volatility.

    Overall bias and SD use all trials. Stable/volatile split excludes
    non-predictive blocks (BlockType == 1) as these have no environmental
    structure to adapt to. env_adaptation metrics are volatile minus stable.
    """
    result = {
        "confidence_bias":          np.nan,
        "confidence_SD":            np.nan,
        "confidence_bias_stable":   np.nan,
        "confidence_SD_stable":     np.nan,
        "confidence_bias_volatile": np.nan,
        "confidence_SD_volatile":   np.nan,
        "env_adaptation_bias":      np.nan,
        "env_adaptation_SD":        np.nan,
    }

    conf = pd.to_numeric(trial["confidence"], errors="coerce").dropna()
    if len(conf) > 0:
        result["confidence_bias"] = float(conf.mean())
        result["confidence_SD"]   = float(conf.std(ddof=1)) if len(conf) > 1 else np.nan

    if "BlockVolatility" not in trial.columns:
        warnings.warn("BlockVolatility column missing — stable/volatile split skipped")
        return result

    for vol_val, label in [(0, "stable"), (1, "volatile")]:
        mask     = (trial["BlockVolatility"] == vol_val) & (trial["BlockType"] != 1)
        conf_sub = pd.to_numeric(
            trial.loc[mask, "confidence"], errors="coerce"
        ).dropna()
        if len(conf_sub) > 0:
            result[f"confidence_bias_{label}"] = float(conf_sub.mean())
            result[f"confidence_SD_{label}"]   = (
                float(conf_sub.std(ddof=1)) if len(conf_sub) > 1 else np.nan
            )

    bias_s = result["confidence_bias_stable"]
    bias_v = result["confidence_bias_volatile"]
    sd_s   = result["confidence_SD_stable"]
    sd_v   = result["confidence_SD_volatile"]

    if np.isfinite(bias_v) and np.isfinite(bias_s):
        result["env_adaptation_bias"] = bias_v - bias_s
    if np.isfinite(sd_v) and np.isfinite(sd_s):
        result["env_adaptation_SD"] = sd_v - sd_s

    return result


# %% ── RRI cleaning ───────────────────────────────────────────────────────────

def clean_rri(rri_ms: np.ndarray, sid: str) -> np.ndarray:
    """
    Apply two-stage plausibility filter to RRI series before HRV computation.

    Stage 1 — range filter: remove RRIs outside RRI_MIN_MS – RRI_MAX_MS.
    Stage 2 — successive difference filter: remove any RRI where the
              change from the previous interval exceeds RRI_MAX_DIFF_MS.
              This catches residual spline-correction artefacts that produce
              valid individual RRI values but implausible beat-to-beat jumps.

    Parameters
    ----------
    rri_ms : np.ndarray  — raw RRI values in ms (artifact-free beats only)
    sid    : str         — subject ID for warning messages

    Returns
    -------
    np.ndarray of bool — True for the RRI values to keep (same length as
    rri_ms, so the caller can apply it to the beat times as well)
    """
    keep = (rri_ms >= RRI_MIN_MS) & (rri_ms <= RRI_MAX_MS)

    # Stage 1: range filter
    n_range_removed = int((~keep).sum())
    if n_range_removed > 0:
        print(f"    Range filter: removed {n_range_removed} RRI values "
              f"outside {RRI_MIN_MS:.0f}–{RRI_MAX_MS:.0f} ms")

    # Stage 2: successive difference filter, on the values that survived stage 1
    idx = np.where(keep)[0]
    if len(idx) > 1:
        diffs     = np.abs(np.diff(rri_ms[idx]))
        drop      = idx[1:][diffs > RRI_MAX_DIFF_MS]
        n_removed = len(drop)
        if n_removed > 0:
            pct_removed = n_removed / len(idx)
            keep[drop]  = False
            print(f"    Successive diff filter: removed {n_removed} RRI values "
                  f"({pct_removed*100:.1f}%)")
            if pct_removed > RRI_DIFF_WARN_PCT:
                warnings.warn(
                    f"sub-{sid}: {pct_removed*100:.1f}% of RRIs removed by "
                    f"successive diff filter — HRV may be unreliable. "
                    f"Consider excluding this subject's task HRV."
                )

    return keep


# %% ── HRV computation ────────────────────────────────────────────────────────

def compute_hrv(t_ms: np.ndarray, rri_ms: np.ndarray, sid: str) -> dict:
    """
    Compute task-period RMSSD, HF, LF, and LF/HF ratio.

    Parameters
    ----------
    t_ms   : R-peak time (ms) of each clean beat
    rri_ms : interval from that beat to the next detected beat (ms)

    Beats removed as breaks, artifacts or implausible intervals leave gaps
    in t_ms. Two intervals are "successive" only if the second beat's time
    equals the first beat's time plus its interval; RMSSD is computed over
    those pairs only, and the frequency-domain measures are given the real
    beat times so that a gap is not squeezed out of the time axis.

    Returns
    -------
    dict with keys: HRV_RMSSD_task, HRV_HF_task, HRV_LF_task, HRV_LFHF_task
    """
    result = {
        "HRV_RMSSD_task": np.nan,
        "HRV_HF_task":    np.nan,
        "HRV_LF_task":    np.nan,
        "HRV_LFHF_task":  np.nan,
    }

    if len(rri_ms) < 10:
        warnings.warn(f"sub-{sid}: too few RR intervals for HRV (n={len(rri_ms)})")
        return result

    # RMSSD — over successive intervals only (no gap between the two beats)
    adjacent = np.isclose(t_ms[1:] - t_ms[:-1], rri_ms[:-1], atol=1.0)
    diff_ms  = np.diff(rri_ms)[adjacent]
    if len(diff_ms) < 10:
        warnings.warn(f"sub-{sid}: too few successive RR pairs for RMSSD (n={len(diff_ms)})")
        return result
    result["HRV_RMSSD_task"] = float(np.sqrt(np.mean(diff_ms ** 2)))

    # Frequency-domain HRV via NeuroKit2
    # Warn if series is shorter than 2 minutes — LF/HF unreliable on short segments
    duration_min = rri_ms.sum() / 60000.0
    if duration_min < 2.0:
        warnings.warn(
            f"sub-{sid}: short RRI series ({duration_min:.1f} min) — "
            f"frequency-domain HRV may be unreliable"
        )

    try:
        # Give NeuroKit2 the intervals with their real times (seconds), so
        # that gaps stay gaps instead of being concatenated away.
        hrv_freq = nk.hrv_frequency(
            {"RRI": rri_ms, "RRI_Time": t_ms / 1000.0},
            sampling_rate=cfg.downsampling_freq,
            normalize=False,
            show=False
        )
        lf = float(hrv_freq["HRV_LF"].iloc[0]) if "HRV_LF" in hrv_freq.columns else np.nan
        hf = float(hrv_freq["HRV_HF"].iloc[0]) if "HRV_HF" in hrv_freq.columns else np.nan

        result["HRV_LF_task"]   = lf
        result["HRV_HF_task"]   = hf
        result["HRV_LFHF_task"] = (
            lf / hf if (np.isfinite(lf) and np.isfinite(hf) and hf > 0) else np.nan
        )

    except Exception as e:
        warnings.warn(f"sub-{sid}: NeuroKit2 frequency HRV failed — {e}")

    return result


# %% ── Load resting state HRV ─────────────────────────────────────────────────

def load_rest_hrv() -> pd.DataFrame:
    """
    Load resting state RMSSD from the systole-derived cardiac metrics summary
    (manual R-peak correction; matches Banellis et al., PNAS 2026 Methods).

    Normalises the participant ID from 'sub-NNNN' format to zero-padded
    4-digit integer string to match pipeline sID format (confirmed: the
    file uses 'sub-XXXX', one row per participant).

    Outlier handling depends on USE_PUBLISHED_REST_HRV_CONVENTION:
      - False (Option A): fixed floor/ceiling in ms (10–120 ms).
      - True  (Option B): no trimming here; trim_rest_rmssd_log() is applied
        in main() after the join, so the log + 3 SD rule uses the analysed
        sample's mean and SD, not the whole resting-state file's.

    Returns an empty DataFrame with the expected columns on any failure.
    """
    empty = pd.DataFrame(columns=["sID", "HRV_RMSSD_rest"])

    if not REST_HRV_PATH.exists():
        warnings.warn(
            f"Resting state HRV file not found:\n  {REST_HRV_PATH}\n"
            f"HRV_RMSSD_rest will be NaN in output."
        )
        return empty

    rest = pd.read_csv(REST_HRV_PATH, sep="\t")

    if REST_ID_COL not in rest.columns:
        warnings.warn(
            f"'{REST_ID_COL}' column not found in resting state HRV file. "
            f"Actual columns: {list(rest.columns)} — update REST_ID_COL."
        )
        return empty

    if REST_RMSSD_COL not in rest.columns:
        warnings.warn(
            f"'{REST_RMSSD_COL}' column not found in resting state HRV file. "
            f"Actual columns: {list(rest.columns)} — update REST_RMSSD_COL."
        )
        return empty

    # Harmonise ID: sub-NNNN -> NNNN (zero-padded 4-digit string)
    rest["sID"] = (
        rest[REST_ID_COL]
        .astype(str)
        .str.replace(r"^sub-", "", regex=True)
        .apply(lambda x: f"{int(x):04d}")
    )

    rest_out = rest[["sID", REST_RMSSD_COL]].rename(
        columns={REST_RMSSD_COL: "HRV_RMSSD_rest"}
    ).copy()

    if USE_PUBLISHED_REST_HRV_CONVENTION:
        # Option B — the log + 3 SD trim is NOT applied here: this file holds
        # every resting-state participant (vmp1 + vmp2, n = 537), and the
        # trim must use the mean and SD of the analysed sample only. It is
        # applied in main() after the join (trim_rest_rmssd_log()).
        print(f"  Loaded resting state HRV (systole): {len(rest_out)} subjects "
              f"(log + {HRV_REST_OUTLIER_SD:.0f} SD trim applied after joining)")

    else:
        # Option A — fixed floor/ceiling in ms
        flagged_low = rest_out["HRV_RMSSD_rest"] < HRV_REST_FLOOR_MS
        n_low = int(flagged_low.sum())
        if n_low > 0:
            warnings.warn(
                f"Setting HRV_RMSSD_rest to NaN for {n_low} subject(s) below "
                f"floor ({HRV_REST_FLOOR_MS:.0f} ms):\n"
                + rest_out.loc[flagged_low, ["sID", "HRV_RMSSD_rest"]].to_string(index=False)
            )
            rest_out.loc[flagged_low, "HRV_RMSSD_rest"] = np.nan

        flagged_high = rest_out["HRV_RMSSD_rest"] > HRV_REST_CEILING_MS
        n_high = int(flagged_high.sum())
        if n_high > 0:
            warnings.warn(
                f"Setting HRV_RMSSD_rest to NaN for {n_high} subject(s) above "
                f"ceiling ({HRV_REST_CEILING_MS:.0f} ms):\n"
                + rest_out.loc[flagged_high, ["sID", "HRV_RMSSD_rest"]].to_string(index=False)
            )
            rest_out.loc[flagged_high, "HRV_RMSSD_rest"] = np.nan

        print(f"  Loaded resting state HRV (systole; fixed floor/ceiling): "
              f"{len(rest_out)} subjects")
        print(f"  Valid RMSSD (floor={HRV_REST_FLOOR_MS:.0f}, "
              f"ceiling={HRV_REST_CEILING_MS:.0f} ms): "
              f"{rest_out['HRV_RMSSD_rest'].notna().sum()} subjects")

    return rest_out


def trim_rest_rmssd_log(subj_df: pd.DataFrame) -> pd.DataFrame:
    """
    Option B outlier rule, applied to the analysed sample only: log-transform
    HRV_RMSSD_rest and set values more than HRV_REST_OUTLIER_SD SDs from the
    mean of the log values to NaN. The mean and SD are computed over the
    subjects in subj_df (i.e. after the join), not over the full resting-state
    file. The output column stays on the raw ms scale; the R analysis takes
    the log itself.
    """
    rmssd = subj_df["HRV_RMSSD_rest"]
    log_rmssd = np.log(rmssd.where(rmssd > 0))

    log_mean = log_rmssd.mean()
    log_sd   = log_rmssd.std(ddof=1)
    lower    = log_mean - HRV_REST_OUTLIER_SD * log_sd
    upper    = log_mean + HRV_REST_OUTLIER_SD * log_sd

    flagged   = log_rmssd.notna() & ((log_rmssd < lower) | (log_rmssd > upper))
    n_flagged = int(flagged.sum())
    print(f"  log(RMSSD_rest) trim over the analysed sample (n = {log_rmssd.notna().sum()}): "
          f"keep {np.exp(lower):.1f}–{np.exp(upper):.1f} ms "
          f"(mean ± {HRV_REST_OUTLIER_SD:.0f} SD on the log scale)")
    if n_flagged > 0:
        warnings.warn(
            f"Setting HRV_RMSSD_rest to NaN for {n_flagged} subject(s) "
            f">{HRV_REST_OUTLIER_SD:.0f} SD from the mean of log(RMSSD_rest):\n"
            + subj_df.loc[flagged, ["sID", "HRV_RMSSD_rest"]].to_string(index=False)
        )
        subj_df = subj_df.copy()
        subj_df.loc[flagged, "HRV_RMSSD_rest"] = np.nan
    print(f"  Removed as outliers: {n_flagged}; valid RMSSD_rest: "
          f"{subj_df['HRV_RMSSD_rest'].notna().sum()} subjects")
    return subj_df


# %% ── Per-subject computation ────────────────────────────────────────────────

def compute_subject_metrics(sid: str,
                             physio: pd.DataFrame,
                             trial: pd.DataFrame) -> dict:
    row = {
        "sID":                      sid,
        "confidence_bias":          np.nan,
        "confidence_SD":            np.nan,
        "confidence_bias_stable":   np.nan,
        "confidence_SD_stable":     np.nan,
        "confidence_bias_volatile": np.nan,
        "confidence_SD_volatile":   np.nan,
        "env_adaptation_bias":      np.nan,
        "env_adaptation_SD":        np.nan,
        "HRV_RMSSD_task":           np.nan,
        "HRV_HF_task":              np.nan,
        "HRV_LF_task":              np.nan,
        "HRV_LFHF_task":            np.nan,
        "artifact_rate":            np.nan,
    }
    # Rest HRV columns are intentionally absent here — they are joined
    # after the subject loop via load_rest_hrv() in main().

    # ── Confidence metrics ────────────────────────────────────────────────────
    if len(trial) > 0:
        conf_metrics = compute_confidence_metrics(trial)
        row.update(conf_metrics)

    # ── Artifact rate (task periods only, break periods excluded) ─────────────
    if len(physio) > 0:
        if "break_flag" in physio.columns:
            physio_task = physio[physio["break_flag"] == 0]
        else:
            warnings.warn(
                f"sub-{sid}: break_flag not found — artifact rate computed "
                f"over full recording including breaks"
            )
            physio_task = physio
        row["artifact_rate"] = float(physio_task["artifact_flag"].mean())

    # ── Task HRV ──────────────────────────────────────────────────────────────
    # Remove break periods before HRV computation — rest periods have
    # fundamentally different cardiac dynamics and inflate RMSSD.
    physio_clean = physio.copy()

    if "break_flag" in physio_clean.columns:
        n_break      = (physio_clean["break_flag"] == 1).sum()
        physio_clean = physio_clean[physio_clean["break_flag"] == 0]
        if n_break > 0:
            print(f"    Break masking: removed {n_break} R-peaks in break periods")
    else:
        warnings.warn(
            f"sub-{sid}: break_flag not found in physio_raw — "
            f"skipping break exclusion"
        )

    # Use only artifact-free RRI intervals — do NOT use spline-corrected
    # intervals as correction introduces artificial variance into RMSSD.
    physio_clean_hrv = physio_clean[physio_clean["artifact_flag"] == 0].copy()

    if len(physio_clean_hrv) < 10:
        warnings.warn(
            f"sub-{sid}: too few clean peaks after masking ({len(physio_clean_hrv)})"
        )
        return row

    physio_clean_hrv = physio_clean_hrv.dropna(subset=["RRI_ms"])
    rri_ms = physio_clean_hrv["RRI_ms"].values
    t_ms   = physio_clean_hrv["rpeak_time_ms"].values

    # Two-stage plausibility filter (range + successive difference); the
    # mask is applied to the beat times too, so gaps stay visible
    keep   = clean_rri(rri_ms, sid)
    rri_ms = rri_ms[keep]
    t_ms   = t_ms[keep]

    if len(rri_ms) < 10:
        warnings.warn(f"sub-{sid}: too few plausible RRI after cleaning")
        return row

    hrv = compute_hrv(t_ms, rri_ms, sid)
    row.update(hrv)

    # Physiological ceiling check — RMSSD above RMSSD_CEILING_MS during a
    # cognitive task is almost certainly residual artifact. Set all task HRV
    # to NaN so these subjects don't distort group-level analyses.
    if np.isfinite(row["HRV_RMSSD_task"]) and row["HRV_RMSSD_task"] > RMSSD_CEILING_MS:
        warnings.warn(
            f"sub-{sid}: HRV_RMSSD_task = {row['HRV_RMSSD_task']:.1f} ms exceeds "
            f"ceiling ({RMSSD_CEILING_MS:.0f} ms) — task HRV set to NaN"
        )
        row["HRV_RMSSD_task"] = np.nan
        row["HRV_HF_task"]    = np.nan
        row["HRV_LF_task"]    = np.nan
        row["HRV_LFHF_task"]  = np.nan

    return row


# %% ── Main ───────────────────────────────────────────────────────────────────

def main():
    print(f"MetaCardio subject-level metrics — task: {cfg.TASK}")
    print(f"Output: {cfg.subjectlevel_path}")
    print(f"RRI bounds: {RRI_MIN_MS:.0f}–{RRI_MAX_MS:.0f} ms "
          f"({60000/RRI_MAX_MS:.0f}–{60000/RRI_MIN_MS:.0f} bpm)")
    print(f"RMSSD ceiling (task): {RMSSD_CEILING_MS:.0f} ms")
    if USE_PUBLISHED_REST_HRV_CONVENTION:
        print(f"RMSSD rest outlier rule: log-transform, {HRV_REST_OUTLIER_SD:.0f} SD trim")
    else:
        print(f"RMSSD ceiling (rest): {HRV_REST_CEILING_MS:.0f} ms "
              f"(floor {HRV_REST_FLOOR_MS:.0f} ms)")
    print("-" * 60)

    if not cfg.physio_output_path.exists():
        raise FileNotFoundError(
            f"physio_raw not found: {cfg.physio_output_path}\n"
            f"Run preprocess_physio.py first."
        )
    if not cfg.triallevel_path.exists():
        raise FileNotFoundError(
            f"triallevel not found: {cfg.triallevel_path}\n"
            f"Run preprocess_behaviour.py first."
        )

    physio_all = pd.read_csv(cfg.physio_output_path)
    trial_all  = pd.read_csv(cfg.triallevel_path)

    physio_all["sID"] = physio_all["sID"].apply(lambda x: f"{int(x):04d}")
    trial_all["sID"]  = trial_all["sID"].apply(lambda x: f"{int(x):04d}")

    print(f"Loaded physio_raw : {len(physio_all)} rows, "
          f"{physio_all['sID'].nunique()} subjects")
    print(f"Loaded triallevel : {len(trial_all)} rows, "
          f"{trial_all['sID'].nunique()} subjects")

    physio_sids = set(physio_all["sID"].unique())
    trial_sids  = set(trial_all["sID"].unique())
    sids        = sorted(physio_sids & trial_sids)

    missing_physio = trial_sids  - physio_sids
    missing_trial  = physio_sids - trial_sids
    if missing_physio:
        warnings.warn(f"In triallevel but not physio_raw: {missing_physio}")
    if missing_trial:
        warnings.warn(f"In physio_raw but not triallevel: {missing_trial}")

    print(f"Processing {len(sids)} subjects with both files\n")

    rows   = []
    failed = []

    for sid in sids:
        print(f"  sub-{sid}")
        try:
            physio = physio_all[physio_all["sID"] == sid].copy()
            trial  = trial_all[trial_all["sID"]   == sid].copy()

            row = compute_subject_metrics(sid, physio, trial)

            if row is None:
                warnings.warn(
                    f"sub-{sid}: compute_subject_metrics returned None — skipped"
                )
                failed.append(sid)
                continue

            rows.append(row)

            rmssd_str = (f"{row['HRV_RMSSD_task']:.1f} ms"
                         if np.isfinite(row["HRV_RMSSD_task"]) else "NaN")
            print(
                f"    conf_bias={row['confidence_bias']:.2f}  "
                f"RMSSD_task={rmssd_str}  "
                f"HF_task={row['HRV_HF_task']:.1f}  "
                f"LF_task={row['HRV_LF_task']:.1f}  "
                f"LFHF_task={row['HRV_LFHF_task']:.2f}  "
                f"artifact_rate={row['artifact_rate']:.3f}"
            )

        except Exception as e:
            warnings.warn(f"sub-{sid}: FAILED — {e}")
            failed.append(sid)
            import traceback
            traceback.print_exc()

    if not rows:
        print("\nNo subjects processed successfully.")
        return

    subj_df = pd.DataFrame(rows)

    # ── Join resting state HRV ────────────────────────────────────────────────
    # Loaded and joined after the subject loop so that a missing/broken rest
    # HRV file never aborts per-subject processing.
    print(f"\n{'─'*60}")
    print("Joining resting state HRV...")
    rest_hrv  = load_rest_hrv()
    rest_cols = list(REST_HRV_COLS.values())   # HRV_RMSSD_rest

    if len(rest_hrv) > 0 and "sID" in rest_hrv.columns:
        subj_df = subj_df.drop(columns=rest_cols, errors="ignore")
        subj_df = subj_df.merge(rest_hrv, on="sID", how="left")
        n_matched = subj_df["HRV_RMSSD_rest"].notna().sum()
        print(f"  Resting state HRV joined: {n_matched} / {len(subj_df)} subjects matched")
        if USE_PUBLISHED_REST_HRV_CONVENTION:
            subj_df = trim_rest_rmssd_log(subj_df)
    else:
        warnings.warn(
            "Resting state HRV not joined — load_rest_hrv() returned no valid data.\n"
            f"Check that the file exists at:\n  {REST_HRV_PATH}"
        )
        for col in rest_cols:
            subj_df[col] = np.nan

    # ── Enforce column order ──────────────────────────────────────────────────
    col_order = [
        "sID",
        "confidence_bias",
        "confidence_SD",
        "confidence_bias_stable",
        "confidence_SD_stable",
        "confidence_bias_volatile",
        "confidence_SD_volatile",
        "env_adaptation_bias",
        "env_adaptation_SD",
        "HRV_RMSSD_task",
        "HRV_HF_task",
        "HRV_LF_task",
        "HRV_LFHF_task",
        "HRV_RMSSD_rest",
        "artifact_rate",
    ]
    subj_df = subj_df[[c for c in col_order if c in subj_df.columns]]

    print(f"\n{'─'*60}")
    print(f"Completed: {len(subj_df)} subjects")
    if failed:
        print(f"Failed ({len(failed)}): {failed}")

    print(f"\nGroup means:")
    report_cols = [
        "confidence_bias", "confidence_bias_stable", "confidence_bias_volatile",
        "env_adaptation_bias", "env_adaptation_SD",
        "HRV_RMSSD_task", "HRV_HF_task", "HRV_LF_task", "HRV_LFHF_task",
        "HRV_RMSSD_rest",
        "artifact_rate",
    ]
    for col in report_cols:
        if col in subj_df.columns:
            vals = subj_df[col].dropna()
            print(f"  {col}: {vals.mean():.3f}  (n={len(vals)})")

    subj_df.to_csv(cfg.subjectlevel_path, index=False)
    print(f"\nSaved → {cfg.subjectlevel_path}")


if __name__ == "__main__":
    main()