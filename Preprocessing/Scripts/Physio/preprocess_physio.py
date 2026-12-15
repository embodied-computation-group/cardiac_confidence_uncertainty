###############################################################################
# MetaCardio — Physio (ECG) Preprocessing
# Task: CWT
#
# Author: Kelly Hoogervorst
# Date:   14-04-2026
#
# Output: Data/Processed/MetaCardio_cwt_physio_raw.csv
#           One row per R-peak per subject:
#           sID, rpeak_time_ms, RRI_ms, HR_inst, artifact_flag, break_flag
#
#         Data/Processed/MetaCardio_cwt_triggers.csv
#           One row per trial per subject:
#           sID, trial_id, cue_sample, cue_time_ms,
#                          face_sample, face_time_ms,
#                          decision_sample, decision_time_ms
###############################################################################

import json
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config as cfg
import ecg_helpers as eh
import photodiode as pd_module
import signal_quality as sq_module


# %% ── I/O ────────────────────────────────────────────────────────────────────

def load_physio(sid: str):
    """
    Load physio TSV and JSON sidecar for one subject.

    Returns
    -------
    df   : pd.DataFrame  — columns include ECG_conv and Stim
    meta : dict          — JSON sidecar (contains SamplingFrequency)
    """
    tsv_path  = cfg.physio_path(sid)
    json_path = cfg.physio_json_path(sid)

    with open(json_path) as f:
        meta = json.load(f)

    df = pd.read_csv(tsv_path, sep="\t", compression="gzip")

    # Handle files without a header row
    if "Unnamed" in str(df.columns[0]) or df.columns[0] == "0":
        df = pd.read_csv(tsv_path, sep="\t", header=None, compression="gzip")
        if "Columns" in meta:
            df.columns = meta["Columns"]

    return df, meta


# %% ── Break detection ────────────────────────────────────────────────────────

def detect_breaks(behavior: pd.DataFrame) -> list[tuple[float, float]]:
    """
    Detect rest breaks between trials from behavioural timestamps.

    A break is any gap between RatingEnd of trial i and CueOn of trial i+1
    that exceeds cfg.BREAK_THRESHOLD_S.

    Returns
    -------
    list of (start_s, end_s) tuples in behavioural time (seconds)
    """
    breaks = []
    for i in range(len(behavior) - 1):
        gap_start = behavior["RatingEnd"].iloc[i]
        gap_end   = behavior["CueOn"].iloc[i + 1]
        if gap_end - gap_start > cfg.BREAK_THRESHOLD_S:
            breaks.append((gap_start, gap_end))
            print(f"  Break detected: {gap_start:.1f}s – {gap_end:.1f}s "
                  f"({gap_end - gap_start:.1f}s)")
    return breaks


def flag_break_peaks(peaks: np.ndarray, breaks: list, fs: float,
                     offset_s: float) -> np.ndarray:
    """
    Flag R-peaks that fall within break periods.

    Break timestamps are in behavioural time; we add the alignment offset
    to convert them into physio-signal time before comparing to peak times.

    Parameters
    ----------
    peaks    : R-peak sample indices (in downsampled signal)
    breaks   : list of (start_s, end_s) in behavioural time
    fs       : downsampled sampling frequency (Hz)
    offset_s : alignment offset (physio time = beh time + offset_s)

    Returns
    -------
    np.ndarray of int (0 = task, 1 = break)
    """
    peak_times = peaks / fs   # in physio-signal time
    flags      = np.zeros(len(peaks), dtype=int)

    for beh_start, beh_end in breaks:
        phys_start = beh_start + offset_s
        phys_end   = beh_end   + offset_s
        flags     |= ((peak_times >= phys_start) & (peak_times <= phys_end)).astype(int)

    return flags


# %% ── Trigger index saving ───────────────────────────────────────────────────

def build_trigger_dataframe(trigger_indices: dict, behavior: pd.DataFrame,
                             fs: float, offset_s: float, sid: str) -> pd.DataFrame:
    """
    Build per-trial trigger timing dataframe for one subject.

    Converts sample indices to ms timestamps relative to task onset
    (same reference frame as rpeak_time_ms in the physio output).

    Parameters
    ----------
    trigger_indices : dict with keys 'cue', 'face', 'decision'
                      (sample index arrays from alignment)
    behavior        : behavioural dataframe (for trial_id)
    fs              : sampling frequency of physio signal (Hz)
    offset_s        : alignment offset in seconds
    sid             : subject ID string

    Returns
    -------
    pd.DataFrame — one row per trial
    """
    cue_samps      = trigger_indices.get("cue",      np.array([]))
    face_samps     = trigger_indices.get("face",     np.array([]))
    decision_samps = trigger_indices.get("decision", np.array([]))

    n_trials = len(behavior)

    def samps_to_ms(samps, n):
        """Convert sample indices to task-relative ms, NaN-pad to length n."""
        times_ms = np.full(n, np.nan)
        valid    = min(len(samps), n)
        times_ms[:valid] = ((samps[:valid] / fs) - offset_s) * 1000.0
        return times_ms

    def samps_to_arr(samps, n):
        """Return sample array NaN-padded to length n."""
        arr = np.full(n, np.nan)
        valid = min(len(samps), n)
        arr[:valid] = samps[:valid]
        return arr

    # There is one decision trigger per trial WITH a response (see
    # extract_cwt_event_indices), so the decision samples must be placed at
    # those trials, not filled in from trial 0 as the cue/face samples are.
    # Filling from trial 0 shifted every decision time after the first
    # no-response trial by one trial.
    has_decision = behavior["Decision"].isin([0, 1]).values
    dec_pos      = np.where(has_decision)[0][:len(decision_samps)]
    dec_samps    = decision_samps[:len(dec_pos)]
    decision_arr = np.full(n_trials, np.nan)
    decision_ms  = np.full(n_trials, np.nan)
    decision_arr[dec_pos] = dec_samps
    decision_ms[dec_pos]  = ((dec_samps / fs) - offset_s) * 1000.0

    return pd.DataFrame({
        "sID":              sid,
        "trial_id":         behavior["TrialNumber"].values[:n_trials],
        "cue_sample":       samps_to_arr(cue_samps,      n_trials),
        "cue_time_ms":      samps_to_ms(cue_samps,       n_trials),
        "face_sample":      samps_to_arr(face_samps,     n_trials),
        "face_time_ms":     samps_to_ms(face_samps,      n_trials),
        "decision_sample":  decision_arr,
        "decision_time_ms": decision_ms,
    })


# %% ── Signal trimming ────────────────────────────────────────────────────────

def trim_peaks_to_task(peaks: np.ndarray, artifact_flags: np.ndarray,
                       alignment: dict, behavior: pd.DataFrame,
                       fs: float) -> tuple[np.ndarray, np.ndarray]:
    """
    Remove R-peaks outside the task window.

    Task window: first CueOn - TRIM_PRE_FIRST_ONSET_S → last CueOn + TRIM_POST_LAST_ONSET_S.
    Skipped silently if alignment failed (peaks returned unchanged).

    Parameters
    ----------
    peaks          : R-peak sample indices (downsampled signal)
    artifact_flags : bool array, length = len(peaks) - 1
    alignment      : result dict from calculate_cwt_alignment()
    behavior       : behavioural dataframe
    fs             : downsampled sampling frequency (Hz)

    Returns
    -------
    peaks_trimmed, flags_trimmed
    """
    if not alignment["passed"]:
        return peaks, artifact_flags

    offset_s = alignment.get("offset_seconds", 0.0)
    if np.isnan(offset_s):
        offset_s = 0.0

    first_onset = behavior["CueOn"].iloc[0]
    last_onset  = behavior["CueOn"].iloc[-1]

    task_start_samp = max(0, int((first_onset + offset_s - cfg.TRIM_PRE_FIRST_ONSET_S) * fs))
    task_end_samp   = int((last_onset  + offset_s + cfg.TRIM_POST_LAST_ONSET_S) * fs)

    mask          = (peaks >= task_start_samp) & (peaks <= task_end_samp)
    trimmed_peaks = peaks[mask]

    n_removed = len(peaks) - len(trimmed_peaks)
    if n_removed > 0:
        print(f"  Trimmed {n_removed} peaks outside task window")

    # Re-derive artifact flags for the trimmed peak set.
    # flag[i] describes the interval between peak[i] and peak[i+1].
    # After masking, we keep only flags where both endpoints survived
    # and were originally adjacent.
    original_indices = np.where(mask)[0]
    if len(original_indices) > 1:
        kept_pairs    = np.where(np.diff(original_indices) == 1)[0]
        flags_trimmed = artifact_flags[original_indices[kept_pairs]]
    else:
        flags_trimmed = np.array([], dtype=bool)

    return trimmed_peaks, flags_trimmed


# %% ── Main ───────────────────────────────────────────────────────────────────

def main():
    print("MetaCardio CWT physio preprocessing")
    print(f"BIDS root : {cfg.BIDS_ROOT}")
    print(f"Output    : {cfg.physio_output_path}")
    print(f"Triggers  : {cfg.triggers_path}")
    print(f"Subjects  : {len(cfg.sIDs)} with physio + beh")
    print("-" * 60)

    fig_dir = cfg.figures_dir / "preproc"
    fig_dir.mkdir(parents=True, exist_ok=True)

    all_physio      = []
    all_triggers    = []
    quality_results = []

    # alignment_log entries: (sid, match_quality, correlation, mean_timing_error)
    # Used for QC reporting and manual check flagging at the end of the run.
    alignment_log   = []

    exclusions = {
        "physio_load_error":   [],
        "short_recording":     [],
        "alignment_failed":    [],
        "poor_signal_quality": [],
    }

    for sid in cfg.sIDs:
        print(f"\n── sub-{sid} ──────────────────────────────")

        try:
            # ── 1. Load ───────────────────────────────────────────────────────
            df, meta = load_physio(sid)
            ecg_raw  = df[cfg.TASK_CFG["ecg_col"]].values
            stim_raw = df["Stim"].values
            fs       = float(meta.get("SamplingFrequency", cfg.sampling_freq))
            behavior = pd.read_csv(cfg.beh_path(sid), sep="\t")

            duration_s = len(ecg_raw) / fs
            print(f"  Loaded {len(ecg_raw)} samples at {fs:.0f} Hz "
                  f"({duration_s/60:.1f} min), {len(behavior)} trials")

            # ── 2. Recording length check ─────────────────────────────────────
            if duration_s < cfg.MIN_RECORDING_S:
                msg = (f"sub-{sid}: recording too short "
                       f"({duration_s/60:.1f} min < "
                       f"{cfg.MIN_RECORDING_S/60:.0f} min) — excluded")
                warnings.warn(msg)
                print(f"  ✗ {msg}")
                exclusions["short_recording"].append(sid)
                continue

            # ── 3. Plot raw ECG ───────────────────────────────────────────────
            if cfg.plot_raw_data:
                fig = eh.plot_raw(ecg_raw, fs, sid)
                fig.savefig(fig_dir / f"sub-{sid}_raw.png",
                            dpi=cfg.dpi, bbox_inches="tight")
                plt.close(fig)

            # ── 4. Alignment ──────────────────────────────────────────────────
            print("  Alignment: trying CWT pattern match ...")
            alignment = pd_module.calculate_cwt_alignment(
                stim_raw, behavior,
                sample_rate=int(fs),
                n_pattern_trials=cfg.N_PATTERN_TRIALS,
                peak_height=cfg.PD_PEAK_HEIGHT,
                min_distance=cfg.PD_MIN_DISTANCE,
            )

            if not alignment["passed"]:
                msg = f"sub-{sid}: alignment failed — {alignment['message']}"
                warnings.warn(msg)
                print(f"  ✗ {msg}")
                exclusions["alignment_failed"].append(sid)
                continue

            match_quality = alignment.get('pattern_match_quality', 1.0)
            print(f"  ✓ Alignment: offset={alignment['offset_seconds']:.2f}s, "
                  f"correlation={alignment['correlation']:.3f}, "
                  f"usable trials={alignment['usable_trials']}, "
                  f"pattern match={match_quality:.0%}")
            if match_quality < 1.0:
                print(f"  ⚠ Partial pattern match ({match_quality:.0%}) — "
                      f"verify alignment manually for sub-{sid}")

            offset_s = alignment["offset_seconds"]
            if np.isnan(offset_s):
                offset_s = 0.0

            # Store match quality, ITI correlation, and mean timing error for
            # end-of-run QC summary and manual check flagging.
            alignment_log.append((
                sid,
                alignment.get("pattern_match_quality", 1.0),
                alignment.get("correlation",            np.nan),
                alignment.get("mean_timing_error",      np.nan),
            ))

            # ── 5. Filter ─────────────────────────────────────────────────────
            print("  Filtering ...")
            filters      = eh.design_filters(cfg)
            ecg_filtered = eh.apply_filters(ecg_raw, filters)

            if cfg.plot_filtered_data:
                fig = eh.plot_raw_vs_filtered(ecg_raw, ecg_filtered, fs, sid)
                fig.savefig(fig_dir / f"sub-{sid}_filtered.png",
                            dpi=cfg.dpi, bbox_inches="tight")
                plt.close(fig)

            # ── 6. Downsample ─────────────────────────────────────────────────
            print(f"  Downsampling to {cfg.downsampling_freq} Hz ...")
            ecg_ds, _ = eh.apply_downsampling(
                ecg_filtered, fs, cfg.downsampling_freq, cfg.downsampling_method
            )
            fs_ds = cfg.downsampling_freq

            if cfg.plot_downsampled_data:
                fig = eh.plot_filtered_vs_downsampled(
                    ecg_filtered, ecg_ds, fs, fs_ds, sid
                )
                fig.savefig(fig_dir / f"sub-{sid}_downsampled.png",
                            dpi=cfg.dpi, bbox_inches="tight")
                plt.close(fig)

            # ── 7. R-peak detection ───────────────────────────────────────────
            print("  Detecting R-peaks ...")
            rpeaks, _ = eh.detect_r_peaks(ecg_ds, cfg)

            if cfg.detect_early_peaks:
                early_peaks     = eh.detect_early_peaks(ecg_ds, cfg)
                rpeaks, n_added = eh.merge_early_and_regular_peaks(early_peaks, rpeaks)
                if n_added > 0:
                    print(f"  Added {n_added} early peaks")

            rpeaks       = eh.refine_rpeak_timing(ecg_ds, rpeaks, cfg)
            clean_result = eh.filter_rr_intervals(rpeaks, cfg)
            clean_peaks  = clean_result["peaks"]
            print(f"  R-peaks after filtering: {len(clean_peaks)}")

            if cfg.plot_rpeaks:
                fig = eh.plot_rpeaks(ecg_ds, clean_peaks, fs_ds, sid)
                fig.savefig(fig_dir / f"sub-{sid}_rpeaks.png",
                            dpi=cfg.dpi, bbox_inches="tight")
                plt.close(fig)

            if cfg.plot_recordingstats:
                fig = eh.plot_rr_intervals(clean_peaks, fs_ds, sid)
                fig.savefig(fig_dir / f"sub-{sid}_rr_intervals.png",
                            dpi=cfg.dpi, bbox_inches="tight")
                plt.close(fig)

            # ── 8. Signal quality ─────────────────────────────────────────────
            # Assessed after peak detection so all seven checks use real peaks.
            # All three arguments use the downsampled signal and fs_ds so that
            # peak indices, signal arrays, and sampling rate are all consistent.
            print("  Assessing signal quality ...")
            quality = sq_module.assess_signal_quality(
                ecg_raw=ecg_ds,
                ecg_clean=ecg_ds,
                rpeaks=clean_peaks,
                sampling_rate=int(fs_ds),
            )
            sq_module.print_quality_summary(quality, sid)
            quality_results.append({"sid": sid, "signal_quality": quality})

            if quality["overall_quality"] in ("poor", "unusable"):
                msg = (f"sub-{sid}: signal quality '{quality['overall_quality']}' "
                       f"(score={quality['quality_score']:.2f}) — excluded")
                warnings.warn(msg)
                print(f"  ✗ {msg}")
                exclusions["poor_signal_quality"].append(sid)
                continue
            elif quality["overall_quality"] == "acceptable":
                print(f"  ⚠ sub-{sid}: acceptable quality — kept with caution")

            # ── 9. Artifact detection ─────────────────────────────────────────
            # Peaks are NOT corrected/reconstructed here. Rebuilding peak
            # positions as a cumulative sum of corrected RR intervals shifted
            # every later peak whenever an interval was replaced, drifting
            # R-peak times by up to tens of seconds away from the behavioural
            # events. Detected peaks are passed through unchanged; flagged
            # intervals are excluded downstream (HR spline in build_glmdata.py,
            # HRV computation).
            print("  Detecting artifacts ...")
            artifact_flags = eh.detect_artifacts(
                clean_peaks, fs=fs_ds,
                method=cfg.a_detection_method,
                lv_window=cfg.lv_window,
                lv_threshold=cfg.lv_threshold,
            )

            art_rate = np.mean(artifact_flags) * 100
            if art_rate > cfg.max_artifact:
                warnings.warn(
                    f"sub-{sid}: artifact rate {art_rate:.1f}% exceeds "
                    f"threshold ({cfg.max_artifact}%) — flagged but kept"
                )

            # ── 10. Trim to task window ───────────────────────────────────────
            print("  Trimming to task window ...")
            task_peaks, artifact_flags = trim_peaks_to_task(
                clean_peaks, artifact_flags, alignment, behavior, fs_ds
            )

            # ── 11. Break detection ───────────────────────────────────────────
            breaks     = detect_breaks(behavior)
            break_flag = flag_break_peaks(task_peaks, breaks, fs_ds, offset_s)
            n_break    = int(np.sum(break_flag))
            if n_break > 0:
                print(f"  {n_break} R-peaks flagged as break periods")

            # ── 12. HRV summary (diagnostic print only — not saved to CSV) ───
            hrv = eh.compute_hrv_summary(task_peaks, fs_ds, artifact_flags)
            print(f"  HRV — mean RRI: {hrv.get('mean_RRI_ms', 0):.1f} ms  "
                  f"HR: {hrv.get('mean_HR_bpm', 0):.1f} bpm  "
                  f"RMSSD: {hrv.get('RMSSD_ms', 0):.1f} ms  "
                  f"artifacts: {art_rate:.1f}%")

            # ── 13. Build physio output ───────────────────────────────────────
            subj_df = eh.build_physio_dataframe(
                task_peaks, artifact_flags, fs_ds, sid,
                offset_seconds=offset_s,
            )
            subj_df["break_flag"]      = break_flag
            subj_df["quality_score"]   = quality["quality_score"]
            subj_df["quality_overall"] = quality["overall_quality"]
            all_physio.append(subj_df)

            # ── 14. Build trigger output ──────────────────────────────────────
            trig_df = build_trigger_dataframe(
                alignment["trigger_indices"], behavior, fs, offset_s, sid
            )
            all_triggers.append(trig_df)

            print(f"  ✓ Done — {len(subj_df)} peaks, {len(trig_df)} trials saved")

        except Exception as e:
            warnings.warn(f"sub-{sid}: FAILED — {e}")
            exclusions["physio_load_error"].append(sid)
            import traceback; traceback.print_exc()

    # ── Combine and save ──────────────────────────────────────────────────────
    print(f"\n{'─'*60}")

    if not all_physio:
        print("No subjects processed successfully.")
        _print_exclusion_summary(exclusions, alignment_log)
        cfg.save_exclusions(exclusions)
        return

    physio_df = pd.concat(all_physio, ignore_index=True)
    physio_df.to_csv(cfg.physio_output_path, index=False)
    print(f"Saved → {cfg.physio_output_path}")

    trigger_df = pd.concat(all_triggers, ignore_index=True)
    trigger_df.to_csv(cfg.triggers_path, index=False)
    print(f"Saved → {cfg.triggers_path}")

    n_sub   = physio_df["sID"].nunique()
    n_peaks = len(physio_df)
    art_pct = physio_df["artifact_flag"].mean() * 100
    brk_pct = physio_df["break_flag"].mean() * 100
    print(f"\nCombined: {n_sub} subjects, {n_peaks} R-peaks")
    print(f"  Overall artifact rate : {art_pct:.1f}%")
    print(f"  Break-flagged peaks   : {brk_pct:.1f}%")

    if quality_results:
        sq_module.summarise_dataset_quality(quality_results)

    _print_exclusion_summary(exclusions, alignment_log)
    cfg.save_exclusions(exclusions)


# %% ── Exclusion reporting ────────────────────────────────────────────────────

def _print_exclusion_summary(exclusions: dict, alignment_log: list) -> None:
    print(f"\n{'═'*60}")
    print("PHYSIO EXCLUSION SUMMARY")
    print(f"{'═'*60}")

    labels = {
        "physio_load_error":   "Load / processing error",
        "short_recording":     f"Recording < {cfg.MIN_RECORDING_S/60:.0f} min",
        "alignment_failed":    "CWT alignment failed",
        "poor_signal_quality": "Poor / unusable signal quality",
    }

    for key, label in labels.items():
        sids = exclusions.get(key, [])
        print(f"  {label} ({len(sids)}): {', '.join(str(s) for s in sids) or 'none'}")

    print(f"  {'─'*56}")
    print(f"  Total excluded this run: {sum(len(v) for v in exclusions.values())}")

    # ── Alignment quality distribution ────────────────────────────────────────
    if alignment_log:
        print(f"\n  Alignment quality (n={len(alignment_log)} subjects):")
        bins = [(0.9, 1.01, "90–100%"), (0.8, 0.9, "80–90%"),
                (0.7, 0.8, "70–80%"),   (0.0, 0.7, "< 70%")]
        for lo, hi, label in bins:
            sids_in_bin = [s for s, q, *_ in alignment_log if lo <= q < hi]
            if sids_in_bin:
                print(f"    {label} ({len(sids_in_bin)}): "
                      f"{', '.join(str(s) for s in sids_in_bin)}")
        exact = [s for s, q, *_ in alignment_log if q >= 1.0]
        if exact:
            print(f"    Exact match     ({len(exact)}): "
                  f"{', '.join(str(s) for s in exact)}")

    # ── Manual check warnings ─────────────────────────────────────────────────
    # Subjects that passed alignment but have suspicious timing metrics.
    # Thresholds: ITI correlation < 0.98 or mean timing error > 0.10s.
    # Review the Stim channel plot for these subjects before trusting their
    # trial-locked HR epochs.
    CORR_WARN         = 0.98
    TIMING_ERROR_WARN = 0.10   # seconds

    flagged = []
    for sid, match_q, corr, timing_err in alignment_log:
        reasons = []
        if not np.isnan(corr) and corr < CORR_WARN:
            reasons.append(f"correlation={corr:.3f} < {CORR_WARN}")
        if not np.isnan(timing_err) and timing_err > TIMING_ERROR_WARN:
            reasons.append(f"timing error={timing_err:.3f}s > {TIMING_ERROR_WARN}s")
        if reasons:
            flagged.append((sid, reasons))

    if flagged:
        print(f"\n  {'─'*56}")
        print(f"  ⚠  MANUAL CHECK RECOMMENDED ({len(flagged)} subject(s))")
        print(f"     Review: Figures/preproc/sub-{{sid}}_raw.png")
        print(f"  {'─'*56}")
        for sid, reasons in flagged:
            print(f"    sub-{sid}: {' | '.join(reasons)}")
    else:
        print(f"\n  ✓ All aligned subjects passed timing QC "
              f"(corr ≥ {CORR_WARN}, error ≤ {TIMING_ERROR_WARN}s)")

    print(f"{'═'*60}")


if __name__ == "__main__":
    main()