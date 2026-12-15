"""
Show what the old cubic-spline "correction" did to R-peak timestamps.

Until this fix, preprocess_physio.py rebuilt the peak positions after
artifact detection as

    new_peaks[i + 1] = new_peaks[i] + corrected_RR[i]

i.e. a cumulative sum of RR intervals in which every flagged interval had
been replaced by an interpolated value. Each replacement therefore moved
*every later peak* by (interpolated RR - real RR), and those moved
timestamps went into physio_raw.csv and every HR epoch.

This script re-runs the peak pipeline for a few subjects, applies the old
correction next to the detected peaks, and reports how far the timestamps
were moved. It changes nothing on disk.

Usage (from Preprocessing/):
    python checks/check_rpeak_timestamps.py <subject-id> [<subject-id> ...]
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.interpolate import CubicSpline

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "Scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "Scripts" / "Physio"))
import config as cfg                          # noqa: E402
import ecg_helpers as eh                      # noqa: E402
from preprocess_physio import load_physio     # noqa: E402


def old_correction(peaks, artifact_flags):
    """The removed correct_artifacts_cubic_spline(), verbatim in spirit."""
    peaks     = np.asarray(peaks, dtype=float)
    rr        = np.diff(peaks)
    corrected = rr.copy()
    clean_idx = np.where(~artifact_flags)[0]
    cs        = CubicSpline(clean_idx, rr[clean_idx])
    for i in np.where(artifact_flags)[0]:
        corrected[i] = max(cs(i), 1)
    new_peaks    = np.empty(len(peaks))
    new_peaks[0] = peaks[0]
    for i in range(len(corrected)):
        new_peaks[i + 1] = new_peaks[i] + corrected[i]
    return np.round(new_peaks).astype(int)


def detected_peaks(sid):
    df, meta = load_physio(sid)
    ecg  = df[cfg.TASK_CFG["ecg_col"]].values
    fs   = float(meta.get("SamplingFrequency", cfg.sampling_freq))
    ecg  = eh.apply_filters(ecg, eh.design_filters(cfg))
    ecg_ds, _ = eh.apply_downsampling(ecg, fs, cfg.downsampling_freq,
                                      cfg.downsampling_method)
    fs_ds = cfg.downsampling_freq
    rpeaks, _ = eh.detect_r_peaks(ecg_ds, cfg)
    if cfg.detect_early_peaks:
        rpeaks, _ = eh.merge_early_and_regular_peaks(
            eh.detect_early_peaks(ecg_ds, cfg), rpeaks)
    rpeaks = eh.refine_rpeak_timing(ecg_ds, rpeaks, cfg)
    peaks  = eh.filter_rr_intervals(rpeaks, cfg)["peaks"]
    flags  = eh.detect_artifacts(peaks, fs=fs_ds, method=cfg.a_detection_method,
                                 lv_window=cfg.lv_window,
                                 lv_threshold=cfg.lv_threshold)
    return peaks, flags, fs_ds


def main(sids):
    rows = []
    for sid in sids:
        peaks, flags, fs = detected_peaks(sid)
        moved    = old_correction(peaks, flags)
        shift_ms = (moved - peaks) / fs * 1000
        rows.append({
            "sID":                 sid,
            "n_peaks":             len(peaks),
            "n_flagged":           int(flags.sum()),
            "artifact_rate_%":     round(100 * flags.mean(), 2),
            "max_|shift|_ms":      round(np.abs(shift_ms).max(), 1),
            "shift_at_last_peak_ms": round(shift_ms[-1], 1),
            "%_peaks_moved_>250ms": round(100 * np.mean(np.abs(shift_ms) > 250), 1),
        })
    out = pd.DataFrame(rows)
    print("\nHow far the old correction moved the detected R-peaks:\n")
    print(out.to_string(index=False))
    print("\nWith this fix the shift is 0 for every peak: timestamps are the "
          "detected R-peaks and flagged beats are only excluded downstream.")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit("Usage: python checks/check_rpeak_timestamps.py "
                 "<subject-id> [<subject-id> ...]")
    main(sys.argv[1:])
