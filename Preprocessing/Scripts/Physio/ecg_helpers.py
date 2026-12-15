"""
MetaCardio — ECG Preprocessing Helper Functions

Helper functions for filtering, downsampling, R-peak detection,
artifact correction, and visualisation. Task-agnostic — works for
both CWT and Trivia. Task-specific logic lives in preprocess_physio.py,
photodiode.py, and config.py.

Author: Kelly Hoogervorst
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import signal
from scipy.signal import find_peaks
import neurokit2 as nk
import warnings
from typing import Dict, List, Tuple, Optional


# ============================================================================
# Filter design
# ============================================================================

def notch_sos(notch_freq: float, notch_q: float, fs: float) -> np.ndarray:
    """Return notch filter in SOS form, compatible with old and new SciPy."""
    try:
        b, a = signal.iirnotch(notch_freq, Q=notch_q, fs=fs)
    except TypeError:
        w0 = notch_freq / (fs / 2.0)
        b, a = signal.iirnotch(w0, Q=notch_q)
    return signal.tf2sos(b, a)


def design_filters(config) -> dict:
    """
    Build high-pass, low-pass, and notch filters from config.

    Returns
    -------
    dict with keys: 'fs', 'highpass', 'lowpass', 'notch'
        Each filter entry contains 'sos' and parameter values.
    """
    fs = config.sampling_freq

    sos_hp = signal.butter(
        config.hpass_order, config.hpass_cutoff,
        btype="high", fs=fs, output="sos"
    )
    sos_lp = signal.butter(
        config.lpass_order, config.lpass_cutoff,
        btype="low", fs=fs, output="sos"
    )
    sos_notch = notch_sos(config.notch_freq, config.notch_q, fs)

    return {
        "fs": fs,
        "highpass": {"order": config.hpass_order, "cutoff": config.hpass_cutoff, "sos": sos_hp},
        "lowpass":  {"order": config.lpass_order, "cutoff": config.lpass_cutoff, "sos": sos_lp},
        "notch":    {"freq": config.notch_freq,   "q": config.notch_q,           "sos": sos_notch},
    }


def apply_filters(ecg_signal: np.ndarray, filters: dict) -> np.ndarray:
    """
    Apply high-pass, low-pass, and notch filters sequentially.

    Parameters
    ----------
    ecg_signal : np.ndarray
        Raw ECG signal
    filters : dict
        Output of design_filters()

    Returns
    -------
    np.ndarray
        Filtered ECG signal
    """
    ecg_hp   = signal.sosfiltfilt(filters["highpass"]["sos"], ecg_signal)
    ecg_lp   = signal.sosfiltfilt(filters["lowpass"]["sos"],  ecg_hp)
    ecg_filt = signal.sosfiltfilt(filters["notch"]["sos"],    ecg_lp)
    return ecg_filt


# ============================================================================
# Downsampling
# ============================================================================

def apply_downsampling(
    signal_data: np.ndarray,
    original_fs: float,
    target_fs: float,
    method: str = "poly"
) -> Tuple[np.ndarray, dict]:
    """
    Downsample a signal.

    Parameters
    ----------
    signal_data : np.ndarray
    original_fs : float
    target_fs : float
    method : str
        One of 'poly', 'decimate', 'resample'

    Returns
    -------
    downsampled_signal : np.ndarray
    info : dict
    """
    if target_fs >= original_fs:
        raise ValueError("target_fs must be less than original_fs")

    factor = original_fs / target_fs

    if method == "poly":
        from math import gcd
        up   = int(target_fs)
        down = int(original_fs)
        g    = gcd(up, down)
        downsampled = signal.resample_poly(signal_data, up // g, down // g)

    elif method == "decimate":
        factor_int  = int(round(factor))
        downsampled = signal.decimate(signal_data, factor_int, ftype="iir", zero_phase=True)

    elif method == "resample":
        n_samples   = int(len(signal_data) * target_fs / original_fs)
        downsampled = signal.resample(signal_data, n_samples)

    else:
        raise ValueError(f"Unknown method '{method}'. Choose from ['poly', 'decimate', 'resample']")

    info = {
        "method": method,
        "original_fs": original_fs,
        "new_fs": target_fs,
        "factor": factor,
    }
    return downsampled, info


# ============================================================================
# Photodiode / trial onset detection
# ============================================================================

def detect_photodiode_onsets(
    stim_signal: np.ndarray,
    fs: float,
    threshold_sd: float = 3.0,
    min_interval_s: float = 0.5,
    verbose: bool = True
) -> np.ndarray:
    """
    Detect trial onsets from the photodiode (Stim) channel.

    Uses a threshold crossing approach: onset = first sample where the
    z-scored signal exceeds threshold_sd after being below it.

    Parameters
    ----------
    stim_signal : np.ndarray
        Raw Stim channel from physio TSV (sampled at fs)
    fs : float
        Sampling frequency (Hz)
    threshold_sd : float
        Z-score threshold for onset detection
    min_interval_s : float
        Minimum interval between onsets (seconds) — prevents double-detection
    verbose : bool
        Print summary of detected onsets

    Returns
    -------
    np.ndarray
        Sample indices of detected onsets (at original fs)
    """
    stim = np.asarray(stim_signal, dtype=float)

    z = (stim - np.mean(stim)) / (np.std(stim) + 1e-10)
    above  = z > threshold_sd
    onsets = np.where(np.diff(above.astype(int)) == 1)[0] + 1

    if len(onsets) > 1:
        min_gap = int(min_interval_s * fs)
        keep    = [onsets[0]]
        for o in onsets[1:]:
            if o - keep[-1] >= min_gap:
                keep.append(o)
        onsets = np.array(keep)

    if verbose:
        print(f"  Photodiode: {len(onsets)} onsets detected")
        if len(onsets) > 1:
            intervals_s = np.diff(onsets) / fs
            print(f"  Inter-onset interval — mean: {np.mean(intervals_s):.2f}s, "
                  f"min: {np.min(intervals_s):.2f}s, max: {np.max(intervals_s):.2f}s")
            print(f"  First onset at {onsets[0]/fs:.2f}s, "
                  f"last at {onsets[-1]/fs:.2f}s")

    return onsets


# ============================================================================
# R-peak detection
# ============================================================================

def detect_r_peaks(ecg_signal: np.ndarray, config) -> Tuple[np.ndarray, dict]:
    """
    Detect R-peaks using NeuroKit2's default detector (method="neurokit",
    not Pan-Tompkins). Set explicitly so a change in NeuroKit2's default
    cannot silently change peak positions.

    Parameters
    ----------
    ecg_signal : np.ndarray
        Downsampled ECG signal
    config : module
        Config with new_sampling_freq (= downsampling_freq)

    Returns
    -------
    rpeaks : np.ndarray
        Sample indices of detected R-peaks
    info : dict
        NeuroKit2 info dict
    """
    _, info = nk.ecg_peaks(
        ecg_signal,
        sampling_rate=config.downsampling_freq,
        method="neurokit",
        correct_artifacts=False
    )
    return info["ECG_R_Peaks"], info


def detect_early_peaks(
    ecg_signal: np.ndarray,
    config,
    segment_length: int = 900
) -> np.ndarray:
    early        = ecg_signal[:segment_length]
    baseline_win = max(100, segment_length // 10)
    baseline     = np.mean(early[:baseline_win])
    noise        = np.std(early[:baseline_win])

    peaks, _ = find_peaks(
        early,
        distance=int(0.2 * config.downsampling_freq),
        height=baseline + 4 * noise
    )
    return peaks


def merge_early_and_regular_peaks(
    early_peaks: np.ndarray,
    rpeaks: np.ndarray
) -> Tuple[np.ndarray, int]:
    """
    Merge early-detected peaks with regular peaks, removing duplicates.

    Returns
    -------
    rpeaks_final : np.ndarray
    num_added : int
    """
    if len(early_peaks) == 0:
        return rpeaks, 0

    early_new = early_peaks[~np.isin(early_peaks, rpeaks)]
    if len(early_new) > 0:
        rpeaks    = np.sort(np.concatenate([early_new, rpeaks]))
        num_added = len(early_new)
    else:
        num_added = 0

    return np.unique(rpeaks), num_added


def refine_rpeak_timing(
    ecg_signal: np.ndarray,
    rpeaks: np.ndarray,
    config
) -> np.ndarray:
    """
    Snap each R-peak to the true local maximum within a search window.

    Parameters
    ----------
    ecg_signal : np.ndarray
    rpeaks : np.ndarray
    config : module
        Config with rpeak_window (ms) and downsampling_freq (Hz)

    Returns
    -------
    np.ndarray
        Refined peak indices
    """
    ecg_signal = np.asarray(ecg_signal)
    half_win   = int((config.rpeak_window / 1000.0) * config.downsampling_freq / 2)
    refined    = []

    for peak in rpeaks:
        start     = max(0, peak - half_win)
        end       = min(len(ecg_signal), peak + half_win)
        local_max = np.argmax(ecg_signal[start:end])
        refined.append(start + local_max)

    return np.unique(refined)


def filter_rr_intervals(peaks: np.ndarray, config) -> dict:
    """
    Remove peaks that produce physiologically implausible RR intervals.

    A peak is kept if at least one of its neighbouring RR intervals
    (preceding or following) falls within [min_rr, max_rr].

    Returns
    -------
    dict with keys: 'peaks', 'n_peaks', 'n_rejected', 'sampling_freq'
    """
    fs     = config.downsampling_freq
    min_rr = config.min_rr_interval
    max_rr = config.max_rr_interval
    peaks  = np.asarray(peaks)

    if len(peaks) < 2:
        return {"peaks": peaks, "n_peaks": len(peaks), "n_rejected": 0, "sampling_freq": fs}

    rr       = np.diff(peaks) / fs
    valid_rr = (rr >= min_rr) & (rr <= max_rr)

    valid_peaks       = np.zeros(len(peaks), dtype=bool)
    valid_peaks[0]    = valid_rr[0]
    valid_peaks[-1]   = valid_rr[-1]
    valid_peaks[1:-1] = valid_rr[:-1] | valid_rr[1:]

    clean = peaks[valid_peaks]
    n_rej = len(peaks) - len(clean)

    if n_rej > 0:
        print(f"  RR filter: removed {n_rej} peaks, {len(clean)} remaining")
    else:
        print(f"  RR filter: all {len(clean)} peaks passed")

    return {"peaks": clean, "n_peaks": len(clean), "n_rejected": n_rej, "sampling_freq": fs}


# ============================================================================
# Artifact detection
# ============================================================================

def detect_artifacts(
    peaks: np.ndarray,
    fs: float,
    method: str = "local_variability",
    lv_window: int = 10,
    lv_threshold: float = 0.25
) -> np.ndarray:
    """
    Flag RR intervals as artifacts.

    Parameters
    ----------
    peaks : np.ndarray
        Clean R-peak sample indices
    fs : float
        Sampling frequency (Hz)
    method : str
        'local_variability' — flags RR intervals that deviate more than
        lv_threshold (fraction) from a local moving average
    lv_window : int
        Number of beats for the moving average window
    lv_threshold : float
        Fractional deviation threshold (e.g. 0.25 = 25%)

    Returns
    -------
    np.ndarray of bool
        True = artifact, length = len(peaks) - 1
    """
    rr    = np.diff(peaks) / fs
    n     = len(rr)
    flags = np.zeros(n, dtype=bool)

    if method == "local_variability":
        half_w = lv_window // 2
        for i in range(n):
            lo         = max(0, i - half_w)
            hi         = min(n, i + half_w + 1)
            neighbours = np.concatenate([rr[lo:i], rr[i + 1:hi]])
            if len(neighbours) == 0:
                continue
            local_mean = np.mean(neighbours)
            if local_mean > 0:
                deviation = abs(rr[i] - local_mean) / local_mean
                flags[i]  = deviation > lv_threshold
    else:
        raise ValueError(f"Unknown artifact detection method: '{method}'")

    n_art = int(np.sum(flags))
    pct   = 100 * n_art / n if n > 0 else 0
    print(f"  Artifacts flagged: {n_art}/{n} RR intervals ({pct:.1f}%)")

    return flags


# ============================================================================
# Build output dataframe (MetaCardio_physio_raw.csv)
# ============================================================================

def build_physio_dataframe(
    peaks: np.ndarray,
    artifact_flags: np.ndarray,
    fs: float,
    sid: str,
    offset_seconds: float = 0.0
) -> pd.DataFrame:
    """
    Build one row per R-peak for MetaCardio_physio_raw.csv.

    Columns match R script expectations:
        sID, rpeak_time_ms, RRI_ms, instantaneous_HR, artifact_flag

    Parameters
    ----------
    peaks : np.ndarray
        R-peak sample indices (after artifact correction)
    artifact_flags : np.ndarray of bool
        Artifact flag per RR interval (len = len(peaks) - 1).
    fs : float
        Sampling frequency used for peak detection (downsampling_freq)
    sid : str
        Subject ID string
    offset_seconds : float
        Alignment offset (seconds) to subtract from peak times so that
        rpeak_time_ms is expressed relative to task onset, matching
        behavioural trial timestamps.

    Returns
    -------
    pd.DataFrame — columns in R spec order:
        sID, rpeak_time_ms, RRI_ms, instantaneous_HR, artifact_flag, break_flag
        (break_flag is added by preprocess_physio.py after this function returns)
    """
    peaks = np.asarray(peaks)
    n     = len(peaks)

    # Timestamps in ms, adjusted by alignment offset
    rpeak_time_ms = ((peaks / fs) - offset_seconds) * 1000.0

    # RRI: interval to the *next* peak (NaN for last peak)
    rri_ms      = np.full(n, np.nan)
    rri_ms[:-1] = np.diff(peaks) / fs * 1000.0

    # Instantaneous HR
    instantaneous_HR      = np.full(n, np.nan)
    instantaneous_HR[:-1] = 60000.0 / rri_ms[:-1]

    # Artifact flag: flag[i] refers to interval i → i+1, assigned to peak i
    art_flag = np.zeros(n, dtype=int)
    if len(artifact_flags) == n - 1:
        art_flag[:-1] = artifact_flags.astype(int)
    else:
        warnings.warn(
            f"sub-{sid}: artifact_flags length {len(artifact_flags)} "
            f"does not match n_peaks-1 ({n-1}) — flags set to 0"
        )

    # Column order matches R physio spec:
    #   sID, rpeak_time_ms, RRI_ms, instantaneous_HR, artifact_flag
    # (break_flag appended by preprocess_physio.py)
    return pd.DataFrame({
        "sID":              sid,
        "rpeak_time_ms":    rpeak_time_ms,
        "RRI_ms":           rri_ms,
        "instantaneous_HR": instantaneous_HR,
        "artifact_flag":    art_flag,
    })


# ============================================================================
# HRV summary (for printing / optional subject-level output)
# ============================================================================

def compute_hrv_summary(peaks: np.ndarray, fs: float,
                        artifact_flags: Optional[np.ndarray] = None) -> dict:
    """
    Compute basic time-domain HRV metrics from R-peak indices.

    If artifact_flags (one per RR interval) is given, flagged intervals are
    excluded. Successive differences are only taken between adjacent clean
    intervals.

    Returns a dict suitable for printing or adding to a subject-level file.
    """
    rr_ms = np.diff(peaks) / fs * 1000.0
    if artifact_flags is not None and len(artifact_flags) == len(rr_ms):
        clean   = ~np.asarray(artifact_flags, dtype=bool)
        both    = clean[:-1] & clean[1:]
        diff_ms = np.diff(rr_ms)[both]
        rr_ms   = rr_ms[clean]
    else:
        diff_ms = np.diff(rr_ms)

    if len(rr_ms) < 2 or len(diff_ms) == 0:
        return {}

    return {
        "n_peaks":     len(peaks),
        "mean_RRI_ms": float(np.mean(rr_ms)),
        "SDNN_ms":     float(np.std(rr_ms, ddof=1)),
        "RMSSD_ms":    float(np.sqrt(np.mean(diff_ms ** 2))),
        "pNN50":       float(np.mean(np.abs(diff_ms) > 50) * 100),
        "mean_HR_bpm": float(np.mean(60000.0 / rr_ms)),
    }


# ============================================================================
# Visualisation
# ============================================================================

_ROSE     = "#CD6574"
_DARK_RED = "#8b0000"
_NAVY     = "#1f3b4d"


def plot_raw(ecg_signal: np.ndarray, fs: float, sid: str,
             short_seconds: float = 60) -> plt.Figure:
    """Plot full recording and a short window of raw ECG."""
    t = np.arange(len(ecg_signal)) / fs

    fig, axes = plt.subplots(2, 1, figsize=(14, 8))
    fig.suptitle(f"sub-{sid} — Raw ECG", fontsize=13)

    axes[0].plot(t / 60, ecg_signal, color=_ROSE, lw=0.8)
    axes[0].set(title="Full recording", xlabel="Time (min)", ylabel="ECG (mV)")
    axes[0].grid(alpha=0.3)

    mask = t <= short_seconds
    axes[1].plot(t[mask], ecg_signal[mask], color=_DARK_RED, lw=0.8)
    axes[1].set(title=f"First {short_seconds}s", xlabel="Time (s)", ylabel="ECG (mV)")
    axes[1].grid(alpha=0.3)

    plt.tight_layout()
    return fig


def plot_raw_vs_filtered(ecg_signal: np.ndarray, ecg_filtered: np.ndarray,
                         fs: float, sid: str,
                         max_seconds: float = 60) -> plt.Figure:
    """Plot raw and filtered ECG side by side."""
    t    = np.arange(len(ecg_signal)) / fs
    mask = t <= max_seconds

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 6))
    fig.suptitle(f"sub-{sid} — Raw vs Filtered", fontsize=13)

    ax1.plot(t[mask], ecg_signal[mask],   color=_ROSE,     lw=0.8, label="Raw")
    ax2.plot(t[mask], ecg_filtered[mask], color=_DARK_RED, lw=0.8, label="Filtered")

    for ax, title in zip([ax1, ax2], ["Raw ECG", "Filtered ECG"]):
        ax.set(title=title, xlabel="Time (s)", ylabel="ECG (mV)")
        ax.grid(alpha=0.3)

    plt.tight_layout()
    return fig


def plot_filtered_vs_downsampled(ecg_filtered: np.ndarray, ecg_downsampled: np.ndarray,
                                  original_fs: float, target_fs: float, sid: str,
                                  max_seconds: float = 60) -> plt.Figure:
    """Plot filtered and downsampled ECG."""
    t_filt = np.arange(len(ecg_filtered))    / original_fs
    t_down = np.arange(len(ecg_downsampled)) / target_fs

    mask_f = t_filt <= max_seconds
    mask_d = t_down <= max_seconds

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 6))
    fig.suptitle(f"sub-{sid} — Filtered vs Downsampled", fontsize=13)

    ax1.plot(t_filt[mask_f], ecg_filtered[mask_f],    color=_DARK_RED, lw=0.8)
    ax2.plot(t_down[mask_d], ecg_downsampled[mask_d], color=_NAVY,     lw=0.8)

    for ax, title in zip([ax1, ax2],
                         ["Filtered ECG",
                          f"Downsampled ECG ({target_fs:.0f} Hz)"]):
        ax.set(title=title, xlabel="Time (s)", ylabel="ECG (mV)")
        ax.grid(alpha=0.3)

    plt.tight_layout()
    return fig


def plot_rpeaks(ecg_signal: np.ndarray, peaks: np.ndarray,
                fs: float, sid: str, duration: float = 60) -> plt.Figure:
    """Plot ECG with detected R-peaks marked."""
    n     = min(int(duration * fs), len(ecg_signal))
    t     = np.arange(n) / fs
    p_vis = peaks[peaks < n]

    fig, ax = plt.subplots(figsize=(14, 4))
    ax.plot(t, ecg_signal[:n], color=_ROSE, lw=1.2, label="ECG")
    ax.scatter(p_vis / fs, ecg_signal[p_vis],
               color=_DARK_RED, edgecolor="white", s=60,
               label=f"R-peaks (n={len(p_vis)})", zorder=5)
    ax.set(title=f"sub-{sid} — R-peaks (first {duration}s)",
           xlabel="Time (s)", ylabel="Amplitude")
    ax.legend()
    ax.grid(alpha=0.3)
    plt.tight_layout()
    return fig


def plot_rr_intervals(peaks: np.ndarray, fs: float, sid: str) -> plt.Figure:
    """Plot RR intervals and instantaneous HR over time."""
    rr_ms = np.diff(peaks) / fs * 1000.0
    hr    = 60000.0 / rr_ms

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 7))
    fig.suptitle(f"sub-{sid} — RR Intervals & HR", fontsize=13)

    ax1.plot(rr_ms, color=_ROSE, lw=1.2)
    ax1.axhline(np.mean(rr_ms), color=_DARK_RED, ls="--",
                label=f"Mean: {np.mean(rr_ms):.1f} ms")
    ax1.set(title="RR Intervals", ylabel="RR (ms)")
    ax1.legend(); ax1.grid(alpha=0.3)

    ax2.plot(hr, color=_DARK_RED, lw=1.2)
    ax2.axhline(np.mean(hr), color=_ROSE, ls="--",
                label=f"Mean: {np.mean(hr):.1f} bpm")
    ax2.set(title="Instantaneous HR", xlabel="Beat number", ylabel="HR (bpm)")
    ax2.legend(); ax2.grid(alpha=0.3)

    plt.tight_layout()
    return fig


def plot_photodiode(stim_signal: np.ndarray, onsets: np.ndarray,
                    fs: float, sid: str) -> plt.Figure:
    """Plot photodiode signal with detected onsets marked."""
    t = np.arange(len(stim_signal)) / fs

    fig, ax = plt.subplots(figsize=(14, 3))
    ax.plot(t, stim_signal, color=_NAVY, lw=0.8, label="Stim channel")
    for o in onsets:
        ax.axvline(o / fs, color=_DARK_RED, alpha=0.6, lw=0.8)
    ax.axvline(onsets[0] / fs, color=_DARK_RED, alpha=0.6, lw=0.8,
               label=f"Onsets (n={len(onsets)})")
    ax.set(title=f"sub-{sid} — Photodiode onsets",
           xlabel="Time (s)", ylabel="Amplitude")
    ax.legend()
    ax.grid(alpha=0.3)
    plt.tight_layout()
    return fig