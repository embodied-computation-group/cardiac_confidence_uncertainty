"""
MetaCardio — Signal Quality Assessment
Scripts/Physio/signal_quality.py

Provides absolute quality metrics for ECG signals, independent of
within-recording relative measures. Catches recordings that are
fundamentally unusable (noise, flatline, no detectable heartbeat).

Note on known limitations (see comments inline):
- Quality score is a weighted average of binary pass/fail checks — small
  differences near a threshold cause discrete score jumps. Use as a guide,
  not an absolute cutoff.
- QRS amplitude CV is a relative consistency check, not an absolute amplitude
  check. A consistently low-amplitude signal can still pass.

Author: Kelly Hoogervorst 
"""

import numpy as np
from scipy import signal as scipy_signal
from typing import Dict, Optional, Tuple, List
import warnings
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config as cfg


# =============================================================================
# Main entry point
# =============================================================================

def assess_signal_quality(
    ecg_raw: np.ndarray,
    ecg_clean: np.ndarray,
    rpeaks: np.ndarray,
    sampling_rate: int,
) -> Dict:
    """
    Comprehensive absolute signal quality assessment.

    Parameters
    ----------
    ecg_raw : np.ndarray
        Raw ECG signal (before filtering)
    ecg_clean : np.ndarray
        Cleaned ECG signal (after filtering)
    rpeaks : np.ndarray
        Detected R-peak indices
    sampling_rate : int
        Sampling rate in Hz

    Returns
    -------
    dict with keys:
        overall_quality : str  — 'good', 'acceptable', 'poor', 'unusable'
        quality_score   : float — 0–1
        checks          : dict  — individual check results
        flags           : dict  — text descriptions of issues found
        recommendation  : str
    """
    flags  = {}
    checks = {}

    # 1. Flatline
    checks['flatline'] = check_flatline(ecg_raw, sampling_rate)
    if not checks['flatline']['passed']:
        flags['flatline'] = (f"Excessive flatline: "
                             f"{checks['flatline']['percent_flat']:.1f}%")

    # 2. Clipping
    checks['clipping'] = check_clipping(ecg_raw)
    if not checks['clipping']['passed']:
        flags['clipping'] = (f"Signal clipping: "
                             f"{checks['clipping']['percent_clipped']:.1f}%")

    # 3. SNR
    checks['snr'] = estimate_snr(ecg_clean, rpeaks, sampling_rate)
    if not checks['snr']['passed']:
        flags['snr'] = f"Low SNR: {checks['snr']['snr_db']:.1f} dB"

    # 4. Peak detection
    checks['peak_detection'] = assess_peak_detection(ecg_clean, rpeaks, sampling_rate)
    if not checks['peak_detection']['passed']:
        flags['peak_detection'] = (f"Poor peak detection: "
                                   f"{checks['peak_detection']['detection_rate']:.1%}")

    # 5. Heart rate plausibility
    checks['heart_rate'] = check_heart_rate_plausibility(rpeaks, sampling_rate)
    if not checks['heart_rate']['passed']:
        flags['heart_rate'] = (f"Implausible HR: "
                               f"{checks['heart_rate']['mean_hr']:.0f} bpm")

    # 6. QRS amplitude consistency
    # NOTE: CV is a relative check — consistent low amplitude will still pass.
    checks['qrs_amplitude'] = check_qrs_amplitude(ecg_clean, rpeaks, sampling_rate)
    if not checks['qrs_amplitude']['passed']:
        flags['qrs_amplitude'] = (f"Inconsistent QRS amplitude "
                                  f"(CV={checks['qrs_amplitude']['cv']:.2f})")

    # 7. Baseline wander
    checks['baseline'] = check_baseline_wander(ecg_clean, sampling_rate)
    if not checks['baseline']['passed']:
        flags['baseline'] = "Excessive baseline wander"

    # Overall score (weighted binary pass/fail — see module note)
    quality_score = _calculate_quality_score(checks)

    if quality_score >= 0.8 and len(flags) == 0:
        overall_quality = 'good'
        recommendation  = 'Data suitable for analysis'
    elif quality_score >= 0.6 and len(flags) <= 2:
        overall_quality = 'acceptable'
        recommendation  = 'Data usable with caution — review flagged issues'
    elif quality_score >= 0.4:
        overall_quality = 'poor'
        recommendation  = 'Data quality compromised — consider excluding or manual review'
    else:
        overall_quality = 'unusable'
        recommendation  = 'Data unsuitable for analysis — exclude from study'

    return {
        'overall_quality': overall_quality,
        'quality_score':   quality_score,
        'checks':          checks,
        'flags':           flags,
        'recommendation':  recommendation,
    }


# =============================================================================
# Individual checks
# =============================================================================

def check_flatline(ecg_signal: np.ndarray, sampling_rate: int,
                   window_s: float = 1.0, threshold_std: float = 0.01) -> Dict:
    """Detect flatline segments (no signal variation)."""
    window_samples = int(window_s * sampling_rate)
    n_windows      = len(ecg_signal) // window_samples
    flat_windows   = 0
    flat_segments  = []
    flat_start     = None

    for i in range(n_windows):
        start = i * window_samples
        end   = start + window_samples
        if np.std(ecg_signal[start:end]) < threshold_std:
            flat_windows += 1
            if flat_start is None:
                flat_start = start
        else:
            if flat_start is not None:
                flat_segments.append((flat_start, start))
                flat_start = None

    if flat_start is not None:
        flat_segments.append((flat_start, len(ecg_signal)))

    percent_flat = 100 * flat_windows / max(n_windows, 1)

    return {
        'percent_flat':    percent_flat,
        'n_flat_segments': len(flat_segments),
        'passed':          percent_flat < 10,
    }


def check_clipping(ecg_signal: np.ndarray) -> Dict:
    """Detect signal clipping (saturation at min/max values)."""
    signal_range    = np.ptp(ecg_signal)
    min_val         = np.min(ecg_signal)
    max_val         = np.max(ecg_signal)
    clip_threshold  = signal_range * 0.01

    n_at_min        = np.sum(ecg_signal < min_val + clip_threshold)
    n_at_max        = np.sum(ecg_signal > max_val - clip_threshold)
    percent_clipped = 100 * (n_at_min + n_at_max) / len(ecg_signal)

    return {
        'percent_clipped': percent_clipped,
        'passed':          percent_clipped < 5,
    }


def estimate_snr(ecg_clean: np.ndarray, rpeaks: np.ndarray,
                 sampling_rate: int, qrs_window_ms: float = 100,
                 baseline_window_ms: float = 100) -> Dict:
    """
    Estimate SNR from QRS amplitude vs inter-beat baseline noise.

    Known limitation: uses factor-of-2 in denominator → underestimates
    true SNR by ~6 dB. Values are internally consistent only.
    """
    if len(rpeaks) < 5:
        return {'snr_db': 0, 'qrs_amplitude': 0, 'noise_std': np.inf,
                'passed': False}

    qrs_half         = int(qrs_window_ms / 2 * sampling_rate / 1000)
    baseline_samples = int(baseline_window_ms * sampling_rate / 1000)
    qrs_amplitudes   = []
    noise_stds       = []

    for i, peak in enumerate(rpeaks[1:-1], 1):
        start = max(0, peak - qrs_half)
        end   = min(len(ecg_clean), peak + qrs_half)
        qrs_amplitudes.append(np.ptp(ecg_clean[start:end]))

        baseline_start = rpeaks[i - 1] + qrs_half
        baseline_end   = min(baseline_start + baseline_samples, peak - qrs_half)
        if baseline_end > baseline_start + 10:
            noise_stds.append(np.std(ecg_clean[baseline_start:baseline_end]))

    if not qrs_amplitudes or not noise_stds:
        return {'snr_db': 0, 'qrs_amplitude': 0, 'noise_std': np.inf,
                'passed': False}

    mean_qrs   = np.mean(qrs_amplitudes)
    mean_noise = np.mean(noise_stds)
    snr_db = (20 * np.log10(max(mean_qrs / mean_noise, 0.001))
          if mean_noise > 0 else 40)

    return {
        'snr_db':        snr_db,
        'qrs_amplitude': mean_qrs,
        'noise_std':     mean_noise,
        'passed':        snr_db >= 10,
    }


def assess_peak_detection(ecg_clean: np.ndarray, rpeaks: np.ndarray,
                           sampling_rate: int) -> Dict:
    """
    Check whether R-peak detection is working reliably.
    HR range is read from config (HR_MIN_BPM, HR_MAX_BPM).
    """
    hr_range     = (cfg.HR_MIN_BPM, cfg.HR_MAX_BPM)
    duration_s   = len(ecg_clean) / sampling_rate
    n_peaks      = len(rpeaks)
    expected_min = duration_s * hr_range[0] / 60
    expected_max = duration_s * hr_range[1] / 60

    if n_peaks < 2:
        return {'detection_rate': 0, 'detected_peaks': n_peaks, 'passed': False}

    if n_peaks < expected_min:
        detection_rate = n_peaks / expected_min
    elif n_peaks > expected_max:
        detection_rate = expected_max / n_peaks
    else:
        detection_rate = 1.0

    rr_intervals = np.diff(rpeaks) / sampling_rate
    median_rr    = np.median(rr_intervals)
    n_gaps       = np.sum(rr_intervals > 2 * median_rr)

    return {
        'detection_rate': detection_rate,
        'detected_peaks': n_peaks,
        'n_gaps':         int(n_gaps),
        'passed':         detection_rate >= 0.8 and n_gaps < n_peaks * 0.05,
    }


def check_heart_rate_plausibility(rpeaks: np.ndarray, sampling_rate: int) -> Dict:
    """
    Check detected HR is physiologically plausible.
    HR range is read from config (HR_MIN_BPM, HR_MAX_BPM).
    """
    hr_range = (cfg.HR_MIN_BPM, cfg.HR_MAX_BPM)

    if len(rpeaks) < 2:
        return {'plausible': False, 'mean_hr': 0, 'percent_implausible': 100,
                'passed': False}

    hr_values           = 60 / (np.diff(rpeaks) / sampling_rate)
    mean_hr             = float(np.mean(hr_values))
    percent_implausible = 100 * np.mean(
        (hr_values < hr_range[0]) | (hr_values > hr_range[1])
    )
    plausible = (hr_range[0] <= mean_hr <= hr_range[1]) and percent_implausible < 20

    return {
        'mean_hr':             mean_hr,
        'std_hr':              float(np.std(hr_values)),
        'percent_implausible': percent_implausible,
        'plausible':           plausible,
        'passed':              plausible,
    }


def check_qrs_amplitude(ecg_clean: np.ndarray, rpeaks: np.ndarray,
                         sampling_rate: int, window_ms: float = 100) -> Dict:
    """
    Check QRS amplitude consistency via coefficient of variation.

    Known limitation: CV is a relative measure — a consistently
    low-amplitude signal will still pass this check.
    """
    if len(rpeaks) < 5:
        return {'mean_amplitude': 0, 'cv': np.inf, 'passed': False}

    half_window = int(window_ms / 2 * sampling_rate / 1000)
    amplitudes  = []

    for peak in rpeaks:
        start = max(0, peak - half_window)
        end   = min(len(ecg_clean), peak + half_window)
        amplitudes.append(np.ptp(ecg_clean[start:end]))

    amplitudes = np.array(amplitudes)
    mean_amp   = np.mean(amplitudes)
    cv         = np.std(amplitudes) / mean_amp if mean_amp > 0 else np.inf

    return {
        'mean_amplitude': float(mean_amp),
        'cv':             float(cv),
        'passed':         cv < 0.5,
    }


def check_baseline_wander(ecg_clean: np.ndarray, sampling_rate: int,
                           lowpass_freq: float = 0.5) -> Dict:
    """Check for excessive baseline wander."""
    nyq          = sampling_rate / 2
    lowpass_freq = min(lowpass_freq, nyq * 0.9)

    try:
        sos      = scipy_signal.butter(2, lowpass_freq / nyq, btype='low', output='sos')
        baseline = scipy_signal.sosfiltfilt(sos, ecg_clean)
    except Exception:
        return {'wander_ratio': 0, 'passed': True}

    signal_std   = np.std(ecg_clean)
    wander_ratio = np.std(baseline) / signal_std if signal_std > 0 else 0

    return {
        'wander_ratio': float(wander_ratio),
        'passed':       wander_ratio < 0.5,
    }


def _calculate_quality_score(checks: Dict) -> float:
    """
    Weighted average of binary pass/fail checks.

    Weights sum to 1.0. Omitting any check redistributes its weight
    proportionally across the remaining checks.

    Note: binary nature means scores can jump discretely near thresholds.
    Interpret scores near 0.6 and 0.4 boundaries with caution.
    """
    weights = {
        'snr':            0.25,
        'peak_detection': 0.25,
        'heart_rate':     0.20,
        'qrs_amplitude':  0.10,
        'baseline':       0.10,
        'flatline':       0.07,
        'clipping':       0.03,
    }
    score        = 0.0
    total_weight = 0.0

    for name, weight in weights.items():
        if name in checks and 'passed' in checks[name]:
            if checks[name]['passed']:
                score += weight
            total_weight += weight

    return score / total_weight if total_weight > 0 else 0.0


# =============================================================================
# Reporting
# =============================================================================

def print_quality_summary(assessment: Dict, sid: str) -> None:
    """Print a concise quality summary for one subject."""
    score   = assessment['quality_score']
    quality = assessment['overall_quality'].upper()
    flags   = assessment['flags']

    status = {'GOOD': '✓', 'ACCEPTABLE': '~', 'POOR': '⚠', 'UNUSABLE': '✗'}.get(quality, '?')
    print(f"  Quality {status} {quality} (score={score:.2f})", end="")

    if flags:
        print(f" — {', '.join(flags.values())}")
    else:
        print()


def summarise_dataset_quality(results: List[Dict]) -> Dict:
    """Summarise signal quality across all processed subjects."""
    counts  = {'good': [], 'acceptable': [], 'poor': [], 'unusable': []}
    scores  = []
    by_flag = {}

    for r in results:
        sid   = r.get('sid', 'unknown')
        sq    = r.get('signal_quality', {})
        q     = sq.get('overall_quality', 'unusable')
        s     = sq.get('quality_score', 0.0)
        flags = sq.get('flags', {})

        if q in counts:
            counts[q].append(sid)
        scores.append(s)

        for flag_name in flags:
            by_flag.setdefault(flag_name, []).append(sid)

    n = len(results)
    print("=" * 60)
    print("DATASET SIGNAL QUALITY SUMMARY")
    print("=" * 60)
    print(f"Subjects: {n}   Mean score: {np.mean(scores):.2f}")
    print(f"  ✓ Good:       {len(counts['good']):3d} ({100*len(counts['good'])/max(n,1):.0f}%)")
    print(f"  ~ Acceptable: {len(counts['acceptable']):3d} ({100*len(counts['acceptable'])/max(n,1):.0f}%)")
    print(f"  ⚠ Poor:       {len(counts['poor']):3d} ({100*len(counts['poor'])/max(n,1):.0f}%)")
    print(f"  ✗ Unusable:   {len(counts['unusable']):3d} ({100*len(counts['unusable'])/max(n,1):.0f}%)")
    if counts['poor']:
        print(f"\nPoor:     {', '.join(counts['poor'])}")
    if counts['unusable']:
        print(f"Unusable: {', '.join(counts['unusable'])}")
    if by_flag:
        print("\nCommon issues:")
        for flag, sids in sorted(by_flag.items(), key=lambda x: -len(x[1])):
            print(f"  {flag}: {len(sids)} subject(s)")
    print("=" * 60)

    return {
        'counts':     counts,
        'mean_score': float(np.mean(scores)) if scores else 0.0,
        'by_flag':    by_flag,
    }