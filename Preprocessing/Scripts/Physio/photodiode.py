"""
MetaCardio — Photodiode Detection and Alignment
Task: CWT (and fallback methods for other tasks)

Functions for detecting stimulus onsets from the photodiode (Stim) channel
and aligning physiological data with behavioural timestamps.

Based on Alex Vasilichi's triggerevents.py approach for CWT bidirectional
trigger detection, extended with ITI correlation and variance-based fallbacks.

Author: Kelly Hoogervorst (based on PI's implementation)
"""

import numpy as np
from scipy.signal import butter, sosfilt, find_peaks
from typing import Tuple, Dict, Optional
import warnings
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config as cfg


# =============================================================================
# CWT-specific trigger detection
# =============================================================================

def find_cwt_triggers(stim: np.ndarray, sfreq: int = 1000,
                      lp_cutoff: float = 20.0, hp_cutoff: float = 2.0,
                      peak_height: float = 2.0,
                      min_distance: float = 0.5) -> np.ndarray:
    """
    Detect bidirectional photodiode triggers from the CWT Stim channel.

    The CWT task encodes events as rising edges (white square ON) and
    falling edges (black square ON):
        - 1 = rising edge  (white square)
        - 2 = falling edge (black square)

    Parameters
    ----------
    stim : np.ndarray
        Raw Stim channel from physio TSV
    sfreq : int
        Sampling frequency (Hz)
    lp_cutoff : float
        Low-pass cutoff to remove high-frequency noise (Hz)
    hp_cutoff : float
        High-pass cutoff to isolate sharp transients (Hz)
    peak_height : float
        Minimum peak height in z-scores
    min_distance : float
        Minimum distance between triggers (seconds)

    Returns
    -------
    np.ndarray
        Trigger vector, same length as stim:
        0 = no trigger, 1 = rising edge, 2 = falling edge
    """
    # Step 1: Low-pass filter
    sos_lp    = butter(2, lp_cutoff, btype="lowpass", fs=sfreq, output="sos")
    stim_filt = sosfilt(sos_lp, stim)

    # Step 2: Split into above/below median
    median_val = np.nanmedian(stim_filt)
    stim_above = stim_filt.copy()
    stim_below = stim_filt.copy()
    stim_above[stim_above < median_val] = median_val
    stim_below[stim_below > median_val] = median_val

    # Step 3: High-pass filter to isolate transients
    sos_hp     = butter(1, hp_cutoff, btype="highpass", fs=sfreq, output="sos")
    stim_above = sosfilt(sos_hp, stim_above)
    stim_below = sosfilt(sos_hp, stim_below)

    # Step 4: Remove edge artifacts (first 500 samples)
    edge = min(500, len(stim_above) // 10)
    stim_above[:edge] = np.nanmedian(stim_above)
    stim_below[:edge] = np.nanmedian(stim_below)

    # Step 5: Z-score normalise
    with np.errstate(divide='ignore', invalid='ignore'):
        stim_above = (stim_above - stim_above.mean()) / stim_above.std()
        stim_below = (stim_below - stim_below.mean()) / stim_below.std()
        stim_above[np.isnan(stim_above)] = 0
        stim_below[np.isnan(stim_below)] = 0

    # Invert below-median to detect falling edges as positive peaks
    stim_below = -stim_below

    # Step 6: Peak detection
    min_samples    = int(min_distance * sfreq)
    peaks_above, _ = find_peaks(stim_above, height=peak_height, distance=min_samples)
    peaks_below, _ = find_peaks(stim_below, height=peak_height, distance=min_samples)

    # Step 7: Build trigger vector
    trigger_vec               = np.zeros(len(stim), dtype=int)
    trigger_vec[peaks_above]  = 1
    trigger_vec[peaks_below]  = 2

    return trigger_vec


def build_expected_pattern(behavior: 'pd.DataFrame', n_trials: int = 15,
                           include_decision: bool = True) -> Tuple[np.ndarray, np.ndarray]:
    """
    Build expected CWT trigger sequence from behavioural data.

    Encoding:
        Cue 0 (elephant) → rising edge (1)
        Cue 1 (bicycle)  → falling edge (2)
        Happy face (FaceOutcome=1) → rising edge (1)
        Angry face (FaceOutcome=0) → falling edge (2)
        Happy response (Decision=1) → rising edge (1)
        Angry response (Decision=0) → falling edge (2)

    Returns
    -------
    pattern : np.ndarray of int (1s and 2s)
    labels  : np.ndarray of str ('cue', 'face', 'decision')
    """
    pattern  = []
    labels   = []
    n_trials = min(n_trials, len(behavior))

    for i in range(n_trials):
        # Cue
        cue = behavior['Cue'].iloc[i]
        pattern.append(1 if cue == 0 else 2)
        labels.append('cue')

        # Face
        outcome = behavior['FaceOutcome'].iloc[i]
        pattern.append(1 if outcome == 1 else 2)
        labels.append('face')

        # Decision (only if response was made)
        if include_decision:
            decision = behavior['Decision'].iloc[i]
            if decision in [0, 1]:
                pattern.append(1 if decision == 1 else 2)
                labels.append('decision')

    return np.array(pattern), np.array(labels)


def extract_cwt_event_indices(trigger_vec: np.ndarray, behavior: 'pd.DataFrame',
                               task_start_sample: int) -> Dict:
    """
    Map CWT triggers to per-trial cue, face, and decision sample indices.

    Parameters
    ----------
    trigger_vec : np.ndarray
        Output of find_cwt_triggers (0/1/2)
    behavior : pd.DataFrame
    task_start_sample : int
        Sample index where the CWT task begins

    Returns
    -------
    dict with keys: 'cue', 'face', 'decision' (sample index arrays),
                    'n_triggers', 'n_expected'
    """
    trigger_indices = np.where(trigger_vec > 0)[0]
    task_triggers   = trigger_indices[trigger_indices >= task_start_sample]
    n_trials        = len(behavior)

    cue_mask      = []
    face_mask     = []
    decision_mask = []

    for i in range(n_trials):
        cue_mask.append(1); face_mask.append(0); decision_mask.append(0)
        cue_mask.append(0); face_mask.append(1); decision_mask.append(0)
        decision = behavior['Decision'].iloc[i]
        if decision in [0, 1]:
            cue_mask.append(0); face_mask.append(0); decision_mask.append(1)

    cue_mask      = np.array(cue_mask)
    face_mask     = np.array(face_mask)
    decision_mask = np.array(decision_mask)

    n_expected = len(cue_mask)
    n_actual   = len(task_triggers)

    if n_actual < n_expected:
        warnings.warn(f"Fewer triggers ({n_actual}) than expected ({n_expected})")
        cue_mask      = cue_mask[:n_actual]
        face_mask     = face_mask[:n_actual]
        decision_mask = decision_mask[:n_actual]

    t = task_triggers[:len(cue_mask)]
    return {
        'cue':        t[cue_mask == 1],
        'face':       t[face_mask == 1],
        'decision':   t[decision_mask == 1],
        'n_triggers': n_actual,
        'n_expected': n_expected,
    }


def calculate_cwt_alignment(stim_signal: np.ndarray, behavior: 'pd.DataFrame',
                             sample_rate: int = 1000,
                             n_pattern_trials: int = 15,
                             peak_height: float = 2.0,
                             min_distance: float = 0.5) -> Dict:
    """
    Align CWT physio data to behavioural timestamps using bidirectional
    photodiode trigger pattern matching.

    Steps:
        1. Detect all bidirectional triggers
        2. Estimate CWT task start (total - expected CWT triggers)
        3. Build expected pattern from first N behavioural trials
        4. Search for pattern match near estimated start
        5. Calculate and validate timing offset
        6. Extract per-trial trigger sample indices

    Pattern match tolerance is read from config.PATTERN_MATCH_MIN_QUALITY.
    Subjects below this threshold are treated as alignment failures.

    Returns
    -------
    dict with keys:
        passed, correlation, offset_seconds, offset_samples,
        n_pd_onsets, n_beh_trials, usable_trials, method, message,
        pattern_match_quality, trigger_indices (dict of cue/face/decision arrays)
    """
    import pandas as pd

    n_beh             = len(behavior)
    n_responses       = behavior['Decision'].notna().sum()
    expected_triggers = n_beh * 2 + n_responses

    result = {
        'passed':                False,
        'correlation':           np.nan,
        'offset_samples':        0,
        'offset_seconds':        np.nan,
        'n_pd_onsets':           0,
        'n_beh_trials':          n_beh,
        'usable_trials':         0,
        'method':                'cwt_pattern_match',
        'pattern_match_quality': np.nan,
        'trigger_indices':       None,
        'message':               '',
    }

    # Step 1: Detect triggers
    trigger_vec     = find_cwt_triggers(stim_signal, sfreq=sample_rate,
                                        peak_height=peak_height,
                                        min_distance=min_distance)
    trigger_indices = np.where(trigger_vec > 0)[0]
    trigger_values  = trigger_vec[trigger_vec > 0]
    n_triggers      = len(trigger_indices)
    trigger_times   = trigger_indices / sample_rate
    result['n_pd_onsets'] = n_triggers

    if n_triggers < expected_triggers:
        result['message'] = (f"Too few triggers ({n_triggers}) "
                             f"for {n_beh} trials (expected ~{expected_triggers})")
        return result

    # Step 2: Estimate CWT start
    estimated_pretask = n_triggers - expected_triggers
    search_start      = max(0, estimated_pretask - 100)
    search_end        = min(n_triggers - 100, estimated_pretask + 100)

    # Step 3: Build expected pattern
    expected_pattern, _ = build_expected_pattern(
        behavior, n_trials=n_pattern_trials, include_decision=True
    )
    pattern_len = min(20, len(expected_pattern))

    # Step 4: Search for pattern match — exact first, then best match
    cwt_start_idx = None
    match_quality = 1.0   # assume exact until proven otherwise

    for start_idx in range(search_start, search_end):
        if start_idx + pattern_len > n_triggers:
            break
        if np.all(trigger_values[start_idx:start_idx + pattern_len]
                  == expected_pattern[:pattern_len]):
            cwt_start_idx = start_idx
            break

    if cwt_start_idx is None:
        best_match = 0
        best_idx   = estimated_pretask
        for start_idx in range(search_start, search_end):
            if start_idx + pattern_len > n_triggers:
                break
            matches = np.sum(trigger_values[start_idx:start_idx + pattern_len]
                             == expected_pattern[:pattern_len])
            if matches > best_match:
                best_match = matches
                best_idx   = start_idx

        match_quality = best_match / pattern_len
        result['pattern_match_quality'] = match_quality

        if match_quality >= cfg.PATTERN_MATCH_MIN_QUALITY:
            cwt_start_idx = best_idx
        else:
            result['message'] = (f"Pattern match below threshold "
                                 f"({match_quality:.0%} < "
                                 f"{cfg.PATTERN_MATCH_MIN_QUALITY:.0%})")
            return result
    else:
        result['pattern_match_quality'] = 1.0

    result['n_pretask_triggers'] = cwt_start_idx

    # Step 5: Calculate offset
    first_trigger_time        = trigger_times[cwt_start_idx]
    first_cue_beh             = behavior['CueOn'].iloc[0]
    offset                    = first_trigger_time - first_cue_beh
    result['offset_seconds']  = offset
    result['offset_samples']  = int(offset * sample_rate)

    # Validate: walk through first 50 trials checking cue + face timing
    n_validate   = min(50, n_beh)
    match_errors = []
    trig_offset  = 0

    for i in range(n_validate):
        cue_idx  = cwt_start_idx + trig_offset
        face_idx = cwt_start_idx + trig_offset + 1
        if face_idx >= n_triggers:
            break

        cue_error  = abs(trigger_times[cue_idx]  - (behavior['CueOn'].iloc[i]  + offset))
        face_error = abs(trigger_times[face_idx] - (behavior['FaceOn'].iloc[i] + offset))
        match_errors.append((cue_error + face_error) / 2)

        has_decision = not np.isnan(behavior['Decision'].iloc[i])
        trig_offset += 3 if has_decision else 2

    if not match_errors:
        result['message'] = "No valid trials for validation"
        return result

    mean_error                   = np.mean(match_errors)
    result['mean_timing_error']  = mean_error

    # ITI correlation
    cwt_cue_times = []
    trig_offset   = 0
    for i in range(min(n_validate + 1, n_beh)):
        trig_idx = cwt_start_idx + trig_offset
        if trig_idx >= n_triggers:
            break
        cwt_cue_times.append(trigger_times[trig_idx])
        has_decision = not np.isnan(behavior['Decision'].iloc[i])
        trig_offset += 3 if has_decision else 2

    cwt_cue_times = np.array(cwt_cue_times)
    beh_cue_times = behavior['CueOn'].values[:len(cwt_cue_times)]

    if len(cwt_cue_times) > 2:
        cwt_itis = np.diff(cwt_cue_times)
        beh_itis = np.diff(beh_cue_times)
        min_len  = min(len(cwt_itis), len(beh_itis))
        if min_len > 5:
            corr = np.corrcoef(cwt_itis[:min_len], beh_itis[:min_len])[0, 1]
            if not np.isnan(corr):
                result['correlation'] = corr

    # Step 6: Extract trigger indices per trial
    task_start_sample     = trigger_indices[cwt_start_idx]
    event_indices         = extract_cwt_event_indices(trigger_vec, behavior,
                                                      task_start_sample)
    result['trigger_indices'] = {
        'cue':      event_indices['cue'],
        'face':     event_indices['face'],
        'decision': event_indices['decision'],
    }

    # Usable trials
    ecg_duration          = len(stim_signal) / sample_rate
    cue_times             = event_indices['cue'] / sample_rate
    result['usable_trials'] = int(
        np.sum((cue_times >= 0) & (cue_times < ecg_duration - 10))
    )

    if mean_error < 0.5:
        result['passed']  = True
        result['message'] = (f"CWT aligned: offset={offset:.2f}s, "
                             f"{cwt_start_idx} pre-task triggers, "
                             f"mean error={mean_error:.3f}s")
    else:
        result['message'] = f"High timing error ({mean_error:.2f}s)"

    return result


# =============================================================================
# Generic fallback — ITI correlation
# =============================================================================

def detect_photodiode_onsets(signal: np.ndarray, sample_rate: int = 1000,
                              lp_cutoff: float = 5.0, lp_order: int = 2,
                              hp_cutoff: float = 1.0, hp_order: int = 4,
                              peak_height: float = 3.0,
                              min_distance: float = 5.0) -> np.ndarray:
    """
    Generic photodiode onset detection (rising edges only).
    Retained as a utility function; not called by the main pipeline.
    """
    sos_lp = butter(lp_order, lp_cutoff, btype="lowpass",  fs=sample_rate, output="sos")
    low    = sosfilt(sos_lp, signal)
    mask   = low < np.nanmedian(low)

    sos_hp = butter(hp_order, hp_cutoff, btype="highpass", fs=sample_rate, output="sos")
    high   = sosfilt(sos_hp, low)

    med           = np.nanmedian(high)
    high[high < med] = med

    with np.errstate(divide='ignore', invalid='ignore'):
        z              = (high - high.mean()) / high.std()
        z[np.isnan(z)] = 0

    min_samples = int(min_distance * sample_rate)
    peaks, _    = find_peaks(z, height=peak_height, distance=min_samples)
    peaks       = np.array([p for p in peaks if not mask[p]], dtype=int)
    return peaks


def calculate_alignment(pd_onsets: np.ndarray, beh_timestamps: np.ndarray,
                        sample_rate: int, corr_threshold: float = 0.95,
                        iti_tolerance: float = 0.1) -> Dict:
    """
    ITI-correlation alignment.
    Retained as a utility function; not called by the main pipeline.
    """
    pd_times  = pd_onsets / sample_rate
    n_pd      = len(pd_times)
    n_beh     = len(beh_timestamps)
    pd_itis   = np.diff(pd_times)
    beh_itis  = np.diff(beh_timestamps)

    result = {
        'passed': False, 'correlation': np.nan, 'offset_samples': 0,
        'offset_seconds': np.nan, 'n_pd_onsets': n_pd,
        'n_beh_trials': n_beh, 'usable_trials': 0,
        'method': 'iti_correlation', 'trigger_indices': None, 'message': '',
    }

    if n_pd < n_beh:
        result['message'] = f"Not enough PD onsets ({n_pd}) for {n_beh} trials"
        return result

    best_corr   = -1
    best_offset = 0
    n_beh_itis  = len(beh_itis)

    for offset in range(len(pd_itis) - n_beh_itis + 1):
        window = pd_itis[offset:offset + n_beh_itis]
        if len(window) != n_beh_itis:
            continue
        corr = np.corrcoef(window, beh_itis)[0, 1]
        if not np.isnan(corr) and corr > best_corr:
            best_corr   = corr
            best_offset = offset

    result['correlation']    = best_corr
    result['offset_samples'] = best_offset

    if best_corr < corr_threshold:
        result['message'] = f"Low ITI correlation: {best_corr:.4f}"
        return result

    pd_aligned  = pd_times[best_offset:best_offset + n_beh]
    mean_offset = float(np.mean(pd_aligned - beh_timestamps))
    result['offset_seconds'] = mean_offset

    iti_diffs = np.abs(pd_itis[best_offset:best_offset + n_beh_itis] - beh_itis)
    if np.max(iti_diffs) > iti_tolerance:
        result['message'] = f"ITI difference too large: {np.max(iti_diffs):.3f}s"
        return result

    result['usable_trials'] = n_beh
    result['passed']        = True
    result['message']       = "ITI alignment successful"
    return result


def apply_alignment(beh_timestamps: np.ndarray, offset_seconds: float,
                    sample_rate: int, ecg_length: int):
    """Convert behavioural timestamps to ECG sample indices using offset."""
    aligned_times   = beh_timestamps + offset_seconds
    aligned_samples = (aligned_times * sample_rate).astype(int)
    ecg_duration    = ecg_length / sample_rate
    valid_mask      = (aligned_times >= 0) & (aligned_times < ecg_duration)
    return aligned_samples, valid_mask