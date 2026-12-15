###############################################################################
# MetaCardio — Configuration File
#
# Authors: Kelly Hoogervorst and Siebe Everaerts
# Date: 14-04-2026
#
###############################################################################

import json
import warnings
from pathlib import Path

# %% ── Project paths ──────────────────────────────────────────────────────────

project_name = "MetaCardio"
project_dir  = Path(__file__).resolve().parent.parent

BIDS_ROOT = Path("/mnt/raid0/scratch/BIDS")

data_dir    = project_dir / "Data"
raw_dir     = data_dir / "Raw"
output_dir  = data_dir / "Processed"
figures_dir = project_dir / "Figures"
logs_dir    = project_dir / "Logs"

for _dir in [data_dir, raw_dir, output_dir, figures_dir, logs_dir]:
    _dir.mkdir(parents=True, exist_ok=True)

# %% ── Task settings ──────────────────────────────────────────────────────────

TASK    = "cwt"
SESSION = "session1"

# %% ── Subject discovery ──────────────────────────────────────────────────────

# Participants excluded before preprocessing (n = 99). The IDs are the lab's
# BIDS identifiers, so they are not kept in this repository; they are read from
# a local file instead:
#
#     Preprocessing/_internal/excluded_subjects.json
#     {"<reason>": [<id>, ...], ...}
#
# Counts per reason:
#
#      6  poor / unusable ECG signal
#      6  incomplete recording, <25 min
#      4  <80% of trials left after the RT filter
#      7  CWT trigger alignment failed
#      2  usable photodiode trigger on <80% of trials
#     13  >5% of task-period beats flagged as artifacts
#     19  task performance flagged only
#      6  task performance and confidence flagged
#     34  confidence QC flagged only
#      2  confidence QC, perceptual-response trials only
#     ---
#     99  total
#
# Participants dropped during preprocessing itself are recorded in the
# exclusion log (see "Exclusion log" below), not here.
EXCLUSIONS_FILE    = project_dir / "_internal" / "excluded_subjects.json"
N_EXCLUDE_EXPECTED = 99


def load_exclusions(path: Path = EXCLUSIONS_FILE) -> list:
    """
    Return the sorted list of excluded subject IDs, or [] if the file is absent.

    The file is deliberately not part of the repository: it holds the lab's
    subject identifiers. find_subjects() refuses to run without it when a BIDS
    root is present, so an incomplete copy cannot silently include subjects
    that were excluded.
    """
    if not path.exists():
        warnings.warn(
            f"Exclusion list not found at {path}; subject-level exclusions are "
            "not applied. The list is lab-internal and is not published with "
            "the code - see the counts per reason above."
        )
        return []

    with open(path) as f:
        groups = json.load(f)

    ids = sorted({int(s) for reason_ids in groups.values() for s in reason_ids})
    if len(ids) != N_EXCLUDE_EXPECTED:
        warnings.warn(
            f"{path} lists {len(ids)} subjects, expected {N_EXCLUDE_EXPECTED}."
        )
    return ids


EXCLUDE_SUBJECTS = load_exclusions()

def find_subjects(require_physio: bool = True):
    """
    Scan BIDS_ROOT and return sorted list of subject ID strings.

    Parameters
    ----------
    require_physio : bool
        If True (default), subject must have beh.tsv AND physio files.
        Set to False for behavioural-only preprocessing.
    """
    valid = []

    if not BIDS_ROOT.exists():
        warnings.warn(f"BIDS root not found: {BIDS_ROOT}")
        return valid

    if not EXCLUDE_SUBJECTS:
        raise RuntimeError(
            f"Refusing to discover subjects without the exclusion list "
            f"({EXCLUSIONS_FILE}): the {N_EXCLUDE_EXPECTED} config-level "
            "exclusions would not be applied."
        )

    for d in sorted(BIDS_ROOT.iterdir()):
        if not (d.is_dir() and d.name.startswith("sub-")):
            continue

        sid = d.name.replace("sub-", "")

        try:
            if int(sid) in EXCLUDE_SUBJECTS:
                continue
        except ValueError:
            continue

        beh_dir  = d / f"ses-{SESSION}" / "beh"
        prefix   = f"sub-{sid}_ses-{SESSION}_task-{TASK}"
        beh_file = beh_dir / f"{prefix}_beh.tsv"

        if not beh_dir.exists() or not beh_file.exists():
            continue

        if require_physio:
            physio_files = [
                beh_dir / f"{prefix}_physio.tsv.gz",
                beh_dir / f"{prefix}_physio.json",
            ]
            if not all(f.exists() for f in physio_files):
                continue

        valid.append(sid)

    return valid


sIDs          = find_subjects(require_physio=True)
sIDs_beh_only = find_subjects(require_physio=False)

# %% ── File path helpers ──────────────────────────────────────────────────────

def beh_path(sid: str) -> Path:
    return (BIDS_ROOT / f"sub-{sid}" / f"ses-{SESSION}" / "beh"
            / f"sub-{sid}_ses-{SESSION}_task-{TASK}_beh.tsv")

def physio_path(sid: str) -> Path:
    return (BIDS_ROOT / f"sub-{sid}" / f"ses-{SESSION}" / "beh"
            / f"sub-{sid}_ses-{SESSION}_task-{TASK}_physio.tsv.gz")

def physio_json_path(sid: str) -> Path:
    return (BIDS_ROOT / f"sub-{sid}" / f"ses-{SESSION}" / "beh"
            / f"sub-{sid}_ses-{SESSION}_task-{TASK}_physio.json")

triallevel_path    = output_dir / f"MetaCardio_{TASK}_triallevel.csv"
subjectlevel_path  = output_dir / f"MetaCardio_{TASK}_subj_level.csv"
physio_output_path = output_dir / f"MetaCardio_{TASK}_physio_raw.csv"
glm_output_path    = output_dir / f"MetaCardio_{TASK}_glm_long.csv"
triggers_path      = output_dir / f"MetaCardio_{TASK}_triggers.csv"
exclusion_log_path = logs_dir   / f"MetaCardio_{TASK}_exclusions.json"

# %% ── Task column mapping ────────────────────────────────────────────────────

TASK_CFG = {
    # ── Rename map ────────────────────────────────────────────────────────────
    # Applied in preprocess_behaviour.py before any derived columns are built.
    # Keys   = raw column names in the BIDS beh.tsv
    # Values = standardised names used throughout the pipeline and in R
    "rename": {
        "id":            "sID",
        "TrialNumber":   "trial_number",
        "Condition":     "condition",
        "Confidence":    "confidence",
        "DecisionRT":    "RT_perception",
        "ConfidenceRT":  "RT_confidence",
        "StimulusLevel": "face_precision",  # morph level 0–200; endpoints = high precision
        "TrialValidity": "cue_validity",    # 1 = valid, 2 = invalid
        "FaceOutcome":   "face_outcome",    # 0 = angry, 200 = happy
        # accuracy  — derived from Decision + FaceOutcome in preprocess_behaviour.py
        # response  — derived from Decision in preprocess_behaviour.py
        # precision — derived in derive_precision() after rename
    },
    # ── Extra columns to carry through from raw beh.tsv ──────────────────────
    # Passed as-is into the trial-level CSV after the rename map is applied.
    # Column order here matches the tail of the R spec for trialdata.
    "extra_cols": [
        "BlockType",       # 1 = non-predictive, 2 = pred. short, 3 = pred. long
        "BlockVolatility", # 0 = stable, 1 = volatile
    ],
    "rt_cols": ["RT_perception", "RT_confidence"],
    "ecg_col": "ECG_conv",                 # use converted (mV) channel, not raw 16-bit
}

# %% ── Behavioural processing settings ───────────────────────────────────────

RT_MIN_S                       = 0.05   # trials faster than 50 ms are excluded
CONFIDENCE_MIN                 = 0
CONFIDENCE_MAX                 = 100
PREV_ACCURACY_WITHIN_CONDITION = True
MIN_TRIAL_RETENTION            = 0.80   # subjects with less than 80% of trials are excluded

# %% ── Physio / ECG processing settings ──────────────────────────────────────
#
# Parameters are grouped by pipeline step and listed in the order they are
# used in preprocess_physio.py. See that script for step-by-step comments.
#
# Steps:
#   2.  Recording length check
#   4.  Photodiode alignment (CWT pattern match)
#   5.  Bandpass filtering
#   6.  Downsampling
#   7.  R-peak detection & refinement
#   8.  Signal quality assessment
#   9.  Artifact detection & correction
#   10. Task window trimming
#   11. Break detection

# ── Step 2: Recording length ──────────────────────────────────────────────────
MIN_RECORDING_S        = 1500.0  # 25 minutes; shorter recordings are excluded

# ── Step 4: Photodiode alignment ─────────────────────────────────────────────
# CWT uses bidirectional trigger detection (rising = white square,
# falling = black square). Pattern match finds the task start by comparing
# the first N_PATTERN_TRIALS triggers to the expected cue/face/decision sequence.
PD_PEAK_HEIGHT          = 2.0    # z-score threshold for trigger detection
PD_MIN_DISTANCE         = 0.5    # minimum seconds between triggers
PD_LOWPASS_CUTOFF       = 20.0   # Hz — remove high-frequency noise before detection
PD_HIGHPASS_CUTOFF      = 2.0    # Hz — isolate sharp transients
PD_LOWPASS_ORDER        = 2
PD_HIGHPASS_ORDER       = 4

N_PATTERN_TRIALS          = 15   # number of trials used to build the expected pattern
PATTERN_MATCH_MIN_QUALITY = 0.85 # minimum fraction of triggers matching expected pattern
                                  # below this threshold alignment is rejected

# Generic (non-CWT) photodiode fallback — not used in main pipeline
PD_GENERIC_PEAK_HEIGHT  = 3.0
PD_GENERIC_MIN_DISTANCE = 5.0

# Alignment validation thresholds — used in _print_exclusion_summary()
# to flag subjects that passed alignment but have suspicious timing.
ALIGNMENT_CORR_THRESHOLD = 0.98  # ITI correlation below this → manual check
ITI_TOLERANCE_S          = 0.10  # mean timing error above this (s) → manual check

# ── Step 5: Bandpass filtering ────────────────────────────────────────────────
# Applied sequentially: highpass → lowpass → notch.
# sosfiltfilt ensures zero phase distortion (critical for R-peak timing).
# Note: 1 Hz highpass is slightly aggressive — preserves R-peaks well but
# would remove ST-segment information if full waveform analysis were needed.
sampling_freq  = 1000            # Hz — raw acquisition rate (from JSON sidecar)
hpass_cutoff   = 1               # Hz — removes baseline wander and breathing drift
hpass_order    = 4
lpass_cutoff   = 40              # Hz — removes high-frequency noise above QRS
lpass_order    = 4
notch_freq     = 50              # Hz — European mains interference
notch_q        = 50              # notch quality factor (sharpness)
filter_type    = "butterworth"

# ── Step 6: Downsampling ──────────────────────────────────────────────────────
# Polyphase resampling applies anti-aliasing automatically.
# 300 Hz gives ±3.3 ms R-peak timing precision — adequate for RMSSD and
# instantaneous HR. Below 250 Hz, quantisation error inflates RMSSD noticeably.
downsampling_freq   = 300        # Hz
downsampling_method = "poly"     # polyphase resampling (recommended)

# ── Step 7: R-peak detection & refinement ─────────────────────────────────────
# NeuroKit2's default detector (nk.ecg_peaks, method="neurokit" — NOT
# Pan-Tompkins) detects peaks; refine_rpeak_timing snaps each to the true
# local maximum within ±(rpeak_window/2) ms.
# detect_early_peaks catches beats in the first ~3s where the detector's
# adaptive threshold is still warming up.
detect_early_peaks = True
rpeak_window       = 75          # ms total search window for peak refinement (±37.5 ms)
                                  # kept narrow to avoid T-wave misidentification
min_rr_interval = 0.43   # seconds — rejects intervals implying > 140 bpm
max_rr_interval = 1.50   # seconds — rejects intervals implying < 40 bpm

# ── Step 8: Signal quality assessment ────────────────────────────────────────
# Seven checks (flatline, clipping, SNR, peak detection, HR plausibility,
# QRS amplitude consistency, baseline wander) produce a weighted quality score.
# Subjects rated 'poor' or 'unusable' are excluded from the pipeline.
# SNR is peak-to-peak QRS amplitude / baseline noise std (threshold 10 dB).
HR_MIN_BPM           = 40        # physiological HR range used by quality checks
HR_MAX_BPM           = 140
SIGNAL_QUALITY_MIN_SCORE = 0.6   # minimum score to be kept (for reference; gating
                                  # uses overall_quality label, not raw score)

# ── Step 9: Artifact detection & correction ───────────────────────────────────
# Local variability method: flags any RR interval that deviates more than
# lv_threshold (fraction) from the mean of its lv_window neighbouring intervals.
# Flagged intervals are corrected by cubic spline interpolation through clean beats.
# Corrected peak timestamps are used for interpolation continuity in the GLM
# script; corrected RRI/HR values are excluded from HRV via artifact_flag.
a_detection_method  = "local_variability"
lv_window           = 10         # number of neighbouring beats for local mean
lv_threshold        = 0.20       # 20% deviation threshold — tuned for task-period HRV
                                  # (lenient enough for RSA, catches ectopics/missed beats)
max_artifact        = 10         # artifact rate (%) above which a warning is printed
a_correction_method = "cubic_spline"
quality_threshold   = 0.8        # legacy parameter (currently unused in pipeline)

# ── Step 10: Task window trimming ─────────────────────────────────────────────
TRIM_PRE_FIRST_ONSET_S = 5.0     # seconds of data kept before the first trial CueOn
                                  # (the -1..0 s baseline of trial 1 needs beats before it)
TRIM_POST_LAST_ONSET_S = 15.0    # seconds of data kept after the last trial CueOn

# ── Step 11: Break detection ──────────────────────────────────────────────────
# Gaps between RatingEnd and the next CueOn exceeding BREAK_THRESHOLD_S are
# flagged as rest breaks. Break-flagged peaks are excluded from HRV and HR
# interpolation in subject_level.py and build_glm_data.py.
CROP_REMOVE_BREAKS = True
BREAK_THRESHOLD_S  = 10.0        # seconds

# %% ── Plotting settings ──────────────────────────────────────────────────────

dpi                   = 300
plot_raw_data         = True
plot_filtered_data    = True
plot_downsampled_data = True
plot_rpeaks           = True
plot_recordingstats   = True
plot_epochs           = True
plot_metrics          = True

# %% ── Exclusion log ──────────────────────────────────────────────────────────
#
# Shared log written by preprocess_behaviour.py and preprocess_physio.py.
# Each script merges its own exclusions so neither overwrites the other.
#
# Structure:
#   {
#     "task": "cwt",
#     "beh_load_error":      ["NNNN", ...],
#     "missing_trials":      ["NNNN", ...],
#     "physio_load_error":   ["NNNN", ...],
#     "short_recording":     ["NNNN", ...],
#     "alignment_failed":    ["NNNN", ...],
#     "poor_signal_quality": ["NNNN", ...],
#   }


def _load_log_raw() -> dict:
    """Return the raw JSON log dict, or a minimal skeleton if absent or corrupt."""
    if not exclusion_log_path.exists():
        return {"task": TASK}
    with open(exclusion_log_path) as f:
        content = f.read().strip()
    if not content:
        warnings.warn(
            f"Exclusion log at {exclusion_log_path} is empty — starting fresh."
        )
        return {"task": TASK}
    try:
        return json.loads(content)
    except json.JSONDecodeError as e:
        warnings.warn(
            f"Exclusion log at {exclusion_log_path} is corrupted ({e}) — "
            f"starting fresh. Back up the file if you need its contents."
        )
        return {"task": TASK}


def save_exclusions(new_exclusions: dict) -> None:
    """
    Merge new_exclusions into the shared exclusion log (additive update).
    Keys present in the log but absent from new_exclusions are preserved.
    """
    log = _load_log_raw()
    log["task"] = TASK

    for key, sids in new_exclusions.items():
        existing = log.get(key, [])
        log[key] = existing + [s for s in sids if s not in existing]

    with open(exclusion_log_path, "w") as f:
        json.dump(log, f, indent=2)

    print(f"Exclusion log updated → {exclusion_log_path}")


def load_exclusions() -> dict:
    """Load the shared exclusion log. Returns empty dict with a warning if absent."""
    if not exclusion_log_path.exists():
        warnings.warn(
            f"No exclusion log found at {exclusion_log_path}. "
            f"Run preprocess_behaviour.py or preprocess_physio.py first."
        )
        return {}
    return _load_log_raw()


def get_excluded_sids() -> list:
    """
    Return the union of all subject IDs that are hard-excluded from both outputs.
    Alignment failures are excluded from this set — those subjects are kept in
    the physio CSV flagged with alignment_ok=0.
    """
    hard_exclusion_keys = [
        "beh_load_error",
        "missing_trials",
        "physio_load_error",
        "short_recording",
        "poor_signal_quality",
    ]
    log  = _load_log_raw()
    seen = set()
    out  = []
    for key in hard_exclusion_keys:
        for sid in log.get(key, []):
            if sid not in seen:
                seen.add(sid)
                out.append(sid)
    return out