###############################################################################
# MetaCardio — CWT Sample Descriptives
#
# Counts how many participants have CWT data, how many are retained after
# exclusions, and extracts age and gender from the BIDS participants.tsv.
#
# Run from the project root:
#   python scripts/cwt_descriptives.py
###############################################################################

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config as cfg

# ── BIDS participants.tsv ─────────────────────────────────────────────────────
# Standard BIDS location: <bids_root>/participants.tsv
# Expected columns (adjust GENDER_COL / AGE_COL if yours differ):

PARTICIPANTS_TSV = cfg.BIDS_ROOT / "participants.tsv"

# Everything printed below is also written here, so the demographics are
# citable from the repo alongside the other reporting output.
DESCRIPTIVES_OUT = cfg.logs_dir / f"MetaCardio_{cfg.TASK}_descriptives.txt"
GENDER_COL       = "sex"      # change to "gender" if that's the column name
AGE_COL          = "age"
PARTICIPANT_COL  = "participant_id"   # e.g. "sub-NNNN"


# ── Helper ────────────────────────────────────────────────────────────────────

# BIDS subject directories are zero-padded to 4 digits (e.g. sub-NNNN), so any
# subject ID coming from a processed CSV (where sID is a bare integer) must be
# padded to the same width before it will match participants.tsv.
SID_WIDTH = 4


def sid_to_participant_id(sid: str) -> str:
    """Convert a subject ID to a BIDS participant_id (e.g. '42' -> 'sub-0042').

    Accepts IDs that are already padded ('0042') or bare ('42'); both end up
    as 'sub-0042'.
    """
    return f"sub-{str(sid).lstrip('0').zfill(SID_WIDTH)}"


# ── Step 1: Who has a CWT behavioural file? ───────────────────────────────────

def find_all_cwt_subjects() -> list[str]:
    """
    Return all subject IDs that have a CWT beh.tsv, regardless of exclusions.
    Mirrors find_subjects() in config but ignores EXCLUDE_SUBJECTS and
    does not require physio files.
    """
    found = []
    if not cfg.BIDS_ROOT.exists():
        warnings.warn(f"BIDS root not found: {cfg.BIDS_ROOT}")
        return found

    for d in sorted(cfg.BIDS_ROOT.iterdir()):
        if not (d.is_dir() and d.name.startswith("sub-")):
            continue
        sid      = d.name.replace("sub-", "")
        beh_dir  = d / f"ses-{cfg.SESSION}" / "beh"
        beh_file = beh_dir / f"sub-{sid}_ses-{cfg.SESSION}_task-{cfg.TASK}_beh.tsv"
        if beh_file.exists():
            found.append(sid)

    return found


# ── Step 2: Load participants.tsv ─────────────────────────────────────────────

def load_participants() -> pd.DataFrame:
    if not PARTICIPANTS_TSV.exists():
        raise FileNotFoundError(
            f"participants.tsv not found at {PARTICIPANTS_TSV}.\n"
            f"Check that BIDS_ROOT is correct in config.py."
        )
    df = pd.read_csv(PARTICIPANTS_TSV, sep="\t", dtype=str)
    print(f"participants.tsv — {len(df)} rows, columns: {list(df.columns)}")
    return df


# ── Step 3: Descriptives for a given subject list ─────────────────────────────

def compute_descriptives(sids: list[str], participants: pd.DataFrame,
                         label: str) -> None:
    """Print age and gender descriptives for a list of subject IDs."""

    pids = [sid_to_participant_id(s) for s in sids]
    sub  = participants[participants[PARTICIPANT_COL].isin(pids)].copy()

    n_matched = len(sub)
    n_missing = len(sids) - n_matched
    if n_missing > 0:
        warnings.warn(
            f"{label}: {n_missing} subject(s) not found in participants.tsv — "
            f"they will be excluded from demographic summaries."
        )

    print(f"\n{'═'*60}")
    print(f"  {label}  (N = {len(sids)}; {n_matched} matched in participants.tsv)")
    print(f"{'═'*60}")

    # ── Age ───────────────────────────────────────────────────────────────────
    if AGE_COL in sub.columns:
        age = pd.to_numeric(sub[AGE_COL], errors="coerce")
        print(f"\n  Age")
        print(f"    Median : {age.median():.1f}")
        print(f"    Mean   : {age.mean():.1f}  (SD = {age.std():.1f})")
        print(f"    Range  : {age.min():.0f} – {age.max():.0f}")
        print(f"    Missing: {age.isna().sum()}")
    else:
        print(f"\n  ⚠ Age column '{AGE_COL}' not found in participants.tsv")

    # ── Gender ────────────────────────────────────────────────────────────────
    if GENDER_COL in sub.columns:
        gender_counts = sub[GENDER_COL].value_counts(dropna=False)
        print(f"\n  Gender / Sex  (column: '{GENDER_COL}')")
        for val, count in gender_counts.items():
            print(f"    {val if pd.notna(val) else 'missing':<20} {count}")
    else:
        print(f"\n  ⚠ Gender column '{GENDER_COL}' not found in participants.tsv")
        print(f"     Available columns: {list(sub.columns)}")


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    print("MetaCardio — CWT Sample Descriptives")
    print(f"BIDS root : {cfg.BIDS_ROOT}")
    print(f"Task      : {cfg.TASK}  |  Session: {cfg.SESSION}")
    print("-" * 60)

    # 1. All subjects with a CWT file (no exclusions applied)
    all_cwt = find_all_cwt_subjects()
    print(f"\nSubjects with CWT beh.tsv (no exclusions): {len(all_cwt)}")

    # 2. After config-level exclusions (EXCLUDE_SUBJECTS), with beh only
    beh_only = cfg.find_subjects(require_physio=False)
    print(f"After config exclusions (beh only)        : {len(beh_only)}")

    # 3. After config-level exclusions, requiring physio (final pipeline input)
    with_physio = cfg.find_subjects(require_physio=True)
    print(f"After config exclusions (beh + physio)    : {len(with_physio)}")

    # Note: further exclusions (signal quality, alignment, confidence QC etc.)
    # can happen inside the preprocessing scripts; the final analytic sample is
    # read back from the triallevel CSV below rather than assumed here.

    # 4. Load participants.tsv
    try:
        participants = load_participants()
    except FileNotFoundError as e:
        print(f"\n✗ {e}")
        return

    # 5. Descriptives at each stage
    compute_descriptives(all_cwt,    participants, "All CWT subjects (pre-exclusion)")
    compute_descriptives(beh_only,   participants, "Post config exclusions (beh only)")
    compute_descriptives(with_physio, participants, "Post config exclusions (beh + physio)")

    # 6. Final analytic sample — read sIDs from the processed triallevel CSV
    #    (only exists after preprocessing is complete)
    if cfg.triallevel_path.exists():
        triallevel   = pd.read_csv(cfg.triallevel_path)
        final_sids   = (
            triallevel["sID"]
            .astype(int)
            .astype(str)
            .unique()
            .tolist()
        )
        compute_descriptives(
            final_sids, participants,
            f"Final analytic sample (N={len(final_sids)})",
        )
    else:
        print(
            f"\n  ⚠ Triallevel CSV not found at {cfg.triallevel_path}.\n"
            f"     Run preprocess_behaviour.py first to get final sample descriptives."
        )

    print(f"\n{'─'*60}")
    print("Done.")


class _Tee:
    """Write to several streams at once (stdout + the descriptives file)."""

    def __init__(self, *streams):
        self._streams = streams

    def write(self, text):
        for st in self._streams:
            st.write(text)

    def flush(self):
        for st in self._streams:
            st.flush()


if __name__ == "__main__":
    with open(DESCRIPTIVES_OUT, "w", encoding="utf-8") as _fh:
        _stdout = sys.stdout
        sys.stdout = _Tee(_stdout, _fh)
        try:
            main()
        finally:
            sys.stdout = _stdout
    print(f"\nWritten to: {DESCRIPTIVES_OUT}")