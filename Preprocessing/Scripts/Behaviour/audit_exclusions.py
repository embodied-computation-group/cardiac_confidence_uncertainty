"""
MetaCardio — Full exclusion audit (cohort 2 / CWT)
==================================================

Builds the participant count from the ground up:

  Layer A  — BIDS enumeration
             Every sub-XXX folder in BIDS_ROOT, classified by what data
             is physically present on disk.

  Layer B  — "Did the task"
             Subjects whose beh.tsv contains at least MIN_ATTEMPTED_TRIALS
             non-header rows. This is the true starting N for the paper.

  Layer C  — Exclusion pipeline applied to Layer B, in the exact stages of
             the methods section:
                Stage 1: physiological / recording quality
                Stage 2: task performance + confidence QC
                Stage 3: RT filter + trial retention

  Layer D  — Cell coverage for the precision × accuracy repeated-measures
             ANOVA (the N = 120 sub-sample).

Run:
    (metacardio_env) $ cd ~/Projects/MetaCardio/Scripts/Behaviour
    (metacardio_env) $ python audit_exclusions.py

No files are written; output goes to stdout only.
"""

from __future__ import annotations

import sys
import json
import gzip
from pathlib import Path
from collections import OrderedDict

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config as cfg


# ─────────────────────────────────────────────────────────────────────────────
# Tunables
# ─────────────────────────────────────────────────────────────────────────────

# Minimum non-header rows in beh.tsv to count a subject as "attempted the task".
# Set to 1 to include anyone who has ANY trial row; raise if you want to filter
# out subjects who quit within a handful of trials.
MIN_ATTEMPTED_TRIALS = 1

# R-side cutoffs — kept identical to the R QC script so the numbers agree.
CUTOFF_LOW       = 0.60
CUTOFF_HIGH      = 0.80
SD_CUTOFF        = 10
MEAN_LOW_CUTOFF  = 10
MEAN_HIGH_CUTOFF = 90
ANCHOR_CUTOFF    = 0.70


# ─────────────────────────────────────────────────────────────────────────────
# Formatting helpers
# ─────────────────────────────────────────────────────────────────────────────

def _s(x) -> str:
    """Cast a subject id (int, float, zero-padded str, …) to a bare string."""
    try:
        return str(int(x))
    except (TypeError, ValueError):
        return str(x)

def _sortkey(sid: str):
    return (0, int(sid)) if sid.isdigit() else (1, sid)

def _ids(collection) -> str:
    ids = sorted({_s(i) for i in collection}, key=_sortkey)
    return "[" + ", ".join(ids) + "]"

def _row(label: str, n: int, remaining: int | None = None,
         ids=None, show_ids: bool = True) -> None:
    tail = f"   remaining: {remaining}" if remaining is not None else ""
    print(f"  {label:<48s} n = {n:>3d}{tail}")
    if show_ids and ids is not None and len(ids) > 0 and len(ids) <= 40:
        print(f"      → {_ids(ids)}")

def _hdr(text: str) -> None:
    print()
    print("─" * 76)
    print(text)
    print("─" * 76)


# ─────────────────────────────────────────────────────────────────────────────
# Layer A — BIDS enumeration
# ─────────────────────────────────────────────────────────────────────────────

def count_beh_rows(path: Path) -> int:
    """Return trial-row count (excluding header). 0 if empty or unreadable."""
    try:
        with open(path, "rb") as f:
            n = sum(1 for _ in f)
        return max(0, n - 1)
    except OSError:
        return 0

def enumerate_bids() -> pd.DataFrame:
    """Return one row per sub-XXX folder in BIDS_ROOT with data-completeness flags."""
    rows = []
    if not cfg.BIDS_ROOT.exists():
        print(f"[error] BIDS_ROOT not found: {cfg.BIDS_ROOT}")
        return pd.DataFrame(rows)

    for d in sorted(cfg.BIDS_ROOT.iterdir()):
        if not (d.is_dir() and d.name.startswith("sub-")):
            continue
        sid       = d.name.replace("sub-", "")
        ses_dir   = d / f"ses-{cfg.SESSION}"
        beh_dir   = ses_dir / "beh"
        prefix    = f"sub-{sid}_ses-{cfg.SESSION}_task-{cfg.TASK}"
        beh_file  = beh_dir / f"{prefix}_beh.tsv"
        physio_tsv  = beh_dir / f"{prefix}_physio.tsv.gz"
        physio_json = beh_dir / f"{prefix}_physio.json"

        rows.append({
            "sID"           : _s(sid),
            "has_session"   : ses_dir.exists(),
            "has_beh_dir"   : beh_dir.exists(),
            "has_beh_tsv"   : beh_file.exists(),
            "beh_bytes"     : beh_file.stat().st_size if beh_file.exists() else 0,
            "n_beh_rows"    : count_beh_rows(beh_file) if beh_file.exists() else 0,
            "has_physio_tsv": physio_tsv.exists(),
            "has_physio_json": physio_json.exists(),
        })
    df = pd.DataFrame(rows)
    df["attempted"] = df["n_beh_rows"] >= MIN_ATTEMPTED_TRIALS
    df["has_physio"] = df["has_physio_tsv"] & df["has_physio_json"]
    return df


# ─────────────────────────────────────────────────────────────────────────────
# Layer B/C — reason splits and log extras
# ─────────────────────────────────────────────────────────────────────────────

CONFIG_REASONS = OrderedDict([
    ("poor_signal_quality",  {266, 284, 285, 373, 507, 614}),
    ("short_recording",      {290, 320, 430, 448, 453, 553}),
    ("missing_trials",       {309, 311, 458, 611}),
    ("alignment_failed",     {336, 375, 449, 554, 558, 559, 551}),
    ("poor_trigger_coverage", {423, 580}),
    ("high_artifact_rate",   {272, 274, 346, 357, 372, 383, 411,
                              434, 464, 485, 500, 521, 616}),
])

def load_log_extras(hardcoded: set) -> dict[str, set]:
    """Return log-derived exclusions keyed by stage, minus already-hardcoded IDs."""
    path = cfg.exclusion_log_path
    if not path.exists():
        return {}
    try:
        with open(path) as f:
            log = json.load(f)
    except json.JSONDecodeError:
        print(f"[warn] Exclusion log unreadable: {path}")
        return {}
    out = {}
    for key, ids in log.items():
        if key == "task":
            continue
        extras = {_s(i) for i in ids} - hardcoded
        if extras:
            out[key] = extras
    return out


# ─────────────────────────────────────────────────────────────────────────────
# Layer C — QC computations (mirror R script exactly)
# ─────────────────────────────────────────────────────────────────────────────

def compute_perf_flags(df: pd.DataFrame) -> dict[str, set]:
    d = df.dropna(subset=["accuracy", "precision"]).copy()
    acc = (d.groupby(["sID", "precision"], observed=True)["accuracy"]
             .mean().unstack("precision"))
    low  = {_s(i) for i in acc.index[acc.get("low",  pd.Series(dtype=float)) < CUTOFF_LOW]}
    high = {_s(i) for i in acc.index[acc.get("high", pd.Series(dtype=float)) < CUTOFF_HIGH]}
    return {
        "acc_low_only":  low - high,
        "acc_high_only": high - low,
        "acc_both":      low & high,
        "acc_any":       low | high,
    }

def compute_conf_flags(df: pd.DataFrame) -> dict[str, set]:
    # Ratings of an actual decision only: a confidence rating on a trial
    # without a perceptual response is not interpretable (same rule as
    # validation.R and the R confidence analyses)
    d = df.dropna(subset=["confidence", "response"]).copy()
    g = d.groupby("sID")["confidence"]
    sd   = g.std()
    mean = g.mean()
    anch = g.apply(lambda s: ((s == 0) | (s == 100)).mean())
    low_var = {_s(i) for i in sd.index[sd < SD_CUTOFF]}
    mean_b  = {_s(i) for i in mean.index[(mean < MEAN_LOW_CUTOFF) | (mean > MEAN_HIGH_CUTOFF)]}
    anchor  = {_s(i) for i in anch.index[anch > ANCHOR_CUTOFF]}
    return {
        "conf_low_variance": low_var,
        "conf_mean_bias":    mean_b,
        "conf_anchoring":    anchor,
        "conf_any":          low_var | mean_b | anchor,
    }

def compute_retention_exclusion(df: pd.DataFrame) -> tuple[set, pd.Series]:
    total = df.groupby("sID").size()
    kept  = (df[df["RT_perception"] >= cfg.RT_MIN_S]
             .groupby("sID").size().reindex(total.index, fill_value=0))
    retention = kept / total
    excl = {_s(i) for i in retention.index[retention < cfg.MIN_TRIAL_RETENTION]}
    return excl, retention

def missing_any_cell(df: pd.DataFrame) -> set:
    d = df.dropna(subset=["accuracy", "precision"]).copy()
    cells = (d.groupby(["sID", "precision", "accuracy"], observed=True).size()
               .unstack(["precision", "accuracy"]))
    return {_s(i) for i in cells.index[cells.isna().any(axis=1)]}


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main() -> None:
    print("=" * 76)
    print("MetaCardio CWT — full exclusion audit")
    print("=" * 76)
    print(f"BIDS root      : {cfg.BIDS_ROOT}")
    print(f"Trial-level CSV: {cfg.triallevel_path}")
    print(f"Exclusion log  : {cfg.exclusion_log_path}")
    print(f"MIN_ATTEMPTED_TRIALS threshold: {MIN_ATTEMPTED_TRIALS}")

    # ── LAYER A ─ BIDS enumeration ──────────────────────────────────────────
    _hdr("LAYER A — BIDS enumeration (raw data on disk)")
    bids = enumerate_bids()
    if bids.empty:
        return

    n_folders   = len(bids)
    n_session   = int(bids["has_session"].sum())
    n_beh_dir   = int(bids["has_beh_dir"].sum())
    n_beh_tsv   = int(bids["has_beh_tsv"].sum())
    n_beh_empty = int(((bids["has_beh_tsv"]) & (bids["n_beh_rows"] == 0)).sum())
    n_attempted = int(bids["attempted"].sum())
    n_physio    = int(bids["has_physio"].sum())
    n_both      = int((bids["attempted"] & bids["has_physio"]).sum())

    print(f"  sub-XXX folders in BIDS_ROOT                     : {n_folders}")
    print(f"    with ses-{cfg.SESSION}/ folder                       : {n_session}")
    print(f"    with beh/ folder                               : {n_beh_dir}")
    print(f"    with {cfg.TASK}_beh.tsv                              : {n_beh_tsv}")
    print(f"      of which empty (only header / 0 trials)      : {n_beh_empty}")
    print(f"  ATTEMPTED task (≥ {MIN_ATTEMPTED_TRIALS} trial row)               : {n_attempted}")
    print(f"    also has physio.tsv.gz + physio.json           : {n_both}")
    print(f"    physio missing / incomplete                    : {n_attempted - n_both}")

    # Diagnostic: subjects with unusually few trials
    thin = bids[bids["attempted"] & (bids["n_beh_rows"] < 50)].sort_values("n_beh_rows")
    if len(thin) > 0:
        print(f"\n  ⚠ subjects with < 50 trial rows (possible early drop-out):")
        for _, r in thin.iterrows():
            print(f"      sub-{r['sID']}  → {int(r['n_beh_rows'])} rows")

    # Diagnostic: subjects with beh but no physio
    beh_no_physio = bids[bids["attempted"] & ~bids["has_physio"]]
    if len(beh_no_physio) > 0:
        print(f"\n  Subjects with behavioural but no physio ({len(beh_no_physio)}):")
        print(f"    → {_ids(beh_no_physio['sID'])}")

    # ── LAYER B ─ starting N ────────────────────────────────────────────────
    starting = set(bids.loc[bids["attempted"], "sID"])
    n0 = len(starting)
    _hdr(f"LAYER B — Starting sample: {n0} participants attempted CWT")
    print(f"  Definition: sub-XXX folder with ≥ {MIN_ATTEMPTED_TRIALS} trial rows in beh.tsv")
    print(f"  This is the number to report as 'starting N' in the methods.")

    # ── LAYER C ─ Exclusion pipeline ────────────────────────────────────────
    _hdr("LAYER C — Exclusion pipeline (applied cumulatively)")

    # ---- Stage 1a: physiological quality (from config.EXCLUDE_SUBJECTS)
    physio_reasons = {
        "poor_signal_quality":  {_s(i) for i in CONFIG_REASONS["poor_signal_quality"]},
        "short_recording":      {_s(i) for i in CONFIG_REASONS["short_recording"]},
        "alignment_failed":     {_s(i) for i in CONFIG_REASONS["alignment_failed"]},
        "poor_trigger_coverage": {_s(i) for i in CONFIG_REASONS["poor_trigger_coverage"]},
        "high_artifact_rate":   {_s(i) for i in CONFIG_REASONS["high_artifact_rate"]},
    }
    # Restrict to subjects that actually attempted the task
    physio_reasons = {k: v & starting for k, v in physio_reasons.items()}
    stage1_union = set().union(*physio_reasons.values())
    after_stage1 = starting - stage1_union

    print("\n Stage 1 — Physiological / recording quality (config-level)")
    for k, v in physio_reasons.items():
        _row(k, len(v), ids=v)
    _row("stage 1 UNION (unique)", len(stage1_union),
         remaining=len(after_stage1), ids=stage1_union)

    # Also flag subjects who attempted but had no physio at all — these
    # are technically not covered by any of the four config reasons but
    # cannot enter physiological analyses.
    no_physio = starting & set(bids.loc[~bids["has_physio"], "sID"])
    no_physio_extra = no_physio - stage1_union
    if no_physio_extra:
        _row("+ attempted but no physio files at all", len(no_physio_extra),
             ids=no_physio_extra)
        after_stage1 = after_stage1 - no_physio_extra
        print(f"    remaining after stage 1 (incl. no-physio): {len(after_stage1)}")

    # ---- Stage 1b: log-based extras
    hardcoded_all = set().union(*(set(_s(i) for i in v) for v in CONFIG_REASONS.values()))
    log_extras = load_log_extras(hardcoded_all)
    log_extras = {k: v & after_stage1 for k, v in log_extras.items() if (v & after_stage1)}
    if log_extras:
        print("\n Stage 1b — Additional exclusions logged during preprocessing")
        for k, v in log_extras.items():
            _row(k, len(v), ids=v)
        extra_union = set().union(*log_extras.values())
        after_stage1 = after_stage1 - extra_union
        _row("stage 1b UNION (unique)", len(extra_union),
             remaining=len(after_stage1), show_ids=False)

    # ---- Load trial-level CSV for stages 2 & 3
    if not cfg.triallevel_path.exists():
        print(f"\n[error] Trial-level CSV missing: {cfg.triallevel_path}")
        print("        Rerun preprocess_behaviour.py first, then rerun this audit.")
        return

    df = pd.read_csv(cfg.triallevel_path)
    df["sID"] = df["sID"].map(_s)

    csv_subjects = set(df["sID"].unique())
    missing_from_csv = after_stage1 - csv_subjects
    unexpected_in_csv = csv_subjects - after_stage1
    if missing_from_csv:
        print(f"\n  ⚠ {len(missing_from_csv)} stage-1 survivors NOT in trial-level CSV:")
        print(f"     → {_ids(missing_from_csv)}")
        print(f"     (they will be treated as excluded for stages 2/3)")
        after_stage1 = after_stage1 - missing_from_csv
    if unexpected_in_csv:
        print(f"\n  note: {len(unexpected_in_csv)} subjects in CSV not in current stage-1 pool "
              f"(hardcoded-excluded but still in CSV, or upstream mismatch)")

    df = df[df["sID"].isin(after_stage1)].copy()

    # ---- Stage 2: task performance + confidence QC
    perf = compute_perf_flags(df)
    conf = compute_conf_flags(df)

    print("\n Stage 2 — Task performance + confidence QC")
    print("  Task performance (accuracy cutoffs):")
    _row("acc_low  < 60% only",   len(perf["acc_low_only"]),  ids=perf["acc_low_only"])
    _row("acc_high < 80% only",   len(perf["acc_high_only"]), ids=perf["acc_high_only"])
    _row("both low AND high",     len(perf["acc_both"]),      ids=perf["acc_both"])
    _row("performance UNION",     len(perf["acc_any"]),       show_ids=False)
    print("  Confidence QC:")
    _row("low variance (SD < 10)",    len(conf["conf_low_variance"]), ids=conf["conf_low_variance"])
    _row("mean bias (<10 or >90)",    len(conf["conf_mean_bias"]),    ids=conf["conf_mean_bias"])
    _row("anchoring (>70% at 0/100)", len(conf["conf_anchoring"]),    ids=conf["conf_anchoring"])
    _row("confidence UNION",          len(conf["conf_any"]),          show_ids=False)

    stage2_union   = perf["acc_any"] | conf["conf_any"]
    stage2_overlap = perf["acc_any"] & conf["conf_any"]
    _row("stage 2 UNION (perf ∪ conf)", len(stage2_union),   show_ids=False)
    _row("stage 2 OVERLAP (perf ∩ conf)", len(stage2_overlap), ids=stage2_overlap)

    after_stage2 = after_stage1 - stage2_union
    print(f"    remaining after stage 2: {len(after_stage2)}")

    # ---- Stage 3: RT filter + retention
    df3 = df[df["sID"].isin(after_stage2)].copy()
    rt_excl, retention = compute_retention_exclusion(df3)
    print("\n Stage 3 — RT filter + trial retention")
    print(f"  RT_MIN_S = {cfg.RT_MIN_S}s, MIN_TRIAL_RETENTION = "
          f"{cfg.MIN_TRIAL_RETENTION*100:.0f}%")
    _row("subjects retaining < 80% after RT filter",
         len(rt_excl), ids=rt_excl)
    after_stage3 = after_stage2 - rt_excl
    print(f"    remaining after stage 3: {len(after_stage3)}")

    # ── LAYER D ─ 2×2 cell coverage ─────────────────────────────────────────
    _hdr("LAYER D — 2×2 (precision × accuracy) cell coverage for RM-ANOVA")
    df4 = df[df["sID"].isin(after_stage3)].copy()
    missing_cells = missing_any_cell(df4) & after_stage3
    anova_n = len(after_stage3 - missing_cells)
    _row("subjects missing ≥ 1 cell of the 2×2",
         len(missing_cells), ids=missing_cells)
    print(f"  N available for RM-ANOVA: {anova_n}")

    # ── Summary ─────────────────────────────────────────────────────────────
    _hdr("SUMMARY (numbers for the methods section)")
    print(f"  Starting sample (attempted CWT)      : {n0}")
    print(f"  After stage 1 (physio/quality)       : {len(after_stage1)}"
          f"   (dropped {n0 - len(after_stage1)})")
    print(f"  After stage 2 (task perf + conf QC)  : {len(after_stage2)}"
          f"   (dropped {len(after_stage1) - len(after_stage2)})")
    print(f"  After stage 3 (RT / trial retention) : {len(after_stage3)}"
          f"   (dropped {len(after_stage2) - len(after_stage3)})")
    print(f"  Final analytic sample                : {len(after_stage3)}")
    print(f"  N for RM-ANOVA (2×2 cells)           : {anova_n}")

    print()
    print("Methods-section arithmetic check:")
    print(f"  {n0} - {n0 - len(after_stage1)} (stage 1) "
          f"- {len(after_stage1) - len(after_stage2)} (stage 2) "
          f"- {len(after_stage2) - len(after_stage3)} (stage 3) "
          f"= {len(after_stage3)}")


if __name__ == "__main__":
    main()
