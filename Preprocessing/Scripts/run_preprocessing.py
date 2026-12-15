###############################################################################
# MetaCardio — Run the full preprocessing
#
# Runs, in order:
#   1. Physio/preprocess_physio.py        -> physio_raw.csv, triggers.csv
#                                            + the physio exclusions in the log
#   2. Behaviour/preprocess_behaviour.py  -> triallevel.csv   (reads the log
#                                            written by 1, so that triallevel
#                                            and physio_raw hold the same
#                                            subjects)
#   3. compute_subject_level.py           -> subj_level.csv   (needs 1 + 2)
#   4. build_glmdata.py                   -> glmdata_*.csv    (needs 1 + 2)
#
# Usage (from the Scripts folder):
#   python run_preprocessing.py              # all steps
#   python run_preprocessing.py --from 3     # start at step 3
#   python run_preprocessing.py --only 2     # run a single step
#
# Each step runs as its own process, exactly as if run by hand, and the run
# stops at the first step that fails. Console output is also written to
# ../Logs/run_preprocessing_<timestamp>.log
###############################################################################

import argparse
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parent

STEPS = [
    ("Physio",        SCRIPTS_DIR / "Physio" / "preprocess_physio.py"),
    ("Behaviour",     SCRIPTS_DIR / "Behaviour" / "preprocess_behaviour.py"),
    ("Subject level", SCRIPTS_DIR / "compute_subject_level.py"),
    ("GLM data",      SCRIPTS_DIR / "build_glmdata.py"),
]


def main():
    parser = argparse.ArgumentParser(description="Run MetaCardio preprocessing")
    parser.add_argument("--from", dest="start", type=int, default=1,
                        help="first step to run (1-4)")
    parser.add_argument("--only", type=int, default=None,
                        help="run only this step (1-4)")
    args = parser.parse_args()

    first, last = (args.only, args.only) if args.only else (args.start, len(STEPS))
    if not (1 <= first <= last <= len(STEPS)):
        sys.exit(f"Steps must be between 1 and {len(STEPS)}")

    missing = [str(p) for _, p in STEPS if not p.exists()]
    if missing:
        sys.exit("Script(s) not found:\n  " + "\n  ".join(missing))

    logs_dir = SCRIPTS_DIR.parent / "Logs"
    logs_dir.mkdir(exist_ok=True)
    log_path = logs_dir / f"run_preprocessing_{datetime.now():%Y%m%d_%H%M%S}.log"

    t_total = time.time()
    with open(log_path, "w", encoding="utf-8") as log:
        def out(line=""):
            print(line, flush=True)
            log.write(line + "\n")
            log.flush()

        out(f"MetaCardio preprocessing — {datetime.now():%Y-%m-%d %H:%M}")
        out(f"Python: {sys.executable}")
        out(f"Log:    {log_path}")

        for i in range(first, last + 1):
            name, script = STEPS[i - 1]
            out("\n" + "=" * 70)
            out(f"Step {i}/{len(STEPS)}: {name}  ({script.relative_to(SCRIPTS_DIR)})")
            out("=" * 70)
            t0 = time.time()

            # Run in the script's own folder, as when started by hand;
            # stream its output to the console and the log
            proc = subprocess.Popen(
                [sys.executable, "-u", str(script)],
                cwd=script.parent,
                stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                text=True, encoding="utf-8", errors="replace",
            )
            for line in proc.stdout:
                out(line.rstrip("\n"))
            proc.wait()

            minutes = (time.time() - t0) / 60
            if proc.returncode != 0:
                out(f"\n!! Step {i} ({name}) FAILED (exit code {proc.returncode}) "
                    f"after {minutes:.1f} min. Later steps were not run.")
                out(f"   Fix it, then resume with: python run_preprocessing.py --from {i}")
                sys.exit(proc.returncode)
            out(f"\nStep {i} ({name}) done in {minutes:.1f} min")

        out("\n" + "=" * 70)
        out(f"All steps done in {(time.time() - t_total) / 60:.1f} min")
        out("Outputs are in Data/Processed/. Copy them to the analysis repo's Data/")
        out("folder, and delete the R .RData caches there before rerunning the R scripts.")


if __name__ == "__main__":
    main()