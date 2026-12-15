# Cardiac-confidence uncertainty — R analysis

Analysis pipeline for *Cardiac-confidence coupling is modulated by sensory but not higher-order uncertainty* (Hoogervorst, Everaerts, Bavato, Tyrer, Allen).

## Running the pipeline

Set the working directory to the `Analysis/` project root, then in R:

```r
source("MetaCardio_pipeline.R")
```

Each step can be turned off in the `run_steps` block at the top of `MetaCardio_pipeline.R`. Each script in `Scripts/` can also be sourced on its own.

The pipeline prints every value needed for reporting. It saves the reporting blocks to `Results/MetaCardio_reporting.txt` and the full console output to `Results/MetaCardio_pipeline_log.txt`.

`run_steps` is in dependency order, not name order: a step another step reads from disk comes first (`04a` before `04`, and `08` before `06`, which needs the window SDs that `08` writes).

Steps 06 to 10 cover the Psychophysiology reporting requirements (sample-size justification, effect sizes with intervals, measure reliability, confidence-ceiling check) and write one CSV each to `Results/`.

## Prerequisites

- The data deposit has been unpacked into `Data/` (see the repository README). The CSVs come from the Python preprocessing, where exclusions and cleaning happen.
- Participants are identified by the public codes `P001`–`P167` in every CSV and cache (see the Data section of the top-level README).
- R 4.6.1 (the version used for the analyses). R packages: dplyr, tidyr, tibble, stringr, purrr, ggplot2, patchwork, gghalves, ez, lme4, lmerTest, progressr, BayesFactor, rjags, coda, metaSDT (from GitHub: `remotes::install_github("craddm/metaSDT")`), brms, ordbetareg, cmdstanr (from `https://stan-dev.r-universe.dev`).
- CmdStan (`cmdstanr::install_cmdstan()`) and a C++ toolchain (Rtools on Windows), needed by brms for the Figure 2 models.
- JAGS (https://mcmc-jags.sourceforge.io), needed by rjags for the HMeta-d fits in `04a_mratio.R`.
- The pipeline stops and lists any missing R packages; set `install_missing <- TRUE` at the top of `MetaCardio_pipeline.R` to have it install them (gghalves comes from the CRAN archive, because it is no longer on CRAN).

## Layout

```
Analysis/
├── MetaCardio_pipeline.R            # runs the steps below, collects reporting output
├── Scripts/
│   ├── helpers.R                    # palette, theme, statistical + reporting helpers
│   ├── 01_behaviour.R               # Figure 2: brms multilevel models (probit SDT, lognormal RT, ordered-beta confidence) + frequentist checks
│   ├── 02_hr_timeseries.R           # Figure 3
│   ├── 03_coupling_permutation.R    # Figure 4 (+ Bayes factors for the null panels, logistic check of panel A, supp. within-stimulus figure)
│   ├── 04a_mratio.R                 # M-ratio: hierarchical HMeta-d + HMeta-d regressions on the Figure 5 covariates, MLE fits; writes Results/MetaCardio_mratio_*.csv
│   ├── 04_individual_differences.R  # Figure 5 from the 04a outputs (+ MLE and AUROC2 checks); writes Results/MetaCardio_subject_derived.csv
│   ├── HMeta-d/                     # HMeta-d toolbox (R port, Fleming 2017): trials2counts.R + JAGS models
│   ├── 05_supplementary.R           # Supplementary figure (emotion x HR) and table
│   ├── 05b_supp_volatility_cuevalidity.R  # Supplementary figure: rating-locked HR by volatility and cue validity
│   ├── 08_effectsizes.R             # Effect sizes and 95% CIs for every reported test; writes Results/MetaCardio_effectsizes.csv
│   ├── 06_sensitivity_power.R       # Sensitivity analysis (smallest detectable effects); writes Results/MetaCardio_sensitivity.csv
│   ├── 07_reliability.R             # Odd/even split-half reliability of the individual-difference measures; writes Results/MetaCardio_reliability.csv
│   ├── 09_ceiling_check.R           # Whether the HR x precision cluster survives dropping ceiling confidence ratings; writes Results/MetaCardio_ceiling_check.csv
│   ├── 10_hrv_companion.R           # RMSSD vs mean heart rate, and the M-ratio regression with mean HR as a covariate; writes Results/MetaCardio_hrv_companion.csv
│   └── check_brms_convergence.R     # Figure 2 convergence diagnostics per parameter class; run manually
├── Data/                            # NOT in this repository — unpack the Zenodo deposit here
├── Figures/                         # PNG outputs, 300 dpi (created by the pipeline)
└── Results/                         # reporting output (created by the pipeline)
```

## Caching

Long-running steps write a cache to `Data/`. Each cache stores a key next to the results: the MD5 checksum of every input CSV plus the settings the results depend on (number of permutations, seed, cluster thresholds, subset sizes, model formulas). The helpers are `cache_key()`, `cache_load()` and `cache_save()` in `Scripts/helpers.R`.

- If the stored key matches the current one, the cache is loaded and the computation is skipped.
- If anything differs, the script prints which fields changed (cached vs current value), ignores the cache, recomputes and writes a new cache. Caches written before keys were added have no key and are recomputed on the first run.
- A cache is written only after a fresh computation, so its file date shows when the results were computed.
- Deleting the file still forces a recomputation.

For a quick smoke test of a permutation script, set `options(metacardio.n_perm = 5)` before sourcing it. The permutation count is part of the key, so a normal run afterwards recomputes with 1000 permutations (and overwrites the small cache).

| Script | Cache | Contents | Key |
|---|---|---|---|
| `01_behaviour.R` | `brms/fig2_<panel>_iter<N>.rds` | the six Figure 2 brms fits | brms's own check (`file_refit = "on_change"`): refits when the data or Stan code change; the iteration count is in the file name. Not in the repository (about 1.8 GB) — deposited separately; put them back in `Data/brms/` to avoid refitting. |
| `02_hr_timeseries.R` | `MetaCardio_perm_hr_timeseries.RData` | 2 × 1000 sign-flip permutations | rating-start CSV, n_perm, both t thresholds, N participants, precision-subset rows, precision model formula, seed |
| `03_coupling_permutation.R` | `MetaCardio_perm_coupling.RData` | 5 × 1000 sign-flip permutations, with each null distribution | both CSVs, n_perm, seed, per panel: t threshold, subset rows, formula, term |
| `03_coupling_permutation.R` | `MetaCardio_perm_coupling_within_stim.RData` | 1000 sign-flip permutations for the supplementary within-stimulus test | rating-start CSV, n_perm, seed, t threshold, rows, formula |
| `09_ceiling_check.R` | `MetaCardio_perm_coupling_ceiling.RData` | 1000 sign-flip permutations of the Panel C test on trials rated below 95 | rating-start CSV, n_perm, seed, sides, ceiling cut, t threshold, rows, formula, term |
| `03_coupling_permutation.R` | `MetaCardio_logistic_accuracy.RData` | Panel A refit as a logistic mixed model per timebin (robustness check, no permutations) | face-onset CSV, formula, rows |
| `helpers.R` (`load_coupling_betas()`, used by 04a and 04) | `MetaCardio_coupling_betas_cache.RData` | per-participant coupling betas | rating-start CSV, coupling window, formulas |
| `04a_mratio.R` | `MetaCardio_mratio_fits.RData` | HMeta-d group fit, one regression fit per covariate, MLE fits | trial-level, subject-level and rating-start CSVs, number of bins and bin edges, MCMC settings, covariates, checksums of the two JAGS model files |
| `10_hrv_companion.R` | `MetaCardio_mratio_hrv_fits.RData` | HMeta-d regressions of log(M-ratio) on mean heart rate, alone and alongside ln(resting RMSSD) | trial-level, subject-level and physio CSVs, number of bins and bin edges, MCMC settings, covariate sets, checksums of the two JAGS model files |
| `05_supplementary.R` | `MetaCardio_perm_emotion_hr.RData` | 1000 sign-flip permutations (emotion × HR) | face-onset CSV, n_perm, t threshold, rows, model formula, emotion/precision factor levels, seed |
| `05b_supp_volatility_cuevalidity.R` | `MetaCardio_perm_hr_vol_cue_<subset>.RData` | 1000 sign-flip permutations for the volatility and cue-validity timecourses | rating-start CSV, n_perm, low-precision flag, t thresholds, rows, formula, seed |

## Palette

Defined in `Scripts/helpers.R`.

- High precision: `#3A3A3A` (dark grey)
- Low precision: `#9B1B1F` (deep red)
- Second level of the other contrasts (incorrect, invalid, volatile): `#5A7D9A` (blue-grey)
