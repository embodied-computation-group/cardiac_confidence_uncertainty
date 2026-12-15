###########################################################################
# MetaCardio — 08 Effect sizes and confidence intervals
#
# Psychophysiology asks for an effect size AND a confidence interval
# alongside every p value. This script collects them in one place and
# writes one row per test to Results/MetaCardio_effectsizes.csv.
#
#   1. The cluster-based results, as a participant-level effect size: each
#      participant's mean beta across the bins the cluster test flagged
#      (one OLS per participant x bin, no random effect), then the group
#      mean with a t-based and a bootstrap 95% CI and Cohen's dz.
#        - HR -> confidence              (Fig 4B cluster)
#        - HR x precision                (Fig 4C cluster)
#        - precision effect on HR        (Fig 3C cluster; BPM, not betas)
#   2. The null windows, the same way over a fixed summary window rather
#      than a cluster: HR -> accuracy (0 to 3.5 s), HR x cue validity and
#      HR x block volatility (-0.5 to 1.0 s). These are the windows the
#      Bayes factors in 03_coupling_permutation.R are computed on, and the
#      means and SDs printed here reproduce the ones printed there.
#   3. The individual-difference correlations with their 95% CIs.
#   4. The Supp Table behavioural tests with an interval on both effect
#      sizes: Cohen's dz with the exact noncentral-t CI, and the
#      rank-biserial r with a percentile bootstrap CI.
#
# Note on the cluster effect sizes: the cluster test itself is a test of a
# trial-level mixed model at each timebin, so there is no single "effect
# size of the cluster". The participant-level mean beta is a summary of the
# same quantity that can carry an interval; it is not the number the
# cluster p value was computed from.
#
# Data:     Data/MetaCardio_cwt_glmdata_ratingstart.csv
#           Data/MetaCardio_cwt_glmdata_faceon.csv
#           Data/MetaCardio_cwt_triallevel.csv
#           Data/MetaCardio_cwt_subj_level.csv
#           Data/MetaCardio_perm_coupling.RData      (cluster bins, 03)
#           Data/MetaCardio_perm_hr_timeseries.RData (cluster bins, 02)
#           Results/MetaCardio_subject_derived.csv   (from 04)
# Requires: Scripts/helpers.R; 02, 03 and 04 must have run
# Output:   Results/MetaCardio_effectsizes.csv
###########################################################################

rm(list = ls())
set.seed(123)

# Libraries + shared helpers ----------------------------------------------
library(tidyr)
library(purrr)
library(tibble)
library(stringr)
source(file.path("Scripts", "helpers.R"))

# The windows the null-result Bayes factors in 03 use
WINDOW_ACC <- c(0, 3.5)      # face-locked, post-stimulus epoch
WINDOW_RS  <- c(-0.5, 1.0)   # rating-scale-locked, where coupling peaks

###########################################################################
# Load data and the cluster definitions -----------------------------------
###########################################################################

glmdata_ratingstart <- read.csv(file.path("Data", "MetaCardio_cwt_glmdata_ratingstart.csv"),
                                stringsAsFactors = FALSE)
glmdata_faceon      <- read.csv(file.path("Data", "MetaCardio_cwt_glmdata_faceon.csv"),
                                stringsAsFactors = FALSE)
trialdata           <- read.csv(file.path("Data", "MetaCardio_cwt_triallevel.csv"),
                                stringsAsFactors = FALSE)
master              <- read.csv(file.path("Data", "MetaCardio_cwt_subj_level.csv"),
                                stringsAsFactors = FALSE)

# The same subsets as 03 (helpers.R)
glmdata_rs  <- scale_glmdata(glmdata_ratingstart)
glmdata_fo  <- scale_glmdata(glmdata_faceon)
glmdata_int <- scale_glmdata_interactions(glmdata_ratingstart)

glmdata_cue <- glmdata_int %>%
  filter(precision == "low", BlockVolatility == "stable", !is.na(cue_validity))
glmdata_vol <- glmdata_int %>%
  filter(precision == "low", BlockType != 1)

# The same subset as 02
glmdata_rs_prec <- glmdata_ratingstart %>%
  mutate(precision = factor(precision, levels = c("high", "low"))) %>%
  filter(!is.na(HR_baseline_corrected), !is.na(precision))

# Cluster bins, read from the permutation caches so the effect size is
# averaged over exactly the bins the published tests flagged
load_cache_objects <- function(path, what) {
  if (!file.exists(path))
    stop("Missing ", path, ". Run the pipeline steps 02-04 first.")
  e <- new.env()
  load(path, envir = e)
  missing <- setdiff(what, ls(e))
  if (length(missing) > 0)
    stop(path, " does not contain: ", paste(missing, collapse = ", "))
  mget(what, envir = e)
}

coupling_cache <- load_cache_objects(
  file.path("Data", "MetaCardio_perm_coupling.RData"),
  c("results_rs_perm", "results_prec_perm"))
hr_cache <- load_cache_objects(
  file.path("Data", "MetaCardio_perm_hr_timeseries.RData"),
  c("results_prec_rs"))

bins_rs      <- significant_bins(coupling_cache$results_rs_perm)
bins_prec    <- significant_bins(coupling_cache$results_prec_perm)
bins_hr_prec <- significant_bins(hr_cache$results_prec_rs)

###########################################################################
# Row builders ------------------------------------------------------------
###########################################################################

fmt_ci <- function(lo, hi, digits = 3)
  sprintf("[%.*f, %.*f]", digits, lo, digits, hi)

# One row of the effect-size table from a vector of per-participant values
es_row <- function(x, analysis, quantity, unit, source,
                   window = c(NA_real_, NA_real_), n_bins = NA_integer_,
                   bins_from = NA_character_) {
  m  <- mean_ci_dz(x)
  bs <- boot_ci(x, mean)
  # dz against zero is the paired dz of x against a vector of zeros, so the
  # same noncentral-t interval applies
  dc <- d_paired_ci(x, rep(0, length(x)))
  tibble(
    analysis        = analysis,
    quantity        = quantity,
    unit            = unit,
    n               = as.integer(m[["n"]]),
    mean            = m[["mean"]],
    sd              = m[["sd"]],
    ci_lo_t         = m[["lo"]],
    ci_hi_t         = m[["hi"]],
    ci_lo_boot      = bs[["lo"]],
    ci_hi_boot      = bs[["hi"]],
    dz              = m[["dz"]],
    dz_lo           = dc[["lo"]],
    dz_hi           = dc[["hi"]],
    t               = m[["t"]],
    df              = m[["df"]],
    p               = m[["p"]],
    window_start    = window[1],
    window_end      = window[2],
    n_bins          = n_bins,
    bins_from       = bins_from,
    source          = source
  )
}

# Per-participant mean beta over a set of bins, then one row
beta_row <- function(data, formula, term, bins, analysis, quantity, unit,
                     source, bins_from) {
  if (length(bins) == 0)
    stop("No bins for ", analysis)
  b <- participant_window_betas(data, as.formula(formula), term,
                                window = range(bins))
  x <- b$beta[b$included]
  cat(sprintf("  %-42s bins %5.2f to %5.2f (%d) | N = %3d (dropped %d) | M = %.4f, SD = %.4f\n",
              analysis, min(bins), max(bins), length(bins),
              length(x), sum(!b$included), mean(x), sd(x)))
  es_row(x, analysis, quantity, unit, source,
         window = range(bins), n_bins = length(bins), bins_from = bins_from)
}

###########################################################################
# 1. Cluster-based results ------------------------------------------------
###########################################################################

cat("\nParticipant-level betas over the significant cluster bins:\n")

row_rs <- beta_row(
  glmdata_rs, "confidence_z ~ HR_z + accuracy + precision", "HR_z", bins_rs,
  "HR -> confidence (Fig 4B cluster)",
  "mean beta of HR_z on confidence_z",
  "SD of confidence per SD of HR (both within participant)",
  "03_coupling_permutation.R", "Fig 4B significant cluster")

row_prec <- beta_row(
  glmdata_int,
  "confidence_z ~ HR_z * precision + cue_validity + accuracy",
  "HR_z:precisionlow", bins_prec,
  "HR x precision (Fig 4C cluster)",
  "mean beta of HR_z:precisionlow on confidence_z",
  "difference in coupling slope, low minus high precision",
  "03_coupling_permutation.R", "Fig 4C significant cluster")

row_hr_prec <- beta_row(
  glmdata_rs_prec, "HR_baseline_corrected ~ precision", "precisionlow",
  bins_hr_prec,
  "Precision effect on HR (Fig 3C cluster)",
  "mean low-minus-high difference in baseline-corrected HR",
  "BPM", "02_hr_timeseries.R", "Fig 3C significant cluster")

###########################################################################
# 2. Null windows ---------------------------------------------------------
###########################################################################

cat("\nParticipant-level betas over the null summary windows:\n")

row_acc <- beta_row(
  glmdata_fo, "accuracy ~ HR_z + confidence_z + precision", "HR_z",
  sort(unique(glmdata_fo$timepoint[glmdata_fo$timepoint >= WINDOW_ACC[1] &
                                   glmdata_fo$timepoint <= WINDOW_ACC[2]])),
  "HR -> accuracy (null window)",
  "mean beta of HR_z on accuracy",
  "proportion correct per SD of HR", "03_coupling_permutation.R",
  "fixed window 0 to 3.5 s after face onset")

row_cue <- beta_row(
  glmdata_cue, "confidence_z ~ HR_z * cue_validity + accuracy",
  "HR_z:cue_validityinvalid",
  sort(unique(glmdata_cue$timepoint[glmdata_cue$timepoint >= WINDOW_RS[1] &
                                    glmdata_cue$timepoint <= WINDOW_RS[2]])),
  "HR x cue validity (null window)",
  "mean beta of HR_z:cue_validityinvalid on confidence_z",
  "difference in coupling slope, invalid minus valid",
  "03_coupling_permutation.R", "fixed window -0.5 to 1.0 s")

row_vol <- beta_row(
  glmdata_vol, "confidence_z ~ HR_z * BlockVolatility + accuracy",
  "HR_z:BlockVolatilityvolatile",
  sort(unique(glmdata_vol$timepoint[glmdata_vol$timepoint >= WINDOW_RS[1] &
                                    glmdata_vol$timepoint <= WINDOW_RS[2]])),
  "HR x block volatility (null window)",
  "mean beta of HR_z:BlockVolatilityvolatile on confidence_z",
  "difference in coupling slope, volatile minus stable",
  "03_coupling_permutation.R", "fixed window -0.5 to 1.0 s")

###########################################################################
# 3. Individual-difference correlations -----------------------------------
# Recomputed from the participant table 04 writes, so these are the same
# correlations 04 reports; here they go into the table with their CIs.
###########################################################################

derived_path <- file.path("Results", "MetaCardio_subject_derived.csv")
if (!file.exists(derived_path))
  stop("Missing ", derived_path, ". Run Scripts/04_individual_differences.R first.")
derived <- read.csv(derived_path, stringsAsFactors = FALSE) %>%
  left_join(master %>% transmute(sID, rmssd_log = log(HRV_RMSSD_rest)), by = "sID")

cor_row <- function(x, y, analysis, source) {
  ok <- complete.cases(x, y)
  ct <- cor.test(x[ok], y[ok])
  tibble(analysis = analysis, quantity = "Pearson r", unit = "correlation",
         n = sum(ok), mean = unname(ct$estimate), sd = NA_real_,
         ci_lo_t = ct$conf.int[1], ci_hi_t = ct$conf.int[2],
         ci_lo_boot = NA_real_, ci_hi_boot = NA_real_, dz = NA_real_,
         t = unname(ct$statistic), df = unname(ct$parameter), p = ct$p.value,
         window_start = NA_real_, window_end = NA_real_,
         n_bins = NA_integer_, bins_from = NA_character_, source = source)
}

cor_rows <- bind_rows(
  cor_row(derived$beta_low, derived$auroc2_low,
          "Coupling beta (low precision) vs AUROC2", "04_individual_differences.R"),
  cor_row(derived$rmssd_log, derived$auroc2_low,
          "ln(resting RMSSD) vs AUROC2", "04_individual_differences.R"),
  cor_row(derived$beta_low, derived$m_ratio_mle,
          "Coupling beta (low precision) vs MLE M-ratio", "04_individual_differences.R"),
  cor_row(derived$rmssd_log, derived$m_ratio_mle,
          "ln(resting RMSSD) vs MLE M-ratio", "04_individual_differences.R")
)

# The partial correlations (controlling d'), which carry their own CI
partial_row <- function(x, y, covar, analysis) {
  pc <- partial_cor_test(x, y, covar)
  tibble(analysis = analysis, quantity = "partial Pearson r (d' controlled)",
         unit = "correlation", n = pc$n, mean = pc$estimate, sd = NA_real_,
         ci_lo_t = pc$conf.int[1], ci_hi_t = pc$conf.int[2],
         ci_lo_boot = NA_real_, ci_hi_boot = NA_real_, dz = NA_real_,
         t = NA_real_, df = pc$parameter, p = pc$p.value,
         window_start = NA_real_, window_end = NA_real_,
         n_bins = NA_integer_, bins_from = NA_character_,
         source = "04_individual_differences.R")
}

ok_beta  <- complete.cases(derived$beta_low,  derived$auroc2_low, derived$d_prime_low)
ok_rmssd <- complete.cases(derived$rmssd_log, derived$auroc2_low, derived$d_prime_low)
cor_rows <- bind_rows(
  cor_rows,
  partial_row(derived$beta_low[ok_beta], derived$auroc2_low[ok_beta],
              derived$d_prime_low[ok_beta],
              "Coupling beta vs AUROC2, partial on d'"),
  partial_row(derived$rmssd_log[ok_rmssd], derived$auroc2_low[ok_rmssd],
              derived$d_prime_low[ok_rmssd],
              "ln(resting RMSSD) vs AUROC2, partial on d'")
)

###########################################################################
# 4. Supp Table behavioural tests -----------------------------------------
# The same subsets as 05_supplementary.R. Both effect sizes are reported
# for every row, each with its interval, whichever test was run.
###########################################################################

recode_cue <- function(x) factor(recode(as.character(x), `1` = "Valid", `2` = "Invalid"),
                                 levels = c("Valid", "Invalid"))
recode_vol <- function(x) factor(recode(as.character(x), `0` = "Stable", `1` = "Volatile"),
                                 levels = c("Stable", "Volatile"))

trials_prec <- trialdata %>%
  filter(!is.na(precision)) %>%
  mutate(cond = factor(str_to_title(precision), levels = c("High", "Low")))
trials_cue <- trialdata %>%
  filter(precision == "low", BlockVolatility == 0, cue_validity %in% c(1, 2)) %>%
  mutate(cond = recode_cue(cue_validity))
trials_vol <- trialdata %>%
  filter(precision == "low", BlockType != 1, BlockVolatility %in% c(0, 1)) %>%
  mutate(cond = recode_vol(BlockVolatility))

behav_specs <- list(
  list(label = "Sensory precision", data = trials_prec),
  list(label = "Cue validity",      data = trials_cue),
  list(label = "Block volatility",  data = trials_vol)
)
dv_labels <- c(RT_perception = "RT (s)", accuracy = "Accuracy")

behav_rows <- map_dfr(behav_specs, function(m) {
  map_dfr(names(dv_labels), function(dv) {
    subj <- m$data %>%
      filter(!is.na(.data[[dv]])) %>%
      group_by(sID, cond) %>%
      summarise(mean_dv = mean(.data[[dv]]), .groups = "drop")
    lv   <- levels(subj$cond)
    wide <- subj %>%
      pivot_wider(names_from = cond, values_from = mean_dv) %>%
      filter(!is.na(.data[[lv[1]]]), !is.na(.data[[lv[2]]]))
    x <- wide[[lv[2]]]; y <- wide[[lv[1]]]     # level 2 - level 1, as in compare_two()
    res  <- paired_test(x, y)
    dci  <- d_paired_ci(x, y)
    rci  <- boot_ci_pairs(x, y, rank_biserial_r)
    diff <- x - y
    tt   <- t.test(x, y, paired = TRUE)
    # computed before tibble(), whose data mask would resolve `mean` to the
    # column being defined in the same call
    bs   <- boot_ci(diff, mean)
    tibble(
      analysis   = sprintf("Supp Table: %s, %s", m$label, dv_labels[[dv]]),
      quantity   = sprintf("%s minus %s", lv[2], lv[1]),
      unit       = if (dv == "RT_perception") "s" else "proportion correct",
      n          = length(x),
      mean       = mean(diff), sd = sd(diff),
      ci_lo_t    = unname(tt$conf.int[1]), ci_hi_t = unname(tt$conf.int[2]),
      ci_lo_boot = bs[["lo"]],
      ci_hi_boot = bs[["hi"]],
      dz         = dci[["d"]],
      dz_lo      = dci[["lo"]], dz_hi = dci[["hi"]],
      rank_biserial    = rci[["est"]],
      rank_biserial_lo = rci[["lo"]], rank_biserial_hi = rci[["hi"]],
      t          = unname(tt$statistic), df = unname(tt$parameter),
      p          = tt$p.value,
      test_run   = if (grepl("Wilcoxon", res$label)) "Wilcoxon" else "paired t",
      test_label = res$label,
      source     = "05_supplementary.R"
    )
  })
})

###########################################################################
# Output ------------------------------------------------------------------
###########################################################################

effectsizes <- bind_rows(
  row_rs, row_prec, row_hr_prec, row_acc, row_cue, row_vol,
  cor_rows, behav_rows
)

dir.create("Results", showWarnings = FALSE)
write.csv(effectsizes, file.path("Results", "MetaCardio_effectsizes.csv"),
          row.names = FALSE)

###########################################################################
# Reporting ---------------------------------------------------------------
###########################################################################

report_header("REPORTING — Effect sizes and confidence intervals")
cat("Formulas used here:\n")
cat("  Cohen's dz = M / SD of the per-participant values (for a paired\n")
cat("    contrast, M and SD of the differences x - y). Its CI inverts the\n")
cat("    noncentral t distribution (df = n - 1) for the noncentrality\n")
cat("    parameter and divides by sqrt(n) (Steiger & Fouladi, 1997).\n")
cat("  Rank-biserial r (Kerby, 2014) = (sum of positive ranks - sum of\n")
cat("    negative ranks) / (sum of all ranks), on the non-zero differences;\n")
cat("    CI by percentile bootstrap over participants (10,000 resamples).\n")
cat("  Bootstrap CIs of a mean: percentile bootstrap over participants\n")
cat("    (10,000 resamples, seed 123).\n")
cat("  Pearson r: Fisher-z CI (as cor.test()); partial r residualises both\n")
cat("    variables on the covariate, df = n - 3.\n\n")

report_subheader("1. Cluster results as participant-level effect sizes")
cat("  Each participant's mean beta across the bins the cluster test flagged\n")
cat("  (one OLS per participant x bin). The cluster p values are unchanged;\n")
cat("  these are a summary of the same quantity that can carry an interval.\n\n")
for (r in list(row_rs, row_prec, row_hr_prec)) {
  cat(sprintf("  %s\n", r$analysis))
  cat(sprintf("    Bins: %.2f to %.2f s (%d bins), N = %d\n",
              r$window_start, r$window_end, r$n_bins, r$n))
  cat(sprintf("    M = %.4f, SD = %.4f  (%s)\n", r$mean, r$sd, r$unit))
  cat(sprintf("    95%% CI %s (t-based) | %s (bootstrap)\n",
              fmt_ci(r$ci_lo_t, r$ci_hi_t, 4), fmt_ci(r$ci_lo_boot, r$ci_hi_boot, 4)))
  cat(sprintf("    dz = %.3f, 95%% CI %s; t(%.0f) = %.2f, %s\n\n",
              r$dz, fmt_ci(r$dz_lo, r$dz_hi), r$df, r$t, fmt_p(r$p)))
}

report_subheader("2. Null windows")
cat("  Fixed summary windows, the same ones the Bayes factors in 03 use, so\n")
cat("  the means and SDs here reproduce the ones printed there.\n\n")
for (r in list(row_acc, row_cue, row_vol)) {
  cat(sprintf("  %s\n", r$analysis))
  cat(sprintf("    Window: %.2f to %.2f s (%d bins), N = %d\n",
              r$window_start, r$window_end, r$n_bins, r$n))
  cat(sprintf("    M = %.4f, SD = %.4f  (%s)\n", r$mean, r$sd, r$unit))
  cat(sprintf("    95%% CI %s (t-based) | %s (bootstrap)\n",
              fmt_ci(r$ci_lo_t, r$ci_hi_t, 4), fmt_ci(r$ci_lo_boot, r$ci_hi_boot, 4)))
  cat(sprintf("    dz = %.3f, 95%% CI %s; t(%.0f) = %.2f, %s\n\n",
              r$dz, fmt_ci(r$dz_lo, r$dz_hi), r$df, r$t, fmt_p(r$p)))
}

report_subheader("3. Individual-difference correlations with 95% CIs")
for (i in seq_len(nrow(cor_rows))) {
  r <- cor_rows[i, ]
  cat(sprintf("  %-46s r(%.0f) = %.3f, %s, 95%% CI %s\n",
              r$analysis, r$df, r$mean, fmt_p(r$p),
              fmt_ci(r$ci_lo_t, r$ci_hi_t)))
}
cat("\n")

report_subheader("4. Supp Table behavioural tests, both effect sizes with intervals")
cat("  The test actually run (paired t or Wilcoxon, chosen by Shapiro-Wilk on\n")
cat("  the differences) is named in the last column; both effect sizes are\n")
cat("  given for every row so that each has an interval.\n\n")
behav_show <- behav_rows %>%
  transmute(
    Test        = analysis,
    Contrast    = quantity,
    Delta       = sprintf("%.4f %s", mean, unit),
    CI_delta    = sprintf("[%.4f, %.4f]", ci_lo_t, ci_hi_t),
    dz          = sprintf("%.3f %s", dz, fmt_ci(dz_lo, dz_hi)),
    rank_bis_r  = sprintf("%.3f %s", rank_biserial,
                          fmt_ci(rank_biserial_lo, rank_biserial_hi)),
    N           = n,
    Test_run    = test_run
  ) %>%
  as.data.frame()
old_width <- options(width = 250)
print(behav_show, row.names = FALSE, right = FALSE)
options(old_width)
cat("\n")
cat("  A rank-biserial r of exactly -1 or 1 means every participant's\n")
cat("  difference went the same way; its bootstrap CI then sits on that\n")
cat("  bound, which is the correct interval and not a formatting fault.\n\n")

cat(sprintf("Written: %s (%d rows)\n\n",
            file.path("Results", "MetaCardio_effectsizes.csv"), nrow(effectsizes)))
