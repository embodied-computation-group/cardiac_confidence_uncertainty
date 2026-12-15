###########################################################################
# MetaCardio — 06 Sensitivity analysis (sample-size justification)
#
# Psychophysiology asks for a power analysis or another sample-size
# justification, especially where null effects are reported. The sample was
# already collected when these analyses were planned, so an a priori power
# analysis is not the right instrument: what follows is a SENSITIVITY
# analysis, i.e. the smallest effect each test could have detected with 80%
# power at alpha = .05, two-sided. Nothing here is post hoc power: no power
# is computed at an observed effect size.
#
#   1. Correlations (the individual-difference analyses): the smallest
#      detectable r at N = 160 (resting-HRV analyses) and N = 167 (coupling
#      analyses), plus the power each N has at r = .1, .2 and .3.
#   2. The per-participant window-mean tests behind the null Bayes factors
#      (Supp Table 2): the smallest detectable dz at N = 167, and the same
#      effect in the raw beta units of each window, using the observed
#      between-participant SD of that window mean.
#   3. The trial-level mixed models at each timebin: the smallest beta a
#      single bin could detect, from the observed standard errors. This is
#      an uncorrected single-bin figure and therefore a LOWER bound on what
#      the cluster-corrected test needs; the cluster tests themselves are
#      not covered by a simulation (see the limitations note below).
#   4. The HMeta-d regressions: the smallest standardised beta the
#      posterior could separate from zero, from the width of the 95% HDI.
#
# Formulas:
#   Correlations: power as in pwr.r.test() (Cohen, 1988) -- the critical r
#     is Fisher-z transformed and compared with z(rho) + rho / (2 (n - 1)),
#     scaled by sqrt(n - 3).
#   One-sample t: power from the noncentral t distribution with
#     ncp = dz sqrt(n), df = n - 1.
#   Single-bin regression coefficient: the smallest beta detectable at 80%
#     power is (z(.975) + z(.80)) x SE = 2.802 x SE (normal approximation;
#     the mixed-model Satterthwaite df are in the thousands here).
#
# Data:     Results/MetaCardio_effectsizes.csv   (window means and SDs, 08)
#           Results/MetaCardio_mratio_summary.csv (HMeta-d posteriors, 04a)
#           Data/MetaCardio_perm_coupling.RData   (per-bin SEs, 03)
#           Data/MetaCardio_perm_hr_timeseries.RData (per-bin SEs, 02)
# Requires: Scripts/helpers.R; 02, 03, 04a and 08 must have run
# Output:   Results/MetaCardio_sensitivity.csv
###########################################################################

rm(list = ls())
set.seed(123)

# Libraries + shared helpers ----------------------------------------------
library(tidyr)
library(purrr)
library(tibble)
source(file.path("Scripts", "helpers.R"))

ALPHA  <- 0.05
POWER  <- 0.80
N_HRV  <- 160   # participants with resting HRV
N_FULL <- 167   # participants in the analysed sample

# The smallest beta a single two-sided test at `POWER` can detect, given its
# standard error: (z(1 - alpha/2) + z(POWER)) x SE
Z_FACTOR <- qnorm(1 - ALPHA / 2) + qnorm(POWER)

rows <- list()
add_row <- function(...) rows[[length(rows) + 1]] <<- tibble(...)

###########################################################################
# 1. Correlations ---------------------------------------------------------
###########################################################################

cor_sens <- map_dfr(c(N_HRV, N_FULL), function(n) {
  tibble(n = n,
         r_detectable_80 = r_detectable(n, POWER, ALPHA),
         power_at_r10    = power_r(0.10, n, ALPHA),
         power_at_r20    = power_r(0.20, n, ALPHA),
         power_at_r30    = power_r(0.30, n, ALPHA))
})

for (i in seq_len(nrow(cor_sens))) {
  s <- cor_sens[i, ]
  add_row(analysis = sprintf("Correlation, N = %d", s$n),
          family = "Pearson correlation", n = s$n,
          quantity = "smallest detectable r (80% power, two-sided alpha .05)",
          value = s$r_detectable_80, unit = "r",
          observed = NA_real_, observed_unit = NA_character_,
          note = sprintf("power at r = .1/.2/.3: %.3f / %.3f / %.3f",
                         s$power_at_r10, s$power_at_r20, s$power_at_r30))
}

###########################################################################
# 2. Window-mean tests (Supp Table 2) -------------------------------------
# The between-participant SD of each window mean and the observed mean come
# from Results/MetaCardio_effectsizes.csv (08), so there is one definition
# of these windows in the project.
###########################################################################

es_path <- file.path("Results", "MetaCardio_effectsizes.csv")
if (!file.exists(es_path))
  stop("Missing ", es_path, ". Run Scripts/08_effectsizes.R first.")
es <- read.csv(es_path, stringsAsFactors = FALSE)

window_rows <- es %>%
  filter(grepl("null window", analysis)) %>%
  select(analysis, unit, n, mean, sd, ci_lo_t, ci_hi_t, dz,
         window_start, window_end, n_bins)

if (nrow(window_rows) == 0)
  stop("No null-window rows found in ", es_path)

dz_min <- dz_detectable(N_FULL, POWER, ALPHA)

window_sens <- window_rows %>%
  mutate(
    dz_detectable_80   = dz_min,
    beta_detectable_80 = dz_min * sd,
    observed_mean      = mean,
    # how far the observed mean falls short of the detectable effect
    ratio_observed     = abs(mean) / (dz_min * sd),
    # whether the observed interval rules the detectable effect out in the
    # direction the observed mean points
    ci_excludes        = ifelse(mean >= 0,
                                ci_hi_t <  dz_min * sd,
                                ci_lo_t > -dz_min * sd)
  )

add_row(analysis = "Window-mean one-sample t test", family = "one-sample t",
        n = N_FULL,
        quantity = "smallest detectable dz (80% power, two-sided alpha .05)",
        value = dz_min, unit = "dz",
        observed = NA_real_, observed_unit = NA_character_,
        note = "applies to every per-participant window mean at N = 167")

for (i in seq_len(nrow(window_sens))) {
  s <- window_sens[i, ]
  add_row(analysis = s$analysis, family = "one-sample t", n = s$n,
          quantity = "smallest detectable effect in raw beta units (80% power)",
          value = s$beta_detectable_80, unit = s$unit,
          observed = s$observed_mean, observed_unit = s$unit,
          note = sprintf("between-participant SD = %.4f; observed mean is %.2f x the detectable effect; observed 95%% CI [%.4f, %.4f]",
                         s$sd, s$ratio_observed, s$ci_lo_t, s$ci_hi_t))
}

###########################################################################
# 3. Trial-level mixed models, per bin ------------------------------------
# The smallest coefficient a single timebin could detect, from the observed
# standard errors. Uncorrected for the cluster test, so a lower bound.
###########################################################################

load_cache_objects <- function(path, what) {
  if (!file.exists(path))
    stop("Missing ", path, ". Run the pipeline steps 02-03 first.")
  e <- new.env()
  load(path, envir = e)
  missing <- setdiff(what, ls(e))
  if (length(missing) > 0)
    stop(path, " does not contain: ", paste(missing, collapse = ", "))
  mget(what, envir = e)
}

coupling <- load_cache_objects(
  file.path("Data", "MetaCardio_perm_coupling.RData"),
  c("results_accuracy", "results_rs_perm", "results_prec_perm",
    "results_cue_perm", "results_vol_perm"))
hr_ts <- load_cache_objects(
  file.path("Data", "MetaCardio_perm_hr_timeseries.RData"),
  c("results_prec_rs"))

bin_specs <- list(
  list(key = "results_accuracy",  res = coupling$results_accuracy,
       label = "HR -> accuracy (per bin, face-locked)",
       unit = "beta: P(correct) per SD of HR"),
  list(key = "results_rs_perm",   res = coupling$results_rs_perm,
       label = "HR -> confidence (per bin)",
       unit = "beta: SD of confidence per SD of HR"),
  list(key = "results_prec_perm", res = coupling$results_prec_perm,
       label = "HR x precision (per bin)",
       unit = "beta: difference in coupling slope"),
  list(key = "results_cue_perm",  res = coupling$results_cue_perm,
       label = "HR x cue validity (per bin)",
       unit = "beta: difference in coupling slope"),
  list(key = "results_vol_perm",  res = coupling$results_vol_perm,
       label = "HR x block volatility (per bin)",
       unit = "beta: difference in coupling slope"),
  list(key = "results_prec_rs",   res = hr_ts$results_prec_rs,
       label = "Precision effect on HR (per bin)",
       unit = "BPM")
)

bin_sens <- map_dfr(bin_specs, function(b) {
  se <- b$res$se[is.finite(b$res$se)]
  be <- b$res$beta[is.finite(b$res$beta)]
  tibble(label = b$label, unit = b$unit, n_bins = length(se),
         se_median = median(se), se_min = min(se), se_max = max(se),
         beta_detectable_median = Z_FACTOR * median(se),
         beta_detectable_best   = Z_FACTOR * min(se),
         beta_observed_max_abs  = max(abs(be)))
})

for (i in seq_len(nrow(bin_sens))) {
  s <- bin_sens[i, ]
  add_row(analysis = s$label, family = "trial-level LMM, single bin",
          n = N_FULL,
          quantity = "smallest detectable beta at the median-SE bin (80% power, uncorrected)",
          value = s$beta_detectable_median, unit = s$unit,
          observed = s$beta_observed_max_abs,
          observed_unit = s$unit,
          note = sprintf("%d bins; SE median %.4f (range %.4f-%.4f); best bin detects %.4f; UNCORRECTED single-bin figure, a lower bound for the cluster test",
                         s$n_bins, s$se_median, s$se_min, s$se_max,
                         s$beta_detectable_best))
}

###########################################################################
# 4. HMeta-d regressions --------------------------------------------------
# The posterior of beta (change in log M-ratio per SD of the covariate) is
# roughly symmetric, so the half-width of its 95% HDI is the smallest shift
# that would move the HDI off zero. That assumes the posterior width does
# not change much as beta moves, which holds while the covariate's
# information about beta is unchanged.
###########################################################################

mratio_path <- file.path("Results", "MetaCardio_mratio_summary.csv")
if (!file.exists(mratio_path))
  stop("Missing ", mratio_path, ". Run Scripts/04a_mratio.R first.")
mratio <- read.csv(mratio_path, stringsAsFactors = FALSE)

beta_rows <- mratio %>% filter(model == "regression", parameter == "mu_beta1")

hmetad_sens <- beta_rows %>%
  transmute(
    covariate, n,
    beta = mean, hdi_low, hdi_high, BF01,
    hdi_width      = hdi_high - hdi_low,
    hdi_half_width = (hdi_high - hdi_low) / 2,
    # the same shift expressed as a multiplicative change in M-ratio
    mratio_factor  = exp((hdi_high - hdi_low) / 2)
  )

for (i in seq_len(nrow(hmetad_sens))) {
  s <- hmetad_sens[i, ]
  add_row(analysis = sprintf("HMeta-d regression: log(M-ratio) ~ %s", s$covariate),
          family = "HMeta-d regression (JAGS)", n = s$n,
          quantity = "smallest standardised beta separable from zero (95% HDI half-width)",
          value = s$hdi_half_width, unit = "log M-ratio per SD of covariate",
          observed = s$beta, observed_unit = "log M-ratio per SD of covariate",
          note = sprintf("posterior beta = %.3f, 95%% HDI [%.3f, %.3f] (width %.3f); BF01 = %s; a beta of this size would multiply M-ratio by %.3f per SD",
                         s$beta, s$hdi_low, s$hdi_high, s$hdi_width,
                         fmt_bf(s$BF01), s$mratio_factor))
}

###########################################################################
# Output ------------------------------------------------------------------
###########################################################################

sensitivity <- bind_rows(rows)

dir.create("Results", showWarnings = FALSE)
write.csv(sensitivity, file.path("Results", "MetaCardio_sensitivity.csv"),
          row.names = FALSE)

###########################################################################
# Reporting ---------------------------------------------------------------
###########################################################################

report_header("REPORTING — Sensitivity analysis (sample-size justification)")
cat("The sample was collected before these analyses were planned, so this is\n")
cat("a sensitivity analysis, not an a priori power analysis: it gives the\n")
cat("smallest effect each test could detect with 80% power at a two-sided\n")
cat("alpha of .05. No power is computed at an observed effect size.\n\n")
cat("N = 167 analysed; N = 160 for the analyses that need resting HRV.\n\n")

report_subheader("1. Correlations")
cor_show <- cor_sens %>%
  transmute(N = n,
            `Smallest r at 80% power` = sprintf("%.3f", r_detectable_80),
            `Power at r = .10` = sprintf("%.3f", power_at_r10),
            `Power at r = .20` = sprintf("%.3f", power_at_r20),
            `Power at r = .30` = sprintf("%.3f", power_at_r30)) %>%
  as.data.frame()
print(cor_show, row.names = FALSE, right = FALSE)
cat("\n  Formula: power as in pwr.r.test() (Cohen, 1988); see the header of\n")
cat("  this script. Two-sided, alpha = .05.\n\n")

report_subheader("2. Per-participant window means (Supp Table 2)")
cat(sprintf("  Smallest detectable dz at N = %d, 80%% power: %.3f\n", N_FULL, dz_min))
cat("  Translated into the raw units of each window using that window's\n")
cat("  observed between-participant SD. The observed means are near zero;\n")
cat("  they are shown for comparison, not to compute power from.\n\n")
win_show <- window_sens %>%
  transmute(Window = sub(" \\(null window\\)", "", analysis),
            Bins   = sprintf("%.2f to %.2f s", window_start, window_end),
            SD     = sprintf("%.4f", sd),
            `Detectable effect` = sprintf("%.4f", beta_detectable_80),
            `Observed mean`     = sprintf("%.4f", observed_mean),
            `Observed 95% CI`   = sprintf("[%.4f, %.4f]", ci_lo_t, ci_hi_t),
            `Observed / detectable` = sprintf("%.2f", ratio_observed),
            `CI rules it out`       = ifelse(ci_excludes, "yes", "no")) %>%
  as.data.frame()
old_width <- options(width = 220)
print(win_show, row.names = FALSE, right = FALSE)
options(old_width)
cat("\n  Read as: a true effect of the size in 'Detectable effect' would have\n")
cat("  been found 80% of the time. The observed means are a fraction of it.\n")
cat("  'CI rules it out' says whether the observed 95% CI excludes an effect\n")
cat("  that large in the direction the observed mean points; where it says no,\n")
cat("  an effect of the detectable size is still inside the interval, and the\n")
cat("  Bayes factor is the stronger statement about that null.\n\n")

report_subheader("3. Trial-level mixed models, single bin (uncorrected)")
cat(sprintf("  Smallest detectable coefficient = %.3f x SE at 80%% power,\n", Z_FACTOR))
cat("  two-sided alpha = .05 (normal approximation). This is the sensitivity\n")
cat("  of ONE timebin with no correction for testing many bins, so it is a\n")
cat("  lower bound on what the cluster-corrected test needs.\n\n")
bin_show <- bin_sens %>%
  transmute(Analysis = label, Bins = n_bins,
            `SE (median)` = sprintf("%.4f", se_median),
            `Detectable beta (median SE)` = sprintf("%.4f", beta_detectable_median),
            `Detectable beta (best bin)`  = sprintf("%.4f", beta_detectable_best),
            `Largest |observed beta|`     = sprintf("%.4f", beta_observed_max_abs)) %>%
  as.data.frame()
old_width <- options(width = 220)
print(bin_show, row.names = FALSE, right = FALSE)
options(old_width)
cat("\n")

report_subheader("4. HMeta-d regressions")
cat("  The smallest standardised beta the posterior could separate from zero,\n")
cat("  taken as the half-width of the 95% HDI (the posterior is close to\n")
cat("  symmetric, so a beta of that size would put the HDI just off zero).\n\n")
hm_show <- hmetad_sens %>%
  transmute(Covariate = covariate, N = n,
            Beta = sprintf("%.3f", beta),
            `95% HDI` = sprintf("[%.3f, %.3f]", hdi_low, hdi_high),
            `HDI half-width` = sprintf("%.3f", hdi_half_width),
            `M-ratio factor per SD` = sprintf("%.3f", mratio_factor),
            BF01 = vapply(BF01, fmt_bf, "")) %>%
  as.data.frame()
old_width <- options(width = 220)
print(hm_show, row.names = FALSE, right = FALSE)
options(old_width)
cat("\n")

report_subheader("What this does NOT cover")
cat("  The cluster-based permutation tests are covered here only by the\n")
cat("  window-mean approximation (section 2) and the uncorrected single-bin\n")
cat("  figures (section 3). A simulation-based sensitivity analysis for the\n")
cat("  trial-level interaction terms -- generating data under a known\n")
cat("  interaction and rerunning the full cluster test -- was not run: each\n")
cat("  cluster test is about five hours of compute, so a simulation with\n")
cat("  enough replications per effect size is not feasible here. The\n")
cat("  sensitivity of the cluster tests is therefore not quantified.\n\n")

cat(sprintf("Written: %s (%d rows)\n\n",
            file.path("Results", "MetaCardio_sensitivity.csv"), nrow(sensitivity)))
