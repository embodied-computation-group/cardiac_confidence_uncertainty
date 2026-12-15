###########################################################################
# MetaCardio — 07 Internal reliability of the individual-difference measures
#
# Psychophysiology asks papers that correlate individual differences to
# report the internal reliability of the physiological measures (e.g. an
# odd/even split) and of the other instruments. This script splits each
# participant's trials into odd and even trial numbers, recomputes every
# measure on each half, and correlates the halves.
#
#   Odd/even split-half reliability, Spearman-Brown corrected, with a
#   percentile bootstrap 95% CI over participants, for:
#     - HR-confidence coupling strength (low-precision trials), defined
#       exactly as in 04: the mean HR_z coefficient of
#       confidence_z ~ HR_z + accuracy across the -0.5 to 1.0 s bins
#     - Type-2 AUROC (low-precision trials)
#     - d' (low-precision trials)
#     - MLE M-ratio (low-precision trials), flagged as noisy
#
#   Then the ceiling each pair of reliabilities puts on an observable
#   correlation, sqrt(rel_x * rel_y), and the disattenuated correlation
#   r / sqrt(rel_x * rel_y) with a bootstrap CI. The disattenuated values
#   are SUPPLEMENTARY: they are what the correlation would be between
#   perfectly reliable measures, they are not estimates of the observed
#   relationship, and they inflate with noisy measures.
#
# Resting RMSSD is a single 14-minute recording from a separate session and
# its beat-level data are not in this project (the preprocessing reads them
# from an external derivatives path), so no split-half reliability can be
# computed for it; this is stated in the report rather than estimated.
# The study used no questionnaires, so there are no other instruments.
#
# Trials are split by the odd/even value of trial_number, which is the
# presentation order within each participant's session.
#
# Data:     Data/MetaCardio_cwt_glmdata_ratingstart.csv
#           Data/MetaCardio_cwt_triallevel.csv
#           Data/MetaCardio_cwt_subj_level.csv
#           Results/MetaCardio_mratio_mle.csv  (full-sample MLE M-ratios)
# Requires: Scripts/helpers.R; Scripts/HMeta-d/trials2counts.R; metaSDT;
#           04a_mratio.R must have run
# Output:   Results/MetaCardio_reliability.csv
###########################################################################

rm(list = ls())
set.seed(123)

# Libraries + shared helpers ----------------------------------------------
library(tidyr)
library(purrr)
library(tibble)
library(metaSDT)
source(file.path("Scripts", "helpers.R"))
source(file.path("Scripts", "HMeta-d", "trials2counts.R"))

N_RATINGS   <- 4                             # as in 04a
CONF_BREAKS <- c(-Inf, 25, 50, 75, Inf)      # as in 04a
MIN_TRIALS_PER_ACCURACY <- 5                 # as in 04

###########################################################################
# Load data ---------------------------------------------------------------
###########################################################################

glmdata_ratingstart <- read.csv(file.path("Data", "MetaCardio_cwt_glmdata_ratingstart.csv"),
                                stringsAsFactors = FALSE)
trialdata <- read.csv(file.path("Data", "MetaCardio_cwt_triallevel.csv"),
                      stringsAsFactors = FALSE)
master    <- read.csv(file.path("Data", "MetaCardio_cwt_subj_level.csv"),
                      stringsAsFactors = FALSE)

mle_path <- file.path("Results", "MetaCardio_mratio_mle.csv")
if (!file.exists(mle_path))
  stop("Missing ", mle_path, ". Run Scripts/04a_mratio.R first.")
mratio_mle_full <- read.csv(mle_path, stringsAsFactors = FALSE)

stopifnot("trial_number" %in% names(trialdata),
          "trial_number" %in% names(glmdata_ratingstart))

half_of <- function(trial_number) ifelse(trial_number %% 2 == 1, "odd", "even")

###########################################################################
# 1. Coupling strength ----------------------------------------------------
# The definition in helpers.R: HR and confidence z-scored within
# participant over ALL of that participant's trials, then one OLS per
# participant x timebin on low-precision trials only, averaged over the
# -0.5 to 1.0 s bins. The split changes which trials enter the OLS, not the
# scaling, so each half is the same measure computed on half the data.
###########################################################################

coupling_scaled <- glmdata_ratingstart %>%
  mutate(precision = factor(precision, levels = c("low", "high"))) %>%
  group_by(sID) %>%
  mutate(HR_z         = scale(HR_baseline_corrected)[, 1],
         confidence_z = scale(confidence)[, 1]) %>%
  ungroup() %>%
  filter(!is.na(HR_z), !is.na(confidence_z), !is.na(accuracy), !is.na(precision),
         as.character(precision) == "low")

coupling_half <- function(which_half) {
  d <- if (is.null(which_half)) coupling_scaled else
    coupling_scaled %>% filter(half_of(trial_number) == which_half)
  participant_window_betas(
    d, as.formula(COUPLING_FORMULAS[["single"]]), "HR_z",
    window = c(COUPLING_WINDOW_START, COUPLING_WINDOW_END)) %>%
    filter(included) %>%
    select(sID, beta)
}

cat("Coupling strength: full sample and the two halves...\n")
coupling_full <- coupling_half(NULL)  %>% rename(coupling_full = beta)
coupling_odd  <- coupling_half("odd")  %>% rename(coupling_odd  = beta)
coupling_even <- coupling_half("even") %>% rename(coupling_even = beta)

###########################################################################
# 2. AUROC2, d' and MLE M-ratio -------------------------------------------
# The same definitions as 04 (AUROC2, d') and 04a (M-ratio bins and MLE
# fit), applied to each half.
###########################################################################

type2_auroc <- function(df) {
  cc <- df$confidence[df$accuracy == 1]
  ci <- df$confidence[df$accuracy == 0]
  if (length(cc) < MIN_TRIALS_PER_ACCURACY ||
      length(ci) < MIN_TRIALS_PER_ACCURACY) return(NA_real_)
  w <- suppressWarnings(wilcox.test(cc, ci, exact = FALSE))
  as.numeric(w$statistic) / (length(cc) * length(ci))
}

# d' as in 04: happy = signal, log-linear corrected rates. The minimum
# trial count is halved for a half (10 instead of 20), so that a
# participant is not dropped simply because a half has fewer trials.
compute_dprime <- function(df, min_trials = 20) {
  n_sig   <- sum(df$stimID == 2)
  n_noise <- sum(df$stimID == 1)
  if (n_sig == 0 || n_noise == 0 || nrow(df) < min_trials) return(NA_real_)
  H <- (sum(df$stimID == 2 & df$resp2 == 2) + 0.5) / (n_sig   + 1)
  F <- (sum(df$stimID == 1 & df$resp2 == 2) + 0.5) / (n_noise + 1)
  qnorm(H) - qnorm(F)
}

low_trials <- trialdata %>%
  filter(!is.na(confidence), !is.na(response), !is.na(face_outcome),
         !is.na(accuracy), !is.na(precision), tolower(precision) == "low") %>%
  mutate(stimID = face_outcome + 1,
         resp2  = response + 1,
         rating = cut(confidence, CONF_BREAKS, labels = FALSE),
         half   = half_of(trial_number))

# The MLE meta-d' fit is an unconstrained optimisation over the type-2
# criteria, and on a half (about 63 trials, so several response cells are
# empty or near-empty) its optimiser routinely warns. The warnings are
# expected and uninformative one by one, so they are counted rather than
# printed, and the count goes into the report as the reason M-ratio
# reliability is flagged as noisy.
mle_warnings <- new.env()
mle_warnings$n <- 0L

mle_mratio <- function(df) {
  if (nrow(df) < 20) return(NA_real_)
  counts <- tryCatch(trials2counts(df$face_outcome, df$response, df$rating,
                                   N_RATINGS), error = function(e) NULL)
  if (is.null(counts)) return(NA_real_)
  fit <- withCallingHandlers(
    tryCatch(fit_meta_d_MLE(as.numeric(counts[[1]]), as.numeric(counts[[2]]),
                            add_constant = TRUE), error = function(e) NULL),
    warning = function(w) {
      mle_warnings$n <- mle_warnings$n + 1L
      invokeRestart("muffleWarning")
    })
  if (is.null(fit)) return(NA_real_)
  fit$M_ratio[1]
}

measures_for <- function(df, min_trials_dprime) {
  df %>%
    group_by(sID) %>%
    group_modify(~ tibble(auroc2 = type2_auroc(.x),
                          dprime = compute_dprime(.x, min_trials_dprime),
                          mratio = mle_mratio(.x))) %>%
    ungroup()
}

cat("AUROC2, d' and MLE M-ratio: the two halves...\n")
half_odd  <- measures_for(low_trials %>% filter(half == "odd"),  10)
half_even <- measures_for(low_trials %>% filter(half == "even"), 10)

# Full-sample values: AUROC2 and d' recomputed here with the 04 settings,
# M-ratio taken from 04a's output
full_meas <- measures_for(low_trials, 20) %>%
  select(sID, auroc2_full = auroc2, dprime_full = dprime) %>%
  left_join(mratio_mle_full %>% select(sID, mratio_full = m_ratio_mle), by = "sID")

###########################################################################
# Participant table -------------------------------------------------------
###########################################################################

subj <- master %>%
  transmute(sID, rmssd_log = log(HRV_RMSSD_rest)) %>%
  full_join(full_meas,     by = "sID") %>%
  full_join(coupling_full, by = "sID") %>%
  full_join(coupling_odd,  by = "sID") %>%
  full_join(coupling_even, by = "sID") %>%
  full_join(half_odd  %>% rename(auroc2_odd  = auroc2, dprime_odd  = dprime,
                                 mratio_odd  = mratio), by = "sID") %>%
  full_join(half_even %>% rename(auroc2_even = auroc2, dprime_even = dprime,
                                 mratio_even = mratio), by = "sID")

###########################################################################
# Reliabilities -----------------------------------------------------------
# Split-half r between the two halves, Spearman-Brown corrected to full
# test length, with a percentile bootstrap CI over participants.
###########################################################################

MEASURES <- list(
  coupling = list(label = "HR-confidence coupling (low precision)",
                  odd = "coupling_odd", even = "coupling_even",
                  full = "coupling_full"),
  auroc2   = list(label = "Type-2 AUROC (low precision)",
                  odd = "auroc2_odd", even = "auroc2_even",
                  full = "auroc2_full"),
  dprime   = list(label = "d' (low precision)",
                  odd = "dprime_odd", even = "dprime_even",
                  full = "dprime_full"),
  mratio   = list(label = "MLE M-ratio (low precision) [noisy]",
                  odd = "mratio_odd", even = "mratio_even",
                  full = "mratio_full")
)

# Spearman-Brown corrected split-half reliability of one measure
rel_of <- function(d, odd, even) {
  ok <- is.finite(d[[odd]]) & is.finite(d[[even]])
  if (sum(ok) < 4) return(NA_real_)
  spearman_brown(cor(d[[odd]][ok], d[[even]][ok]))
}

rel_table <- map_dfr(names(MEASURES), function(nm) {
  m  <- MEASURES[[nm]]
  ok <- is.finite(subj[[m$odd]]) & is.finite(subj[[m$even]])
  d  <- subj[ok, ]
  r_half <- cor(d[[m$odd]], d[[m$even]])
  # bootstrap over participants, recomputing the split-half r each time
  bs <- boot_ci_pairs(d[[m$odd]], d[[m$even]],
                      function(a, b) spearman_brown(cor(a, b)))
  tibble(measure      = nm,
         label        = m$label,
         n            = nrow(d),
         r_split_half = r_half,
         reliability  = spearman_brown(r_half),
         rel_lo       = bs[["lo"]],
         rel_hi       = bs[["hi"]],
         odd_M  = mean(d[[m$odd]]),  odd_SD  = sd(d[[m$odd]]),
         even_M = mean(d[[m$even]]), even_SD = sd(d[[m$even]]))
})

rel_lookup <- setNames(rel_table$reliability, rel_table$measure)

###########################################################################
# Attenuation ceiling and disattenuated correlations ----------------------
# SUPPLEMENTARY. Resting RMSSD has no reliability estimate here, so its
# pairs are corrected for the metacognitive measure only; with rel <= 1,
# that is a LOWER bound on the disattenuated value.
###########################################################################

CORR_PAIRS <- list(
  list(label = "Coupling beta (low precision) vs AUROC2",
       x = "coupling_full", y = "auroc2_full",
       rel_x = "coupling", rel_y = "auroc2"),
  list(label = "Coupling beta (low precision) vs MLE M-ratio",
       x = "coupling_full", y = "mratio_full",
       rel_x = "coupling", rel_y = "mratio"),
  list(label = "ln(resting RMSSD) vs AUROC2",
       x = "rmssd_log", y = "auroc2_full",
       rel_x = NA_character_, rel_y = "auroc2"),
  list(label = "ln(resting RMSSD) vs MLE M-ratio",
       x = "rmssd_log", y = "mratio_full",
       rel_x = NA_character_, rel_y = "mratio")
)

# One bootstrap over participants per pair, recomputing the observed r, both
# reliabilities and the disattenuated r in each resample, so the CI carries
# the uncertainty in the reliabilities as well.
disattenuated_row <- function(pr, R = BOOT_R, seed = 123) {
  need <- c(pr$x, pr$y)
  rels <- c(pr$rel_x, pr$rel_y)
  half_cols <- unlist(lapply(rels[!is.na(rels)], function(nm)
    c(MEASURES[[nm]]$odd, MEASURES[[nm]]$even)))
  d <- subj[complete.cases(subj[, c(need, half_cols)]), , drop = FALSE]
  n <- nrow(d)

  rel_from <- function(dd, nm) {
    if (is.na(nm)) return(1)              # unknown reliability: treated as 1
    m <- MEASURES[[nm]]
    spearman_brown(cor(dd[[m$odd]], dd[[m$even]]))
  }

  # The correction needs both reliabilities to be positive: a split-half r
  # at or below zero gives a Spearman-Brown reliability at or below zero,
  # and sqrt(rel_x * rel_y) is then undefined. That happens in a share of
  # the bootstrap resamples whenever a reliability is close to zero, so
  # those resamples are counted and reported rather than silently dropped.
  defined <- function(rx, ry)
    is.finite(rx) && is.finite(ry) && rx > 0 && ry > 0

  r_obs   <- cor(d[[pr$x]], d[[pr$y]])
  rx      <- rel_from(d, pr$rel_x)
  ry      <- rel_from(d, pr$rel_y)
  ceiling <- if (defined(rx, ry)) max_observable_r(rx, ry) else NA_real_
  r_dis   <- if (defined(rx, ry)) disattenuate_r(r_obs, rx, ry) else NA_real_

  set.seed(seed)
  bs <- vapply(seq_len(R), function(i) {
    j    <- sample.int(n, n, replace = TRUE)
    dd   <- d[j, , drop = FALSE]
    rx_b <- rel_from(dd, pr$rel_x)
    ry_b <- rel_from(dd, pr$rel_y)
    if (!defined(rx_b, ry_b)) return(NA_real_)
    r_b <- suppressWarnings(cor(dd[[pr$x]], dd[[pr$y]]))
    if (!is.finite(r_b)) return(NA_real_)
    disattenuate_r(r_b, rx_b, ry_b)
  }, numeric(1))
  n_undefined <- sum(!is.finite(bs))

  tibble(pair = pr$label, n = n,
         r_observed = r_obs,
         rel_x = rx, rel_x_known = !is.na(pr$rel_x),
         rel_y = ry, rel_y_known = !is.na(pr$rel_y),
         max_observable_r = ceiling,
         r_disattenuated = r_dis,
         r_dis_lo = unname(quantile(bs, 0.025, na.rm = TRUE)),
         r_dis_hi = unname(quantile(bs, 0.975, na.rm = TRUE)),
         boot_undefined = n_undefined,
         boot_undefined_pct = 100 * n_undefined / R)
}

cat("Disattenuated correlations (bootstrap over participants)...\n")
disatt_table <- map_dfr(CORR_PAIRS, disattenuated_row)

###########################################################################
# Output ------------------------------------------------------------------
###########################################################################

reliability_out <- bind_rows(
  rel_table %>%
    transmute(section = "split-half reliability", item = label, n,
              statistic = "Spearman-Brown reliability", value = reliability,
              lo = rel_lo, hi = rel_hi,
              note = sprintf("raw odd-even r = %.3f; odd M = %.4f (SD %.4f), even M = %.4f (SD %.4f)",
                             r_split_half, odd_M, odd_SD, even_M, even_SD)),
  disatt_table %>%
    transmute(section = "attenuation ceiling", item = pair, n,
              statistic = "max observable r = sqrt(rel_x * rel_y)",
              value = max_observable_r, lo = NA_real_, hi = NA_real_,
              note = sprintf("rel_x = %.3f (%s), rel_y = %.3f (%s)",
                             rel_x, ifelse(rel_x_known, "estimated", "unknown, set to 1"),
                             rel_y, ifelse(rel_y_known, "estimated", "unknown, set to 1"))),
  disatt_table %>%
    transmute(section = "disattenuated correlation (supplementary)", item = pair,
              n, statistic = "r / sqrt(rel_x * rel_y)",
              value = r_disattenuated, lo = r_dis_lo, hi = r_dis_hi,
              note = sprintf("observed r = %.3f; %.1f%% of bootstrap resamples undefined (a reliability <= 0)",
                             r_observed, boot_undefined_pct))
)

dir.create("Results", showWarnings = FALSE)
write.csv(reliability_out, file.path("Results", "MetaCardio_reliability.csv"),
          row.names = FALSE)

###########################################################################
# Reporting ---------------------------------------------------------------
###########################################################################

report_header("REPORTING — Internal reliability of the individual-difference measures")
cat("Trials are split by the odd/even value of trial_number (presentation\n")
cat("order within the session). Each measure is recomputed on each half with\n")
cat("the definition the paper uses, the halves are correlated, and the\n")
cat("correlation is Spearman-Brown corrected to full test length:\n")
cat("  reliability = 2 r / (1 + r)\n")
cat("The CI is a percentile bootstrap over participants (10,000 resamples,\n")
cat("seed 123), recomputing the split-half correlation in each resample.\n\n")

report_subheader("Split-half reliability")
rel_show <- rel_table %>%
  transmute(Measure = label, N = n,
            `Odd-even r` = sprintf("%.3f", r_split_half),
            `Reliability (SB)` = sprintf("%.3f", reliability),
            `95% CI` = sprintf("[%.3f, %.3f]", rel_lo, rel_hi)) %>%
  as.data.frame()
old_width <- options(width = 220)
print(rel_show, row.names = FALSE, right = FALSE)
options(old_width)
cat("\n  A half has about 63 low-precision trials, so these are reliabilities\n")
cat("  of half-length measures corrected up to full length, and the MLE\n")
cat("  M-ratio in particular is estimated from very few trials per half:\n")
cat(sprintf("  optimiser warnings across all half-sample MLE meta-d' fits: %d.\n",
            mle_warnings$n))
cat("  Its reliability is flagged as noisy because of how few trials each\n")
cat("  half gives the fit, not because the fits failed, and it should not be\n")
cat("  read as a property of the M-ratio the paper reports: that one is\n")
cat("  hierarchical and fitted on all of a participant's trials at once.\n\n")

report_subheader("Resting RMSSD and the other instruments")
cat("  Resting RMSSD comes from a single 14-minute resting-state recording in\n")
cat("  a separate session. The beat-level data for that scan are not in this\n")
cat("  project -- the preprocessing reads a summary table from an external\n")
cat("  derivatives path (see Preprocessing/Scripts/config.py, REST_HRV_PATH)\n")
cat("  and only the RMSSD value per participant is carried into\n")
cat("  MetaCardio_cwt_subj_level.csv. A first-half/second-half split of that\n")
cat("  recording is therefore not possible here, and no reliability is\n")
cat("  estimated for it. The study used no questionnaires or other\n")
cat("  instruments, so there are none to report.\n\n")

report_subheader("Attenuation ceiling and disattenuated correlations (supplementary)")
cat("  Ceiling on an observable correlation: sqrt(rel_x * rel_y).\n")
cat("  Disattenuated correlation (Spearman, 1904): r / sqrt(rel_x * rel_y),\n")
cat("  with a bootstrap CI that recomputes r and both reliabilities in each\n")
cat("  resample. Where a reliability is unknown (resting RMSSD) it is set to\n")
cat("  1, which makes the ceiling an upper bound and the disattenuated r a\n")
cat("  LOWER bound.\n")
cat("  These are supplementary: a disattenuated r is what the correlation\n")
cat("  would be between perfectly reliable measures, not an estimate of the\n")
cat("  relationship between the measures actually used, and it grows without\n")
cat("  limit as the reliabilities fall.\n\n")
dis_show <- disatt_table %>%
  transmute(Pair = pair, N = n,
            `Observed r` = sprintf("%.3f", r_observed),
            rel_x = sprintf("%.3f%s", rel_x, ifelse(rel_x_known, "", "*")),
            rel_y = sprintf("%.3f%s", rel_y, ifelse(rel_y_known, "", "*")),
            `Max observable r` = sprintf("%.3f", max_observable_r),
            `Disattenuated r` = sprintf("%.3f [%.3f, %.3f]",
                                        r_disattenuated, r_dis_lo, r_dis_hi),
            `Undefined resamples` = sprintf("%.1f%%", boot_undefined_pct)) %>%
  as.data.frame()
old_width <- options(width = 250)
print(dis_show, row.names = FALSE, right = FALSE)
options(old_width)
cat("\n  * reliability unknown, set to 1 (see above).\n")
cat("  N here is smaller than in the published correlations: a row needs both\n")
cat("  halves of each measure as well as the full-sample values, so the\n")
cat("  observed r in this table is computed on that subsample and differs\n")
cat("  slightly from the one reported under Figure 5.\n")
cat("  A disattenuated r or CI bound outside [-1, 1] is arithmetically\n")
cat("  possible and means the correction is not informative at these\n")
cat("  reliabilities; it is not a correlation.\n")
cat("  'Undefined resamples' is the share of bootstrap resamples in which a\n")
cat("  reliability came out at or below zero, so the correction had no value.\n")
cat("  A large share is itself the finding: the measure's reliability is not\n")
cat("  distinguishable from zero, and the disattenuated correlation is then\n")
cat("  not estimable rather than large.\n\n")

cat(sprintf("Written: %s (%d rows)\n\n",
            file.path("Results", "MetaCardio_reliability.csv"),
            nrow(reliability_out)))
