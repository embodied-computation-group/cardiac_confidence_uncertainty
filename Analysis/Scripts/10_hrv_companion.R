###########################################################################
# MetaCardio — 10 HRV companion analyses
#
# Two questions a reader of the resting-HRV analysis will ask.
#
#   1. Does resting RMSSD track mean heart rate? RMSSD and heart rate are
#      not independent (a slower heart leaves more room for beat-to-beat
#      variation), so the correlation is reported with its 95% CI.
#      WHAT IS AVAILABLE: resting RMSSD comes from a separate resting-state
#      session, but only the RMSSD value per participant was carried into
#      this project; the resting beat series, and therefore resting mean
#      heart rate, are not here (the preprocessing reads a summary table
#      from an external derivatives path -- see REST_HRV_PATH in
#      Preprocessing/Scripts/config.py). Mean heart rate is therefore taken
#      from the ECG recorded during the task, over artifact- and break-free
#      beats, exactly as the Figure 3 descriptives define it. Task RMSSD is
#      also in the subject-level file, so the within-session pair
#      (ln(task RMSSD), task mean HR) is reported as well.
#
#   2. Does the null result for resting HRV survive adding mean heart rate
#      as a covariate? The HMeta-d regression of log(M-ratio) on
#      ln(resting RMSSD) is refitted with mean heart rate alongside it
#      (a second regressor with the same N(0, 1) prior), and mean heart
#      rate is also fitted on its own as a reference.
#
#   Respiration was not recorded in this study, so no respiratory control
#   analysis is possible. None is attempted.
#
# This is a separate model rather than an extension of 04a_mratio.R, so the
# published fits and their cache are untouched.
#
# Data:     Data/MetaCardio_cwt_physio_raw.csv   (beats, for mean HR)
#           Data/MetaCardio_cwt_subj_level.csv   (RMSSD rest and task)
#           Data/MetaCardio_cwt_triallevel.csv   (M-ratio counts)
# Requires: Scripts/helpers.R
#           Scripts/HMeta-d/trials2counts.R
#           Scripts/HMeta-d/Bayes_metad_group_regress_nodp.txt
#           Scripts/HMeta-d/Bayes_metad_group_regress2_nodp.txt
#           JAGS + rjags
# Output:   Results/MetaCardio_hrv_companion.csv
# Cache:    Data/MetaCardio_mratio_hrv_fits.RData
###########################################################################

rm(list = ls())
set.seed(123)

# Libraries + shared helpers ----------------------------------------------
library(tidyr)
library(purrr)
library(tibble)
library(rjags)
library(coda)
source(file.path("Scripts", "helpers.R"))

hmetad_dir <- file.path("Scripts", "HMeta-d")
source(file.path(hmetad_dir, "trials2counts.R"))

# Settings, the same as 04a_mratio.R --------------------------------------
N_RATINGS   <- 4
CONF_BREAKS <- c(-Inf, 25, 50, 75, Inf)
MCMC        <- c(n_chains  = 3,
                 n_burn    = getOption("metacardio.mcmc_burn", 1000),
                 n_iter    = getOption("metacardio.mcmc_iter", 10000),
                 seed_base = 122)
MODEL_REGR  <- file.path(hmetad_dir, "Bayes_metad_group_regress_nodp.txt")
MODEL_REGR2 <- file.path(hmetad_dir, "Bayes_metad_group_regress2_nodp.txt")

trials_path <- file.path("Data", "MetaCardio_cwt_triallevel.csv")
subj_path   <- file.path("Data", "MetaCardio_cwt_subj_level.csv")
physio_path <- file.path("Data", "MetaCardio_cwt_physio_raw.csv")

###########################################################################
# Load data ---------------------------------------------------------------
###########################################################################

trialdata <- read.csv(trials_path, stringsAsFactors = FALSE)
master    <- read.csv(subj_path,   stringsAsFactors = FALSE)
physio    <- read.csv(physio_path, stringsAsFactors = FALSE)

# Mean task heart rate, defined exactly as in 02_hr_timeseries.R
hr_subj <- physio %>%
  filter(artifact_flag == 0, break_flag == 0, !is.na(instantaneous_HR)) %>%
  group_by(sID) %>%
  summarise(mean_HR = mean(instantaneous_HR, na.rm = TRUE), .groups = "drop")

subj <- master %>%
  transmute(sID,
            rmssd_rest     = HRV_RMSSD_rest,
            rmssd_rest_log = log(HRV_RMSSD_rest),
            rmssd_task     = HRV_RMSSD_task,
            rmssd_task_log = log(HRV_RMSSD_task)) %>%
  left_join(hr_subj, by = "sID")

###########################################################################
# 1. RMSSD and mean heart rate --------------------------------------------
###########################################################################

cor_pairs <- list(
  list(label = "ln(resting RMSSD) vs mean task HR",
       x = "rmssd_rest_log", y = "mean_HR",
       note = "RMSSD from the resting-state session, HR from the task ECG"),
  list(label = "ln(task RMSSD) vs mean task HR",
       x = "rmssd_task_log", y = "mean_HR",
       note = "both from the task ECG (same session)"),
  list(label = "ln(resting RMSSD) vs ln(task RMSSD)",
       x = "rmssd_rest_log", y = "rmssd_task_log",
       note = "the two RMSSD measures, for reference")
)

cor_results <- map_dfr(cor_pairs, function(pr) {
  ok <- complete.cases(subj[[pr$x]], subj[[pr$y]])
  ct <- cor.test(subj[[pr$x]][ok], subj[[pr$y]][ok])
  bf <- bf01_cor(subj[[pr$x]][ok], subj[[pr$y]][ok])
  tibble(pair = pr$label, n = sum(ok), r = unname(ct$estimate),
         ci_lo = ct$conf.int[1], ci_hi = ct$conf.int[2],
         t = unname(ct$statistic), df = unname(ct$parameter), p = ct$p.value,
         BF01_medium = bf[["medium"]], note = pr$note)
})

###########################################################################
# 2. HMeta-d regressions with mean heart rate -----------------------------
###########################################################################

low <- trialdata %>%
  filter(tolower(precision) == "low", !is.na(confidence),
         !is.na(response), !is.na(face_outcome)) %>%
  mutate(rating = cut(confidence, CONF_BREAKS, labels = FALSE))

stopifnot(all(low$face_outcome %in% c(0, 1)),
          all(low$response     %in% c(0, 1)),
          all(low$rating       %in% seq_len(N_RATINGS)))

subjects <- sort(unique(low$sID))
counts_list <- lapply(subjects, function(s) {
  d <- low[low$sID == s, ]
  trials2counts(d$face_outcome, d$response, d$rating, N_RATINGS)
})
nR_S1 <- sapply(counts_list, function(x) as.numeric(x[[1]]))
nR_S2 <- sapply(counts_list, function(x) as.numeric(x[[2]]))

covariates <- tibble(sID = subjects) %>%
  left_join(subj %>% select(sID, rmssd_rest_log, mean_HR), by = "sID")

# The same type-1 parameters and data list as 04a_mratio.R
type1_params <- function(nR_S1, nR_S2) {
  nR  <- nrow(nR_S1) / 2
  adj <- 1 / (2 * nR)
  t(sapply(seq_len(ncol(nR_S1)), function(j) {
    s1  <- nR_S1[, j] + adj
    s2  <- nR_S2[, j] + adj
    HR  <- sum(s2[(nR + 1):(2 * nR)]) / sum(s2)
    FAR <- sum(s1[(nR + 1):(2 * nR)]) / sum(s1)
    c(d1 = qnorm(HR) - qnorm(FAR), c1 = -0.5 * (qnorm(HR) + qnorm(FAR)))
  }))
}

hmetad_data <- function(nR_S1, nR_S2) {
  t1 <- type1_params(nR_S1, nR_S2)
  list(d1 = t1[, "d1"], c1 = t1[, "c1"], nsubj = ncol(nR_S1),
       counts = cbind(t(nR_S1), t(nR_S2)),
       nratings = N_RATINGS, Tol = 1e-05)
}

run_jags <- function(model_file, data, monitor) {
  inits <- lapply(seq_len(MCMC[["n_chains"]]), function(i)
    list(.RNG.name = "base::Mersenne-Twister",
         .RNG.seed = MCMC[["seed_base"]] + i))
  m <- jags.model(model_file, data = data, inits = inits,
                  n.chains = MCMC[["n_chains"]], quiet = TRUE)
  update(m, n.iter = MCMC[["n_burn"]])
  coda.samples(m, variable.names = monitor, n.iter = MCMC[["n_iter"]])
}

# The three fits:
#   hr_only      log(M-ratio) ~ mean HR
#   rmssd_plus_hr log(M-ratio) ~ ln(resting RMSSD) + mean HR
# Both regressors are z-scored over the participants in that fit, as in 04a,
# so a beta is the change in log(M-ratio) per SD of its covariate.
FIT_SPECS <- list(
  hr_only = list(
    label = "log(M-ratio) ~ mean task HR",
    covs  = "mean_HR",
    model = MODEL_REGR,
    pars  = c("mu_beta1")),
  rmssd_plus_hr = list(
    label = "log(M-ratio) ~ ln(resting RMSSD) + mean task HR",
    covs  = c("rmssd_rest_log", "mean_HR"),
    model = MODEL_REGR2,
    pars  = c("mu_beta1", "mu_beta2"))
)

hrv_cache <- file.path("Data", "MetaCardio_mratio_hrv_fits.RData")
hrv_key   <- cache_key(
  trials      = trials_path,
  subj        = subj_path,
  physio      = physio_path,
  n_ratings   = N_RATINGS,
  conf_breaks = CONF_BREAKS,
  mcmc        = MCMC,
  fits        = lapply(FIT_SPECS, function(f) f$covs),
  model_regr  = unname(tools::md5sum(MODEL_REGR)),
  model_regr2 = unname(tools::md5sum(MODEL_REGR2)),
  counts_code = unname(tools::md5sum(file.path(hmetad_dir, "trials2counts.R")))
)

if (!cache_load(hrv_cache, hrv_key)) {
  hrv_fits <- lapply(names(FIT_SPECS), function(nm) {
    f    <- FIT_SPECS[[nm]]
    keep <- complete.cases(covariates[, f$covs, drop = FALSE])
    data <- hmetad_data(nR_S1[, keep, drop = FALSE], nR_S2[, keep, drop = FALSE])
    cov_raw <- covariates[keep, f$covs, drop = FALSE]
    if (length(f$covs) == 1) {
      data$cov <- as.numeric(scale(cov_raw[[1]]))
    } else {
      data$cov1 <- as.numeric(scale(cov_raw[[1]]))
      data$cov2 <- as.numeric(scale(cov_raw[[2]]))
    }
    cat(sprintf("Fitting HMeta-d regression: %s (%d participants)...\n",
                f$label, sum(keep)))
    set.seed(123)
    list(fit      = run_jags(f$model, data,
                             c("mu_logMratio", "sigma_logMratio", f$pars)),
         n        = sum(keep),
         covs     = f$covs,
         cov_mean = vapply(cov_raw, mean, numeric(1)),
         cov_sd   = vapply(cov_raw, sd,   numeric(1)))
  })
  names(hrv_fits) <- names(FIT_SPECS)
  cache_save(hrv_cache, hrv_key, "hrv_fits")
}

max_rhat <- function(fit) unname(max(gelman.diag(fit, autoburnin = FALSE,
                                                 multivariate = FALSE)$psrf[, 1]))

hrv_summary <- map_dfr(names(hrv_fits), function(nm) {
  f    <- hrv_fits[[nm]]
  spec <- FIT_SPECS[[nm]]
  map_dfr(seq_along(spec$pars), function(i) {
    par <- spec$pars[i]
    summarise_param(f$fit, par) %>%
      mutate(fit = nm, fit_label = spec$label, covariate = f$covs[i],
             n = f$n, BF01 = bf01_sd(f$fit, par),
             cov_mean = unname(f$cov_mean[i]), cov_sd = unname(f$cov_sd[i]),
             max_rhat_model = max_rhat(f$fit))
  })
}) %>%
  select(fit, fit_label, covariate, parameter, n, mean, hdi_low, hdi_high,
         p_gt_0, BF01, Rhat, ESS, cov_mean, cov_sd, max_rhat_model)

###########################################################################
# Output ------------------------------------------------------------------
###########################################################################

dir.create("Results", showWarnings = FALSE)
write.csv(
  bind_rows(
    cor_results %>%
      transmute(section = "correlation", item = pair, n,
                statistic = "Pearson r", value = r, lo = ci_lo, hi = ci_hi,
                p, note = sprintf("%s; BF01 (medium prior) = %s",
                                  note, vapply(BF01_medium, fmt_bf, ""))),
    hrv_summary %>%
      transmute(section = "HMeta-d regression", item = fit_label, n,
                statistic = sprintf("beta for %s (%s)", covariate, parameter),
                value = mean, lo = hdi_low, hi = hdi_high,
                p = NA_real_,
                note = sprintf("P(beta > 0) = %.3f; Savage-Dickey BF01 = %s; max R-hat = %.3f",
                               p_gt_0, vapply(BF01, fmt_bf, ""), max_rhat_model))
  ),
  file.path("Results", "MetaCardio_hrv_companion.csv"), row.names = FALSE)

###########################################################################
# Reporting ---------------------------------------------------------------
###########################################################################

report_header("REPORTING — HRV companion analyses")

report_subheader("What is available, and what is not")
cat("  Resting RMSSD comes from a separate resting-state session, but only\n")
cat("  the RMSSD value per participant was carried into this project. The\n")
cat("  resting beat series is not here, so RESTING mean heart rate cannot be\n")
cat("  computed. Mean heart rate below is from the task ECG (artifact- and\n")
cat("  break-free beats), the same definition as the Figure 3 descriptives.\n")
cat("  Respiration was not recorded in this study, so no respiratory control\n")
cat("  analysis is possible and none is attempted.\n\n")

report_subheader("1. RMSSD and mean heart rate")
cat("  BF01 > 1 favours the null; JZS prior (correlationBF medium = 1/3).\n\n")
for (i in seq_len(nrow(cor_results))) {
  r <- cor_results[i, ]
  cat(sprintf("  %s\n", r$pair))
  cat(sprintf("    N = %d; r(%.0f) = %.3f, %s, 95%% CI [%.3f, %.3f]; BF01 = %s\n",
              r$n, r$df, r$r, fmt_p(r$p), r$ci_lo, r$ci_hi,
              fmt_bf(r$BF01_medium)))
  cat(sprintf("    (%s)\n\n", r$note))
}
cat(sprintf("  Mean task HR: N = %d, M = %.1f BPM, SD = %.1f\n",
            sum(!is.na(subj$mean_HR)), mean(subj$mean_HR, na.rm = TRUE),
            sd(subj$mean_HR, na.rm = TRUE)))
cat(sprintf("  Resting RMSSD: N = %d, M = %.1f ms, SD = %.1f\n\n",
            sum(!is.na(subj$rmssd_rest)), mean(subj$rmssd_rest, na.rm = TRUE),
            sd(subj$rmssd_rest, na.rm = TRUE)))

report_subheader("2. HMeta-d regressions with mean heart rate")
cat("  beta = change in log(M-ratio) per SD of the covariate, with the same\n")
cat("  N(0, 1) prior and the same MCMC settings as 04a. BF01 is the\n")
cat("  Savage-Dickey ratio of the posterior to the prior density at zero.\n")
cat("  Compare with the published single-covariate fit: ln(resting RMSSD)\n")
cat("  beta = 0.026, 95% HDI [-0.052, 0.105], BF01 = 20.61 (N = 160).\n\n")
for (i in seq_len(nrow(hrv_summary))) {
  r <- hrv_summary[i, ]
  cat(sprintf("  %-46s  %s\n", r$fit_label, r$covariate))
  cat(sprintf("    N = %d; beta = %.3f, 95%% HDI [%.3f, %.3f], P(beta > 0) = %.3f\n",
              r$n, r$mean, r$hdi_low, r$hdi_high, r$p_gt_0))
  cat(sprintf("    Savage-Dickey BF01 = %s; %s\n", fmt_bf(r$BF01),
              bf_label(r$BF01)))
  cat(sprintf("    R-hat = %.4f, ESS = %.0f; max R-hat in the model = %.4f%s\n\n",
              r$Rhat, r$ESS, r$max_rhat_model,
              ifelse(r$max_rhat_model > 1.1, "  !! R-hat > 1.1", "")))
}

cat(sprintf("Written: %s\n\n",
            file.path("Results", "MetaCardio_hrv_companion.csv")))
