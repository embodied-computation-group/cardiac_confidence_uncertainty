###########################################################################
# MetaCardio — 04 Individual differences (Figure 5)
#
# Whether trait vagal tone (resting RMSSD) and the strength of each
# participant's HR-confidence coupling (low-precision trials) relate to
# metacognitive efficiency (M-ratio, low-precision trials).
#
# Primary: HMeta-d regressions of log(M-ratio) on each covariate, fitted in
# 04a_mratio.R (posterior mean, 95% HDI, Savage-Dickey BF01 against the
# N(0, 1) prior on beta). This script reads those outputs, reports them
# and draws Figure 5.
# Robustness: correlations with non-hierarchical MLE M-ratios (04a), and
# with Type-2 AUROC (zero-order and partial on d'), each with a BF.
#
# Data:     Data/MetaCardio_cwt_triallevel.csv
#           Data/MetaCardio_cwt_subj_level.csv
#           Data/MetaCardio_cwt_glmdata_ratingstart.csv (via the betas cache)
#           Results/MetaCardio_mratio_summary.csv, _draws.csv, _mle.csv
#           (from 04a_mratio.R, which must run first)
# Requires: Scripts/helpers.R
# Output:   Figures/MetaCardio_figure5.png
#           Results/MetaCardio_subject_derived.csv (auroc2_low, d_prime_low,
#           coupling betas, MLE d', meta-d', M-ratio per participant)
# Cache:    Data/MetaCardio_coupling_betas_cache.RData (see helpers.R)
###########################################################################

rm(list = ls())
set.seed(123)

# Libraries + shared helpers ----------------------------------------------
library(tidyr)
library(tibble)
library(stringr)
library(patchwork)
source(file.path("Scripts", "helpers.R"))
if (!requireNamespace("BayesFactor", quietly = TRUE)) install.packages("BayesFactor")

# Load data ---------------------------------------------------------------
trials_path      <- file.path("Data", "MetaCardio_cwt_triallevel.csv")
subj_path        <- file.path("Data", "MetaCardio_cwt_subj_level.csv")
ratingstart_path <- file.path("Data", "MetaCardio_cwt_glmdata_ratingstart.csv")

trialdata <- read.csv(trials_path, stringsAsFactors = FALSE)
master    <- read.csv(subj_path,   stringsAsFactors = FALSE)

coupling_betas <- load_coupling_betas()

# M-ratio outputs from 04a_mratio.R ----------------------------------------
mratio_files <- file.path("Results", c(summary = "MetaCardio_mratio_summary.csv",
                                       draws   = "MetaCardio_mratio_draws.csv",
                                       mle     = "MetaCardio_mratio_mle.csv"))
names(mratio_files) <- c("summary", "draws", "mle")
if (!all(file.exists(mratio_files)))
  stop("Run Scripts/04a_mratio.R first; missing: ",
       paste(mratio_files[!file.exists(mratio_files)], collapse = ", "))

mratio_summary <- read.csv(mratio_files[["summary"]], stringsAsFactors = FALSE)
mratio_draws   <- read.csv(mratio_files[["draws"]],   stringsAsFactors = FALSE)
mratio_mle     <- read.csv(mratio_files[["mle"]],     stringsAsFactors = FALSE)

# The M-ratio outputs must come from the same inputs this script uses: the
# trial-level CSV (M-ratio itself), the subject-level CSV (resting RMSSD)
# and the rating-scale-locked glmdata plus the coupling definition (beta_low).
# Otherwise the Figure 5 points (computed here) and the regression line
# (fitted in 04a) would silently describe different data.
expected <- c(trials_md5      = unname(tools::md5sum(trials_path)),
              subj_md5        = unname(tools::md5sum(subj_path)),
              ratingstart_md5 = unname(tools::md5sum(ratingstart_path)),
              coupling_def    = coupling_definition())
stale <- names(expected)[vapply(names(expected), function(nm)
  is.null(mratio_summary[[nm]]) || any(mratio_summary[[nm]] != expected[[nm]]),
  logical(1))]
if (length(stale) > 0)
  stop("The M-ratio outputs in Results/ do not match the current inputs (",
       paste(stale, collapse = ", "), "). Rerun Scripts/04a_mratio.R first.")

###########################################################################
# Type-2 AUROC (low-precision trials; robustness check) -------------------
# AUROC2 = P(confidence higher on a correct than an incorrect trial),
# computed as Wilcoxon U / (n_correct * n_incorrect); ties count 0.5.
# Requires >= 5 correct and >= 5 incorrect trials.
# d' (low precision): happy = signal, log-linear corrected rates.
###########################################################################

MIN_TRIALS_PER_ACCURACY <- 5

type2_auroc <- function(df) {
  cc <- df$confidence[df$accuracy == 1]
  ci <- df$confidence[df$accuracy == 0]
  if (length(cc) < MIN_TRIALS_PER_ACCURACY ||
      length(ci) < MIN_TRIALS_PER_ACCURACY) return(NA_real_)
  w <- suppressWarnings(wilcox.test(cc, ci, exact = FALSE))
  as.numeric(w$statistic) / (length(cc) * length(ci))
}

compute_dprime <- function(df) {
  n_sig   <- sum(df$stimID == 2)
  n_noise <- sum(df$stimID == 1)
  if (n_sig == 0 || n_noise == 0 || nrow(df) < 20) return(NA_real_)
  H <- (sum(df$stimID == 2 & df$resp2 == 2) + 0.5) / (n_sig   + 1)  # hit
  F <- (sum(df$stimID == 1 & df$resp2 == 2) + 0.5) / (n_noise + 1)  # false alarm
  qnorm(H) - qnorm(F)
}

meta_low <- trialdata %>%
  filter(!is.na(confidence), !is.na(response),
         !is.na(face_outcome), !is.na(accuracy), !is.na(precision)) %>%
  filter(tolower(precision) == "low") %>%
  mutate(stimID = face_outcome + 1,
         resp2  = response + 1) %>%
  group_by(sID) %>%
  group_modify(~ tibble(auroc2_low  = type2_auroc(.x),
                        d_prime_low = compute_dprime(.x))) %>%
  ungroup()

###########################################################################
# Participant-level table -------------------------------------------------
# Resting RMSSD is right-skewed, so it is log-transformed. Outliers (more
# than 3 SD from the mean of the log values) are already set to missing in
# the preprocessing (compute_subject_level.py); they are not trimmed again
# here, which would be a second, iterative pass.
###########################################################################

master_id <- master %>%
  select(sID, HRV_RMSSD_rest) %>%
  mutate(rmssd_log = log(HRV_RMSSD_rest)) %>%
  full_join(meta_low,       by = "sID") %>%
  full_join(coupling_betas, by = "sID") %>%
  full_join(mratio_mle,     by = "sID")

###########################################################################
# Robustness checks -------------------------------------------------------
# (i) Non-hierarchical MLE M-ratio: Pearson and Spearman correlations
#     (MLE M-ratios are noisy and can be <= 0 or extreme, hence Spearman)
# (ii) AUROC2: zero-order and partial (controlling d') correlations, each
#      with a Bayes factor. The partial BF is computed on the
#      d'-residualised variables, which ignores the one df lost to the
#      covariate.
###########################################################################

run_mle_correlation <- function(xvar) {
  dat <- master_id %>% filter(!is.na(.data[[xvar]]), is.finite(m_ratio_mle))
  list(dat      = dat,
       pearson  = cor.test(dat[[xvar]], dat$m_ratio_mle, method = "pearson"),
       spearman = suppressWarnings(cor.test(dat[[xvar]], dat$m_ratio_mle,
                                            method = "spearman", exact = FALSE)))
}

run_auroc_correlation <- function(xvar) {
  dat <- master_id %>% filter(!is.na(.data[[xvar]]), !is.na(auroc2_low))
  pc  <- partial_cor_test(dat[[xvar]], dat$auroc2_low, dat$d_prime_low)
  list(
    dat        = dat,
    zero       = cor.test(dat[[xvar]], dat$auroc2_low, method = "pearson"),
    bf_zero    = bf01_cor(dat[[xvar]], dat$auroc2_low),
    partial    = pc,
    bf_partial = bf01_cor(pc$resid_x, pc$resid_y)
  )
}

mle_rmssd    <- run_mle_correlation("rmssd_log")
mle_beta     <- run_mle_correlation("beta_low")
auroc_rmssd  <- run_auroc_correlation("rmssd_log")
auroc_beta   <- run_auroc_correlation("beta_low")

###########################################################################
# Figure 5 ----------------------------------------------------------------
# Top (A, B): per-participant MLE M-ratio (points; log axis, so M-ratios
# <= 0 are not drawn; their number is in the reporting block, for the
# legend) and the population-level line from the HMeta-d regression,
# exp(mu + beta * z), with its 95% credible band. The dashed line at
# M-ratio = 1 (meta-d' = d') is drawn on top of the points.
# Bottom (C, D): posterior of beta with the N(0, 1) prior (dashed) and the
# 95% HDI (bar); the Savage-Dickey BF01 is the ratio of the two densities
# at 0.
###########################################################################

reg_row <- function(cv, par) {
  mratio_summary %>% filter(model == "regression", covariate == cv,
                            parameter == par)
}

mratio_panel <- function(cv, x_col, from_cov, x_lab, title, tag,
                         log_x = FALSE, col = red_deep, fill = red_mid) {
  s     <- reg_row(cv, "mu_beta1")
  draws <- mratio_draws %>% filter(covariate == cv)
  dat   <- master_id %>% filter(!is.na(.data[[cv]]), is.finite(m_ratio_mle))
  pts   <- dat %>% filter(m_ratio_mle > 0)

  # Credible band on the covariate's own scale
  grid <- seq(min(dat[[cv]]), max(dat[[cv]]), length.out = 100)
  z    <- (grid - s$cov_mean) / s$cov_sd
  pred <- sapply(z, function(zz) exp(draws$mu_logMratio + draws$mu_beta1 * zz))
  line <- tibble(x  = from_cov(grid),
                 M  = apply(pred, 2, median),
                 lo = apply(pred, 2, quantile, 0.025),
                 hi = apply(pred, 2, quantile, 0.975))

  p <- ggplot(pts, aes(x = .data[[x_col]], y = m_ratio_mle)) +
    geom_point(colour = col, alpha = 0.55, size = 2.3) +
    geom_hline(yintercept = 1, linetype = "dashed",
               colour = ref_line_col, linewidth = ref_line_lwd) +
    geom_ribbon(data = line, aes(x = x, ymin = lo, ymax = hi),
                inherit.aes = FALSE, fill = fill, alpha = 0.3) +
    geom_line(data = line, aes(x = x, y = M), inherit.aes = FALSE,
              colour = col, linewidth = 1) +
    scale_y_log10() +
    labs(title = title, x = x_lab,
         y = "Metacognitive efficiency\n(M-ratio, log scale)", tag = tag) +
    my_theme()
  if (log_x) p <- p + scale_x_log10(breaks = c(10, 20, 50, 100, 200))
  p
}

posterior_panel <- function(cv, title, x_lab, tag, col = red_deep, fill = red_mid) {
  s     <- reg_row(cv, "mu_beta1")
  draws <- mratio_draws %>% filter(covariate == cv)
  # The x scale spans every draw (and 0) plus a margin, so the density is
  # drawn out to its tails rather than cut at the most extreme draws
  lims  <- range(c(draws$mu_beta1, 0))
  lims  <- lims + c(-1, 1) * 0.25 * diff(lims)

  ggplot(draws, aes(x = mu_beta1)) +
    geom_vline(xintercept = 0, linetype = "dashed",
               colour = ref_line_col, linewidth = ref_line_lwd) +
    stat_function(fun = dnorm, args = list(mean = 0, sd = 1),
                  linetype = "dashed", colour = grey_dark, linewidth = 0.6) +
    geom_density(fill = fill, colour = col, alpha = 0.3, linewidth = 0.8) +
    # 95% HDI: thin grey bar, as the cluster bar in Figure 3
    annotate("segment", x = s$hdi_low, xend = s$hdi_high, y = 0, yend = 0,
             colour = grey_dark, alpha = 0.6, linewidth = 1.2, lineend = "butt") +
    scale_x_continuous(limits = lims) +
    labs(title = title, x = x_lab, y = "Posterior density", tag = tag) +
    my_theme()
}

beta_lab <- "β on log(M-ratio) per SD of covariate"

panel_a <- mratio_panel("rmssd_log", "HRV_RMSSD_rest", exp,
                        x_lab = "Resting RMSSD (ms, log scale)",
                        title = "Resting HRV and Metacognitive Efficiency",
                        tag = "A", log_x = TRUE, col = hrv_col, fill = hrv_col)
panel_b <- mratio_panel("beta_low", "beta_low", identity,
                        x_lab = "HR–confidence coupling β (low precision)",
                        title = "Coupling and Metacognitive Efficiency",
                        tag = "B") +
  geom_vline(xintercept = 0, linetype = "dashed",
             colour = ref_line_col, linewidth = ref_line_lwd)
panel_c <- posterior_panel("rmssd_log", "Resting HRV Effect on M-ratio", beta_lab, "C",
                           col = hrv_col, fill = hrv_col)
panel_d <- posterior_panel("beta_low",  "Coupling Effect on M-ratio",    beta_lab, "D")

figure_5 <- (panel_a | panel_b) / (panel_c | panel_d) +
  plot_layout(heights = c(2.2, 1))

print(figure_5)

ggsave("Figures/MetaCardio_figure5.png",
       figure_5,
       width  = 13,
       height = 9,
       dpi    = 300,
       bg     = "white")

###########################################################################
# Save the derived subject-level metrics ----------------------------------
# Written to Results/, not back into Data/MetaCardio_cwt_subj_level.csv.
# That file is the output of the Python preprocessing and an input of this
# script; an analysis script must not rewrite its own input, otherwise the
# file can no longer be regenerated from the code that is supposed to
# produce it. Nothing downstream reads these columns back.
###########################################################################

derived <- meta_low %>%
  full_join(coupling_betas, by = "sID") %>%
  full_join(mratio_mle,     by = "sID") %>%
  arrange(sID)

write.csv(derived, file.path("Results", "MetaCardio_subject_derived.csv"),
          row.names = FALSE)

###########################################################################
# Reporting ---------------------------------------------------------------
###########################################################################

report_regression <- function(cv, indent = "  ") {
  b   <- reg_row(cv, "mu_beta1")
  mu  <- reg_row(cv, "mu_logMratio")
  cat(sprintf("%sN = %d; covariate z-scored over these participants\n", indent, b$n))
  cat(sprintf("%sβ (log M-ratio per SD) = %.3f, 95%% HDI [%.3f, %.3f], P(β > 0) = %.3f\n",
              indent, b$mean, b$hdi_low, b$hdi_high, b$p_gt_0))
  cat(sprintf("%sSavage-Dickey BF01 = %s (N(0, 1) prior on β); %s\n",
              indent, fmt_bf(b$BF01), bf_label(b$BF01)))
  cat(sprintf("%sM-ratio at the covariate mean = %.3f, 95%% HDI [%.3f, %.3f]\n",
              indent, exp(mu$mean), exp(mu$hdi_low), exp(mu$hdi_high)))
  cat(sprintf("%sConvergence: R-hat(β) = %.3f, ESS(β) = %.0f, max R-hat in model = %.3f\n\n",
              indent, b$Rhat, b$ESS, b$max_rhat_model))
}

report_mle <- function(res, indent = "    ") {
  cat(sprintf("%sN = %d; Pearson %s\n", indent, nrow(res$dat), fmt_cor(res$pearson)))
  cat(sprintf("%s        Spearman rho = %.3f, %s\n", indent,
              unname(res$spearman$estimate), fmt_p(res$spearman$p.value)))
}

report_auroc <- function(res, indent = "    ") {
  cat(sprintf("%sN = %d\n", indent, nrow(res$dat)))
  cat(sprintf("%sZero-order:                %s\n", indent, fmt_cor(res$zero)))
  print_bf(res$bf_zero, indent = paste0(indent, "  "))
  cat(sprintf("%sPartial (controlling d'):  %s  [N = %d]\n",
              indent, fmt_cor(res$partial), res$partial$n))
  print_bf(res$bf_partial, indent = paste0(indent, "  "))
}

grp_mu  <- mratio_summary %>% filter(model == "group", parameter == "mu_logMratio")
grp_sig <- mratio_summary %>% filter(model == "group", parameter == "sigma_logMratio")
mle_ok  <- mratio_mle %>% filter(is.finite(m_ratio_mle))
meta_rep <- meta_low %>% filter(!is.na(auroc2_low))

report_header("REPORTING — Individual differences (Figure 5)")

report_subheader("Metacognitive efficiency (hierarchical HMeta-d, low-precision trials)")
cat(sprintf("  Confidence in 4 equal-width bins; %d chains x %s samples after %s burn-in\n",
            grp_mu$n_chains, format(grp_mu$n_iter, big.mark = ","),
            format(grp_mu$n_burn, big.mark = ",")))
cat(sprintf("  N = %d\n", grp_mu$n))
cat(sprintf("  Group M-ratio = %.3f, 95%% HDI [%.3f, %.3f]; sigma(log M-ratio) = %.3f\n",
            exp(grp_mu$mean), exp(grp_mu$hdi_low), exp(grp_mu$hdi_high), grp_sig$mean))
cat(sprintf("  Max R-hat = %.3f\n", grp_mu$max_rhat_model))
cat(sprintf("  Resting RMSSD: M = %.2f ms, SD = %.2f ms (N = %d); ln(RMSSD) is the covariate\n",
            mean(master_id$HRV_RMSSD_rest[!is.na(master_id$m_ratio_mle)], na.rm = TRUE),
            sd(master_id$HRV_RMSSD_rest[!is.na(master_id$m_ratio_mle)],   na.rm = TRUE),
            sum(!is.na(master_id$HRV_RMSSD_rest) & !is.na(master_id$m_ratio_mle))))
cat(sprintf("  Coupling β (low precision; %.1f to %.1f s around rating scale onset): M = %.4f, SD = %.4f\n\n",
            COUPLING_WINDOW_START, COUPLING_WINDOW_END,
            mean(master_id$beta_low[!is.na(master_id$m_ratio_mle)], na.rm = TRUE),
            sd(master_id$beta_low[!is.na(master_id$m_ratio_mle)],   na.rm = TRUE)))

report_subheader("Regression 1 (Fig 5A, C): ln(resting RMSSD) -> log(M-ratio)")
report_regression("rmssd_log")

report_subheader("Regression 2 (Fig 5B, D): HR-confidence coupling (low precision) -> log(M-ratio)")
report_regression("beta_low")

report_subheader("Robustness: non-hierarchical MLE M-ratio")
cat(sprintf("  N = %d; M-ratio mean = %.3f, median = %.3f, SD = %.3f; %d <= 0\n",
            nrow(mle_ok), mean(mle_ok$m_ratio_mle), median(mle_ok$m_ratio_mle),
            sd(mle_ok$m_ratio_mle), sum(mle_ok$m_ratio_mle <= 0)))
cat("  ln(resting RMSSD):\n");        report_mle(mle_rmssd)
cat("  Coupling β (low precision):\n"); report_mle(mle_beta)
cat("\n")

report_subheader("Robustness: Type-2 AUROC (low-precision trials)")
cat("BF01 > 1 favours the null; JZS prior (correlationBF medium = 1/3;\n")
cat("rscale 0.5 and 1.0 are both wider).\n")
cat(sprintf("  N = %d; AUROC2 M = %.3f, SD = %.3f; d' (low precision) M = %.3f, SD = %.3f\n",
            nrow(meta_rep), mean(meta_rep$auroc2_low), sd(meta_rep$auroc2_low),
            mean(meta_rep$d_prime_low, na.rm = TRUE), sd(meta_rep$d_prime_low, na.rm = TRUE)))
cat("  ln(resting RMSSD):\n");        report_auroc(auroc_rmssd)
cat("  Coupling β (low precision):\n"); report_auroc(auroc_beta)
