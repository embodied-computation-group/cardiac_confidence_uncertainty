###########################################################################
# MetaCardio — 05b Supplementary: rating-scale-locked HR by volatility and
#              cue validity
#
# Same approach as the precision timecourse in Scripts/02_hr_timeseries.R
# (Figure 3C), applied to the other two uncertainty manipulations:
#
#   A  Cue validity      (Valid vs Invalid;   ref = Valid)
#   B  Block volatility  (Stable vs Volatile; ref = Stable)
#
# Per timepoint: HR_baseline_corrected ~ condition + (1|sID), two-tailed
# cluster-based sign-flip permutation test on the condition term.
#
# Trial subsets mirror the behavioural panels (Figure 2E-F):
#   Volatility:    non-predictive blocks (BlockType 1) excluded
#   Cue validity:  stable blocks only (BlockType 3)
#   Both:          trials without a perceptual decision excluded (as in
#                  every other analysis; accuracy is NA on those trials)
# Set LOW_PRECISION_ONLY <- FALSE to use both precision levels instead of
# low-precision trials only (as in Figure 2).
#
# Run by MetaCardio_pipeline.R, or on its own from the Analysis/ root:
#   source("Scripts/05b_supp_volatility_cuevalidity.R")
#
# Output:  Figures/MetaCardio_suppfigure_volatility_cuevalidity_<subset>.png
# Cache:   Data/MetaCardio_perm_hr_vol_cue_<subset>.RData (keyed on
#          the data and settings; delete to force a rerun)
###########################################################################

rm(list = ls())
set.seed(123)

library(tidyr)
library(purrr)
library(tibble)
library(lme4)
library(lmerTest)
library(patchwork)
library(progressr)
source(file.path("Scripts", "helpers.R"))

# Supp Figure 2: two panels in 10in, so ~5in each.
set_fig_base(16)

handlers("txtprogressbar")

# Options -----------------------------------------------------------------
LOW_PRECISION_ONLY <- TRUE    # match Figure 2E-F subsets
RUN_PERMS          <- TRUE    # FALSE = observed LMM t-values only (fast)

# Override for quick smoke tests: options(metacardio.n_perm = 5) before
# sourcing, as in 02_hr_timeseries.R
N_PERM <- getOption("metacardio.n_perm", 1000)

FORMULA_COND_RS <- "HR_baseline_corrected ~ cond + (1 | sID)"

# Colours -----------------------------------------------------------------
# The shared vol_cols_beh / valid_cols_beh draw the second level in
# blue-grey, but blue-grey marks resting HRV elsewhere in the manuscript
# (hrv_col in Scripts/helpers.R), so the second level is red here. Defined
# locally, so the behavioural panels in 05_supplementary.R that use the
# shared vectors keep their original colours.
vol_cols_supp   <- c(Stable = grey_dark, Volatile = red_deep)
valid_cols_supp <- c(Valid  = grey_dark, Invalid  = red_deep)

subset_tag <- if (LOW_PRECISION_ONLY) "lowprec" else "allprec"
data_path  <- file.path("Data", "MetaCardio_cwt_glmdata_ratingstart.csv")
perm_cache <- file.path("Data",
                        sprintf("MetaCardio_perm_hr_vol_cue_%s.RData", subset_tag))
fig_path   <- file.path("Figures",
                        sprintf("MetaCardio_suppfigure_volatility_cuevalidity_%s.png", subset_tag))

# Load data ---------------------------------------------------------------
glmdata_ratingstart <- read.csv(data_path, stringsAsFactors = FALSE)

# Median time the confidence rating was submitted, after the rating scale
# appeared; marked as a dotted line in both panels (see helpers.R)
rating_submit_s <- rating_submit_median(glmdata_ratingstart)

prec_filter <- if (LOW_PRECISION_ONLY) "low" else c("high", "low")

# Volatility: predictive blocks only (BlockType 2 = volatile, 3 = stable)
glmdata_vol <- glmdata_ratingstart %>%
  filter(!is.na(HR_baseline_corrected), !is.na(accuracy),
         precision %in% prec_filter,
         BlockType != 1,
         BlockVolatility %in% c(0, 1)) %>%
  mutate(cond = factor(recode(as.character(BlockVolatility),
                              `0` = "Stable", `1` = "Volatile"),
                       levels = c("Stable", "Volatile")))

# Cue validity: stable blocks only, so validity isn't confounded with volatility
glmdata_cue <- glmdata_ratingstart %>%
  filter(!is.na(HR_baseline_corrected), !is.na(accuracy),
         precision %in% prec_filter,
         BlockVolatility == 0,
         cue_validity %in% c(1, 2)) %>%
  mutate(cond = factor(recode(as.character(cue_validity),
                              `1` = "Valid", `2` = "Invalid"),
                       levels = c("Valid", "Invalid")))

T_THRESH_VOL <- derive_t_thresh(glmdata_vol)
T_THRESH_CUE <- derive_t_thresh(glmdata_cue)

###########################################################################
# Timepoint-wise LMM + cluster permutation --------------------------------
# Generic version of fit_prec_rs() from 02_hr_timeseries.R; `cond` is the
# two-level factor, first level = reference.
###########################################################################

fit_cond_rs <- function(data) {
  term <- paste0("cond", levels(data$cond)[2])
  map_dfr(sort(unique(data$timepoint)), function(tp) {
    bin <- data %>% filter(timepoint == tp)
    # A timepoint that cannot be fit keeps its row with t = NA, so that the
    # cluster helpers see a gap there instead of joining its neighbours.
    na_row <- tibble(timepoint = tp, n_subjects = n_distinct(bin$sID),
                     beta = NA_real_, se = NA_real_, t_obs = NA_real_)
    if (n_distinct(bin$sID) < 5 || n_distinct(bin$cond) < 2) return(na_row)
    fit <- tryCatch(
      lmer(as.formula(FORMULA_COND_RS),
           data = bin, REML = TRUE,
           control = lmerControl(optimizer = "bobyqa",
                                 optCtrl   = list(maxfun = 2e5))),
      error = function(e) NULL)
    if (is.null(fit)) return(na_row)
    coefs <- summary(fit)$coefficients
    if (!term %in% rownames(coefs)) return(na_row)
    tibble(
      timepoint  = tp,
      n_subjects = n_distinct(bin$sID),
      beta       = coefs[term, "Estimate"],
      se         = coefs[term, "Std. Error"],
      t_obs      = coefs[term, "t value"]
    )
  })
}

# Sign-flip null, same scheme as the precision test in 02_hr_timeseries.R
run_cluster_test <- function(data, t_thresh, label) {
  results <- fit_cond_rs(data)
  null    <- NULL

  if (RUN_PERMS) {
    cat("Permutations:", label, "\n")
    subjects <- unique(data$sID)
    set.seed(123)   # per loop, so each null is reproducible on its own
    null <- with_progress({
      p <- progressor(steps = N_PERM)
      map_dbl(seq_len(N_PERM), function(i) {
        p()
        sign_map <- tibble(sID  = subjects,
                           sign = sample(c(-1, 1), length(subjects), replace = TRUE))
        perm <- data %>%
          left_join(sign_map, by = "sID") %>%
          mutate(HR_baseline_corrected = HR_baseline_corrected * sign) %>%
          select(-sign)
        max_cluster_mass(fit_cond_rs(perm)$t_obs, t_thresh, one_sided = FALSE)
      })
    })
    results <- results %>%
      mutate(cluster_p   = assign_cluster_p(t_obs, t_thresh, null, one_sided = FALSE),
             significant = !is.na(cluster_p) & cluster_p < 0.05)
  } else {
    # No null: flag suprathreshold timepoints only (uncorrected)
    results <- results %>%
      mutate(cluster_p   = NA_real_,
             significant = !is.na(t_obs) & abs(t_obs) > t_thresh)
  }

  list(results = results, null = null, t_thresh = t_thresh)
}

# Cache -------------------------------------------------------------------
# Loaded only if it was computed from the same data file and settings.
perm_key <- cache_key(
  data         = data_path,
  n_perm       = N_PERM,
  low_prec     = LOW_PRECISION_ONLY,
  t_thresh_vol = T_THRESH_VOL,
  t_thresh_cue = T_THRESH_CUE,
  n_rows_vol   = nrow(glmdata_vol),
  n_rows_cue   = nrow(glmdata_cue),
  formula      = FORMULA_COND_RS,
  seed         = 123
)

if (!RUN_PERMS || !cache_load(perm_cache, perm_key)) {
  test_vol <- run_cluster_test(glmdata_vol, T_THRESH_VOL, "volatility")
  test_cue <- run_cluster_test(glmdata_cue, T_THRESH_CUE, "cue validity")
  # Written only after a fresh computation, never after a load
  if (RUN_PERMS) cache_save(perm_cache, perm_key, "test_vol", "test_cue")
}

###########################################################################
# Plot --------------------------------------------------------------------
# Layout as Figure 3C: condition-effect timepoints drawn as a black bar
# under the curves.
###########################################################################

grand_means <- function(data) {
  data %>%
    group_by(sID, cond, timepoint) %>%
    summarise(HR = mean(HR_baseline_corrected, na.rm = TRUE), .groups = "drop") %>%
    group_by(cond, timepoint) %>%
    summarise(M  = mean(HR, na.rm = TRUE),
              SE = sd(HR,   na.rm = TRUE) / sqrt(n()),
              .groups = "drop")
}

hr_ts_panel <- function(data, test, cols, legend_name, title, tag) {
  gm     <- grand_means(data)
  sig    <- test$results %>% filter(significant)
  bar_y  <- min(gm$M - gm$SE, na.rm = TRUE) - 0.08 * diff(range(gm$M, na.rm = TRUE))
  ggplot(gm, aes(x = timepoint, y = M, colour = cond, fill = cond, group = cond)) +
    geom_hline(yintercept = 0, linetype = "dashed",
               colour = grey_mid, linewidth = 0.75) +
    rating_scale_markers(rating_submit_s) +
    geom_ribbon(aes(ymin = M - SE, ymax = M + SE), alpha = 0.25, colour = NA) +
    geom_line(linewidth = 1.2) +
    geom_segment(
      data = sig,
      aes(x = timepoint - 0.25, xend = timepoint + 0.25, y = bar_y, yend = bar_y),
      linewidth = 2, colour = "black", inherit.aes = FALSE
    ) +
    scale_colour_manual(values = cols, name = legend_name) +
    scale_fill_manual(values   = cols, name = legend_name) +
    scale_x_continuous(name   = "Time relative to rating scale onset (s)",
                       breaks = pretty(gm$timepoint, n = 8)) +
    scale_y_continuous(name = "ΔHR from baseline (bpm)") +
    labs(title = title, tag = tag) +
    my_theme() +
    theme(legend.position = "bottom")
}

subset_lbl <- if (LOW_PRECISION_ONLY) "low precision trials" else "all precision levels"
bar_lbl    <- if (RUN_PERMS) {
  "Bar = conditions differ (cluster-corrected p < .05)"
} else {
  "Bar = |t| above threshold (UNCORRECTED, no permutations)"
}

panel_vol <- hr_ts_panel(glmdata_vol, test_vol, vol_cols_supp, "Volatility",
                         "Rating-scale-locked HR by Volatility", "B") +
  labs(subtitle = sprintf("Predictive blocks, %s", subset_lbl))

panel_cue <- hr_ts_panel(glmdata_cue, test_cue, valid_cols_supp, "Cue validity",
                         "Rating-scale-locked HR by Cue Validity", "A") +
  labs(subtitle = sprintf("Stable blocks, %s", subset_lbl))

figure_vol_cue <- (panel_cue | panel_vol) +
  plot_annotation(caption = bar_lbl, theme = caption_theme())

print(figure_vol_cue)

ggsave(fig_path, figure_vol_cue,
       width = 10, height = 4.8, dpi = 300, bg = "white")

###########################################################################
# Reporting ---------------------------------------------------------------
###########################################################################

# The pipeline collects reporting output from the first line that starts
# with "REPORTING", so the header has to start with that word.
report_header("REPORTING — Supplementary: rating-scale-locked HR by volatility and cue validity")
cat(sprintf("  Trial subset: %s\n", subset_lbl))
cat(sprintf("  Permutations: %s\n\n", if (RUN_PERMS) N_PERM else "none (uncorrected)"))

report_one <- function(test, data, label) {
  report_subheader(label)
  cat(sprintf("  Model: HR_baseline_corrected ~ condition + (1|sID), ref = %s\n",
              levels(data$cond)[1]))
  cat(sprintf("  N = %d, trials = %s, t threshold = %.3f\n",
              max(test$results$n_subjects),
              format(n_distinct(paste(data$sID, data$trial_number)), big.mark = ","),
              test$t_thresh))
  contrast <- sprintf("%s vs %s", levels(data$cond)[2], levels(data$cond)[1])
  if (is.null(test$null)) {
    # Uncorrected: list suprathreshold timepoints
    sig <- test$results %>% filter(significant)
    cat(sprintf("  %s (UNCORRECTED)\n", contrast))
    if (nrow(sig) == 0) {
      cat(sprintf("    No |t| > threshold; max |t| = %.3f\n\n",
                  max(abs(test$results$t_obs), na.rm = TRUE)))
    } else {
      cat(sprintf("    %.2f s: beta = %.2f bpm, t = %.3f\n",
                  sig$timepoint, sig$beta, sig$t_obs), sep = "")
      cat("\n")
    }
  } else {
    report_clusters(test$results, contrast, test$t_thresh,
                    quantile(test$null, 0.95))
  }
}

report_one(test_cue, glmdata_cue, "Cue validity (Fig A, two-tailed)")
report_one(test_vol, glmdata_vol, "Volatility (Fig B, two-tailed)")

