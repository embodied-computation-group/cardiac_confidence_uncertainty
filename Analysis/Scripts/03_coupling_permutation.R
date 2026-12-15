###########################################################################
# MetaCardio — 03 HR-confidence coupling (Figure 4, supplementary
#              within-stimulus figure)
#
# Trial-level coupling between heart rate and confidence (and accuracy),
# and its modulation by the three uncertainty manipulations. Linear mixed
# models per timepoint, each tested with a cluster-based sign-flip
# permutation test on HR; Bayes factors quantify evidence for the nulls.
#
# Data:     Data/MetaCardio_cwt_glmdata_ratingstart.csv
#           Data/MetaCardio_cwt_glmdata_faceon.csv
# Requires: Scripts/helpers.R
# Output:   Figures/MetaCardio_figure4.png
#           Figures/MetaCardio_suppfigure_within_stimulus.png
# Cache:    Data/MetaCardio_perm_coupling.RData (keyed on the data, subsets
#           and settings; delete to force a rerun of the 5 x 1000-permutation
#           tests)
#           Data/MetaCardio_perm_coupling_within_stim.RData (the
#           within-stimulus supplementary test, keyed the same way)
###########################################################################

rm(list = ls())
set.seed(123)

# Libraries + shared helpers ----------------------------------------------
library(tidyr)
library(purrr)
library(tibble)
library(lme4)
library(lmerTest)
library(patchwork)
library(progressr)
source(file.path("Scripts", "helpers.R"))

# This script saves two figures and sets a base size for each: Figure 4 here,
# and the within-stimulus supplementary figure further down.
set_fig_base(17)
if (!requireNamespace("BayesFactor", quietly = TRUE)) install.packages("BayesFactor")

handlers("txtprogressbar")

# Load data ---------------------------------------------------------------
glmdata_ratingstart <- read.csv(file.path("Data", "MetaCardio_cwt_glmdata_ratingstart.csv"),
                                stringsAsFactors = FALSE)
glmdata_faceon      <- read.csv(file.path("Data", "MetaCardio_cwt_glmdata_faceon.csv"),
                                stringsAsFactors = FALSE)

# Median time the confidence rating was submitted, after the rating scale
# appeared; marked as a dotted line in every rating-scale-locked panel
# (Fig 4B-E and the within-stimulus supplementary figure). See helpers.R.
rating_submit_s <- rating_submit_median(glmdata_ratingstart)

# Override for quick smoke tests: options(metacardio.n_perm = 5) before
# sourcing. (A plain variable would be wiped by rm(list = ls()) above.)
N_PERM <- getOption("metacardio.n_perm", 1000)

###########################################################################
# Scaling -----------------------------------------------------------------
# HR and confidence z-scored within participant. Cluster threshold per
# analysis: qt(0.975, df = median n participants per timepoint - 1).
###########################################################################

# scale_glmdata() and scale_glmdata_interactions() are in helpers.R, so
# that 09 (the confidence-ceiling check) builds its subsets with exactly
# the same code as the panels here.

glmdata_rs   <- scale_glmdata(glmdata_ratingstart)
glmdata_fo   <- scale_glmdata(glmdata_faceon)
glmdata_int  <- scale_glmdata_interactions(glmdata_ratingstart)

# Cue-validity and volatility interactions are tested within low-precision
# trials only: confidence is at ceiling on most high-precision trials.
# Cue validity: stable blocks only. Volatility: non-predictive blocks
# (BlockType 1) excluded.
glmdata_cue <- glmdata_int %>%
  filter(precision       == "low",
         BlockVolatility == "stable",
         !is.na(cue_validity))

glmdata_vol <- glmdata_int %>%
  filter(precision == "low",
         BlockType != 1)

# Model formula and tested term per panel
FORMULAS <- c(
  accuracy = "accuracy ~ HR_z + confidence_z + precision + (1 | sID)",
  rs       = "confidence_z ~ HR_z + accuracy + precision + (1 | sID)",
  prec     = "confidence_z ~ HR_z * precision + cue_validity + accuracy + (1 | sID)",
  cue      = "confidence_z ~ HR_z * cue_validity + accuracy + (1 | sID)",
  vol      = "confidence_z ~ HR_z * BlockVolatility + accuracy + (1 | sID)"
)
TERMS <- c(
  accuracy = "HR_z",
  rs       = "HR_z",
  prec     = "HR_z:precisionlow",
  cue      = "HR_z:cue_validityinvalid",
  vol      = "HR_z:BlockVolatilityvolatile"
)
# Tail per panel. All five panels are two-tailed: the directional
# predictions for B and C are reported as two-sided tests. Kept here (and in
# the cache key below) so the cache can never be reloaded under a different
# tail than it was computed with.
ONE_SIDED <- c(
  accuracy    = FALSE,
  rs          = FALSE,
  prec        = FALSE,
  cue         = FALSE,
  vol         = FALSE,
  within_stim = FALSE
)

# Cluster-forming threshold per panel, from the subset that panel is fit on
t_thresh_acc  <- derive_t_thresh(glmdata_fo)
t_thresh_rs   <- derive_t_thresh(glmdata_rs)
t_thresh_prec <- derive_t_thresh(glmdata_int)
t_thresh_cue  <- derive_t_thresh(glmdata_cue)
t_thresh_vol  <- derive_t_thresh(glmdata_vol)

# Cache -------------------------------------------------------------------
# Loaded only if it was computed from the same data files, the same subsets
# (their size), thresholds, models and settings.
perm_cache <- file.path("Data", "MetaCardio_perm_coupling.RData")
perm_key   <- cache_key(
  data_rs       = file.path("Data", "MetaCardio_cwt_glmdata_ratingstart.csv"),
  data_fo       = file.path("Data", "MetaCardio_cwt_glmdata_faceon.csv"),
  n_perm        = N_PERM,
  seed          = 123,
  t_thresh_acc  = t_thresh_acc,  n_rows_acc  = nrow(glmdata_fo),
  t_thresh_rs   = t_thresh_rs,   n_rows_rs   = nrow(glmdata_rs),
  t_thresh_prec = t_thresh_prec, n_rows_prec = nrow(glmdata_int),
  t_thresh_cue  = t_thresh_cue,  n_rows_cue  = nrow(glmdata_cue),
  t_thresh_vol  = t_thresh_vol,  n_rows_vol  = nrow(glmdata_vol),
  formulas      = FORMULAS,
  terms         = TERMS,
  # Only the five panels this cache holds; the within-stimulus test has its
  # own cache and key below.
  one_sided     = ONE_SIDED[c("accuracy", "rs", "prec", "cue", "vol")]
)
run_perms <- !cache_load(perm_cache, perm_key)

# The permutation runner, run_cluster_permutation_flip_predictor(), is in
# helpers.R.

###########################################################################
# Panel A — HR-accuracy (face-locked, two-tailed) -------------------------
# accuracy ~ HR_z + confidence_z + precision + (1|sID)
###########################################################################

if (run_perms) {
  # Seed before each panel so each null is reproducible on its own,
  # whichever panels ran before it
  set.seed(123)
  results_accuracy <- run_cluster_permutation_flip_predictor(
    glmdata     = glmdata_fo,
    formula_str = FORMULAS[["accuracy"]],
    term        = TERMS[["accuracy"]],
    flip_var    = "HR_z",
    n_perm      = N_PERM,
    t_thresh    = t_thresh_acc,
    one_sided   = ONE_SIDED[["accuracy"]]
  )
} else {
  stopifnot(exists("results_accuracy"))
}

###########################################################################
# Panel B — HR-confidence (rating-scale-locked, two-tailed) -------
# confidence_z ~ HR_z + accuracy + precision + (1|sID)
###########################################################################

if (run_perms) {
  set.seed(123)   # see Panel A
  results_rs_perm <- run_cluster_permutation_flip_predictor(
    glmdata     = glmdata_rs,
    formula_str = FORMULAS[["rs"]],
    term        = TERMS[["rs"]],
    flip_var    = "HR_z",
    n_perm      = N_PERM,
    t_thresh    = t_thresh_rs,
    one_sided   = ONE_SIDED[["rs"]]
  )
} else {
  stopifnot(exists("results_rs_perm"))
}

###########################################################################
# Panel C — HR x precision (rating-scale-locked, two-tailed) ------
# confidence_z ~ HR_z * precision + cue_validity + accuracy + (1|sID)
# High precision as reference; coupling predicted stronger under low.
###########################################################################

if (run_perms) {
  set.seed(123)   # see Panel A
  results_prec_perm <- run_cluster_permutation_flip_predictor(
    glmdata     = glmdata_int,
    formula_str = FORMULAS[["prec"]],
    term        = TERMS[["prec"]],
    flip_var    = "HR_z",
    n_perm      = N_PERM,
    t_thresh    = t_thresh_prec,
    one_sided   = ONE_SIDED[["prec"]]
  )
} else {
  stopifnot(exists("results_prec_perm"))
}

###########################################################################
# Panel D — HR x cue validity (rating-scale-locked, two-tailed) -----------
# confidence_z ~ HR_z * cue_validity + accuracy + (1|sID)
# Low precision, stable blocks.
###########################################################################

if (run_perms) {
  set.seed(123)   # see Panel A
  results_cue_perm <- run_cluster_permutation_flip_predictor(
    glmdata     = glmdata_cue,
    formula_str = FORMULAS[["cue"]],
    term        = TERMS[["cue"]],
    flip_var    = "HR_z",
    n_perm      = N_PERM,
    t_thresh    = t_thresh_cue,
    one_sided   = ONE_SIDED[["cue"]]
  )
} else {
  stopifnot(exists("results_cue_perm"))
}

###########################################################################
# Panel E — HR x block volatility (rating-scale-locked, two-tailed) -------
# confidence_z ~ HR_z * BlockVolatility + accuracy + (1|sID)
# Low precision, non-predictive blocks excluded.
###########################################################################

if (run_perms) {
  set.seed(123)   # see Panel A
  results_vol_perm <- run_cluster_permutation_flip_predictor(
    glmdata     = glmdata_vol,
    formula_str = FORMULAS[["vol"]],
    term        = TERMS[["vol"]],
    flip_var    = "HR_z",
    n_perm      = N_PERM,
    t_thresh    = t_thresh_vol,
    one_sided   = ONE_SIDED[["vol"]]
  )
} else {
  stopifnot(exists("results_vol_perm"))
}

###########################################################################
# Shared plot function ----------------------------------------------------
###########################################################################

# submit_time marks the median rating submission as a dotted line; left at
# NA for a face-locked panel, which keeps its single line at face onset.
plot_timecourse_perm <- function(results, event_label, y_label,
                                 title, subtitle, plot_tag = NULL,
                                 x_var = "timepoint", y_var = "beta",
                                 submit_time = NA_real_) {
  ggplot(results, aes(x = .data[[x_var]], y = .data[[y_var]])) +
    geom_rect(
      data = filter(results, significant),
      aes(xmin = .data[[x_var]] - 0.25, xmax = .data[[x_var]] + 0.25,
          ymin = -Inf, ymax = Inf),
      fill = grey_light, alpha = 0.4, inherit.aes = FALSE
    ) +
    geom_hline(yintercept = 0, linetype = "dashed",
               colour = ref_line_col, linewidth = ref_line_lwd) +
    (if (is.na(submit_time)) {
       geom_vline(xintercept = 0, linetype = "longdash",
                  colour = grey_dark, linewidth = 0.65)
     } else {
       rating_scale_markers(submit_time)
     }) +
    geom_ribbon(aes(ymin = .data[[y_var]] - se,
                    ymax = .data[[y_var]] + se),
                fill = red_mid, alpha = 0.4) +
    geom_line(colour = red_deep, linewidth = 1.2) +
    scale_x_continuous(
      name   = sprintf("Time relative to %s (s)", event_label),
      breaks = pretty(results[[x_var]], n = 8)
    ) +
    scale_y_continuous(name = y_label) +
    labs(title = title, subtitle = subtitle, tag = plot_tag) +
    my_theme()
}

###########################################################################
# Figure 4 ----------------------------------------------------------------
###########################################################################

fig4_A <- plot_timecourse_perm(
  results     = results_accuracy,
  event_label = "face onset",
  y_label     = "β (HR → accuracy)",
  title       = "HR-Accuracy Coupling",
  subtitle    = "",
  plot_tag    = "A"
)

fig4_B <- plot_timecourse_perm(
  results     = results_rs_perm,
  event_label = "rating scale onset",
  y_label     = "β (HR → confidence)",
  title       = "HR-Confidence Coupling",
  subtitle    = "",
  plot_tag    = "B",
  submit_time = rating_submit_s
)

fig4_C <- plot_timecourse_perm(
  results     = results_prec_perm,
  event_label = "rating scale onset",
  y_label     = "β (HR × precision)",
  title       = "Sensory Precision × HR-Confidence",
  subtitle    = "",
  plot_tag    = "C",
  submit_time = rating_submit_s
)

fig4_D <- plot_timecourse_perm(
  results     = results_cue_perm,
  event_label = "rating scale onset",
  y_label     = "β (HR × cue validity)",
  title       = "Cue Validity × HR-Confidence",
  subtitle    = "Stable blocks, low precision trials",
  plot_tag    = "D",
  submit_time = rating_submit_s
)

fig4_E <- plot_timecourse_perm(
  results     = results_vol_perm,
  event_label = "rating scale onset",
  y_label     = "β (HR × volatility)",
  title       = "Block Volatility × HR-Confidence",
  subtitle    = "Low precision trials",
  plot_tag    = "E",
  submit_time = rating_submit_s
)

figure_4 <- (fig4_A + fig4_B) /
  (fig4_C + fig4_D + fig4_E) +
  plot_layout(guides = "collect") +
  plot_annotation(
    caption = paste(
      "Grey shading = significant clusters (p < .05)",
      "Ribbon = ± 1 SE",
      sep = " | "
    ),
    # The axis title is centred under its panel, and panel E sits flush
    # against the figure edge, so the longer title needs room to its right.
    theme = caption_theme() + theme(plot.margin = margin(5.5, 20, 5.5, 5.5, "pt"))
  )

print(figure_4)

ggsave("Figures/MetaCardio_figure4.png",
       figure_4,
       width  = 4400 / 300,
       height = 2300 / 300,
       dpi    = 300,
       bg     = "white")

# Save cache --------------------------------------------------------------
# Written only after a fresh computation, never after a load
if (run_perms) {
  cache_save(perm_cache, perm_key,
             "results_accuracy", "results_rs_perm", "results_prec_perm",
             "results_cue_perm", "results_vol_perm")
}

###########################################################################
# Supplementary — HR-confidence coupling within identical stimuli ---------
# Tests whether the Panel B coupling survives with trial difficulty held
# constant. Low-precision correct trials only: each participant has one
# fixed morph level per emotion at low precision, so the stimulus is
# identical within participant x emotion; a random intercept per
# participant x emotion holds each stimulus's mean confidence constant.
# Log RT (perceptual decision, z-scored within participant) partials out
# the remaining trial-level difficulty, and the shift of the
# rating-scale-locked epoch relative to face onset on slow trials.
#   confidence_z ~ HR_z + logRT_z + (1 | sID/face_outcome)
# One-sided positive, as Panel B. Own cache, so that it can rerun without
# invalidating the Figure 4 cache.
###########################################################################

FORMULA_WITHIN_STIM <- "confidence_z ~ HR_z + logRT_z + (1 | sID/face_outcome)"

glmdata_within_stim <- glmdata_ratingstart %>%
  mutate(precision    = factor(precision, levels = c("low", "high")),
         face_outcome = factor(face_outcome),
         log_rt       = ifelse(RT_perception > 0, log(RT_perception), NA)) %>%
  group_by(sID) %>%
  mutate(
    HR_z         = scale(HR_baseline_corrected)[, 1],
    confidence_z = scale(confidence)[, 1],
    logRT_z      = scale(log_rt)[, 1]
  ) %>%
  ungroup() %>%
  filter(!is.na(HR_z), !is.na(confidence_z), !is.na(logRT_z),
         !is.na(accuracy), !is.na(precision), !is.na(face_outcome),
         precision == "low", accuracy == 1)

t_thresh_within_stim <- derive_t_thresh(glmdata_within_stim)

within_stim_cache <- file.path("Data", "MetaCardio_perm_coupling_within_stim.RData")
within_stim_key   <- cache_key(
  data     = file.path("Data", "MetaCardio_cwt_glmdata_ratingstart.csv"),
  n_perm   = N_PERM,
  seed     = 123,
  t_thresh  = t_thresh_within_stim,
  n_rows    = nrow(glmdata_within_stim),
  formula   = FORMULA_WITHIN_STIM,
  one_sided = ONE_SIDED[["within_stim"]]
)

if (!cache_load(within_stim_cache, within_stim_key)) {
  set.seed(123)   # see Panel A
  results_within_stim <- run_cluster_permutation_flip_predictor(
    glmdata     = glmdata_within_stim,
    formula_str = FORMULA_WITHIN_STIM,
    term        = "HR_z",
    flip_var    = "HR_z",
    n_perm      = N_PERM,
    t_thresh    = t_thresh_within_stim,
    one_sided   = ONE_SIDED[["within_stim"]]
  )
  cache_save(within_stim_cache, within_stim_key, "results_within_stim")
}

# Figure: this model against Panel B, each with its +/- 1 SE ribbon and its
# significant cluster(s) as a bar of its own colour under the curves
within_stim_lbl <- "Identical stimuli, correct trials, RT controlled"
fig4B_lbl       <- "All trials"

within_stim_plot_data <- bind_rows(
  results_rs_perm     %>% mutate(model = fig4B_lbl),
  results_within_stim %>% mutate(model = within_stim_lbl)
) %>%
  mutate(model = factor(model, levels = c(fig4B_lbl, within_stim_lbl)))

within_stim_cols <- setNames(c(grey_dark, red_deep), c(fig4B_lbl, within_stim_lbl))

y_min    <- min(within_stim_plot_data$beta - within_stim_plot_data$se, na.rm = TRUE)
y_range  <- diff(range(c(within_stim_plot_data$beta - within_stim_plot_data$se,
                         within_stim_plot_data$beta + within_stim_plot_data$se),
                       na.rm = TRUE))
bar_y    <- c(y_min - 0.06 * y_range, y_min - 0.12 * y_range)
sig_bars <- within_stim_plot_data %>%
  filter(significant) %>%
  mutate(y = bar_y[as.integer(model)])

# Supp Figure 3: a single wide panel, which already reads well at the
# default size.
set_fig_base(14)

suppfig_within_stim <- ggplot(within_stim_plot_data,
                              aes(x = timepoint, y = beta,
                                  colour = model, fill = model)) +
  geom_hline(yintercept = 0, linetype = "dashed",
             colour = ref_line_col, linewidth = ref_line_lwd) +
  rating_scale_markers(rating_submit_s) +
  geom_ribbon(aes(ymin = beta - se, ymax = beta + se),
              alpha = 0.25, colour = NA) +
  geom_line(linewidth = 1.2) +
  geom_segment(data = sig_bars,
               aes(x = timepoint - 0.25, xend = timepoint + 0.25,
                   y = y, yend = y),
               linewidth = 2.5, show.legend = FALSE) +
  scale_colour_manual(values = within_stim_cols, name = NULL) +
  scale_fill_manual(values = within_stim_cols, name = NULL) +
  scale_x_continuous(name   = "Time relative to rating scale onset (s)",
                     breaks = pretty(within_stim_plot_data$timepoint, n = 8)) +
  scale_y_continuous(name = "β (HR → confidence)") +
  labs(title    = "HR-confidence coupling holds within identical stimuli",
       subtitle = "Low-precision correct trials, controlling for response time",
       caption  = "Bars = significant clusters (p < .05) | Ribbon = ± 1 SE") +
  my_theme() +
  theme(legend.position = "bottom")

print(suppfig_within_stim)

ggsave("Figures/MetaCardio_suppfigure_within_stimulus.png",
       suppfig_within_stim,
       width  = 2400 / 300,
       height = 2000 / 300,
       dpi    = 300,
       bg     = "white")

###########################################################################
# Bayes factors for the null panels (A, D, E) -----------------------------
# Per participant, the panel's model is refit with OLS in each timebin of a
# summary window (no random effect: one participant per fit), and the
# term's beta is averaged across bins. BF01 then tests those betas against
# 0 (one-sample JZS t-test). Requires >= 5 trials per bin and valid fits in
# at least half of the window's bins.
#   A (face-locked):     0 to 3.5 s after face onset (the post-stimulus epoch)
#   D, E (rating-scale-locked): -0.5 to 1.0 s around rating scale onset (the
#                   window in which HR-confidence coupling peaks, Fig 4B-C)
###########################################################################

MIN_TRIALS_PER_BIN <- 5

participant_bf <- function(data, formula, term, window) {
  bins <- sort(unique(data$timepoint[data$timepoint >= window[1] &
                                     data$timepoint <= window[2]]))
  betas <- data %>%
    filter(timepoint %in% bins) %>%
    group_by(sID, timepoint) %>%
    group_modify(~ {
      if (nrow(.x) < MIN_TRIALS_PER_BIN) return(tibble(beta_bin = NA_real_))
      fit <- tryCatch(lm(formula, data = .x), error = function(e) NULL)
      if (is.null(fit)) return(tibble(beta_bin = NA_real_))
      coefs <- coef(fit)
      tibble(beta_bin = if (term %in% names(coefs)) unname(coefs[term]) else NA_real_)
    }) %>%
    ungroup() %>%
    group_by(sID) %>%
    summarise(beta   = mean(beta_bin, na.rm = TRUE),
              n_bins = sum(!is.na(beta_bin)),
              .groups = "drop") %>%
    mutate(included = n_bins >= ceiling(length(bins) / 2))
  x <- betas$beta[betas$included]
  list(window = window, n_bins = length(bins), n_excluded = sum(!betas$included),
       x = x, tt = t.test(x, mu = 0), bf = bf01_ttest(x))
}

bf_accuracy <- participant_bf(glmdata_fo,
                              accuracy ~ HR_z + confidence_z + precision,
                              "HR_z", window = c(0, 3.5))
bf_cue      <- participant_bf(glmdata_cue,
                              confidence_z ~ HR_z * cue_validity + accuracy,
                              "HR_z:cue_validityinvalid", window = c(-0.5, 1.0))
bf_vol      <- participant_bf(glmdata_vol,
                              confidence_z ~ HR_z * BlockVolatility + accuracy,
                              "HR_z:BlockVolatilityvolatile", window = c(-0.5, 1.0))

###########################################################################
# Robustness check for Panel A: logistic model ----------------------------
# Panel A fits a linear mixed model to a binary outcome (accuracy 0/1).
# As a check, the same model is refit in each timebin as a logistic mixed
# model (glmer, binomial) on the observed data only (no permutations), and
# its HR_z z-curve is compared with the linear model's t-curve.
###########################################################################

FORMULA_ACC_LOGIT <- FORMULAS[["accuracy"]]

# Keyed like the permutation cache; the per-bin glmer fits take minutes
logit_cache <- file.path("Data", "MetaCardio_logistic_accuracy.RData")
logit_key   <- cache_key(
  data    = file.path("Data", "MetaCardio_cwt_glmdata_faceon.csv"),
  formula = FORMULA_ACC_LOGIT,
  n_rows  = nrow(glmdata_fo)
)

if (!cache_load(logit_cache, logit_key)) {
  results_accuracy_logit <- map_dfr(sort(unique(glmdata_fo$timepoint)), function(tp) {
    bin <- glmdata_fo %>% filter(timepoint == tp)
    if (n_distinct(bin$sID) < 5) return(NULL)
    # Convergence is recorded per bin below, so warnings are not printed
    fit <- tryCatch(
      suppressWarnings(
        glmer(as.formula(FORMULA_ACC_LOGIT), data = bin, family = binomial,
              control = glmerControl(optimizer = "bobyqa",
                                     optCtrl   = list(maxfun = 2e5)))),
      error = function(e) NULL)
    if (is.null(fit)) return(NULL)
    coefs <- summary(fit)$coefficients
    tibble(
      timepoint = tp,
      beta      = coefs["HR_z", "Estimate"],
      se        = coefs["HR_z", "Std. Error"],
      z_obs     = coefs["HR_z", "z value"],
      p_value   = coefs["HR_z", "Pr(>|z|)"],
      converged = length(fit@optinfo$conv$lme4$messages) == 0,
      singular  = isSingular(fit)
    )
  })
  cache_save(logit_cache, logit_key, "results_accuracy_logit")
}

# Bins where either model has no estimate (failed fit) are left out
logit_vs_linear <- results_accuracy_logit %>%
  inner_join(results_accuracy %>% select(timepoint, t_obs), by = "timepoint") %>%
  filter(is.finite(z_obs), is.finite(t_obs))

###########################################################################
# Reporting ---------------------------------------------------------------
###########################################################################

report_coupling <- function(results, label, model, term, t_thresh, bf = NULL,
                            one_sided = FALSE) {
  report_subheader(label)
  cat(sprintf("  Model: %s\n", model))
  null_dist <- attr(results, "null_dist")
  cat(sprintf("  N = %d, t threshold = %.3f, permutations = %d\n",
              max(results$n_subjects), t_thresh, length(null_dist)))
  report_clusters(results, term, t_thresh, one_sided = one_sided,
                  null_95 = quantile(null_dist, 0.95))
  if (!is.null(bf)) {
    cat(sprintf("  Bayes factor (participant-level betas, %.1f to %.1f s, %d bins):\n",
                bf$window[1], bf$window[2], bf$n_bins))
    cat(sprintf("    N = %d (excluded: %d); mean beta = %.4f, SD = %.4f\n",
                length(bf$x), bf$n_excluded, mean(bf$x), sd(bf$x)))
    cat(sprintf("    One-sample t vs 0: t(%d) = %.2f, %s\n",
                as.integer(bf$tt$parameter), bf$tt$statistic, fmt_p(bf$tt$p.value)))
    print_bf(bf$bf, indent = "    ")
    cat("\n")
  }
}

report_header("REPORTING — HR-confidence coupling (Figure 4)")
cat("BF01 > 1 favours the null; JZS prior on the participant-level betas.\n\n")

report_coupling(results_accuracy,
                "A. HR-accuracy (face-locked, two-tailed)",
                "accuracy ~ HR_z + confidence_z + precision + (1|sID)",
                "HR_z", t_thresh_acc, bf = bf_accuracy)
report_coupling(results_rs_perm,
                "B. HR-confidence (rating-scale-locked, two-tailed)",
                "confidence_z ~ HR_z + accuracy + precision + (1|sID)",
                "HR_z", t_thresh_rs, one_sided = FALSE)
report_coupling(results_prec_perm,
                "C. HR x precision (two-tailed; ref = high precision)",
                "confidence_z ~ HR_z * precision + cue_validity + accuracy + (1|sID)",
                "HR_z:precisionlow", t_thresh_prec, one_sided = FALSE)
report_coupling(results_cue_perm,
                "D. HR x cue validity (low precision, stable blocks, two-tailed)",
                "confidence_z ~ HR_z * cue_validity + accuracy + (1|sID)",
                "HR_z:cue_validityinvalid", t_thresh_cue, bf = bf_cue)
report_coupling(results_vol_perm,
                "E. HR x block volatility (low precision, two-tailed)",
                "confidence_z ~ HR_z * BlockVolatility + accuracy + (1|sID)",
                "HR_z:BlockVolatilityvolatile", t_thresh_vol, bf = bf_vol)

report_coupling(results_within_stim,
                "Supplementary: HR-confidence within identical stimuli (low precision, correct, two-tailed)",
                FORMULA_WITHIN_STIM, "HR_z", t_thresh_within_stim,
                one_sided = ONE_SIDED[["within_stim"]])
# Peak betas, so the attenuation relative to Panel B is read at the peak
# (the Panel B cluster spans almost the whole epoch, so a mean over it
# mostly reflects the early, pre-rating segment)
peak_row <- function(res) res[which.max(res$beta), ]
cat(sprintf("  Trials: %d (participant x emotion stimuli: %d)\n",
            nrow(distinct(glmdata_within_stim, sID, trial_number)),
            nrow(distinct(glmdata_within_stim, sID, face_outcome))))
cat(sprintf("  Peak beta: %.4f (SE %.4f) at %.2f s; Panel B peak: %.4f (SE %.4f) at %.2f s\n",
            peak_row(results_within_stim)$beta, peak_row(results_within_stim)$se,
            peak_row(results_within_stim)$timepoint,
            peak_row(results_rs_perm)$beta, peak_row(results_rs_perm)$se,
            peak_row(results_rs_perm)$timepoint))
cat(sprintf("  Median time the rating was submitted: %.2f s after rating scale onset\n\n",
            rating_submit_s))

report_subheader("Robustness: Panel A as a logistic mixed model (observed data, no permutations)")
cat(sprintf("  Model: %s  [glmer, binomial]\n", FORMULA_ACC_LOGIT))
# Bins whose fit failed are absent from results_accuracy_logit (the fit
# returns NULL), so the count is given out of the full timepoint grid, and
# the summaries use finite estimates only.
logit_ok <- results_accuracy_logit %>% filter(is.finite(z_obs))
cat(sprintf("  Timebins fitted: %d of %d; not converged: %d; singular: %d\n",
            nrow(logit_ok), n_distinct(glmdata_fo$timepoint),
            sum(!logit_ok$converged),
            sum(logit_ok$singular)))
cat(sprintf("  HR_z z range: [%.3f, %.3f]; max |z| = %.3f\n",
            min(logit_ok$z_obs), max(logit_ok$z_obs), max(abs(logit_ok$z_obs))))
cat(sprintf("  Bins with p < .05 (uncorrected): %d of %d\n",
            sum(logit_ok$p_value < .05), nrow(logit_ok)))
cat(sprintf("  Agreement with the linear model: r(z, t) = %.3f; same sign in %.0f%% of bins\n\n",
            cor(logit_vs_linear$z_obs, logit_vs_linear$t_obs),
            100 * mean(sign(logit_vs_linear$z_obs) == sign(logit_vs_linear$t_obs))))
