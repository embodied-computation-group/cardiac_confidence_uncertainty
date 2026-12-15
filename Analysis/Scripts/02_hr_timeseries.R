###########################################################################
# MetaCardio — 02 Heart rate (Figure 3)
#
# Cardiac descriptives (mean task HR, resting RMSSD) and the rating-scale-locked
# HR timecourse: grand mean vs baseline and the precision effect, each
# tested with a cluster-based sign-flip permutation test.
#
# Data:     Data/MetaCardio_cwt_glmdata_ratingstart.csv
#           Data/MetaCardio_cwt_physio_raw.csv
#           Data/MetaCardio_cwt_subj_level.csv
# Requires: Scripts/helpers.R
# Output:   Figures/MetaCardio_figure3.png
# Cache:    Data/MetaCardio_perm_hr_timeseries.RData (keyed on the data
#           and settings; delete to force a rerun of the permutation tests)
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

# Figure 3: the most compact of the main figures, and the one that reads
# correctly at the smallest size.
set_fig_base(13)

handlers("txtprogressbar")

# Load data ---------------------------------------------------------------
glmdata_ratingstart <- read.csv(file.path("Data", "MetaCardio_cwt_glmdata_ratingstart.csv"),
                                stringsAsFactors = FALSE)
physio              <- read.csv(file.path("Data", "MetaCardio_cwt_physio_raw.csv"),
                                stringsAsFactors = FALSE)
master              <- read.csv(file.path("Data", "MetaCardio_cwt_subj_level.csv"),
                                stringsAsFactors = FALSE)

# Median time the confidence rating was submitted, after the rating scale
# appeared; marked as a dotted line in Figure 3C (see helpers.R)
rating_submit_s <- rating_submit_median(glmdata_ratingstart)

# Override for quick smoke tests: options(metacardio.n_perm = 5) before
# sourcing. (A plain variable would be wiped by rm(list = ls()) above.)
N_PERM <- getOption("metacardio.n_perm", 1000)

###########################################################################
# Cardiac descriptives ----------------------------------------------------
# Mean task HR from artifact- and break-free beats; resting RMSSD from the
# separate resting-state session.
###########################################################################

hr_subj <- physio %>%
  filter(artifact_flag == 0, break_flag == 0,
         !is.na(instantaneous_HR)) %>%
  group_by(sID) %>%
  summarise(mean_HR = mean(instantaneous_HR, na.rm = TRUE), .groups = "drop")

rmssd_subj <- master %>%
  filter(!is.na(HRV_RMSSD_rest)) %>%
  select(sID, HRV_RMSSD_rest)

###########################################################################
# Rating-scale-locked HR vs baseline --------------------------------------
# One-sample t per timepoint on participant means; two-tailed cluster test.
###########################################################################

cue_subj <- glmdata_ratingstart %>%
  filter(!is.na(HR_baseline_corrected)) %>%
  group_by(sID, timepoint) %>%
  summarise(HR_mean = mean(HR_baseline_corrected, na.rm = TRUE),
            .groups = "drop")

cue_timecourse_base <- cue_subj %>%
  group_by(timepoint) %>%
  summarise(
    grand_mean = mean(HR_mean, na.rm = TRUE),
    se         = sd(HR_mean,   na.rm = TRUE) / sqrt(n()),
    n_subjects = n(),
    t_obs      = t.test(HR_mean, mu = 0)$statistic,
    .groups    = "drop"
  )

T_THRESH_A <- derive_t_thresh(cue_subj)

subjects_hr <- unique(cue_subj$sID)
n_sub_hr    <- length(subjects_hr)

# Precision-effect data (used below; prepared here so the cache key can
# include its threshold and size)
glmdata_rs_prec <- glmdata_ratingstart %>%
  mutate(precision = factor(precision, levels = c("high", "low"))) %>%
  filter(!is.na(HR_baseline_corrected), !is.na(precision))

timepoints_rs_prec <- sort(unique(glmdata_rs_prec$timepoint))
subjects_rs_prec   <- unique(glmdata_rs_prec$sID)
n_sub_rs_prec      <- length(subjects_rs_prec)

FORMULA_PREC_RS <- "HR_baseline_corrected ~ precision + (1 | sID)"

T_THRESH_PREC_RS <- derive_t_thresh(glmdata_rs_prec)

# Cache -------------------------------------------------------------------
# Loaded only if it was computed from the same data file and settings.
perm_cache <- file.path("Data", "MetaCardio_perm_hr_timeseries.RData")
perm_key   <- cache_key(
  data          = file.path("Data", "MetaCardio_cwt_glmdata_ratingstart.csv"),
  n_perm        = N_PERM,
  t_thresh_a    = T_THRESH_A,
  t_thresh_prec = T_THRESH_PREC_RS,
  n_sub         = n_sub_hr,
  n_rows_prec   = nrow(glmdata_rs_prec),
  formula_prec  = FORMULA_PREC_RS,
  seed          = 123
)
run_perms <- !cache_load(perm_cache, perm_key)

if (run_perms) {
  # Seed right before each permutation loop, so each null distribution is
  # reproducible on its own (not only when the other loop ran first).
  set.seed(123)
  null_hr <- with_progress({
    p <- progressor(steps = N_PERM)
    map_dbl(seq_len(N_PERM), function(i) {
      p()
      signs    <- sample(c(-1, 1), n_sub_hr, replace = TRUE)
      sign_map <- tibble(sID = subjects_hr, sign = signs)
      perm_t   <- cue_subj %>%
        left_join(sign_map, by = "sID") %>%
        mutate(HR_mean = HR_mean * sign) %>%
        group_by(timepoint) %>%
        summarise(t = t.test(HR_mean, mu = 0)$statistic, .groups = "drop") %>%
        pull(t)
      max_cluster_mass(perm_t, T_THRESH_A, one_sided = FALSE)
    })
  })

  cue_timecourse <- cue_timecourse_base %>%
    mutate(
      cluster_p   = assign_cluster_p(t_obs, T_THRESH_A, null_hr, one_sided = FALSE),
      significant = !is.na(cluster_p) & cluster_p < 0.05
    )
} else {
  stopifnot(exists("null_hr"), exists("cue_timecourse"))
  stopifnot(all(c("cluster_p", "significant") %in% names(cue_timecourse)))
}

###########################################################################
# Rating-scale-locked HR by precision -------------------------------------
# LMM per timepoint: HR_baseline_corrected ~ precision + (1|sID), high
# precision as reference; two-tailed cluster test on the precision term.
###########################################################################

fit_prec_rs <- function(data) {
  map_dfr(timepoints_rs_prec, function(tp) {
    bin <- data %>% filter(timepoint == tp)
    # A timepoint that cannot be fit keeps its row with t = NA, so that the
    # cluster helpers see a gap there instead of joining its neighbours.
    na_row <- tibble(timepoint = tp, n_subjects = n_distinct(bin$sID),
                     beta = NA_real_, se = NA_real_, t_obs = NA_real_)
    if (n_distinct(bin$sID) < 5) return(na_row)
    fit <- tryCatch(
      lmer(as.formula(FORMULA_PREC_RS),
           data = bin, REML = TRUE,
           control = lmerControl(optimizer = "bobyqa",
                                 optCtrl   = list(maxfun = 2e5))),
      error = function(e) NULL)
    if (is.null(fit)) return(na_row)
    coefs <- summary(fit)$coefficients
    if (!"precisionlow" %in% rownames(coefs)) return(na_row)
    tibble(
      timepoint  = tp,
      n_subjects = n_distinct(bin$sID),
      beta       = coefs["precisionlow", "Estimate"],
      se         = coefs["precisionlow", "Std. Error"],
      t_obs      = coefs["precisionlow", "t value"]
    )
  })
}

if (run_perms) {
  results_prec_rs <- fit_prec_rs(glmdata_rs_prec)

  set.seed(123)   # see the grand-mean block above
  null_prec_rs <- with_progress({
    p <- progressor(steps = N_PERM)
    map_dbl(seq_len(N_PERM), function(i) {
      p()
      signs    <- sample(c(-1, 1), n_sub_rs_prec, replace = TRUE)
      sign_map <- tibble(sID = subjects_rs_prec, sign = signs)
      perm <- glmdata_rs_prec %>%
        left_join(sign_map, by = "sID") %>%
        mutate(HR_baseline_corrected = HR_baseline_corrected * sign) %>%
        select(-sign)
      tc <- fit_prec_rs(perm)
      max_cluster_mass(tc$t_obs, T_THRESH_PREC_RS, one_sided = FALSE)
    })
  })

  results_prec_rs <- results_prec_rs %>%
    mutate(
      cluster_p   = assign_cluster_p(t_obs, T_THRESH_PREC_RS,
                                     null_prec_rs, one_sided = FALSE),
      significant = !is.na(cluster_p) & cluster_p < 0.05
    )

  # Written only after a fresh computation, never after a load
  cache_save(perm_cache, perm_key,
             "cue_timecourse", "null_hr", "results_prec_rs", "null_prec_rs")
} else {
  stopifnot(exists("results_prec_rs"), exists("null_prec_rs"))
}

# Grand means per precision (for plotting)
prec_grand_rs <- glmdata_rs_prec %>%
  group_by(sID, precision, timepoint) %>%
  summarise(HR = mean(HR_baseline_corrected, na.rm = TRUE), .groups = "drop") %>%
  group_by(precision, timepoint) %>%
  summarise(
    M  = mean(HR, na.rm = TRUE),
    SE = sd(HR,   na.rm = TRUE) / sqrt(n()),
    .groups = "drop"
  )

###########################################################################
# Figure 3 ----------------------------------------------------------------
###########################################################################

fig3_desc_hr <- ggplot(hr_subj, aes(x = mean_HR)) +
  geom_histogram(binwidth = 3, fill = red_mid, colour = "white",
                 linewidth = 0.4, alpha = 0.85) +
  geom_vline(xintercept = mean(hr_subj$mean_HR),
             colour = grey_dark, linetype = "dashed", linewidth = 0.9) +
  annotate("text",
           x = mean(hr_subj$mean_HR) + 0.03 * diff(range(hr_subj$mean_HR)),
           y = Inf,
           label = sprintf("M = %.1f", mean(hr_subj$mean_HR)),
           hjust = 0, vjust = 1.3,
           size = ann_size(4.6), colour = grey_dark, fontface = "italic") +
  scale_x_continuous(breaks = seq(50, 120, by = 10)) +
  scale_y_continuous(expand = expansion(mult = c(0, 0.08))) +
  coord_cartesian(ylim = c(0, 28)) +
  labs(title = "Mean Heart Rate",
       x = "Mean HR (BPM)", y = "Count", tag = "A") +
  my_theme() +
  theme(legend.position = "none")

fig3_desc_rmssd <- ggplot(rmssd_subj, aes(x = HRV_RMSSD_rest)) +
  geom_histogram(binwidth = 8, fill = hrv_col, colour = "white",
                 linewidth = 0.4, alpha = 0.85) +
  geom_vline(xintercept = mean(rmssd_subj$HRV_RMSSD_rest),
             colour = grey_dark, linetype = "dashed", linewidth = 0.9) +
  annotate("text",
           x = mean(rmssd_subj$HRV_RMSSD_rest) +
             0.03 * diff(range(rmssd_subj$HRV_RMSSD_rest)),
           y = Inf,
           label = sprintf("M = %.1f", mean(rmssd_subj$HRV_RMSSD_rest)),
           hjust = 0, vjust = 1.6,
           size = ann_size(4.6), colour = grey_dark, fontface = "italic") +
  scale_x_continuous(breaks = pretty(rmssd_subj$HRV_RMSSD_rest, n = 6)) +
  scale_y_continuous(expand = expansion(mult = c(0, 0.08))) +
  labs(title = "Resting HRV",
       x = "RMSSD (ms)", y = "Count", tag = "B") +
  my_theme() +
  theme(legend.position = "none")

fig3_desc <- fig3_desc_hr / fig3_desc_rmssd +
  plot_layout(heights = c(1, 1))

# Timepoints in a significant precision-effect cluster, drawn as a bar under
# the curves (the shading is the grand-mean test against baseline)
prec_sig_rs <- results_prec_rs %>% filter(significant)
prec_bar_y  <- min(prec_grand_rs$M - prec_grand_rs$SE, na.rm = TRUE) -
  0.08 * diff(range(prec_grand_rs$M, na.rm = TRUE))

fig3_ts <- ggplot(prec_grand_rs,
                  aes(x = timepoint, y = M,
                      colour = precision, fill = precision,
                      group = precision)) +
  geom_rect(
    data = cue_timecourse %>% filter(significant),
    aes(xmin = timepoint - 0.25, xmax = timepoint + 0.25,
        ymin = -Inf, ymax = Inf),
    fill = grey_light, alpha = 0.4, inherit.aes = FALSE
  ) +
  geom_hline(yintercept = 0, linetype = "dashed",
             colour = ref_line_col, linewidth = ref_line_lwd) +
  rating_scale_markers(rating_submit_s) +
  geom_ribbon(aes(ymin = M - SE, ymax = M + SE),
              alpha = 0.25, colour = NA) +
  geom_line(linewidth = 1.2) +
  geom_segment(
    data = prec_sig_rs,
    aes(x = timepoint - 0.25, xend = timepoint + 0.25,
        y = prec_bar_y, yend = prec_bar_y),
    linewidth = 1.2, colour = grey_dark, alpha = 0.6, lineend = "butt",
    inherit.aes = FALSE
  ) +
  scale_colour_manual(values = prec_cols, name = "Precision",
                      labels = c(high = "High", low = "Low")) +
  scale_fill_manual(values   = prec_cols, name = "Precision",
                    labels = c(high = "High", low = "Low")) +
  scale_x_continuous(
    name   = "Time relative to rating scale onset (s)",
    breaks = pretty(prec_grand_rs$timepoint, n = 8)
  ) +
  scale_y_continuous(name = "ΔHR from baseline (bpm)") +
  labs(
    title    = "Rating-scale-locked Heart Rate by Precision",
    tag      = "C"
  ) +
  my_theme() +
  theme(legend.position = "right")

# The caption belongs to the whole figure, not to panel C: panel C is only
# two thirds of the width, so at the larger caption size a caption anchored
# there is wider than its panel and gets clipped at the figure's left edge.
figure_3 <- (fig3_desc | fig3_ts) +
  plot_layout(widths = c(1, 2)) +
  plot_annotation(
    caption = paste0("Shaded = HR differs from baseline; ",
                     "bar = high vs low precision differ ",
                     "(cluster-corrected p < .05)"),
    theme   = caption_theme()
  )

print(figure_3)

ggsave("Figures/MetaCardio_figure3.png",
       figure_3,
       width  = 8.15,
       height = 4.5,
       dpi    = 300,
       bg     = "white")

###########################################################################
# Reporting ---------------------------------------------------------------
###########################################################################

report_header("REPORTING — Heart rate (Figure 3)")

report_subheader("Cardiac descriptives (Fig 3A-B)")
cat(sprintf("  Mean task HR:   N = %d, M = %.1f BPM, SD = %.1f\n",
            nrow(hr_subj), mean(hr_subj$mean_HR), sd(hr_subj$mean_HR)))
cat(sprintf("  Resting RMSSD:  N = %d, M = %.1f ms, SD = %.1f\n\n",
            nrow(rmssd_subj), mean(rmssd_subj$HRV_RMSSD_rest),
            sd(rmssd_subj$HRV_RMSSD_rest)))

report_subheader("Rating-scale-locked HR vs baseline (Fig 3C shading; one-sample t, two-tailed)")
cat(sprintf("  N = %d, t threshold = %.3f, permutations = %d\n",
            max(cue_timecourse$n_subjects, na.rm = TRUE), T_THRESH_A,
            length(null_hr)))
report_clusters(cue_timecourse, "Grand-mean HR", T_THRESH_A,
                quantile(null_hr, 0.95))

report_subheader("Rating-scale-locked HR by precision (Fig 3C, two-tailed)")
cat("  Model: HR_baseline_corrected ~ precision + (1|sID)\n")
cat(sprintf("  N = %d, t threshold = %.3f, permutations = %d\n",
            max(results_prec_rs$n_subjects), T_THRESH_PREC_RS,
            length(null_prec_rs)))
report_clusters(results_prec_rs,
                "Precision main effect (low vs high, ref = high)",
                T_THRESH_PREC_RS, quantile(null_prec_rs, 0.95))
