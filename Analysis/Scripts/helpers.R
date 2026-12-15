###########################################################################
# MetaCardio — Shared helpers
#
# Palette, ggplot theme, statistical and reporting utilities.
# Sourced by every analysis script; reads no data and runs no analyses
# when sourced (load_coupling_betas() reads data only when called).
###########################################################################

suppressPackageStartupMessages({
  library(dplyr)
  library(ggplot2)
})

# Palette -----------------------------------------------------------------
# Low precision = red, high precision = dark grey throughout. The second
# level of the other contrasts (incorrect, invalid, volatile) is blue-grey,
# so it is never confused with low precision. Blue-grey is clearly
# lighter than the dark grey it is shown next to (Fig 2B/C), so the two
# stay apart in greyscale and with red-green colour blindness
# (deuteranopia, protanopia). The lighter reds are tints of the same hue
# (no blue added), so ribbons and fills read as red, not purple.

red_deep   <- "#9B1B1F"   # low precision; lines and points
red_mid    <- "#AD4447"   # ribbons and histogram fills (18% tint of red_deep)
red_light  <- "#BE6B6D"   # 35% tint
rose       <- "#D2989A"   # 55% tint
blue_deep  <- "#5A7D9A"   # blue-grey: incorrect / invalid / volatile
grey_dark  <- "#3A3A3A"   # high precision
grey_mid   <- "#6E6E6E"
grey_light <- "#C8C8C8"

prec_cols <- c(high = grey_dark, low = red_deep)

prec_cols_beh  <- c(High = grey_dark,     Low      = red_deep)
valid_cols_beh <- c(Valid = grey_dark,    Invalid  = blue_deep)
vol_cols_beh   <- c(Stable = grey_dark,   Volatile = blue_deep)
acc_cols_beh   <- c(Correct = grey_dark,  Incorrect = blue_deep)

# Resting HRV (a trait measure, not task heart rate) in blue-grey, so it is
# set apart from the task-HR panels (Fig 3B, Fig 5A/C)
hrv_col <- blue_deep

# Reference lines (zero / chance), the same in every figure
ref_line_col <- grey_mid
ref_line_lwd <- 0.75

mean_col <- "black"   # mean crossbars

# Theme -------------------------------------------------------------------
# Figure font: "sans" (Arial on Windows, Helvetica/Liberation Sans
# elsewhere). Another family name is used where it is registered, serif
# otherwise. On Windows a
# font is available to the graphics device only after windowsFonts()
# registration (windowsFonts("arimo") returns NULL, not an error, when it
# is missing). Off Windows, windowsFonts() does not exist, so we check the
# system font list via systemfonts if that package is installed.
fig_font <- function(base_family = "sans") {
  has_font <- if (.Platform$OS.type == "windows") {
    !is.null(grDevices::windowsFonts(base_family)[[1]])
  } else if (requireNamespace("systemfonts", quietly = TRUE)) {
    tolower(base_family) %in% tolower(systemfonts::system_fonts()$family)
  } else FALSE
  if (has_font) base_family else "serif"
}

# Base text size per figure. Each script calls set_fig_base() once, before it
# builds any panel, and the value is chosen by eye for that figure rather than
# from its width: how much text a figure can carry depends on how many panels
# sit side by side, not on how wide it is. Figure 2 is 14in but three columns,
# so its panels (4.7in) are narrower than Figure 3's (5.4in) and it can take
# less text, even though it is nearly twice as wide.
FIG_BASE_DEFAULT <- 14

set_fig_base <- function(base_size) {
  options(metacardio.fig_base = base_size)
  invisible(base_size)
}

fig_base <- function() getOption("metacardio.fig_base", FIG_BASE_DEFAULT)

# annotate() text is sized in millimetres and does not follow the theme, so it
# has to be scaled by hand. Wrap every annotate()/geom_text() size in this.
ann_size <- function(mm) mm * fig_base() / FIG_BASE_DEFAULT

# Panel titles and axis titles are capped. They scale with the PANEL, and a
# wide figure's panels are no wider than a narrow figure's while its titles
# are just as long -- without these caps Figure 4's row of three panels runs
# title into title and clips "Time relative to rating scale onset (s)" at the
# edge.
# The tick labels, which carry most of the readability, are left uncapped.
FIG_MAX_TITLE      <- 17
FIG_MAX_AXIS_TITLE <- 17

my_theme <- function(base_size = fig_base(), base_family = "sans") {
  fam <- fig_font(base_family)
  theme_classic(base_size = base_size, base_family = fam) +
    theme(
      plot.title       = element_text(hjust = 0.5, face = "bold",
                                      colour = mean_col,
                                      size   = min(base_size * 1.2,
                                                   FIG_MAX_TITLE)),
      plot.subtitle    = element_text(hjust = 0.5, colour = grey_dark,
                                      size  = base_size * 13 / 14),
      axis.title       = element_text(face = "bold",
                                      size = min(base_size * 15 / 14,
                                                 FIG_MAX_AXIS_TITLE)),
      axis.text        = element_text(colour = grey_dark,
                                      size   = base_size * 13 / 14),
      plot.caption     = element_text(hjust = 1, colour = grey_dark,
                                      size  = base_size * 12 / 14),
      legend.title     = element_text(size = base_size),
      legend.text      = element_text(colour = grey_dark,
                                      size   = base_size * 13 / 14),
      axis.line        = element_line(linewidth = 1.2, colour = "black"),
      strip.background = element_rect(fill = "#F5EDED", colour = NA),
      strip.text       = element_text(face = "bold", colour = mean_col),
      panel.grid.minor = element_blank()
    )
}

# Caption style for figures assembled with patchwork. A caption passed to
# plot_annotation() is drawn by patchwork against the *global* ggplot theme,
# not the my_theme() of the panels, so it would otherwise come out at the
# default 8.8pt, the smallest text in the figure. Keep this in step with
# plot.caption in my_theme() above.
caption_theme <- function(base_size = fig_base()) {
  theme(plot.caption = element_text(hjust  = 1,
                                    size   = base_size * 12 / 14,
                                    colour = grey_dark,
                                    family = fig_font()))
}

# Rating-scale-locked panels ----------------------------------------------
# Every rating-scale-locked time course marks two events: the rating scale
# appearing (t = 0) and the median time the confidence rating was submitted
# after it. Both are defined once here, so that every panel marks them at
# the same time and in the same style.

RATINGSTART_PATH <- file.path("Data", "MetaCardio_cwt_glmdata_ratingstart.csv")

# Median RT_confidence across all trials in the rating-scale-locked file,
# one value per trial (the file holds one row per trial x timebin). Pass the
# data frame as read from disk, before any analysis filtering: the subsets
# differ from panel to panel, and the marked time should not.
rating_submit_median <- function(data = NULL) {
  if (is.null(data)) data <- read.csv(RATINGSTART_PATH, stringsAsFactors = FALSE)
  stopifnot(all(c("sID", "trial_number", "RT_confidence") %in% names(data)))
  data %>%
    distinct(sID, trial_number, RT_confidence) %>%
    pull(RT_confidence) %>%
    median(na.rm = TRUE)
}

# The two markers as a list of layers: longdash at the rating scale onset,
# dotted at the median submission time. Face-locked panels do not get these
# -- they keep their single line at face onset.
rating_scale_markers <- function(submit_time = rating_submit_median()) {
  list(
    geom_vline(xintercept = 0, linetype = "longdash",
               colour = grey_dark, linewidth = 0.65),
    geom_vline(xintercept = submit_time, linetype = "dotted",
               colour = grey_dark, linewidth = 0.65)
  )
}

# Statistical helpers -----------------------------------------------------

# Paired t-test, falling back to Wilcoxon if the differences are non-normal
# (Shapiro-Wilk p < .05)
paired_test <- function(x, y) {
  d  <- x - y
  sw <- shapiro.test(d)
  if (sw$p.value < .05) {
    # Zero differences are dropped before the test. R <= 4.5 did this inside
    # wilcox.test(); R >= 4.6 keeps them in the ranking (Pratt), which changes
    # V and the p-value. Dropping them here gives the same result on both.
    d_nz <- d[!is.na(d) & d != 0]
    tt  <- wilcox.test(d_nz, mu = 0)
    # The paired test's statistic is V, the sum of the positive signed ranks
    lbl <- sprintf("V = %.0f, %s  [Wilcoxon]", tt$statistic, fmt_p(tt$p.value))
  } else {
    tt  <- t.test(x, y, paired = TRUE)
    lbl <- sprintf("t(%s) = %.2f, %s",
                   round(tt$parameter, 1), tt$statistic, fmt_p(tt$p.value))
  }
  list(test = tt, label = lbl)
}

cohens_d_paired <- function(x, y) {
  d <- x - y
  mean(d, na.rm = TRUE) / sd(d, na.rm = TRUE)
}

# Matched-pairs rank-biserial correlation (Kerby, 2014):
#   r = (sum of positive ranks - sum of negative ranks) / (sum of all ranks)
# computed on the non-zero differences x - y (as in paired_test()).
# Positive r means x > y, the same direction as cohens_d_paired(x, y).
# Computed from the differences rather than from wilcox.test()'s V, whose
# handling of zero differences depends on the R version.
rank_biserial_r <- function(x, y) {
  d  <- x - y
  d  <- d[!is.na(d) & d != 0]
  rk <- rank(abs(d))
  (sum(rk[d > 0]) - sum(rk[d < 0])) / sum(rk)
}

# Effect-size label matching whichever test paired_test() ran, with a 95%
# CI. The point estimates are unchanged; only the interval is new.
#   Wilcoxon rows: rank-biserial r (Kerby, 2014) with a percentile
#     bootstrap CI over participants (BOOT_R resamples, seed 123), since r
#     has no convenient closed-form interval.
#   t-test rows:   Cohen's dz = mean(x - y) / sd(x - y) with the exact
#     noncentral-t CI (d_paired_ci()).
# An r of exactly -1 or 1 means every participant's difference went the same
# way; the bootstrap CI then collapses onto that bound, which is correct and
# not a formatting error.
paired_es <- function(res, x, y) {
  if (grepl("Wilcoxon", res$label)) {
    ci <- boot_ci_pairs(x, y, rank_biserial_r)
    sprintf("r = %.3f, 95%% CI [%.3f, %.3f]  [rank-biserial, bootstrap CI]",
            ci[["est"]], ci[["lo"]], ci[["hi"]])
  } else {
    ci <- d_paired_ci(x, y)
    sprintf("d = %.3f, 95%% CI [%.3f, %.3f]  [Cohen's d, paired; noncentral-t CI]",
            ci[["d"]], ci[["lo"]], ci[["hi"]])
  }
}

# Partial Pearson correlation of x and y controlling for one covariate.
# Both variables are residualised on the covariate; df = n - 3.
partial_cor_test <- function(x, y, covar) {
  ok <- complete.cases(x, y, covar)
  x  <- x[ok]; y <- y[ok]; covar <- covar[ok]
  rx <- resid(lm(x ~ covar))
  ry <- resid(lm(y ~ covar))
  n  <- length(rx)
  r  <- cor(rx, ry)
  df <- n - 3
  t  <- r * sqrt(df / (1 - r^2))
  ci <- tanh(atanh(r) + c(-1, 1) * qnorm(0.975) / sqrt(n - 4))
  list(estimate = r, parameter = df, p.value = 2 * pt(-abs(t), df),
       conf.int = ci, n = n, resid_x = rx, resid_y = ry)
}

sig_stars <- function(p) {
  ifelse(p < .001, "***", ifelse(p < .01, "**", ifelse(p < .05, "*", "ns")))
}

# Cluster-forming threshold: the two-sided .05 critical t for a one-sample
# test across participants, df = (median participants per timepoint) - 1.
# The same value is used whichever tail a test uses, and for the LMM t values
# (whose Satterthwaite df are far larger, critical t about 1.96), so it is a
# common, slightly conservative cut-off rather than each test's own .05
# point. That is a choice; changing it changes cluster extents.
derive_t_thresh <- function(glmdata) {
  med_n <- glmdata %>%
    group_by(timepoint) %>%
    summarise(n = n_distinct(sID), .groups = "drop") %>%
    pull(n) %>%
    median()
  qt(0.975, df = med_n - 1)
}

# Reporting helpers -------------------------------------------------------

# APA-style p-value (one value at a time). A value just below .05 that
# would round up to .050 (so that "p = .050" sits next to a "*" from
# sig_stars()) is printed with one more digit instead.
fmt_p <- function(p) {
  if (length(p) != 1) stop("fmt_p() formats one p-value at a time")
  if (is.na(p))    return("p = NA")
  if (p < .001)    return("p < .001")
  if (p >= .9995)  return("p > .999")   # round(p * 1000) would print ".1000"
  if (p < .05 && round(p * 1000) >= 50) return(sprintf("p = .%04d", round(p * 10000)))
  sprintf("p = .%03d", round(p * 1000))
}

# One-line correlation summary for cor.test() or partial_cor_test() output
fmt_cor <- function(ct) {
  sprintf("r(%d) = %.3f, %s, 95%% CI [%.3f, %.3f]",
          as.integer(ct$parameter), ct$estimate, fmt_p(ct$p.value),
          ct$conf.int[1], ct$conf.int[2])
}

report_header <- function(title) {
  cat("\n==========================================================\n")
  cat(title, "\n")
  cat("==========================================================\n\n")
}

report_subheader <- function(title) {
  cat("----------------------------------------------------------\n")
  cat(title, "\n")
  cat("----------------------------------------------------------\n")
}

# Descriptives + test + effect-size block for a two-condition comparison
print_test_block <- function(label, desc_df, test_label, es_label) {
  report_subheader(label)
  print(as.data.frame(desc_df), row.names = FALSE)
  cat("  Test:        ", test_label, "\n")
  cat("  Effect size: ", es_label,  "\n\n")
}

# Repeated-measures ANOVA table from ezANOVA() (RT priming, 05_supplementary.R)
print_anova <- function(aov) {
  for (eff in aov$ANOVA$Effect) {
    r <- aov$ANOVA[aov$ANOVA$Effect == eff, ]
    cat(sprintf("  %-40s F(%d, %d) = %7.2f, %s, ges = %.4f\n",
                eff, r$DFn, r$DFd, r$F, fmt_p(r$p), r$ges))
  }
  cat("\n")
}

# Type III F table of a mixed model, from lmerTest's anova() (Satterthwaite df)
print_lmer_anova <- function(aov_tab) {
  for (eff in rownames(aov_tab)) {
    r <- aov_tab[eff, ]
    cat(sprintf("  %-40s F(%d, %.1f) = %7.2f, %s\n",
                eff, r$NumDF, r$DenDF, r$`F value`, fmt_p(r$`Pr(>F)`)))
  }
  cat("\n")
}

# Cluster-permutation summary. `results` has one row per timepoint with the
# observed t, cluster p and significance flag. Clusters are re-formed here
# with cluster_ids(), exactly as the test formed them (runs of adjacent
# timepoints beyond the threshold with the same sign), so that two touching
# clusters of opposite sign are never merged into one line. When no cluster
# is significant, the largest supra-threshold cluster is still reported
# with its p, so that "no significant clusters" is not read as "no bin
# passed the threshold".
report_clusters <- function(results, label, t_thresh, null_95 = NA,
                            t_col = "t_obs", p_col = "cluster_p",
                            sig_col = "significant", one_sided = FALSE) {
  cat(sprintf("  %s\n", label))
  res <- results %>% arrange(timepoint)
  cid <- cluster_ids(res[[t_col]], t_thresh, one_sided)

  clusters <- lapply(unique(na.omit(cid)), function(k) {
    rows   <- res[!is.na(cid) & cid == k, ]
    i_peak <- which.max(abs(rows[[t_col]]))
    p      <- suppressWarnings(min(rows[[p_col]], na.rm = TRUE))
    list(window  = range(rows$timepoint),
         peak_t  = rows[[t_col]][i_peak],
         peak_tp = rows$timepoint[i_peak],
         mass    = sum(rows[[t_col]]),
         p       = if (is.finite(p)) p else NA_real_,
         sig     = any(rows[[sig_col]], na.rm = TRUE))
  })
  sig_cl <- Filter(function(cl) cl$sig, clusters)

  if (length(sig_cl) == 0) {
    cat("    No significant clusters\n")
    # For a one-sided (positive) test only the largest positive t matters
    if (one_sided) {
      cat(sprintf("    Max observed t = %.3f (t threshold = %.3f)\n",
                  max(res[[t_col]], na.rm = TRUE), t_thresh))
    } else {
      cat(sprintf("    Max observed |t| = %.3f (t threshold = %.3f)\n",
                  max(abs(res[[t_col]]), na.rm = TRUE), t_thresh))
    }
    if (length(clusters) > 0) {
      big <- clusters[[which.max(vapply(clusters, function(cl) abs(cl$mass), 1))]]
      cat(sprintf("    Largest supra-threshold cluster: window = [%.2f, %.2f] s, mass = %.3f, %s (n.s.)\n",
                  big$window[1], big$window[2], big$mass, fmt_p(big$p)))
    }
  } else {
    for (i in seq_along(sig_cl)) {
      cl <- sig_cl[[i]]
      cat(sprintf("    Cluster %d: window = [%.2f, %.2f] s, peak t = %.3f at %.2f s, mass = %.3f, %s\n",
                  i, cl$window[1], cl$window[2], cl$peak_t, cl$peak_tp, cl$mass,
                  fmt_p(cl$p)))
    }
    # Supra-threshold clusters that did not survive the permutation test are
    # listed too, so a two-tailed test reports both tails: an excursion in
    # the unpredicted direction is visible in the output rather than dropped
    # because a cluster elsewhere was significant. Numbering of the
    # significant clusters above is unaffected.
    ns_cl <- Filter(function(cl) !cl$sig, clusters)
    for (i in seq_along(ns_cl)) {
      cl <- ns_cl[[i]]
      cat(sprintf("    Cluster %d (n.s.): window = [%.2f, %.2f] s, peak t = %.3f at %.2f s, mass = %.3f, %s\n",
                  length(sig_cl) + i, cl$window[1], cl$window[2], cl$peak_t,
                  cl$peak_tp, cl$mass, fmt_p(cl$p)))
    }
  }
  if (!is.na(null_95))
    cat(sprintf("    Null 95th percentile = %.3f\n", null_95))
  cat("\n")
}

# Bayes factors for null results ------------------------------------------
# BF01 = 1 / BF10 under default JZS priors (BayesFactor package), with a
# prior-width sensitivity check.
#   ttestBF:       medium rscale = sqrt(2)/2; sensitivity at 0.5 and 1.0
#   correlationBF: medium rscale = 1/3; 0.5 and 1.0 are both wider

BF_RSCALES <- list(`0.5` = 0.5, medium = "medium", `1.0` = 1.0)

bf01_ttest <- function(x) {
  sapply(BF_RSCALES, function(rs)
    1 / BayesFactor::extractBF(BayesFactor::ttestBF(x = x, mu = 0, rscale = rs))$bf)
}

bf01_cor <- function(x, y) {
  sapply(BF_RSCALES, function(rs)
    1 / BayesFactor::extractBF(BayesFactor::correlationBF(x, y, rscale = rs))$bf)
}

bf_label <- function(bf01) {
  case_when(
    bf01 < 1   ~ "evidence for H1",
    bf01 < 3   ~ "anecdotal evidence for H0",
    bf01 < 10  ~ "moderate evidence for H0",
    bf01 < 30  ~ "strong evidence for H0",
    bf01 < 100 ~ "very strong evidence for H0",
    TRUE       ~ "extreme evidence for H0"
  )
}

# Same category at every width = stable; a shift that stays on one side of
# both BF01 = 1 (direction of the evidence) and BF01 = 3 (moderate evidence)
# keeps the conclusion; crossing either boundary is flagged, naming it.
bf_stability <- function(bf01) {
  if (length(unique(bf_label(bf01))) == 1) return("stable across prior widths")
  side <- cut(bf01, c(-Inf, 1, 3, Inf))
  if (length(unique(side)) == 1)
    return("category shifts across widths, same conclusion")
  crossed <- c(if (any(bf01 < 1) && any(bf01 >= 1)) "1",
               if (any(bf01 < 3) && any(bf01 >= 3)) "3")
  sprintf("!! conclusion CHANGES across prior widths (crosses BF01 = %s)",
          paste(crossed, collapse = " and "))
}

fmt_bf <- function(b) if (b >= 100) sprintf("%.0f", b) else sprintf("%.2f", b)

print_bf <- function(bf01, indent = "  ") {
  cat(sprintf("%sBF01: rscale 0.5 = %s | medium = %s [primary] | 1.0 = %s\n",
              indent, fmt_bf(bf01[["0.5"]]), fmt_bf(bf01[["medium"]]),
              fmt_bf(bf01[["1.0"]])))
  cat(sprintf("%s      %s; %s\n", indent, bf_label(bf01[["medium"]]),
              bf_stability(bf01)))
}

# Cluster-based permutation helpers ---------------------------------------
# Operate on a vector of per-timepoint t values (one per timepoint, in time
# order; NA where no model could be fit); nulls are built by sign-flipping
# HR per participant.

# Cluster membership of each timepoint: a cluster is a run of adjacent
# timepoints that are above threshold AND have the same sign. Returns an
# integer id per timepoint, NA outside clusters. A timepoint with t = NA
# breaks a run, so it can never join two clusters.
cluster_ids <- function(t_vals, thresh, one_sided = FALSE) {
  lab <- if (one_sided) {
    ifelse(!is.na(t_vals) & t_vals > thresh, 1, 0)
  } else {
    ifelse(is.na(t_vals) | abs(t_vals) <= thresh, 0, sign(t_vals))
  }
  r   <- rle(lab)
  cid <- rep(seq_along(r$lengths), r$lengths)
  cid[lab == 0] <- NA
  cid
}

max_cluster_mass <- function(t_vals, thresh, one_sided = FALSE) {
  cid <- cluster_ids(t_vals, thresh, one_sided)
  if (all(is.na(cid))) return(0)
  masses <- tapply(t_vals[!is.na(cid)], cid[!is.na(cid)], sum)
  if (one_sided) max(masses) else max(abs(masses))
}

# Cluster p-value = (number of null masses >= observed + 1) / (n_perm + 1).
# The +1 counts the observed data as one member of the null distribution:
# with 1000 permutations the smallest p is .001, not 0.
assign_cluster_p <- function(t_vals, thresh, null_dist, one_sided = FALSE) {
  cid <- cluster_ids(t_vals, thresh, one_sided)
  out <- rep(NA_real_, length(t_vals))
  for (cl in unique(na.omit(cid))) {
    idx  <- which(cid == cl)
    mass <- sum(t_vals[idx])
    stat <- if (one_sided) mass else abs(mass)
    out[idx] <- (sum(null_dist >= stat) + 1) / (length(null_dist) + 1)
  }
  out
}

# Per-timepoint LMM + cluster sign-flip permutation test on one term.
# Each permutation flips the sign of `flip_var` (a within-participant
# z-scored predictor) for a random half of participants and refits every
# timepoint. Used by 03_coupling_permutation.R and the exploratory
# coupling scripts; the caller loads lme4, lmerTest, purrr, tibble and
# progressr.
# `sides` runs both tails off ONE set of permutations. Left NULL the
# function behaves exactly as before: one result table for `one_sided`.
# Given a named logical vector, e.g. c(one_sided = TRUE, two_sided = FALSE),
# the per-permutation t vectors are computed once and reduced to a null
# distribution per side, so the two tests share the same permutations (and,
# at the same seed, the same ones a single-sided call would have drawn).
# It then returns a named list of result tables.
run_cluster_permutation_flip_predictor <- function(glmdata, formula_str,
                                                   term, flip_var,
                                                   n_perm    = 1000,
                                                   t_thresh  = NULL,
                                                   alpha     = 0.05,
                                                   one_sided = FALSE,
                                                   sides     = NULL) {
  single_side <- is.null(sides)
  if (single_side) sides <- c(result = one_sided)
  if (is.null(names(sides)) || any(names(sides) == ""))
    stop("run_cluster_permutation_flip_predictor(): every side needs a name")
  formula    <- as.formula(formula_str)
  timepoints <- sort(unique(glmdata$timepoint))
  subjects   <- unique(glmdata$sID)
  n_sub      <- length(subjects)

  if (is.null(t_thresh)) t_thresh <- derive_t_thresh(glmdata)

  side_label <- function(s) if (s) "one-sided positive" else "two-tailed"
  cat(sprintf(
    "\n--- Cluster permutation: %s | %s | %d perms | thresh = %.3f ---\n",
    term, paste(vapply(sides, side_label, ""), collapse = " + "),
    n_perm, t_thresh
  ))

  fit_timepoints <- function(data) {
    map_dfr(timepoints, function(tp) {
      bin <- data %>% filter(timepoint == tp)
      # A timepoint that cannot be fit keeps its row with t = NA, so that
      # the cluster helpers see a gap there instead of joining its
      # neighbours; the permutation loop below does the same.
      na_row <- tibble(timepoint = tp, beta = NA_real_, se = NA_real_,
                       t_obs = NA_real_, p_value = NA_real_,
                       n_subjects = n_distinct(bin$sID), n_trials = nrow(bin),
                       singular = NA)
      if (n_distinct(bin$sID) < 5) return(na_row)
      fit <- tryCatch(
        lmer(formula, data = bin, REML = TRUE,
             control = lmerControl(optimizer = "bobyqa",
                                   optCtrl   = list(maxfun = 2e5))),
        error = function(e) NULL)
      if (is.null(fit)) return(na_row)
      coefs <- summary(fit)$coefficients
      if (!term %in% rownames(coefs)) return(na_row)
      tibble(
        timepoint  = tp,
        beta       = coefs[term, "Estimate"],
        se         = coefs[term, "Std. Error"],
        t_obs      = coefs[term, "t value"],
        p_value    = coefs[term, "Pr(>|t|)"],
        n_subjects = n_distinct(bin$sID),
        n_trials   = nrow(bin),
        singular   = isSingular(fit)
      )
    })
  }

  observed <- fit_timepoints(glmdata)

  n_singular <- sum(observed$singular, na.rm = TRUE)
  n_total    <- nrow(observed)
  cat(sprintf("  Singular fits: %d / %d timepoints (%.0f%%)\n",
              n_singular, n_total, 100 * n_singular / n_total))
  cat(sprintf("  t range: [%.3f, %.3f]\n",
              min(observed$t_obs, na.rm = TRUE), max(observed$t_obs, na.rm = TRUE)))
  for (nm in names(sides))
    cat(sprintf("  Observed max cluster mass (%s): %.3f\n",
                side_label(sides[[nm]]),
                max_cluster_mass(observed$t_obs, t_thresh, sides[[nm]])))

  # One t vector per permutation, kept whole so that either tail can be
  # derived from the same permutations afterwards.
  null_t <- with_progress({
    p <- progressor(steps = n_perm)
    map(seq_len(n_perm), function(i) {
      p()
      signs    <- sample(c(-1, 1), n_sub, replace = TRUE)
      sign_map <- tibble(sID = subjects, sign = signs)

      perm_data <- glmdata %>%
        left_join(sign_map, by = "sID") %>%
        mutate(across(all_of(flip_var), ~ . * sign)) %>%
        select(-sign)

      perm_t <- map_dbl(timepoints, function(tp) {
        bin <- perm_data %>% filter(timepoint == tp)
        if (n_distinct(bin$sID) < 5) return(NA_real_)
        fit <- tryCatch(
          lmer(formula, data = bin, REML = TRUE,
               control = lmerControl(optimizer = "bobyqa",
                                     optCtrl   = list(maxfun = 2e5))),
          error = function(e) NULL)
        if (is.null(fit)) return(NA_real_)
        coefs <- summary(fit)$coefficients
        if (!term %in% rownames(coefs)) return(NA_real_)
        coefs[term, "t value"]
      })

      perm_t
    })
  })
  null_t <- do.call(rbind, null_t)   # n_perm x n_timepoints

  build_side <- function(side) {
    null_dist <- apply(null_t, 1, max_cluster_mass,
                       thresh = t_thresh, one_sided = side)
    cat(sprintf("  Null 95th percentile (%s): %.3f\n",
                side_label(side), quantile(null_dist, 0.95)))
    out <- observed %>%
      mutate(
        cluster_p   = assign_cluster_p(t_obs, t_thresh, null_dist, side),
        significant = !is.na(cluster_p) & cluster_p < alpha
      )
    # Keep the null with the result, so it is cached and can be reported
    attr(out, "null_dist") <- null_dist
    attr(out, "one_sided") <- side
    out
  }

  results <- lapply(sides, build_side)
  if (single_side) results[["result"]] else results
}

# Two-condition paired comparison on participant means --------------------
# `subj` is long format with sID, a two-level factor `cond` and a numeric
# `dv`. Descriptives use all rows; the test uses complete pairs.
compare_two <- function(subj, cond, dv) {
  lv   <- levels(subj[[cond]])
  wide <- subj %>%
    select(sID, all_of(c(cond, dv))) %>%
    tidyr::pivot_wider(names_from = all_of(cond), values_from = all_of(dv)) %>%
    filter(!is.na(.data[[lv[1]]]), !is.na(.data[[lv[2]]]))
  res  <- paired_test(wide[[lv[2]]], wide[[lv[1]]])
  desc <- subj %>%
    group_by(.data[[cond]]) %>%
    summarise(N = n(), M = mean(.data[[dv]], na.rm = TRUE),
              SD = sd(.data[[dv]], na.rm = TRUE), .groups = "drop")
  # Every factor lists the certain condition first (High, Valid, Stable), so
  # level 1 is the reference everywhere: brms, the figure axes and the test
  # here all report level 2 - level 1 (Low - High, Invalid - Valid,
  # Volatile - Stable). `direction` names it so that the report can say so.
  list(n = nrow(wide), res = res, desc = desc,
       es = paired_es(res, wide[[lv[2]]], wide[[lv[1]]]),
       direction = sprintf("%s - %s", lv[2], lv[1]))
}

# Plot helpers (behavioural raincloud panels) -----------------------------

# Raincloud panel for a two-condition comparison (needs library(gghalves))
raincloud_panel <- function(subj, cond, dv, cols, title, subtitle = NULL,
                            x_lab, y_lab, tag, y_expand, ref_line = NULL) {
  set.seed(123)
  subj <- subj %>%
    mutate(x_num    = as.numeric(.data[[cond]]),
           x_jitter = x_num - 0.1 + runif(n(), -0.06, 0.06))
  p <- ggplot(subj, aes(fill = .data[[cond]], colour = .data[[cond]]))
  if (!is.null(ref_line))
    p <- p + geom_hline(yintercept = ref_line, linetype = "dashed",
                        colour = grey_light, linewidth = 0.7)
  p +
    geom_point(aes(x = x_jitter, y = .data[[dv]]), size = 1.3, alpha = 0.75) +
    gghalves::geom_half_violin(aes(x = x_num, y = .data[[dv]], group = .data[[cond]]),
                               side = "r", alpha = 0.85, trim = FALSE, colour = NA,
                               nudge = 0.05) +
    add_mean_ci(x_num, .data[[dv]], .data[[cond]]) +
    scale_x_continuous(breaks = 1:2, labels = levels(subj[[cond]]),
                       expand = expansion(mult = c(0.2, 0.4))) +
    scale_fill_manual(values   = cols) +
    scale_colour_manual(values = cols) +
    scale_y_continuous(expand = expansion(mult = y_expand)) +
    labs(title = title, subtitle = subtitle, x = x_lab, y = y_lab, tag = tag) +
    my_theme() +
    theme(legend.position = "none")
}

# Significance bracket over a two-level x axis
add_bracket <- function(p_obj, x1, x2, y_top, y_rng, p, col = "black") {
  y_brk  <- y_top + 0.08 * y_rng
  y_tick <- 0.03  * y_rng
  y_txt  <- y_top + 0.12 * y_rng
  p_obj +
    annotate("segment", x = x1, xend = x2,
             y = y_brk, yend = y_brk, colour = col, linewidth = 0.8) +
    annotate("segment", x = x1, xend = x1,
             y = y_brk, yend = y_brk - y_tick, colour = col, linewidth = 0.8) +
    annotate("segment", x = x2, xend = x2,
             y = y_brk, yend = y_brk - y_tick, colour = col, linewidth = 0.8) +
    annotate("text", x = (x1 + x2) / 2, y = y_txt,
             label = sig_stars(p), size = ann_size(6), fontface = "bold",
             colour = col)
}

# Mean and t-based 95% CI (same as ggplot2::mean_cl_normal, without the
# Hmisc dependency)
mean_ci_t <- function(x) {
  x  <- x[!is.na(x)]
  m  <- mean(x)
  hw <- qt(0.975, length(x) - 1) * sd(x) / sqrt(length(x))
  data.frame(y = m, ymin = m - hw, ymax = m + hw)
}

# Mean + 95% CI crossbar overlay
add_mean_ci <- function(x_var, y_var, group_var = NULL) {
  list(
    stat_summary(aes(x = {{ x_var }} + 0.11, y = {{ y_var }},
                     group = {{ group_var }}),
                 fun.data  = mean_ci_t,
                 geom      = "crossbar",
                 width     = 0.1,
                 linewidth = 0.5,
                 colour    = mean_col, fill = "white", fatten = 1.5)
  )
}

# Result caches -----------------------------------------------------------
# The permutation tests take hours, so their results are cached in
# Data/*.RData. A cache is only safe to reuse if it was computed from the
# same data and the same settings as the current run. These helpers store a
# "key" (a checksum of each input file plus every parameter that affects the
# result) inside the cache, and refuse to load a cache whose key differs.
#
# Usage in a script:
#   key <- cache_key(data = "Data/x.csv", n_perm = N_PERM, t_thresh = T)
#   if (!cache_load(cache_path, key)) {
#     ... run the permutations ...
#     cache_save(cache_path, key, "result_a", "null_a")
#   }

# Build a cache key from named arguments. A .csv file path is replaced by
# the MD5 checksum of the file, so the key changes whenever the file's
# contents change (e.g. after re-running the preprocessing). Everything
# else is stored as given.
cache_key <- function(...) {
  key <- list(...)
  if (is.null(names(key)) || any(names(key) == ""))
    stop("cache_key(): every argument needs a name")
  for (nm in names(key)) {
    x <- key[[nm]]
    if (is.character(x) && length(x) == 1 && grepl("\\.csv$", x)) {
      if (!file.exists(x)) stop("cache_key(): file not found: ", x)
      key[[nm]] <- unname(tools::md5sum(x))
    }
  }
  key
}

# Load a cache only if its stored key matches `key`. Returns TRUE if the
# cached objects were loaded into the calling environment, FALSE if the
# caller has to compute them (no cache, a cache without a key, or a key
# that differs). A mismatching cache is never loaded.
cache_load <- function(path, key) {
  if (!file.exists(path)) return(FALSE)

  cache <- new.env()
  load(path, envir = cache)

  old_key <- if (exists("cache_key", envir = cache, inherits = FALSE))
    get("cache_key", envir = cache) else NULL

  if (identical(old_key, key)) {
    for (obj in setdiff(ls(cache, all.names = TRUE), "cache_key"))
      assign(obj, get(obj, envir = cache), envir = parent.frame())
    cat("Loaded cache", path, "(key matches)\n")
    return(TRUE)
  }

  # Explain why the cache is not used
  show <- function(v) if (is.null(v)) "<missing>" else paste(format(v, digits = 10), collapse = ", ")
  cat("Cache", path, "is out of date and will NOT be used.\n")
  if (is.null(old_key)) {
    cat("  It has no key (it was written before caches carried one).\n")
  } else {
    for (nm in union(names(key), names(old_key))) {
      if (!identical(old_key[[nm]], key[[nm]]))
        cat(sprintf("  %s: cached = %s | current = %s\n",
                    nm, show(old_key[[nm]]), show(key[[nm]])))
    }
  }
  cat("  The results will be recomputed.\n")
  FALSE
}

# Save the named objects (character strings, as for save(list = ...))
# together with the key they were computed under. Call this only right
# after a fresh computation, never after cache_load(): re-saving loaded
# objects would make an old cache look new.
cache_save <- function(path, key, ...) {
  objs <- c(...)
  env  <- new.env()
  for (obj in objs) assign(obj, get(obj, envir = parent.frame()), envir = env)
  assign("cache_key", key, envir = env)
  save(list = c(objs, "cache_key"), envir = env, file = path)
  cat("Saved cache", path, "\n")
}


# Coupling model subsets --------------------------------------------------
# HR and confidence z-scored within participant, for the trial-level
# coupling models. Moved here from 03_coupling_permutation.R so that the
# confidence-ceiling check (09) builds its subsets with exactly the same
# code as Figure 4's panels.
#   scale_glmdata():              precision with LOW as the reference
#   scale_glmdata_interactions(): precision with HIGH as the reference, and
#                                 cue validity / volatility as labelled
#                                 factors (for the interaction models)

scale_glmdata <- function(glmdata) {
  glmdata %>%
    mutate(precision = factor(precision, levels = c("low", "high"))) %>%
    group_by(sID) %>%
    mutate(
      HR_z         = scale(HR_baseline_corrected)[, 1],
      confidence_z = scale(confidence)[, 1]
    ) %>%
    ungroup() %>%
    filter(!is.na(HR_z), !is.na(confidence_z),
           !is.na(accuracy), !is.na(precision))
}

# For interaction models we need precision with high as the reference
# and cue_validity / BlockVolatility coded as labelled factors.
scale_glmdata_interactions <- function(glmdata) {
  glmdata %>%
    mutate(
      precision       = factor(precision, levels = c("high", "low")),
      cue_validity    = factor(cue_validity, levels = c(1, 2),
                               labels = c("valid", "invalid")),
      BlockVolatility = factor(BlockVolatility, levels = c(0, 1),
                               labels = c("stable", "volatile"))
    ) %>%
    group_by(sID) %>%
    mutate(
      HR_z         = scale(HR_baseline_corrected)[, 1],
      confidence_z = scale(confidence)[, 1]
    ) %>%
    ungroup() %>%
    filter(!is.na(HR_z), !is.na(confidence_z),
           !is.na(accuracy), !is.na(precision))
}

# HR-confidence coupling betas --------------------------------------------
# Per participant, one OLS per timebin in the -0.5 to 1.0 s window around
# rating scale onset, averaged across bins:
#   all trials:             confidence_z ~ HR_z + accuracy + precision
#   single precision level: confidence_z ~ HR_z + accuracy
# Used by 04a_mratio.R (covariate of the M-ratio regression) and
# 04_individual_differences.R. Cached in Data/ so they are computed once.

COUPLING_WINDOW_START <- -0.5
COUPLING_WINDOW_END   <-  1.0
COUPLING_FORMULAS     <- c(
  all    = "confidence_z ~ HR_z + accuracy + precision",   # all trials
  single = "confidence_z ~ HR_z + accuracy"                # one precision level
)

# Returns one row per participant: sID, beta_all, beta_low, beta_high,
# beta_diff (= beta_low - beta_high)
# One string that describes how the coupling betas are defined (window and
# formulas). 04a stores it with the M-ratio fits and 04 compares it, so a
# change to the betas cannot be combined with a regression fitted on the
# old ones.
coupling_definition <- function() {
  paste0("window [", COUPLING_WINDOW_START, ", ", COUPLING_WINDOW_END, "] s; ",
         paste(names(COUPLING_FORMULAS), COUPLING_FORMULAS,
               sep = ": ", collapse = " | "))
}

load_coupling_betas <- function() {
  data_path <- file.path("Data", "MetaCardio_cwt_glmdata_ratingstart.csv")

  # Loaded only if it was computed from the same data file, window and models
  coupling_cache <- file.path("Data", "MetaCardio_coupling_betas_cache.RData")
  coupling_key   <- cache_key(
    data         = data_path,
    window_start = COUPLING_WINDOW_START,
    window_end   = COUPLING_WINDOW_END,
    formulas     = COUPLING_FORMULAS
  )
  if (cache_load(coupling_cache, coupling_key)) return(coupling_betas)

  glmdata_scaled <- read.csv(data_path, stringsAsFactors = FALSE) %>%
    mutate(precision = factor(precision, levels = c("low", "high"))) %>%
    group_by(sID) %>%
    mutate(
      HR_z         = scale(HR_baseline_corrected)[, 1],
      confidence_z = scale(confidence)[, 1]
    ) %>%
    ungroup() %>%
    filter(!is.na(HR_z), !is.na(confidence_z),
           !is.na(accuracy), !is.na(precision))

  extract_coupling_betas <- function(data, label, include_precision = TRUE) {
    formula <- as.formula(if (include_precision) COUPLING_FORMULAS[["all"]]
                          else COUPLING_FORMULAS[["single"]])

    data %>%
      filter(timepoint >= COUPLING_WINDOW_START,
             timepoint <= COUPLING_WINDOW_END) %>%
      group_by(sID, timepoint) %>%
      group_modify(~ {
        fit <- tryCatch(lm(formula, data = .x), error = function(e) NULL)
        if (is.null(fit)) return(tibble::tibble(beta_bin = NA_real_))
        coefs <- coef(fit)
        tibble::tibble(beta_bin = ifelse("HR_z" %in% names(coefs),
                                         coefs["HR_z"], NA_real_))
      }) %>%
      ungroup() %>%
      group_by(sID) %>%
      summarise(
        !!label := mean(beta_bin, na.rm = TRUE),
        n_bins   = sum(!is.na(beta_bin)),
        .groups  = "drop"
      ) %>%
      filter(n_bins > 0) %>%
      select(-n_bins)
  }

  betas_all  <- extract_coupling_betas(glmdata_scaled, "beta_all",
                                       include_precision = TRUE)
  betas_low  <- extract_coupling_betas(
    glmdata_scaled %>% filter(as.character(precision) == "low"),
    "beta_low", include_precision = FALSE
  )
  betas_high <- extract_coupling_betas(
    glmdata_scaled %>% filter(as.character(precision) == "high"),
    "beta_high", include_precision = FALSE
  )

  coupling_betas <- betas_all %>%
    full_join(betas_low,  by = "sID") %>%
    full_join(betas_high, by = "sID") %>%
    mutate(beta_diff = beta_low - beta_high)

  # Written only after a fresh computation, never after a load
  cache_save(coupling_cache, coupling_key, "coupling_betas")
  coupling_betas
}


# Confidence intervals, bootstraps and effect sizes -----------------------
# Added for the Psychophysiology reporting requirements (effect sizes with
# intervals, reliabilities, sensitivity analyses). Nothing here is used by
# 01-05, so no number reported before this was added depends on it.

BOOT_R <- 10000   # bootstrap resamples; 10,000 so the percentile ends are stable

# Percentile bootstrap CI of stat_fn() over the elements of x. The seed is
# set inside, so a CI is reproducible wherever it is called from.
boot_ci <- function(x, stat_fn = mean, R = BOOT_R, seed = 123, level = 0.95) {
  x  <- x[!is.na(x)]
  n  <- length(x)
  set.seed(seed)
  bs <- vapply(seq_len(R), function(i) stat_fn(x[sample.int(n, n, replace = TRUE)]),
               numeric(1))
  a  <- (1 - level) / 2
  c(est = stat_fn(x), lo = unname(quantile(bs, a, na.rm = TRUE)),
    hi = unname(quantile(bs, 1 - a, na.rm = TRUE)))
}

# Percentile bootstrap CI of stat_fn(x, y) resampling PAIRS (participants),
# for paired effect sizes and correlations.
boot_ci_pairs <- function(x, y, stat_fn, R = BOOT_R, seed = 123, level = 0.95) {
  ok <- complete.cases(x, y)
  x  <- x[ok]; y <- y[ok]
  n  <- length(x)
  set.seed(seed)
  bs <- vapply(seq_len(R), function(i) {
    j   <- sample.int(n, n, replace = TRUE)
    out <- tryCatch(suppressWarnings(stat_fn(x[j], y[j])),
                    error = function(e) NA_real_)
    if (length(out) != 1) NA_real_ else as.numeric(out)
  }, numeric(1))
  a <- (1 - level) / 2
  c(est = as.numeric(stat_fn(x, y)),
    lo  = unname(quantile(bs, a, na.rm = TRUE)),
    hi  = unname(quantile(bs, 1 - a, na.rm = TRUE)))
}

# Mean with its t-based 95% CI and Cohen's dz, for a one-sample test of a
# per-participant value against 0.
#   dz = M / SD;  CI(M) = M +/- t(.975, n - 1) * SD / sqrt(n)
mean_ci_dz <- function(x, level = 0.95) {
  x  <- x[!is.na(x)]
  n  <- length(x)
  m  <- mean(x); s <- sd(x)
  hw <- qt(1 - (1 - level) / 2, n - 1) * s / sqrt(n)
  tt <- t.test(x, mu = 0)
  c(n = n, mean = m, sd = s, lo = m - hw, hi = m + hw,
    t = unname(tt$statistic), df = unname(tt$parameter), p = tt$p.value,
    dz = m / s)
}

# Exact (noncentral-t) CI for the paired Cohen's dz.
#   dz = mean(x - y) / sd(x - y);  t = dz * sqrt(n)
# The interval inverts the noncentral t distribution with df = n - 1 for the
# noncentrality parameter and divides by sqrt(n) (Steiger & Fouladi, 1997).
d_paired_ci <- function(x, y, level = 0.95) {
  d  <- (x - y)[complete.cases(x, y)]
  n  <- length(d)
  dz <- mean(d) / sd(d)
  t  <- dz * sqrt(n)
  df <- n - 1
  a  <- (1 - level) / 2
  solve_ncp <- function(target) {
    # pt() warns about precision at the extreme ncp values uniroot brackets
    # with; the root itself is well inside the accurate range.
    f  <- function(ncp) suppressWarnings(pt(t, df, ncp = ncp)) - target
    lo <- t - 10 * sqrt(n); hi <- t + 10 * sqrt(n)
    if (!is.finite(f(lo)) || !is.finite(f(hi)) || f(lo) * f(hi) > 0)
      return(NA_real_)
    uniroot(f, c(lo, hi), tol = 1e-8)$root
  }
  c(d = dz, lo = solve_ncp(1 - a) / sqrt(n), hi = solve_ncp(a) / sqrt(n), n = n)
}

# Pearson r with a Fisher-z 95% CI (the same interval cor.test() gives);
# this form is for bootstrap statistics and summary tables.
r_ci <- function(x, y, level = 0.95) {
  ok <- complete.cases(x, y)
  x  <- x[ok]; y <- y[ok]
  n  <- length(x)
  r  <- cor(x, y)
  z  <- qnorm(1 - (1 - level) / 2) / sqrt(n - 3)
  c(r = r, lo = tanh(atanh(r) - z), hi = tanh(atanh(r) + z), n = n)
}

# Reliability -------------------------------------------------------------

# Spearman-Brown correction of a split-half correlation to full test length:
#   rel = 2 r / (1 + r)
spearman_brown <- function(r) 2 * r / (1 + r)

# Ceiling on an observable correlation given two reliabilities, and the
# correction for attenuation (Spearman, 1904):
#   max observable r = sqrt(rel_x * rel_y);  r_true = r / sqrt(rel_x * rel_y)
max_observable_r <- function(rel_x, rel_y) sqrt(rel_x * rel_y)
disattenuate_r   <- function(r, rel_x, rel_y) r / sqrt(rel_x * rel_y)

# Power and sensitivity ---------------------------------------------------
# Implemented here rather than taken from pwr, so the pipeline gains no
# dependency. The formulas are the ones pwr.r.test() and pwr.t.test() use.

# Power of a two-sided test of a Pearson correlation (Cohen, 1988): the
# critical r is transformed to Fisher z and compared with the z of rho,
# with the small-sample bias correction r / (2 (n - 1)).
power_r <- function(r, n, alpha = 0.05) {
  tt  <- qt(alpha / 2, n - 2, lower.tail = FALSE)
  rc  <- sqrt(tt^2 / (tt^2 + n - 2))
  zr  <- atanh(r) + r / (2 * (n - 1))
  zrc <- atanh(rc)
  pnorm((zr - zrc) * sqrt(n - 3)) + pnorm((-zr - zrc) * sqrt(n - 3))
}

# Smallest r a two-sided test at this n and alpha detects with `power`
r_detectable <- function(n, power = 0.80, alpha = 0.05) {
  f <- function(r) power_r(r, n, alpha) - power
  if (f(1e-6) > 0) return(0)
  uniroot(f, c(1e-6, 0.999), tol = 1e-9)$root
}

# Power of a two-sided one-sample (or paired) t-test for a standardised
# effect dz at n, from the noncentral t distribution with ncp = dz sqrt(n)
power_dz <- function(d, n, alpha = 0.05) {
  nu  <- n - 1
  ncp <- d * sqrt(n)
  qu  <- qt(1 - alpha / 2, nu)
  pt(qu, nu, ncp = ncp, lower.tail = FALSE) + pt(-qu, nu, ncp = ncp)
}

# Smallest dz a two-sided one-sample t-test at this n detects with `power`
dz_detectable <- function(n, power = 0.80, alpha = 0.05) {
  f <- function(d) power_dz(d, n, alpha) - power
  uniroot(f, c(1e-6, 3), tol = 1e-9)$root
}

# Per-participant window betas --------------------------------------------
# One OLS per participant x timebin inside `window` (no random effect: one
# participant per fit), then the mean beta of `term` across that
# participant's bins. The same construction as the Bayes-factor betas in
# 03_coupling_permutation.R and the coupling betas above, written once here
# for the effect-size and sensitivity scripts.
#
# Returns one row per participant: sID, beta, n_bins, included
# (included = a beta from at least half of the window's bins).
participant_window_betas <- function(data, formula, term, window,
                                     min_trials = 5) {
  bins <- sort(unique(data$timepoint[data$timepoint >= window[1] &
                                     data$timepoint <= window[2]]))
  data %>%
    filter(timepoint %in% bins) %>%
    group_by(sID, timepoint) %>%
    group_modify(~ {
      if (nrow(.x) < min_trials) return(tibble::tibble(beta_bin = NA_real_))
      fit <- tryCatch(lm(formula, data = .x), error = function(e) NULL)
      if (is.null(fit)) return(tibble::tibble(beta_bin = NA_real_))
      coefs <- coef(fit)
      tibble::tibble(beta_bin = if (term %in% names(coefs))
        unname(coefs[term]) else NA_real_)
    }) %>%
    ungroup() %>%
    group_by(sID) %>%
    summarise(beta   = mean(beta_bin, na.rm = TRUE),
              n_bins = sum(!is.na(beta_bin)), .groups = "drop") %>%
    mutate(included = n_bins >= ceiling(length(bins) / 2))
}

# Timepoints of the significant clusters in a permutation result table, so
# that an effect size can be averaged over exactly the bins the cluster
# test flagged.
significant_bins <- function(results) {
  sort(results$timepoint[!is.na(results$significant) & results$significant])
}

# Posterior summaries (JAGS / coda) ---------------------------------------
# For the HMeta-d fits in 04a_mratio.R; same summaries as in MetaBites.

# Posterior mean, 95% HDI, P(> 0), R-hat and effective sample size of one
# parameter of an mcmc.list
summarise_param <- function(samples, par) {
  draws <- as.matrix(samples)[, par]
  hdi_p <- coda::HPDinterval(coda::as.mcmc(draws), prob = 0.95)
  data.frame(parameter = par, mean = mean(draws),
             hdi_low = hdi_p[1], hdi_high = hdi_p[2],
             p_gt_0 = mean(draws > 0),
             Rhat = coda::gelman.diag(samples[, par], autoburnin = FALSE)$psrf[1, 1],
             ESS  = unname(coda::effectiveSize(samples[, par])))
}

# Savage-Dickey BF01 for a parameter with a N(0, 1) prior: posterior density
# at 0 (kernel density estimate) over prior density at 0
bf01_sd <- function(samples, par) {
  dens <- density(as.matrix(samples)[, par])
  approx(dens$x, dens$y, xout = 0)$y / dnorm(0, 0, 1)
}
