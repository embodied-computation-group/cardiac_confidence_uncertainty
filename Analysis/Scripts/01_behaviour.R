###########################################################################
# MetaCardio — 01 Behaviour (Figure 2)
#
# Behavioural effects of the three uncertainty manipulations (sensory
# precision, cue validity, block volatility). Each panel is a trial-level
# Bayesian multilevel model (brms), so every trial of every participant is
# used and nobody is dropped for an empty cell:
#   A  d' by precision                  probit model of the response (SDT)
#   B  RT by precision x accuracy       lognormal
#   C  confidence, precision x accuracy ordered beta
#   D  confidence by precision          ordered beta
#   E  confidence by cue validity       ordered beta (low precision, stable blocks)
#   F  confidence by block volatility   ordered beta (low precision, predictive blocks)
# Every model has by-participant random intercepts and correlated random
# slopes for all within-participant terms. Confidence is modelled with
# ordered beta regression (Kubinec, 2022; ordbetareg): it is bounded 0-100
# with many ratings at exactly 0 and 100, which a Gaussian model ignores.
# Estimates are population-level (random effects at 0): posterior median
# and 95% credible interval; pd = probability of direction.
#
# Robustness (reported, not plotted): the frequentist analyses, i.e. lmer
# on log RT and on confidence (Gaussian) for B and C, and paired tests on
# participant means for A, D, E and F.
#
# Data:     Data/MetaCardio_cwt_triallevel.csv
# Requires: Scripts/helpers.R; brms + cmdstanr (with CmdStan), ordbetareg,
#           lmerTest
# Output:   Figures/MetaCardio_figure2.png
# Cache:    Data/brms/fig2_*.rds. brms refits a model when its data or Stan
#           code change (file_refit = "on_change"); the iteration count is
#           part of the file name. Delete the files to force a refit.
###########################################################################

rm(list = ls())
set.seed(123)

# Libraries + shared helpers ----------------------------------------------
library(tidyr)
library(tibble)
library(stringr)
library(patchwork)
library(lmerTest)
library(brms)
library(ordbetareg)
source(file.path("Scripts", "helpers.R"))

# Figure 2: three panels per row in 14in, so ~4.7in each. Held below the
# wider figures to keep the Correct/Incorrect tick labels from colliding.
set_fig_base(16)

# Model settings ----------------------------------------------------------
# 4 chains; warm-up is half of the iterations. Iterations and adapt_delta
# per model are in SAMPLER. The first fits (2000 iterations, adapt_delta
# 0.8) of A, B, D and E had R-hat > 1.01 or low effective sample sizes
# (random-effect SDs and correlations, and in D the intercept), and E had 11
# divergent transitions, so these four went to 4000 iterations, and D and E
# also adapt_delta = 0.95. A, D and F were still flagged at those settings.
# Scripts/check_brms_convergence.R splits the diagnostics by parameter class:
# A's flag is one weakly-identified random-effect correlation while all of
# its coefficients pass, so A stays at 4000; D fails on both reported
# coefficients (b_Intercept bulk ESS 150) and F on its intercept (bulk ESS
# 316) with no divergences anywhere, which is a sampling budget, not a
# misspecification, so D goes to 12000 and F to 4000. C keeps the defaults.
# Whether a fit meets the convergence thresholds (RHAT_MAX, ESS_MIN below)
# is checked and flagged in the report, not assumed from this note.
# For a quick smoke test: options(metacardio.brms_iter = 200) before
# sourcing; it replaces every model's iteration count (and file name, so
# the full fits are not overwritten).
BRMS <- list(chains  = 4,
             seed    = 123,
             # within-chain parallelisation: 4 chains x 3 threads = 12 cores
             threads = getOption("metacardio.brms_threads", 3))
SAMPLER <- list(
  A_dprime    = list(iter = 4000, adapt_delta = 0.80),
  B_rt        = list(iter = 4000, adapt_delta = 0.80),
  C_conf_acc  = list(iter = 2000, adapt_delta = 0.80),
  D_conf_prec = list(iter = 12000, adapt_delta = 0.95),
  E_conf_cue  = list(iter = 4000, adapt_delta = 0.95),
  F_conf_vol  = list(iter = 4000, adapt_delta = 0.80)
)
for (m in names(SAMPLER))
  SAMPLER[[m]]$iter <- getOption("metacardio.brms_iter", SAMPLER[[m]]$iter)
options(mc.cores = BRMS$chains)
dir.create(file.path("Data", "brms"), showWarnings = FALSE, recursive = TRUE)

# The file name carries the sampler settings: brms's file_refit = "on_change"
# only notices changes to the data and the Stan code
brms_file <- function(name) {
  s  <- SAMPLER[[name]]
  ad <- if (s$adapt_delta == 0.8) "" else sprintf("_ad%02.0f", 100 * s$adapt_delta)
  file.path("Data", "brms", sprintf("fig2_%s_iter%d%s", name, s$iter, ad))
}

sampler_args <- function(name) {
  s <- SAMPLER[[name]]
  list(chains = BRMS$chains, iter = s$iter, warmup = s$iter %/% 2,
       seed = BRMS$seed, threads = threading(BRMS$threads),
       control = list(adapt_delta = s$adapt_delta),
       backend = "cmdstanr", refresh = 0,
       file = brms_file(name), file_refit = "on_change")
}

# init = 0 starts every chain at 0 on the unconstrained scale (as ordbetareg
# does by default). Stan's default random inits in (-2, 2) can put the
# probit linear predictor so far out on some of the ~43,000 trials that
# Phi() underflows to 0 and the chain rejects its starting values.
fit_brm <- function(name, ...) {
  do.call(brm, c(list(...), list(init = 0), sampler_args(name)))
}

# Ordered beta: outcome on 0-1 (conf01); coefficients on the logit scale.
# true_bounds tells ordbetareg that 0 and 1 are the scale's real end points.
# Without it the package rescales the outcome to the observed minimum and
# maximum, which is only the identity while a subset happens to contain
# both an exact 0 and an exact 100 rating.
fit_ordbeta <- function(name, formula, data) {
  do.call(ordbetareg, c(list(formula = formula, data = data,
                             true_bounds = c(0, 1),
                             coef_prior_SD = 2.5),
                        sampler_args(name)))
}

sum_coded <- function(f) { contrasts(f) <- contr.sum(nlevels(f)); f }

# Posterior median, 95% CrI and probability of direction of a vector of draws
post_summary <- function(x) {
  tibble(median = median(x), lo = unname(quantile(x, 0.025)),
         hi = unname(quantile(x, 0.975)), pd = max(mean(x > 0), mean(x < 0)))
}

# Population-level predictions for the cells of `grid` (draws x cells):
# linear predictor (exponentiated for log-scale models) or expected value
cell_draws <- function(fit, grid, type = c("epred", "exp_linpred")) {
  type <- match.arg(type)
  if (type == "epred") posterior_epred(fit, newdata = grid, re_formula = NA)
  else exp(posterior_linpred(fit, newdata = grid, re_formula = NA))
}

# Marginal (population-average) predictions for the cells of `grid`: the
# expected value in each cell averaged over the participant-level effects of
# the observed sample, instead of with those effects set to zero. Under a
# non-linear link the two differ, most visibly near the bounds of the scale,
# and it is the marginal prediction that is on the same footing as the
# arithmetic mean of participant means plotted beside it.
#
# FIGURE ONLY. The reported estimates and contrasts stay population-level
# (cell_draws above), so the symbols in panel C and the numbers in the text
# are different quantities and the caption has to say so.
marginal_cell_draws <- function(fit, grid, data) {
  subs   <- unique(data$sID)
  nd     <- grid[rep(seq_len(nrow(grid)), each = length(subs)), , drop = FALSE]
  nd$sID <- rep(subs, times = nrow(grid))
  ep     <- posterior_epred(fit, newdata = nd, re_formula = NULL)
  cell   <- rep(seq_len(nrow(grid)), each = length(subs))
  vapply(seq_len(nrow(grid)),
         function(j) rowMeans(ep[, cell == j, drop = FALSE]),
         numeric(nrow(ep)))
}

fit_diag <- function(fit, name) {
  np <- nuts_params(fit)
  tibble(iter          = SAMPLER[[name]]$iter,
         adapt_delta   = SAMPLER[[name]]$adapt_delta,
         max_rhat      = max(rhat(fit), na.rm = TRUE),
         min_ess_ratio = min(neff_ratio(fit), na.rm = TRUE),
         divergent     = sum(np$Value[np$Parameter == "divergent__"]))
}

# Load data ---------------------------------------------------------------
# Trials without a perceptual decision (response = NA) are excluded from
# every panel: confidence is a rating of that decision.
trialdata <- read.csv(file.path("Data", "MetaCardio_cwt_triallevel.csv"),
                      stringsAsFactors = FALSE)

trials <- trialdata %>%
  filter(!is.na(response), !is.na(precision)) %>%
  mutate(precision = factor(str_to_title(precision), levels = c("High", "Low")),
         accuracy  = factor(recode(as.character(accuracy),
                                   `1` = "Correct", `0` = "Incorrect"),
                            levels = c("Correct", "Incorrect")),
         conf01    = confidence / 100)


###########################################################################
# Panel A — d' by precision -----------------------------------------------
# Probit GLMM of the response (happy = 1), with the face coded -0.5 (angry)
# / +0.5 (happy): P(happy) = Phi(b0 + d' * face) per precision level, so
# the face slope is d' and -b0 the criterion. No hit/false-alarm correction
# is needed. Points: per-participant d' from log-linear corrected rates.
# The model has no trial-level predictors, so it is fitted to the response
# counts per participant x precision x face (binomial), which has the same
# likelihood as the trial-level Bernoulli model and samples much faster.
###########################################################################

sdt_trials <- trials %>%
  filter(!is.na(face_outcome)) %>%
  mutate(face = face_outcome - 0.5)

sdt_counts <- sdt_trials %>%
  group_by(sID, precision, face) %>%
  summarise(n_happy = sum(response == 1), n = n(), .groups = "drop")

fit_A <- fit_brm("A_dprime",
  formula = bf(n_happy | trials(n) ~ 0 + precision + precision:face +
                 (0 + precision + precision:face | sID)),
  data = sdt_counts, family = binomial(link = "probit"),
  prior = prior(normal(0, 3), class = "b"))

draws_A <- as_draws_df(fit_A)
dprime_draws <- cbind(High = draws_A[["b_precisionHigh:face"]],
                      Low  = draws_A[["b_precisionLow:face"]])
est_A <- list(cells = bind_rows(lapply(colnames(dprime_draws), function(p)
                post_summary(dprime_draws[, p]) %>% mutate(precision = p))),
              diff  = post_summary(dprime_draws[, "Low"] - dprime_draws[, "High"]),
              diag  = fit_diag(fit_A, "A_dprime"),
              n_sub = n_distinct(sdt_trials$sID), n_trials = nrow(sdt_trials))

dprime_subj <- sdt_trials %>%
  group_by(sID, precision) %>%
  summarise(
    n_signal = sum(face_outcome == 1),
    n_noise  = sum(face_outcome == 0),
    n_hits   = sum(response == 1 & face_outcome == 1),
    n_fas    = sum(response == 1 & face_outcome == 0),
    .groups  = "drop"
  ) %>%
  mutate(
    hit_rate = (n_hits + 0.5) / (n_signal + 1),
    fa_rate  = (n_fas  + 0.5) / (n_noise  + 1),
    dprime   = qnorm(hit_rate) - qnorm(fa_rate)
  ) %>%
  filter(!is.na(dprime))


###########################################################################
# Panels B and C — RT and confidence by precision x accuracy --------------
# dv ~ accuracy * precision + (1 + accuracy * precision | sID), sum-to-zero
# contrasts. B: lognormal (estimates are exp of the linear predictor, i.e.
# median RTs). C: ordered beta (estimates are expected confidence, 0-100).
# Reported: cell estimates, the accuracy effect (Incorrect - Correct)
# within each precision level, and the interaction (difference of those).
###########################################################################

prec_acc_grid <- expand.grid(accuracy  = factor(c("Correct", "Incorrect"),
                                                levels = c("Correct", "Incorrect")),
                             precision = factor(c("High", "Low"),
                                                levels = c("High", "Low")))

summarise_cells <- function(d) {
  bind_rows(lapply(seq_len(ncol(d)), function(j)
    post_summary(d[, j]) %>% mutate(accuracy  = prec_acc_grid$accuracy[j],
                                    precision = prec_acc_grid$precision[j])))
}

# `marginal = TRUE` adds cells_marginal, the population-average version of
# the same cells for the figure symbols. Everything reported — cells and all
# three contrasts — stays population-level either way.
prec_acc_estimates <- function(fit, name, type, scale = 1, data,
                               marginal = FALSE) {
  d     <- cell_draws(fit, prec_acc_grid, type) * scale
  cells <- summarise_cells(d)
  acc_eff <- function(p) {
    d[, prec_acc_grid$accuracy == "Incorrect" & prec_acc_grid$precision == p] -
      d[, prec_acc_grid$accuracy == "Correct" & prec_acc_grid$precision == p]
  }
  out <- list(cells       = cells,
              acc_high    = post_summary(acc_eff("High")),
              acc_low     = post_summary(acc_eff("Low")),
              interaction = post_summary(acc_eff("Low") - acc_eff("High")),
              diag        = fit_diag(fit, name),
              n_sub       = n_distinct(data$sID), n_trials = nrow(data))
  if (marginal)
    out$cells_marginal <-
      summarise_cells(marginal_cell_draws(fit, prec_acc_grid, data) * scale)
  out
}

# Per-participant summary per cell (figure points). Each participant
# contributes to every cell they have trials in. `fun` matches the point to
# the model symbol beside it: median for panel B, where the lognormal
# estimate is exp(linear predictor) and so a median, mean for panel C, where
# the ordered beta estimate is an expected value.
prec_acc_subj <- function(data, dv, fun = mean) {
  data %>%
    group_by(sID, precision, accuracy) %>%
    summarise(value = fun(.data[[dv]]), .groups = "drop")
}

# Panel B — RT
rt_trials <- trials %>%
  filter(!is.na(accuracy), !is.na(RT_perception), RT_perception > 0) %>%
  mutate(accuracy = sum_coded(accuracy), precision = sum_coded(precision))

fit_B <- fit_brm("B_rt",
  formula = bf(RT_perception ~ accuracy * precision +
                 (1 + accuracy * precision | sID)),
  data = rt_trials, family = lognormal(),
  prior = prior(normal(0, 1), class = "b"))
est_B <- prec_acc_estimates(fit_B, "B_rt", "exp_linpred", data = rt_trials)

# Panel C — confidence
conf_trials <- trials %>%
  filter(!is.na(accuracy), !is.na(confidence)) %>%
  mutate(accuracy = sum_coded(accuracy), precision = sum_coded(precision))

fit_C <- fit_ordbeta("C_conf_acc",
  conf01 ~ accuracy * precision + (1 + accuracy * precision | sID),
  conf_trials)
est_C <- prec_acc_estimates(fit_C, "C_conf_acc", "epred", scale = 100,
                            data = conf_trials, marginal = TRUE)


###########################################################################
# Panels D-F — confidence by one two-level manipulation -------------------
# conf ~ cond + (1 + cond | sID), ordered beta. Reported: the two
# condition estimates and their difference (second level minus first).
###########################################################################

two_cond_estimates <- function(fit, name, var, data) {
  lv   <- levels(data[[var]])
  grid <- tibble(!!var := factor(lv, levels = lv))
  d    <- cell_draws(fit, grid, "epred") * 100
  list(cells = bind_rows(lapply(seq_along(lv), function(j)
                 post_summary(d[, j]) %>% mutate(level = lv[j]))),
       diff  = post_summary(d[, 2] - d[, 1]),
       diag  = fit_diag(fit, name),
       n_sub = n_distinct(data$sID), n_trials = nrow(data))
}

subj_means <- function(data, var) {
  data %>%
    group_by(sID, .data[[var]]) %>%
    summarise(value = mean(confidence), .groups = "drop")
}

# Panel D — confidence by precision (all trials with a decision)
prec_trials <- trials %>%
  filter(!is.na(confidence)) %>%
  mutate(precision = sum_coded(precision))

fit_D <- fit_ordbeta("D_conf_prec",
  conf01 ~ precision + (1 + precision | sID), prec_trials)
est_D <- two_cond_estimates(fit_D, "D_conf_prec", "precision", prec_trials)

# Panel E — confidence by cue validity. Low-precision trials in stable
# blocks only (confidence is at ceiling for most high-precision trials;
# stable blocks isolate cue validity from volatility).
cue_trials <- trials %>%
  filter(precision == "Low", BlockVolatility == 0, cue_validity %in% c(1, 2),
         !is.na(confidence)) %>%
  mutate(cue_validity = sum_coded(factor(recode(as.character(cue_validity),
                                                `1` = "Valid", `2` = "Invalid"),
                                         levels = c("Valid", "Invalid"))))

fit_E <- fit_ordbeta("E_conf_cue",
  conf01 ~ cue_validity + (1 + cue_validity | sID), cue_trials)
est_E <- two_cond_estimates(fit_E, "E_conf_cue", "cue_validity", cue_trials)

# Panel F — confidence by block volatility. Low-precision trials;
# non-predictive blocks (BlockType 1) excluded.
vol_trials <- trials %>%
  filter(precision == "Low", BlockType != 1, BlockVolatility %in% c(0, 1),
         !is.na(confidence)) %>%
  mutate(BlockVolatility = sum_coded(factor(recode(as.character(BlockVolatility),
                                                   `0` = "Stable", `1` = "Volatile"),
                                            levels = c("Stable", "Volatile"))))

fit_F <- fit_ordbeta("F_conf_vol",
  conf01 ~ BlockVolatility + (1 + BlockVolatility | sID), vol_trials)
est_F <- two_cond_estimates(fit_F, "F_conf_vol", "BlockVolatility", vol_trials)


###########################################################################
# Figure 2 ----------------------------------------------------------------
# A, D, E, F: each participant's difference between the two conditions
# (points; participants with both conditions), with the model-estimated
# difference and its 95% CrI (black, on a white halo so the interval stays
# visible over the points). The subtitle names the trials used.
# B, C: participant cell means (faint) with the model cell estimates and
# 95% CrIs, joined by accuracy.
###########################################################################

subj_diff <- function(subj, var, value = "value") {
  lv <- levels(subj[[var]])
  subj %>%
    select(sID, all_of(c(var, value))) %>%
    pivot_wider(names_from = all_of(var), values_from = all_of(value)) %>%
    filter(!is.na(.data[[lv[1]]]), !is.na(.data[[lv[2]]])) %>%
    mutate(diff = .data[[lv[2]]] - .data[[lv[1]]])
}

diff_panel <- function(diffs, est, col, x_lab, y_lab, title, subtitle, tag) {
  ggplot(diffs, aes(x = 1, y = diff)) +
    geom_hline(yintercept = 0, linetype = "dashed",
               colour = ref_line_col, linewidth = ref_line_lwd) +
    geom_point(colour = col, alpha = 0.55, size = 1.6,
               position = position_jitter(width = 0.12, height = 0, seed = 123)) +
    geom_linerange(data = est$diff, aes(x = 1, ymin = lo, ymax = hi),
                   inherit.aes = FALSE, colour = "white", linewidth = 3.4) +
    geom_point(data = est$diff, aes(x = 1, y = median), inherit.aes = FALSE,
               colour = "white", size = 4) +
    geom_pointrange(data = est$diff, aes(x = 1, y = median, ymin = lo, ymax = hi),
                    inherit.aes = FALSE, colour = mean_col,
                    size = 0.45, linewidth = 1.6) +
    # The contrast ("Low − High") is the x-axis title, so it is bold and the
    # same size as the axis titles of B and C; no tick label
    scale_x_continuous(breaks = NULL, limits = c(0.7, 1.3)) +
    labs(title = title, subtitle = subtitle, x = x_lab, y = y_lab, tag = tag) +
    my_theme()
}

# Trial outcome on the x axis, one line per precision level
interaction_panel <- function(subj, est, title, y_lab, tag, cells = est$cells) {
  dodge <- position_dodge(width = 0.35)
  ggplot(subj, aes(x = accuracy, y = value, colour = precision)) +
    geom_point(alpha = 0.25, size = 1.1,
               position = position_jitterdodge(jitter.width = 0.12,
                                               dodge.width  = 0.35, seed = 123)) +
    geom_line(data = cells, aes(x = accuracy, y = median, group = precision),
              position = dodge, linewidth = 1) +
    geom_pointrange(data = cells,
                    aes(x = accuracy, y = median, ymin = lo, ymax = hi),
                    position = dodge, size = 0.6, linewidth = 1.1) +
    scale_colour_manual(values = prec_cols_beh, name = "Face precision") +
    labs(title = title, x = "Trial outcome", y = y_lab, tag = tag) +
    my_theme() +
    theme(legend.position = "right")
}

dprime_diff <- subj_diff(dprime_subj %>% rename(value = dprime), "precision")
panel_A <- diff_panel(dprime_diff, est_A, red_deep, "Low − High", "Δ d'",
                      "Perceptual Sensitivity", NULL, "A")

# Panel B points are participant medians: est_B is exp(linear predictor),
# the median of the lognormal, so arithmetic means would sit systematically
# above the symbols on a right-skewed distribution.
panel_B <- interaction_panel(prec_acc_subj(rt_trials, "RT_perception", median),
                             est_B, "Reaction Time by Outcome", "RT (s)", "B")
# Panel C symbols are the marginal predictions, which are comparable to the
# participant means plotted with them. The text reports est_C$cells, the
# population-level estimates, so the two differ near the scale bounds.
panel_C <- interaction_panel(prec_acc_subj(conf_trials, "confidence"), est_C,
                             "Confidence by Outcome", "Confidence", "C",
                             cells = est_C$cells_marginal)

conf_prec_subj <- subj_means(prec_trials, "precision")
cue_conf_subj  <- subj_means(cue_trials,  "cue_validity")
vol_conf_subj  <- subj_means(vol_trials,  "BlockVolatility")

panel_D <- diff_panel(subj_diff(conf_prec_subj, "precision"), est_D, red_deep,
                      "Low − High", "Δ confidence", "Confidence by Face Precision",
                      NULL, "D")
panel_E <- diff_panel(subj_diff(cue_conf_subj, "cue_validity"), est_E, red_deep,
                      "Invalid − Valid", "Δ confidence", "Confidence by Cue Validity",
                      "Low precision, stable blocks", "E")
panel_F <- diff_panel(subj_diff(vol_conf_subj, "BlockVolatility"), est_F, red_deep,
                      "Volatile − Stable", "Δ confidence", "Confidence by Block Volatility",
                      "Low precision, predictive blocks", "F")

figure_2 <- (panel_A + panel_B + panel_C) /
  (panel_D + panel_E + panel_F) +
  plot_layout(guides = "collect") &
  # A panel title is centred over its panel, and the collected legend takes
  # the space to the right of panel F, where "Confidence by Block Volatility"
  # was losing its last letter. my_theme() caps the title at FIG_MAX_TITLE
  # (17), so the only lever is an explicit size, applied to all six panels
  # so that they stay in step.
  theme(plot.title = element_text(size = 15.5))

print(figure_2)

ggsave("Figures/MetaCardio_figure2.png",
       figure_2,
       width  = 14,
       height = 8.6,
       dpi    = 300,
       bg     = "white")


###########################################################################
# Robustness: frequentist analyses ----------------------------------------
# B, C: lmer, dv ~ accuracy * precision with a by-participant random
# intercept and random slopes for accuracy and precision (random intercept
# only if that fit is singular or does not converge). Sum-to-zero contrasts;
# Type III F tests with Satterthwaite df. RT on the log scale.
# A, D, E, F: paired tests on participant means (paired t-test, or
# Wilcoxon signed-rank if the differences are not normal).
###########################################################################

prec_acc_lmm <- function(data, dv, log_dv) {
  dat  <- data %>% mutate(y = if (log_dv) log(.data[[dv]]) else .data[[dv]])
  ctrl <- lmerControl(optimizer = "bobyqa", optCtrl = list(maxfun = 2e5))
  fit_lmm <- function(re) {
    lmer(as.formula(paste("y ~ accuracy * precision +", re)),
         data = dat, REML = TRUE, control = ctrl)
  }
  fit_ok <- function(fit) {
    !is.null(fit) && !isSingular(fit) &&
      length(fit@optinfo$conv$lme4$messages) == 0
  }
  # Convergence problems are checked explicitly (fit_ok) and trigger the
  # fallback, so their warnings are not printed
  re_struct <- "(1 + accuracy + precision | sID)"
  fit <- tryCatch(suppressWarnings(fit_lmm(re_struct)), error = function(e) NULL)
  if (!fit_ok(fit)) {
    re_struct <- "(1 | sID)"
    fit <- fit_lmm(re_struct)
  }
  list(re_struct = re_struct, aov = anova(fit, type = 3, ddf = "Satterthwaite"))
}

lmm_B <- prec_acc_lmm(rt_trials,   "RT_perception", log_dv = TRUE)
lmm_C <- prec_acc_lmm(conf_trials, "confidence",    log_dv = FALSE)

stat_A <- compare_two(dprime_subj, "precision", "dprime")
stat_D <- compare_two(conf_prec_subj, "precision",       "value")
stat_E <- compare_two(cue_conf_subj,  "cue_validity",    "value")
stat_F <- compare_two(vol_conf_subj,  "BlockVolatility", "value")


###########################################################################
# Reporting ---------------------------------------------------------------
###########################################################################

fmt_est <- function(s, digits = 2) {
  sprintf(paste0("%.", digits, "f [%.", digits, "f, %.", digits, "f], pd = %.3f"),
          s$median, s$lo, s$hi, s$pd)
}

# Convergence thresholds (Vehtari et al., 2021): R-hat below 1.01 and an
# effective sample size of at least 100 per chain for every parameter. The
# ESS is recovered from the ratio brms reports (ratio x post-warm-up draws).
# A fit outside the thresholds is flagged in the report so that its
# estimates are not reported as they stand.
RHAT_MAX <- 1.01
ESS_MIN  <- 100 * BRMS$chains

diag_flags <- function(d) {
  n_draws <- d$iter / 2 * BRMS$chains           # warm-up is half the iterations
  min_ess <- d$min_ess_ratio * n_draws
  c(if (d$max_rhat > RHAT_MAX)
      sprintf("R-hat %.3f > %.2f", d$max_rhat, RHAT_MAX),
    if (min_ess < ESS_MIN)
      sprintf("smallest ESS about %d < %d (ratio %.2f of %d draws)",
              as.integer(round(min_ess)), ESS_MIN, d$min_ess_ratio, as.integer(n_draws)),
    if (d$divergent > 0)
      sprintf("%d divergent transitions", as.integer(d$divergent)))
}

report_diag <- function(est) {
  cat(sprintf("  N = %d participants, %d trials; %d iterations per chain, adapt_delta = %.2f\n",
              est$n_sub, est$n_trials, as.integer(est$diag$iter), est$diag$adapt_delta))
  cat(sprintf("  max R-hat = %.3f, min ESS ratio = %.2f, divergent transitions = %d\n",
              est$diag$max_rhat, est$diag$min_ess_ratio, as.integer(est$diag$divergent)))
  flags <- diag_flags(est$diag)
  if (length(flags) > 0)
    cat(sprintf("  !! NOT CONVERGED: %s. Refit with more iterations or a different\n",
                paste(flags, collapse = "; ")),
        "     parametrisation before reporting these estimates.\n")
}

report_prec_acc <- function(est, label, unit, digits) {
  report_subheader(label)
  report_diag(est)
  cat(sprintf("  Cell estimates (%s), median [95%% CrI]:\n", unit))
  for (i in seq_len(nrow(est$cells))) {
    s <- est$cells[i, ]
    cat(sprintf("    %-4s %-9s: %s\n", s$precision, s$accuracy,
                sprintf(paste0("%.", digits, "f [%.", digits, "f, %.", digits, "f]"),
                        s$median, s$lo, s$hi)))
  }
  cat(sprintf("  Accuracy effect (Incorrect - Correct), High: %s\n", fmt_est(est$acc_high, digits)))
  cat(sprintf("  Accuracy effect (Incorrect - Correct), Low:  %s\n", fmt_est(est$acc_low,  digits)))
  cat(sprintf("  Interaction (Low - High accuracy effect):    %s\n\n",
              fmt_est(est$interaction, digits)))
}

report_two_cond <- function(est, label, digits = 2) {
  report_subheader(label)
  report_diag(est)
  for (i in seq_len(nrow(est$cells))) {
    s <- est$cells[i, ]
    cat(sprintf("  %-9s: %.*f [%.*f, %.*f]\n", s$level, digits, s$median,
                digits, s$lo, digits, s$hi))
  }
  lv <- est$cells$level
  cat(sprintf("  Difference (%s - %s): %s\n\n", lv[2], lv[1], fmt_est(est$diff, digits)))
}

report_lmm <- function(lmm, label) {
  cat(sprintf("  %s  [lmer: %s, sum contrasts]\n", label, lmm$re_struct))
  print_lmer_anova(lmm$aov)
}

report_header("REPORTING — Behaviour (Figure 2)")
cat(sprintf("Bayesian multilevel models (brms %s, cmdstanr): %d chains, half of each chain warm-up.\n",
            as.character(packageVersion("brms")), BRMS$chains))
cat("Population-level estimates: posterior median [95% CrI]; pd = probability of direction.\n\n")

report_subheader("A. d' by precision (probit SDT model)")
report_diag(est_A)
for (i in seq_len(nrow(est_A$cells)))
  cat(sprintf("  d' %-4s: %s\n", est_A$cells$precision[i],
              sprintf("%.2f [%.2f, %.2f]", est_A$cells$median[i],
                      est_A$cells$lo[i], est_A$cells$hi[i])))
cat(sprintf("  Difference (Low - High): %s\n\n", fmt_est(est_A$diff)))

report_prec_acc(est_B, "B. RT by precision x accuracy (lognormal)", "median RT, s", 3)
report_prec_acc(est_C, "C. Confidence by precision x accuracy (ordered beta)", "confidence, 0-100", 2)
report_two_cond(est_D, "D. Confidence by precision (ordered beta)")
report_two_cond(est_E, "E. Confidence by cue validity — low precision, stable blocks (ordered beta)")
report_two_cond(est_F, "F. Confidence by block volatility — low precision, predictive blocks (ordered beta)")

report_subheader("Robustness: frequentist analyses")
print_test_block(sprintf("A. d' by precision, paired test (N = %d; direction %s)",
                         stat_A$n, stat_A$direction),
                 stat_A$desc, stat_A$res$label, stat_A$es)
report_lmm(lmm_B, "B. log(RT) ~ accuracy * precision")
report_lmm(lmm_C, "C. confidence ~ accuracy * precision (Gaussian)")
print_test_block(sprintf("D. Confidence by precision, paired test (N = %d; direction %s)",
                         stat_D$n, stat_D$direction),
                 stat_D$desc, stat_D$res$label, stat_D$es)
print_test_block(sprintf("E. Confidence by cue validity, paired test (N = %d; direction %s)",
                         stat_E$n, stat_E$direction),
                 stat_E$desc, stat_E$res$label, stat_E$es)
print_test_block(sprintf("F. Confidence by block volatility, paired test (N = %d; direction %s)",
                         stat_F$n, stat_F$direction),
                 stat_F$desc, stat_F$res$label, stat_F$es)
