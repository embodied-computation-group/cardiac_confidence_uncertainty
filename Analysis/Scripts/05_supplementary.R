###########################################################################
# MetaCardio — 05 Supplementary analyses
#
# Supplementary behaviour (cue-validity accuracy, RT priming, RT and
# accuracy under each uncertainty source) and face-locked HR by stimulus
# emotion.
#
# Data:     Data/MetaCardio_cwt_triallevel.csv
#           Data/MetaCardio_cwt_glmdata_faceon.csv
# Requires: Scripts/helpers.R
# Output:   Figures/MetaCardio_suppfigure_emotion_hr.png
# Cache:    Data/MetaCardio_perm_emotion_hr.RData (keyed on the data and
#           settings; delete to force a rerun of the permutation test)
###########################################################################

rm(list = ls())
set.seed(123)

# Libraries + shared helpers ----------------------------------------------
library(tidyr)
library(stringr)
library(tibble)
library(purrr)
library(lme4)
library(lmerTest)
library(gghalves)
library(patchwork)
library(progressr)
library(ez)
source(file.path("Scripts", "helpers.R"))

# Supp Figure 1: two panels in 14in, so ~7in each -- the roomiest layout here.
set_fig_base(17)

handlers("txtprogressbar")

# Load data ---------------------------------------------------------------
trialdata           <- read.csv(file.path("Data", "MetaCardio_cwt_triallevel.csv"),
                                stringsAsFactors = FALSE)
glmdata_faceon      <- read.csv(file.path("Data", "MetaCardio_cwt_glmdata_faceon.csv"),
                                stringsAsFactors = FALSE)

# Behavioural subsets (as in the main analyses) ---------------------------
#   precision:  all trials
#   cue:        low precision, stable blocks
#   volatility: low precision, non-predictive blocks (BlockType 1) excluded
#   priming:    all precision levels, non-predictive blocks excluded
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


###########################################################################
# Accuracy by cue validity ------------------------------------------------
# Low precision, stable blocks.
###########################################################################

cue_acc_subj <- trials_cue %>%
  filter(!is.na(accuracy)) %>%
  group_by(sID, cue_validity = cond) %>%
  summarise(mean_acc = mean(accuracy), .groups = "drop")

stat_cue_acc <- compare_two(cue_acc_subj, "cue_validity", "mean_acc")

supp_panel_A <- raincloud_panel(cue_acc_subj, "cue_validity", "mean_acc",
                                valid_cols_beh,
                                title = "Accuracy by Cue Validity",
                                subtitle = "Stable blocks, low precision",
                                x_lab = "Cue Validity", y_lab = "Mean Accuracy",
                                tag = "A", y_expand = c(0.03, 0.07))
supp_panel_A <- add_bracket(supp_panel_A, 1, 2,
                            max(cue_acc_subj$mean_acc, na.rm = TRUE) + 0.15,
                            diff(range(cue_acc_subj$mean_acc, na.rm = TRUE)),
                            stat_cue_acc$res$test$p.value)


###########################################################################
# RT priming — cue validity x precision x block volatility ----------------
# 2 x 2 x 2 repeated-measures ANOVA (Type III) on participant mean RT;
# participants with all 8 cells. Follow-ups collapse across the third
# factor: cue validity within each volatility level and within each
# precision level, and the priming score (Invalid - Valid RT) compared
# between stable and volatile blocks.
###########################################################################

priming_3way <- trialdata %>%
  filter(BlockType       != 1,
         BlockVolatility %in% c(0, 1),
         cue_validity    %in% c(1, 2),
         !is.na(RT_perception),
         !is.na(precision)) %>%
  mutate(cue_validity    = recode_cue(cue_validity),
         precision       = factor(str_to_title(precision), levels = c("High", "Low")),
         BlockVolatility = recode_vol(BlockVolatility)) %>%
  group_by(sID, cue_validity, precision, BlockVolatility) %>%
  summarise(mean_RT = mean(RT_perception), .groups = "drop")

priming_anova_dat <- priming_3way %>%
  group_by(sID) %>%
  filter(n() == 8) %>%
  ungroup() %>%
  mutate(sID = factor(sID))

aov_priming <- ezANOVA(
  data       = priming_anova_dat,
  dv         = mean_RT,
  wid        = sID,
  within     = .(cue_validity, precision, BlockVolatility),
  type       = 3,
  return_aov = TRUE
)

# Cue validity within each level of a factor, collapsed across the other
cue_within <- function(by) {
  collapsed <- priming_3way %>%
    group_by(sID, cue_validity, level = .data[[by]]) %>%
    summarise(mean_RT = mean(mean_RT), .groups = "drop")
  lapply(setNames(levels(collapsed$level), levels(collapsed$level)), function(lv) {
    wide <- collapsed %>%
      filter(level == lv) %>%
      pivot_wider(names_from = cue_validity, values_from = mean_RT) %>%
      filter(!is.na(Valid), !is.na(Invalid))
    res <- paired_test(wide$Valid, wide$Invalid)
    list(wide = wide, res = res, es = paired_es(res, wide$Valid, wide$Invalid))
  })
}

priming_by_vol  <- cue_within("BlockVolatility")
priming_by_prec <- cue_within("precision")

# Priming score by volatility ---------------------------------------------
priming_delta <- priming_3way %>%
  group_by(sID, cue_validity, BlockVolatility) %>%
  summarise(mean_RT = mean(mean_RT), .groups = "drop") %>%
  pivot_wider(names_from = cue_validity, values_from = mean_RT) %>%
  mutate(RT_priming = Invalid - Valid) %>%
  select(sID, BlockVolatility, RT_priming)

stat_delta <- compare_two(priming_delta, "BlockVolatility", "RT_priming")

supp_panel_B <- raincloud_panel(priming_delta, "BlockVolatility", "RT_priming",
                                vol_cols_beh,
                                title = "RT Priming Effect by Volatility",
                                subtitle = "Priming = Invalid − Valid RT (s)",
                                x_lab = "Block Volatility",
                                y_lab = "RT Priming Effect (s)",
                                tag = "B", y_expand = c(0.05, 0.08),
                                ref_line = 0)
supp_panel_B <- add_bracket(supp_panel_B, 1, 2,
                            max(priming_delta$RT_priming, na.rm = TRUE),
                            diff(range(priming_delta$RT_priming, na.rm = TRUE)),
                            stat_delta$res$test$p.value)

supp_figure_1 <- (supp_panel_A + supp_panel_B) +
  plot_layout(guides = "collect")

print(supp_figure_1)   # shown for inspection only; not saved


###########################################################################
# Supplementary Table — RT and accuracy by uncertainty source -------------
###########################################################################

manipulations <- list(
  list(label = "Sensory precision", detail = "all trials",                 data = trials_prec),
  list(label = "Cue validity",      detail = "low precision, stable blocks", data = trials_cue),
  list(label = "Block volatility",  detail = "low precision, non-predictive blocks excluded",
       data = trials_vol)
)

dv_labels <- c(RT_perception = "RT (s)", accuracy = "Accuracy")

supp_table_tests <- list()
for (m in manipulations) {
  for (dv in names(dv_labels)) {
    subj <- m$data %>%
      filter(!is.na(.data[[dv]])) %>%
      group_by(sID, cond) %>%
      summarise(mean_dv = mean(.data[[dv]]), .groups = "drop")
    supp_table_tests[[length(supp_table_tests) + 1]] <-
      c(list(label = m$label, detail = m$detail, dv = dv_labels[[dv]]),
        compare_two(subj, "cond", "mean_dv"))
  }
}

supp_table <- bind_rows(lapply(supp_table_tests, function(t) {
  d <- t$desc
  tibble(
    Manipulation = t$label,
    DV           = t$dv,
    Condition_1  = sprintf("%s: %.3f ± %.3f", d$cond[1], d$M[1], d$SD[1]),
    Condition_2  = sprintf("%s: %.3f ± %.3f", d$cond[2], d$M[2], d$SD[2]),
    Test         = sub("  \\[Wilcoxon\\]", " [W]", t$res$label),
    Effect_size  = sub("  \\[.*\\]", "", t$es),
    N            = t$n
  )
}))


###########################################################################
# Supplementary Figure — HR by stimulus emotion x precision ---------------
# Face-locked LMM per timepoint:
#   HR_baseline_corrected ~ emotion * precision + (1|sID)
# (angry and high precision as references); two-tailed cluster tests on
# all three terms, 1000 sign-flip permutations of HR.
###########################################################################

emo_cache <- file.path("Data", "MetaCardio_perm_emotion_hr.RData")

glmdata_emo <- glmdata_faceon %>%
  mutate(
    precision = factor(precision, levels = c("high", "low")),
    emotion   = factor(face_outcome, levels = c(0, 1),
                       labels = c("angry", "happy"))
  ) %>%
  filter(!is.na(HR_baseline_corrected),
         !is.na(emotion), !is.na(precision))

T_THRESH_EMO <- derive_t_thresh(glmdata_emo)
FORMULA_EMO  <- "HR_baseline_corrected ~ emotion * precision + (1 | sID)"

# Override for quick smoke tests: options(metacardio.n_perm = 5) before
# sourcing. (A plain variable would be wiped by rm(list = ls()) above.)
N_PERM_EMO <- getOption("metacardio.n_perm", 1000)

# Loaded only if it was computed from the same data file and settings
emo_key <- cache_key(
  data     = file.path("Data", "MetaCardio_cwt_glmdata_faceon.csv"),
  n_perm   = N_PERM_EMO,
  t_thresh = T_THRESH_EMO,
  n_rows   = nrow(glmdata_emo),
  formula  = FORMULA_EMO,
  levels   = list(emotion   = levels(glmdata_emo$emotion),
                  precision = levels(glmdata_emo$precision)),
  seed     = 123
)

if (!cache_load(emo_cache, emo_key)) {
  timepoints_emo <- sort(unique(glmdata_emo$timepoint))
  subjects_emo   <- unique(glmdata_emo$sID)

  fit_emotion_terms <- function(data) {
    map_dfr(timepoints_emo, function(tp) {
      bin <- data %>% filter(timepoint == tp)
      # A timepoint that cannot be fit keeps its row with NA terms, so that
      # the cluster helpers see a gap there instead of joining its neighbours
      fit <- if (n_distinct(bin$sID) < 5) NULL else tryCatch(
        lmer(as.formula(FORMULA_EMO),
             data = bin, REML = TRUE,
             control = lmerControl(optimizer = "bobyqa",
                                   optCtrl   = list(maxfun = 2e5))),
        error = function(e) NULL)
      coefs <- if (is.null(fit)) matrix(nrow = 0, ncol = 0) else summary(fit)$coefficients
      keep_row <- function(nm) {
        if (nm %in% rownames(coefs)) coefs[nm, c("Estimate", "Std. Error", "t value")]
        else c(NA_real_, NA_real_, NA_real_)
      }
      ce <- keep_row("emotionhappy")
      cp <- keep_row("precisionlow")
      ci <- keep_row("emotionhappy:precisionlow")
      tibble(
        timepoint     = tp,
        n_subjects    = n_distinct(bin$sID),
        b_emotion     = ce[1], se_emotion     = ce[2], t_emotion     = ce[3],
        b_precision   = cp[1], se_precision   = cp[2], t_precision   = cp[3],
        b_interaction = ci[1], se_interaction = ci[2], t_interaction = ci[3]
      )
    })
  }

  obs_emo <- fit_emotion_terms(glmdata_emo)

  set.seed(123)   # right before the loop, so the null is reproducible on its own
  null_emo <- with_progress({
    p <- progressor(steps = N_PERM_EMO)
    map_dfr(seq_len(N_PERM_EMO), function(i) {
      p()
      sign_map <- tibble(sID  = subjects_emo,
                         sign = sample(c(-1, 1), length(subjects_emo), replace = TRUE))
      perm <- glmdata_emo %>%
        left_join(sign_map, by = "sID") %>%
        mutate(HR_baseline_corrected = HR_baseline_corrected * sign) %>%
        select(-sign)
      tc <- fit_emotion_terms(perm)
      tibble(
        perm             = i,
        max_mass_emotion = max_cluster_mass(tc$t_emotion,     T_THRESH_EMO),
        max_mass_prec    = max_cluster_mass(tc$t_precision,   T_THRESH_EMO),
        max_mass_inter   = max_cluster_mass(tc$t_interaction, T_THRESH_EMO)
      )
    })
  })

  obs_emo <- obs_emo %>%
    mutate(
      p_emotion     = assign_cluster_p(t_emotion,     T_THRESH_EMO, null_emo$max_mass_emotion),
      p_precision   = assign_cluster_p(t_precision,   T_THRESH_EMO, null_emo$max_mass_prec),
      p_interaction = assign_cluster_p(t_interaction, T_THRESH_EMO, null_emo$max_mass_inter),
      sig_emotion     = !is.na(p_emotion)     & p_emotion     < 0.05,
      sig_precision   = !is.na(p_precision)   & p_precision   < 0.05,
      sig_interaction = !is.na(p_interaction) & p_interaction < 0.05
    )

  # Written only after a fresh computation, never after a load
  cache_save(emo_cache, emo_key, "obs_emo", "null_emo")
}

# Figure panels -----------------------------------------------------------
emo_cols <- c(angry = red_deep, happy = grey_dark)
# Precision as line type: solid = high, dotted = low ("11", short dots,
# reads more clearly than a dashed line next to the solid one)
prec_lty <- c(high = "solid", low = "11")

cell_grand_emo <- glmdata_emo %>%
  group_by(sID, emotion, precision, timepoint) %>%
  summarise(HR = mean(HR_baseline_corrected, na.rm = TRUE), .groups = "drop") %>%
  group_by(emotion, precision, timepoint) %>%
  summarise(
    M  = mean(HR, na.rm = TRUE),
    SE = sd(HR,   na.rm = TRUE) / sqrt(n()),
    .groups = "drop"
  ) %>%
  mutate(cell = paste(emotion, precision, sep = " · "))

panel_emo_A <- ggplot(cell_grand_emo,
                      aes(x = timepoint, y = M,
                          colour = emotion, fill = emotion,
                          linetype = precision, group = cell)) +
  geom_hline(yintercept = 0, linetype = "dashed",
             colour = ref_line_col, linewidth = ref_line_lwd) +
  geom_vline(xintercept = 0, linetype = "longdash",
             colour = grey_dark, linewidth = 0.65) +
  geom_ribbon(aes(ymin = M - SE, ymax = M + SE),
              alpha = 0.18, colour = NA) +
  geom_line(linewidth = 1.1) +
  scale_colour_manual(values = emo_cols, name = "Emotion") +
  scale_fill_manual(values   = emo_cols, name = "Emotion") +
  scale_linetype_manual(values = prec_lty, name = "Precision") +
  scale_x_continuous(name   = "Time relative to face onset (s)",
                     breaks = pretty(cell_grand_emo$timepoint, n = 8)) +
  scale_y_continuous(name = "ΔHR from baseline (bpm)") +
  labs(title    = "Face-locked HR by Emotion × Precision",
       tag      = "A") +
  my_theme() +
  theme(legend.position = "right")

term_long_emo <- obs_emo %>%
  select(timepoint,
         b_emotion,     se_emotion,     sig_emotion,
         b_precision,   se_precision,   sig_precision,
         b_interaction, se_interaction, sig_interaction) %>%
  pivot_longer(-timepoint,
               names_to = c(".value", "term"),
               names_pattern = "(b|se|sig)_(.+)") %>%
  mutate(term = factor(term,
                       levels = c("emotion", "precision", "interaction"),
                       labels = c("Emotion (happy − angry)",
                                  "Precision (low − high)",
                                  "Emotion × Precision")))

panel_emo_B <- ggplot(term_long_emo, aes(x = timepoint, y = b)) +
  geom_rect(
    data = filter(term_long_emo, sig),
    aes(xmin = timepoint - 0.25, xmax = timepoint + 0.25,
        ymin = -Inf, ymax = Inf),
    fill = grey_light, alpha = 0.4, inherit.aes = FALSE
  ) +
  geom_hline(yintercept = 0, linetype = "dashed",
             colour = ref_line_col, linewidth = ref_line_lwd) +
  geom_vline(xintercept = 0, linetype = "longdash",
             colour = grey_dark, linewidth = 0.65) +
  geom_ribbon(aes(ymin = b - se, ymax = b + se),
              fill = red_mid, alpha = 0.4) +
  geom_line(colour = red_deep, linewidth = 1.1) +
  facet_wrap(~ term, ncol = 1, scales = "free_y") +
  scale_x_continuous(name   = "Time relative to face onset (s)",
                     breaks = pretty(term_long_emo$timepoint, n = 8)) +
  scale_y_continuous(name = "β") +
  labs(title = "Effects on Heart Rate over Time",
       tag   = "B") +
  my_theme()

supp_fig_emo <- (panel_emo_A | panel_emo_B) +
  plot_annotation(
    caption = paste(
      "Grey shading = significant clusters (p < .05)",
      "Ribbon = ± 1 SE",
      sep = " | "
    ),
    theme = caption_theme()
  )

print(supp_fig_emo)

ggsave("Figures/MetaCardio_suppfigure_emotion_hr.png",
       supp_fig_emo,
       width  = 14,
       height = 7,
       dpi    = 300,
       bg     = "white")


###########################################################################
# Reporting ---------------------------------------------------------------
###########################################################################

report_header("REPORTING — Supplementary analyses")

# Behaviour ---------------------------------------------------------------
print_test_block(sprintf("Accuracy by cue validity — stable blocks, low precision (N = %d)",
                         stat_cue_acc$n),
                 stat_cue_acc$desc, stat_cue_acc$res$label, stat_cue_acc$es)

report_subheader("RT priming: cue validity x precision x block volatility")
cat(sprintf("  N (all 8 cells) = %d; non-predictive blocks excluded\n",
            n_distinct(priming_anova_dat$sID)))
cat("  Cell means (RT, s):\n")
print(as.data.frame(priming_anova_dat %>%
                      group_by(cue_validity, precision, BlockVolatility) %>%
                      summarise(N = n(), M = mean(mean_RT), SD = sd(mean_RT),
                                .groups = "drop")),
      row.names = FALSE)
cat("  Marginal means by cue validity (RT, s):\n")
print(as.data.frame(priming_anova_dat %>%
                      group_by(sID, cue_validity) %>%
                      summarise(mean_RT = mean(mean_RT), .groups = "drop") %>%
                      group_by(cue_validity) %>%
                      summarise(N = n(), M = mean(mean_RT), SD = sd(mean_RT),
                                .groups = "drop")),
      row.names = FALSE)
cat("  Repeated-measures ANOVA on mean RT:\n")
print_anova(aov_priming)

report_priming <- function(fu, header) {
  cat(sprintf("  %s\n", header))
  for (lv in names(fu)) {
    w <- fu[[lv]]$wide
    cat(sprintf("    %-9s Valid M = %.3f s, Invalid M = %.3f s, Δ = %.3f s  (N = %d)\n",
                paste0(lv, ":"), mean(w$Valid), mean(w$Invalid),
                mean(w$Invalid - w$Valid), nrow(w)))
    cat(sprintf("              %s; %s\n", fu[[lv]]$res$label, fu[[lv]]$es))
  }
  cat("\n")
}
report_priming(priming_by_vol,  "Cue validity within each volatility level (collapsed across precision):")
report_priming(priming_by_prec, "Cue validity within each precision level (collapsed across volatility):")
cat("  (Δ = Invalid − Valid; positive = faster on validly cued trials)\n\n")

print_test_block(sprintf("Priming score (Invalid − Valid RT) by volatility (N = %d)",
                         stat_delta$n),
                 stat_delta$desc, stat_delta$res$label, stat_delta$es)

# Supplementary Table -----------------------------------------------------
report_subheader("Supp Table. RT and accuracy by uncertainty source")
cat("  M ± SD of participant means. Subsets: precision = all trials;\n")
cat("  cue validity = low precision, stable blocks; volatility = low\n")
cat("  precision, non-predictive blocks excluded.\n")
cat("  d = Cohen's dz for the paired differences, mean(x - y) / sd(x - y),\n")
cat("  with its exact noncentral-t 95% CI (paired t rows).\n")
cat("  r = matched-pairs rank-biserial correlation (Kerby, 2014) with a\n")
cat("  percentile bootstrap 95% CI over participants (Wilcoxon rows, [W]).\n")
cat("  An r of exactly 1 or -1 means every participant's difference fell in\n")
cat("  the same direction.\n\n")
# Wide console, so that each row of the table prints on one line
old_width <- options(width = 250)
print(as.data.frame(supp_table), right = FALSE, row.names = FALSE)
options(old_width)
cat("\n")

# Emotion x HR ------------------------------------------------------------
report_subheader("Supp Fig (emotion). Face-locked HR by emotion x precision")
cat("  Model: HR_baseline_corrected ~ emotion * precision + (1|sID)\n")
cat(sprintf("  N = %d, t threshold = %.3f, permutations = %d (two-tailed)\n",
            max(obs_emo$n_subjects), T_THRESH_EMO, nrow(null_emo)))
report_clusters(obs_emo, "Emotion main effect (happy vs angry, ref = angry)",
                T_THRESH_EMO, quantile(null_emo$max_mass_emotion, 0.95),
                t_col = "t_emotion", p_col = "p_emotion", sig_col = "sig_emotion")
report_clusters(obs_emo, "Precision main effect (low vs high, ref = high)",
                T_THRESH_EMO, quantile(null_emo$max_mass_prec, 0.95),
                t_col = "t_precision", p_col = "p_precision", sig_col = "sig_precision")
report_clusters(obs_emo, "Emotion x precision interaction",
                T_THRESH_EMO, quantile(null_emo$max_mass_inter, 0.95),
                t_col = "t_interaction", p_col = "p_interaction", sig_col = "sig_interaction")
