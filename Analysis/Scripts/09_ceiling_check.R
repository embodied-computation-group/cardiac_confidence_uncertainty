###########################################################################
# MetaCardio — 09 Confidence-ceiling check on the HR x precision cluster
#
# Confidence sits near the top of the scale on most high-precision trials
# (M = 93.2 on a 0-100 scale, against 60.0 under low precision), so the
# HR x precision interaction of Figure 4C could in principle be a floor on
# how much confidence can move with heart rate under high precision rather
# than a difference in cardiac weighting.
#
# The check: drop every trial with a confidence rating of 95 or more, in
# BOTH precision conditions, and rerun the Panel C cluster test on what is
# left. Everything else is identical to 03_coupling_permutation.R: the same
# model, the same cluster-forming rule, the same seed, the same number of
# permutations. Both tails come from one set of permutations.
#
# Heart rate and confidence are z-scored within participant AFTER the
# restriction, so the restricted set is treated as the analysis sample;
# the cluster-forming threshold is derived from it in the same way.
#
# Data:     Data/MetaCardio_cwt_glmdata_ratingstart.csv
#           Data/MetaCardio_perm_coupling.RData (the published Panel C
#           result, for the side-by-side comparison)
# Requires: Scripts/helpers.R; 03_coupling_permutation.R must have run
# Output:   Results/MetaCardio_ceiling_check.csv
# Cache:    Data/MetaCardio_perm_coupling_ceiling.RData
###########################################################################

rm(list = ls())
set.seed(123)

# Libraries + shared helpers ----------------------------------------------
library(tidyr)
library(purrr)
library(tibble)
library(lme4)
library(lmerTest)
library(progressr)
source(file.path("Scripts", "helpers.R"))

handlers("txtprogressbar")

N_PERM <- getOption("metacardio.n_perm", 1000)

# The ceiling cut: trials rated at or above this are dropped
CONF_CEILING <- 95

# The Panel C model, verbatim from 03
FORMULA_PREC <- "confidence_z ~ HR_z * precision + cue_validity + accuracy + (1 | sID)"
TERM_PREC    <- "HR_z:precisionlow"

# Load data ---------------------------------------------------------------
glmdata_ratingstart <- read.csv(file.path("Data", "MetaCardio_cwt_glmdata_ratingstart.csv"),
                                stringsAsFactors = FALSE)

# Published (unrestricted) subset, for the descriptives of what is dropped
glmdata_full <- scale_glmdata_interactions(glmdata_ratingstart)

# Restricted subset: the ceiling cut first, then the same scaling code
glmdata_ceiling <- scale_glmdata_interactions(
  glmdata_ratingstart %>% filter(!is.na(confidence), confidence < CONF_CEILING)
)

T_THRESH_CEILING <- derive_t_thresh(glmdata_ceiling)

###########################################################################
# What the restriction removes --------------------------------------------
###########################################################################

trial_counts <- function(data, label) {
  data %>%
    distinct(sID, trial_number, precision, confidence) %>%
    group_by(precision) %>%
    summarise(set = label, trials = n(), participants = n_distinct(sID),
              conf_M = mean(confidence), conf_SD = sd(confidence),
              .groups = "drop")
}

counts <- bind_rows(trial_counts(glmdata_full,    "all trials"),
                    trial_counts(glmdata_ceiling, sprintf("confidence < %d", CONF_CEILING)))

# Participants who keep trials at both precision levels: the interaction is
# estimated within participant, so a participant with no high-precision
# trials left contributes only to the low-precision cells.
per_subject <- glmdata_ceiling %>%
  distinct(sID, trial_number, precision) %>%
  count(sID, precision) %>%
  pivot_wider(names_from = precision, values_from = n, values_fill = 0)
both_levels <- sum(per_subject$high > 0 & per_subject$low > 0)

###########################################################################
# Permutations ------------------------------------------------------------
###########################################################################

SIDES <- c(one_sided = TRUE, two_sided = FALSE)

ceiling_cache <- file.path("Data", "MetaCardio_perm_coupling_ceiling.RData")
ceiling_key   <- cache_key(
  data         = file.path("Data", "MetaCardio_cwt_glmdata_ratingstart.csv"),
  n_perm       = N_PERM,
  seed         = 123,
  sides        = SIDES,
  conf_ceiling = CONF_CEILING,
  t_thresh     = T_THRESH_CEILING,
  n_rows       = nrow(glmdata_ceiling),
  formula      = FORMULA_PREC,
  term         = TERM_PREC
)

if (!cache_load(ceiling_cache, ceiling_key)) {
  set.seed(123)   # the same seed as Panel C in 03
  results_ceiling <- run_cluster_permutation_flip_predictor(
    glmdata     = glmdata_ceiling,
    formula_str = FORMULA_PREC,
    term        = TERM_PREC,
    flip_var    = "HR_z",
    n_perm      = N_PERM,
    t_thresh    = T_THRESH_CEILING,
    sides       = SIDES
  )
  cache_save(ceiling_cache, ceiling_key, "results_ceiling")
}

# The published Panel C result, for the comparison
onesided_cache <- file.path("Data", "MetaCardio_perm_coupling.RData")
if (!file.exists(onesided_cache))
  stop("Run Scripts/03_coupling_permutation.R first: ", onesided_cache, " is missing.")
published <- new.env()
load(onesided_cache, envir = published)
results_prec_published <- get("results_prec_perm", envir = published)
t_thresh_published     <- derive_t_thresh(glmdata_full)

###########################################################################
# Summaries ---------------------------------------------------------------
###########################################################################

side_name <- function(side) if (side) "one-sided" else "two-tailed"
p_bare    <- function(x) sub("^p ", "", sub("^p = ", "", fmt_p(x)))

cluster_table <- function(results, side, t_thresh, label) {
  res <- results %>% arrange(timepoint)
  cid <- cluster_ids(res$t_obs, t_thresh, side)
  ks  <- unique(na.omit(cid))
  if (length(ks) == 0)
    return(tibble(Analysis = label, Tail = side_name(side),
                  Cluster = NA_integer_, Window_start = NA_real_,
                  Window_end = NA_real_, Peak_t = NA_real_, Peak_at = NA_real_,
                  Mass = NA_real_, p = NA_real_, Significant = NA))
  map_dfr(seq_along(ks), function(i) {
    rows   <- res[!is.na(cid) & cid == ks[i], ]
    i_peak <- which.max(abs(rows$t_obs))
    p      <- suppressWarnings(min(rows$cluster_p, na.rm = TRUE))
    tibble(Analysis = label, Tail = side_name(side), Cluster = i,
           Window_start = min(rows$timepoint), Window_end = max(rows$timepoint),
           Peak_t = rows$t_obs[i_peak], Peak_at = rows$timepoint[i_peak],
           Mass = sum(rows$t_obs),
           p = if (is.finite(p)) p else NA_real_,
           Significant = any(rows$significant, na.rm = TRUE))
  })
}

ceiling_table <- bind_rows(
  # 03 now tests Panel C two-tailed, so the published row is two-tailed too:
  # its stored cluster_p values ARE the two-tailed ones. Forming the clusters
  # one-sided here would label two-tailed p-values as one-sided.
  cluster_table(results_prec_published, FALSE, t_thresh_published,
                "published (all trials, two-tailed)"),
  cluster_table(results_ceiling[["one_sided"]], TRUE, T_THRESH_CEILING,
                sprintf("confidence < %d (one-sided)", CONF_CEILING)),
  cluster_table(results_ceiling[["two_sided"]], FALSE, T_THRESH_CEILING,
                sprintf("confidence < %d (two-tailed)", CONF_CEILING))
) %>%
  mutate(conf_ceiling = CONF_CEILING, n_perm = N_PERM,
         model = FORMULA_PREC, term = TERM_PREC)

dir.create("Results", showWarnings = FALSE)
write.csv(ceiling_table, file.path("Results", "MetaCardio_ceiling_check.csv"),
          row.names = FALSE)

###########################################################################
# Reporting ---------------------------------------------------------------
###########################################################################

report_header("REPORTING — Confidence-ceiling check on the HR x precision cluster")
cat(sprintf("Trials rated >= %d are dropped in BOTH precision conditions and the\n",
            CONF_CEILING))
cat("Panel C cluster test is rerun on what is left. Same model, same\n")
cat("cluster-forming rule, same seed, same number of permutations. HR and\n")
cat("confidence are z-scored within participant after the restriction.\n\n")

report_subheader("Verdict")
sig_one <- ceiling_table %>%
  filter(Analysis == sprintf("confidence < %d (one-sided)", CONF_CEILING),
         !is.na(Significant), Significant)
sig_two <- ceiling_table %>%
  filter(Analysis == sprintf("confidence < %d (two-tailed)", CONF_CEILING),
         !is.na(Significant), Significant)
if (nrow(sig_one) == 0) {
  cat("  !! The HR x precision cluster does NOT survive the ceiling restriction\n")
  cat("     (no significant cluster one-sided).\n")
} else {
  cat(sprintf("  The HR x precision cluster SURVIVES the ceiling restriction: %s\n",
              paste(sprintf("[%.2f, %.2f] s, peak t = %.3f, %s",
                            sig_one$Window_start, sig_one$Window_end,
                            sig_one$Peak_t, vapply(sig_one$p, fmt_p, "")),
                    collapse = "; ")))
  cat(sprintf("  Two-tailed on the same restricted data: %s\n",
              if (nrow(sig_two) == 0) "NOT significant" else
                paste(sprintf("[%.2f, %.2f] s, %s", sig_two$Window_start,
                              sig_two$Window_end, vapply(sig_two$p, fmt_p, "")),
                      collapse = "; ")))
}
cat("\n")

report_subheader(sprintf("What the restriction removes (confidence < %d)", CONF_CEILING))
counts_show <- counts %>%
  mutate(across(c(conf_M, conf_SD), ~ sprintf("%.2f", .))) %>%
  as.data.frame()
print(counts_show, row.names = FALSE, right = FALSE)
cat(sprintf("\n  Trials retained: %d of %d (%.1f%%)\n",
            n_distinct(paste(glmdata_ceiling$sID, glmdata_ceiling$trial_number)),
            n_distinct(paste(glmdata_full$sID, glmdata_full$trial_number)),
            100 * n_distinct(paste(glmdata_ceiling$sID, glmdata_ceiling$trial_number)) /
              n_distinct(paste(glmdata_full$sID, glmdata_full$trial_number))))
cat(sprintf("  Participants retained: %d of %d; with trials at BOTH precision levels: %d\n",
            n_distinct(glmdata_ceiling$sID), n_distinct(glmdata_full$sID), both_levels))
cat(sprintf("  Cluster-forming |t| threshold: %.3f (published: %.3f)\n\n",
            T_THRESH_CEILING, t_thresh_published))

report_subheader("Clusters, published vs restricted")
show <- data.frame(
  Analysis = ceiling_table$Analysis,
  Cluster  = ifelse(is.na(ceiling_table$Cluster), "-",
                    as.character(ceiling_table$Cluster)),
  Window   = ifelse(is.na(ceiling_table$Window_start), "-",
                    sprintf("[%.2f, %.2f] s", ceiling_table$Window_start,
                            ceiling_table$Window_end)),
  Peak_t   = ifelse(is.na(ceiling_table$Peak_t), "-",
                    sprintf("%.3f", ceiling_table$Peak_t)),
  Peak_at  = ifelse(is.na(ceiling_table$Peak_at), "-",
                    sprintf("%.2f s", ceiling_table$Peak_at)),
  Mass     = ifelse(is.na(ceiling_table$Mass), "-",
                    sprintf("%.3f", ceiling_table$Mass)),
  p        = vapply(ceiling_table$p, function(x)
    if (is.na(x)) "-" else p_bare(x), ""),
  Sig      = ifelse(is.na(ceiling_table$Significant), "-",
                    ifelse(ceiling_table$Significant, "yes", "no")),
  stringsAsFactors = FALSE
)
old_width <- options(width = 200)
print(show, row.names = FALSE, right = FALSE)
options(old_width)
cat(sprintf("\n  Null 95th percentile (restricted): one-sided = %.3f, two-tailed = %.3f\n",
            quantile(attr(results_ceiling[["one_sided"]], "null_dist"), 0.95),
            quantile(attr(results_ceiling[["two_sided"]], "null_dist"), 0.95)))
cat("  The restricted test is run on fewer trials, so a smaller cluster is\n")
cat("  expected even if the effect is unchanged; the comparison is about\n")
cat("  whether the cluster is still there, not about its size.\n\n")
