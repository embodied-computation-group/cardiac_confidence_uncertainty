###########################################################################
# MetaCardio — 04a Metacognitive efficiency (M-ratio)
#
# Fits the meta-d' models used for Figure 5. Figure 5 and its reporting
# are in 04_individual_differences.R, which reads the outputs written here.
#
#   1. Hierarchical HMeta-d fit (Fleming, 2017): group M-ratio
#   2. HMeta-d regressions: log(Mratio_s) = mu + beta * cov_s + noise, one
#      fit per covariate (z-scored over the participants in that fit):
#        - ln(resting RMSSD)                 (participants with resting data)
#        - HR-confidence coupling beta, low-precision trials
#   3. Non-hierarchical MLE fits per participant (robustness check)
#
# Low-precision trials only. On high-precision trials participants make
# almost no errors (median 1) and most ratings fall in the top bin, so
# meta-d' cannot be estimated there; pooling the two precision levels would
# put two type-1 difficulties into one SDT model, which biases M-ratio
# (Rahnev & Fleming, 2019).
#
# Covariates enter the hierarchical model as regressors rather than being
# correlated with individual M-ratios: individual estimates from the
# hierarchical fit are shrunk toward the group mean and cannot be used as
# data in a second-level analysis. In the regression, each participant's
# uncertainty is part of the estimate of beta (as in MetaBites).
#
# Confidence is binned into four equal-width bins of the 0-100 scale
# ((0,25], (25,50], (50,75], (75,100]). Not per-participant quantile bins:
# many ratings are tied at exactly 100, and quantile bins would split those
# ties arbitrarily.
#
# Data:     Data/MetaCardio_cwt_triallevel.csv
#           Data/MetaCardio_cwt_subj_level.csv           (resting RMSSD)
#           Data/MetaCardio_cwt_glmdata_ratingstart.csv  (coupling betas)
# Requires: Scripts/helpers.R
#           Scripts/HMeta-d/ (HMeta-d toolbox, R port: trials2counts.R and
#             the JAGS models)
#           JAGS (https://mcmc-jags.sourceforge.io) + the rjags package
#           metaSDT (remotes::install_github("craddm/metaSDT"))
# Output:   Results/MetaCardio_mratio_summary.csv  posterior summaries
#           Results/MetaCardio_mratio_draws.csv    regression draws (thinned)
#           Results/MetaCardio_mratio_mle.csv      per-participant MLE fits
# Cache:    Data/MetaCardio_mratio_fits.RData (keyed on the data, binning,
#           MCMC settings and model files; delete to force a refit)
###########################################################################

rm(list = ls())
set.seed(123)

# Libraries + shared helpers ----------------------------------------------
library(tidyr)
library(tibble)
library(purrr)
library(rjags)
library(coda)
library(metaSDT)
source(file.path("Scripts", "helpers.R"))

hmetad_dir <- file.path("Scripts", "HMeta-d")
source(file.path(hmetad_dir, "trials2counts.R"))

# Settings ----------------------------------------------------------------
N_RATINGS   <- 4
CONF_BREAKS <- c(-Inf, 25, 50, 75, Inf)
# For a quick smoke test: options(metacardio.mcmc_iter = 200) before
# sourcing (part of the cache key, so a normal run refits afterwards)
MCMC        <- c(n_chains  = 3,
                 n_burn    = getOption("metacardio.mcmc_burn", 1000),
                 n_iter    = getOption("metacardio.mcmc_iter", 10000),
                 seed_base = 122)
DRAWS_THIN  <- 10    # thinning of the draws written for the figure
MODEL_GROUP <- file.path(hmetad_dir, "Bayes_metad_group_R.txt")
MODEL_REGR  <- file.path(hmetad_dir, "Bayes_metad_group_regress_nodp.txt")

REG_COVARIATES <- c(
  rmssd_log = "ln(resting RMSSD)",
  beta_low  = "HR-confidence coupling beta (low precision)"
)

trials_path <- file.path("Data", "MetaCardio_cwt_triallevel.csv")
subj_path   <- file.path("Data", "MetaCardio_cwt_subj_level.csv")

# Load data ---------------------------------------------------------------
trialdata <- read.csv(trials_path, stringsAsFactors = FALSE)
master    <- read.csv(subj_path,   stringsAsFactors = FALSE)

###########################################################################
# Response counts ---------------------------------------------------------
# trials2counts() codes stimulus and response as 0 = S1, 1 = S2 (here
# angry = 0, happy = 1, as in face_outcome and response). The earlier
# MetaCardio M-ratio scripts passed 1/2 codes, so most trials were never
# counted; the check below makes sure every trial lands in a cell.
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
# Rows = response categories, columns = participants (in `subjects` order)
nR_S1 <- sapply(counts_list, function(x) as.numeric(x[[1]]))
nR_S2 <- sapply(counts_list, function(x) as.numeric(x[[2]]))

n_trials <- as.numeric(table(low$sID)[as.character(subjects)])
stopifnot(all(colSums(nR_S1) + colSums(nR_S2) == n_trials))

# Covariates, one row per participant in `subjects` order -----------------
coupling_betas <- load_coupling_betas()

covariates <- tibble(sID = subjects) %>%
  left_join(master %>% transmute(sID, rmssd_log = log(HRV_RMSSD_rest)),
            by = "sID") %>%
  left_join(coupling_betas %>% select(sID, beta_low), by = "sID")

###########################################################################
# Model helpers -----------------------------------------------------------
###########################################################################

# Type 1 d' and c, computed as in the HMeta-d wrappers (padded counts)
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

# Data list shared by the group and regression models
hmetad_data <- function(nR_S1, nR_S2) {
  t1 <- type1_params(nR_S1, nR_S2)
  list(d1 = t1[, "d1"], c1 = t1[, "c1"], nsubj = ncol(nR_S1),
       counts = cbind(t(nR_S1), t(nR_S2)),
       nratings = N_RATINGS, Tol = 1e-05)
}

# JAGS runner; per-chain RNG seeds make the MCMC reproducible
run_jags <- function(model_file, data, monitor) {
  inits <- lapply(seq_len(MCMC[["n_chains"]]), function(i)
    list(.RNG.name = "base::Mersenne-Twister",
         .RNG.seed = MCMC[["seed_base"]] + i))
  m <- jags.model(model_file, data = data, inits = inits,
                  n.chains = MCMC[["n_chains"]], quiet = TRUE)
  update(m, n.iter = MCMC[["n_burn"]])
  coda.samples(m, variable.names = monitor, n.iter = MCMC[["n_iter"]])
}

###########################################################################
# Fits (cached) -----------------------------------------------------------
###########################################################################

mratio_cache <- file.path("Data", "MetaCardio_mratio_fits.RData")
mratio_key   <- cache_key(
  trials      = trials_path,
  subj        = subj_path,
  ratingstart = file.path("Data", "MetaCardio_cwt_glmdata_ratingstart.csv"),
  n_ratings   = N_RATINGS,
  conf_breaks = CONF_BREAKS,
  mcmc        = MCMC,
  covariates  = names(REG_COVARIATES),
  # beta_low depends on the coupling window and formulas in helpers.R
  coupling    = coupling_definition(),
  model_group = unname(tools::md5sum(MODEL_GROUP)),
  model_regr  = unname(tools::md5sum(MODEL_REGR)),
  counts_code = unname(tools::md5sum(file.path(hmetad_dir, "trials2counts.R")))
)

if (!cache_load(mratio_cache, mratio_key)) {

  # 1. Hierarchical fit ----------------------------------------------------
  cat(sprintf("Fitting hierarchical HMeta-d (%d participants)...\n",
              length(subjects)))
  group_fit <- run_jags(MODEL_GROUP, hmetad_data(nR_S1, nR_S2),
                        c("mu_logMratio", "sigma_logMratio", "mu_c2"))

  # 2. Regressions, one per covariate --------------------------------------
  # beta = change in log(Mratio) per 1 SD of the covariate
  reg_fits <- lapply(names(REG_COVARIATES), function(cv) {
    keep <- !is.na(covariates[[cv]])
    cov  <- covariates[[cv]][keep]
    data <- hmetad_data(nR_S1[, keep, drop = FALSE], nR_S2[, keep, drop = FALSE])
    data$cov <- as.numeric(scale(cov))
    cat(sprintf("Fitting HMeta-d regression: log(Mratio) ~ %s (%d participants)...\n",
                cv, sum(keep)))
    list(fit      = run_jags(MODEL_REGR, data,
                             c("mu_logMratio", "sigma_logMratio", "mu_beta1")),
         n        = sum(keep),
         cov_mean = mean(cov),
         cov_sd   = sd(cov))
  })
  names(reg_fits) <- names(REG_COVARIATES)

  # 3. Non-hierarchical MLE fits --------------------------------------------
  # add_constant = TRUE pads every cell by 1/(2*nRatings) to avoid zero counts
  cat("Fitting per-participant MLE meta-d'...\n")
  mle <- map_dfr(seq_along(subjects), function(j) {
    f <- fit_meta_d_MLE(nR_S1[, j], nR_S2[, j], add_constant = TRUE)
    tibble(sID = subjects[j], d_prime_mle = f$da[1],
           meta_d_mle = f$meta_da[1], m_ratio_mle = f$M_ratio[1])
  })

  # Written only after a fresh computation, never after a load
  cache_save(mratio_cache, mratio_key, "group_fit", "reg_fits", "mle")
}

###########################################################################
# Summaries and outputs ---------------------------------------------------
# The checksums of the input CSVs and the coupling-beta definition are
# stored with the summary, so that 04_individual_differences.R can refuse
# outputs fitted on other data or on differently defined betas.
###########################################################################

max_rhat <- function(fit) unname(max(gelman.diag(fit, autoburnin = FALSE,
                                                 multivariate = FALSE)$psrf[, 1]))

mratio_summary <- bind_rows(
  bind_rows(summarise_param(group_fit, "mu_logMratio"),
            summarise_param(group_fit, "sigma_logMratio")) %>%
    mutate(model = "group", covariate = NA_character_, n = length(subjects),
           BF01 = NA_real_, cov_mean = NA_real_, cov_sd = NA_real_,
           max_rhat_model = max_rhat(group_fit)),
  map_dfr(names(reg_fits), function(cv) {
    r <- reg_fits[[cv]]
    bind_rows(summarise_param(r$fit, "mu_beta1") %>%
                mutate(BF01 = bf01_sd(r$fit, "mu_beta1")),
              summarise_param(r$fit, "mu_logMratio"),
              summarise_param(r$fit, "sigma_logMratio")) %>%
      mutate(model = "regression", covariate = cv, n = r$n,
             cov_mean = r$cov_mean, cov_sd = r$cov_sd,
             max_rhat_model = max_rhat(r$fit))
  })
) %>%
  mutate(n_chains = MCMC[["n_chains"]], n_burn = MCMC[["n_burn"]],
         n_iter = MCMC[["n_iter"]],
         # Provenance, checked by 04_individual_differences.R: the three
         # input files and the coupling-beta definition these fits used
         trials_md5      = unname(tools::md5sum(trials_path)),
         subj_md5        = unname(tools::md5sum(subj_path)),
         ratingstart_md5 = unname(tools::md5sum(file.path("Data", "MetaCardio_cwt_glmdata_ratingstart.csv"))),
         coupling_def    = coupling_definition()) %>%
  select(model, covariate, n, parameter, mean, hdi_low, hdi_high, p_gt_0,
         Rhat, ESS, BF01, cov_mean, cov_sd, max_rhat_model,
         n_chains, n_burn, n_iter, trials_md5, subj_md5, ratingstart_md5,
         coupling_def)

mratio_draws <- map_dfr(names(reg_fits), function(cv) {
  m   <- as.matrix(reg_fits[[cv]]$fit)
  idx <- seq(1, nrow(m), by = DRAWS_THIN)
  tibble(covariate    = cv,
         mu_logMratio = m[idx, "mu_logMratio"],
         mu_beta1     = m[idx, "mu_beta1"])
})

dir.create("Results", showWarnings = FALSE)
write.csv(mratio_summary, file.path("Results", "MetaCardio_mratio_summary.csv"),
          row.names = FALSE)
write.csv(mratio_draws,   file.path("Results", "MetaCardio_mratio_draws.csv"),
          row.names = FALSE)
write.csv(mle,            file.path("Results", "MetaCardio_mratio_mle.csv"),
          row.names = FALSE)

# Fit diagnostics (the results themselves are reported in 04) -------------
# The header starts with "REPORTING" so that MetaCardio_pipeline.R keeps
# this block in Results/MetaCardio_reporting.txt.
report_header("REPORTING — M-ratio fits (04a; estimates are reported under Figure 5)")
cat(sprintf("HMeta-d fits: %d participants, %d low-precision trials (median %d per participant)\n",
            length(subjects), nrow(low), as.integer(median(n_trials))))
cat(sprintf("Confidence bins (all participants): %s\n",
            paste(sprintf("%.1f%%", 100 * prop.table(table(low$rating))),
                  collapse = " / ")))
mratio_summary %>%
  distinct(model, covariate, n, max_rhat_model) %>%
  mutate(flag = ifelse(max_rhat_model > 1.1, "!! R-hat > 1.1", "")) %>%
  as.data.frame() %>%
  print(row.names = FALSE)
