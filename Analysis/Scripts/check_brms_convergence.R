###########################################################################
# MetaCardio — Per-parameter convergence check for the Figure 2 brms fits
#
# 01_behaviour.R reports max(rhat) and min(neff_ratio) over EVERY parameter,
# so one badly mixed variance component flags the whole model. That is what
# happened to A, D and F. This script splits the diagnostics by parameter
# class to answer the question that decides whether a refit is needed:
#
#     are the coefficients the manuscript reports converged,
#     or is only the nuisance structure failing?
#
# If the b_* coefficients are clean and the failures sit on sd_* / cor_*,
# the estimates can be reported as they stand with the diagnostic declared.
# If a reported coefficient fails, which diagnostic it fails on decides the
# remedy: low ESS is slow mixing and more iterations fix it; R-hat alone,
# with ESS already adequate, is chain disagreement and more iterations will
# not. The verdict block says which, and for the R-hat case prints the
# per-chain means so the size of the disagreement is visible.
#
# Reads:   Data/brms/fig2_*.rds — the cached fits. Nothing is refitted.
# Output:  console only
#
# Run from the Analysis/ project root:
#   Rscript Scripts/check_brms_convergence.R
###########################################################################

rm(list = ls())

if (!file.exists("MetaCardio_pipeline.R")) {
  stop("Run this from the Analysis/ project root so that file paths resolve.")
}
for (pkg in c("brms", "posterior")) {
  if (!requireNamespace(pkg, quietly = TRUE)) stop("Package missing: ", pkg)
}

# Thresholds — the same ones 01_behaviour.R flags on -----------------------
RHAT_MAX <- 1.01            # Vehtari et al. (2021)
ESS_MIN  <- 100             # per chain; the absolute minimum is ESS_MIN x chains

# The flagged models, and the parameters whose posteriors are reported.
# `reported` is matched against the parameter name exactly; anything else
# beginning with "b_" is still shown, just not counted in the verdict.
MODELS <- list(
  A_conf = list(
    pattern  = "fig2_A_dprime_*.rds",
    label    = "A. d' by precision (probit SDT)",
    reported = c("b_precisionHigh:face", "b_precisionLow:face")
  ),
  D_conf = list(
    pattern  = "fig2_D_conf_prec_*.rds",
    label    = "D. Confidence by precision (ordered beta)",
    reported = c("b_Intercept", "b_precision1")
  ),
  F_conf = list(
    pattern  = "fig2_F_conf_vol_*.rds",
    label    = "F. Confidence by block volatility (ordered beta)",
    reported = c("b_Intercept", "b_BlockVolatility1")
  )
)

# Helpers ------------------------------------------------------------------

param_class <- function(v) {
  ifelse(grepl("^r_",            v), "random effects (per participant)",
  ifelse(grepl("^sd_|^cor_",     v), "variance components",
  ifelse(grepl("^b_",            v), "population-level coefficients",
                                     "auxiliary / sampler")))
}

fmt_row <- function(v, rhat, bulk, tail, ess_min, mark = "") {
  sprintf("    %-34s %7.4f %9.0f %9.0f  %s", v, rhat, bulk, tail, mark)
}

why_flagged <- function(rhat, bulk, tail, ess_min) {
  paste(c(if (isTRUE(rhat > RHAT_MAX)) "R-hat",
          if (isTRUE(bulk < ess_min))  "bulk ESS",
          if (isTRUE(tail < ess_min))  "tail ESS"), collapse = " + ")
}

# Per-model report ---------------------------------------------------------

check_one <- function(m) {
  cat("\n", strrep("=", 74), "\n", sep = "")
  cat(m$label, "\n")
  cat(strrep("=", 74), "\n", sep = "")

  hits <- Sys.glob(file.path("Data", "brms", m$pattern))
  if (length(hits) == 0) {
    cat("  No cached fit matching", m$pattern, "— run 01_behaviour.R first.\n")
    return(invisible(NULL))
  }
  # Most recently written, if a previous iteration setting left an older file
  path <- hits[order(file.mtime(hits), decreasing = TRUE)][1]
  if (length(hits) > 1)
    cat("  (", length(hits), " cached fits match; using the newest)\n", sep = "")
  cat("  file: ", path, "  (",
      format(round(file.size(path) / 1024^2), big.mark = ","), " MB)\n", sep = "")

  fit <- readRDS(path)
  drw <- posterior::as_draws_df(fit)
  n_chains <- posterior::nchains(drw)
  n_draws  <- posterior::ndraws(drw)
  ess_min  <- ESS_MIN * n_chains
  cat(sprintf("  draws: %d chains x %d post-warm-up = %d; thresholds: R-hat <= %.2f, ESS >= %d\n",
              n_chains, n_draws / n_chains, n_draws, RHAT_MAX, ess_min))

  s <- posterior::summarise_draws(drw, "rhat", "ess_bulk", "ess_tail")
  s <- s[!s$variable %in% c("lprior", "lp__", ".chain", ".iteration", ".draw"), ]
  s$class  <- param_class(s$variable)
  s$failed <- (s$rhat > RHAT_MAX) | (s$ess_bulk < ess_min) | (s$ess_tail < ess_min)

  # Every population-level coefficient, plus any other failing parameter.
  # The per-participant random effects are counted, not listed.
  for (cl in c("population-level coefficients", "variance components",
               "auxiliary / sampler", "random effects (per participant)")) {
    rows <- s[s$class == cl, ]
    if (nrow(rows) == 0) next
    show <- if (cl == "random effects (per participant)") rows[rows$failed, ] else rows
    cat("\n  ", cl, "  (", nrow(rows), " parameters, ",
        sum(rows$failed, na.rm = TRUE), " failing)\n", sep = "")
    if (nrow(show) == 0) next
    if (cl == "random effects (per participant)" && nrow(show) > 10) {
      cat("    ", nrow(show), " failing; worst 10 by R-hat:\n", sep = "")
      show <- show[order(show$rhat, decreasing = TRUE), ][1:10, ]
    }
    cat(sprintf("    %-34s %7s %9s %9s\n", "parameter", "rhat", "ess_bulk", "ess_tail"))
    for (i in seq_len(nrow(show))) {
      r <- show[i, ]
      mark <- if (isTRUE(r$failed)) paste0("<-- ", why_flagged(r$rhat, r$ess_bulk, r$ess_tail, ess_min)) else ""
      cat(fmt_row(r$variable, r$rhat, r$ess_bulk, r$ess_tail, ess_min, mark), "\n")
    }
  }

  # Verdict ----------------------------------------------------------------
  rep_rows <- s[s$variable %in% m$reported, ]
  missing  <- setdiff(m$reported, s$variable)
  cat("\n  ", strrep("-", 70), "\n", sep = "")
  if (length(missing) > 0)
    cat("  NOTE: expected parameter(s) not found: ",
        paste(missing, collapse = ", "),
        "\n        (check the `reported` names at the top of this script)\n", sep = "")
  if (nrow(rep_rows) == 0) {
    cat("  VERDICT: could not locate the reported coefficients — inspect the table above.\n")
  } else if (any(rep_rows$failed, na.rm = TRUE)) {
    bad <- rep_rows[rep_rows$failed, ]
    cat("  VERDICT: ", nrow(bad), " of ", nrow(rep_rows),
        " reported coefficients fail:\n", sep = "")
    for (i in seq_len(nrow(bad)))
      cat("           ", bad$variable[i], " (",
          why_flagged(bad$rhat[i], bad$ess_bulk[i], bad$ess_tail[i], ess_min), ")\n", sep = "")

    # Which constraint is binding decides whether more iterations can help.
    # ESS grows with the number of draws; R-hat is a between- over within-chain
    # variance ratio and does not, so quoting an iteration multiplier when only
    # R-hat fails is meaningless (and can come out below 1).
    ess_bound  <- bad$ess_bulk < ess_min | bad$ess_tail < ess_min
    rhat_bound <- bad$rhat > RHAT_MAX
    if (any(ess_bound, na.rm = TRUE)) {
      worst <- min(c(bad$ess_bulk[ess_bound], bad$ess_tail[ess_bound]), na.rm = TRUE)
      cat(sprintf("           MORE ITERATIONS: to reach ESS %d at the current rate, roughly x%.1f.\n",
                  ess_min, ess_min / worst))
    }
    if (any(rhat_bound, na.rm = TRUE) && !any(ess_bound, na.rm = TRUE)) {
      cat("           R-HAT ONLY, ESS IS ADEQUATE. More iterations will not fix this:\n")
      cat("           the chains are settling in different places, not mixing slowly.\n")
      cat("           Per-chain posterior means for the failing coefficients:\n")
      for (v in bad$variable[rhat_bound]) {
        x  <- drw[[v]]
        mu <- tapply(x, drw$.chain, mean)
        sw <- mean(tapply(x, drw$.chain, sd))          # mean within-chain SD
        cat(sprintf("             %-26s %s\n", v,
                    paste(sprintf("%9.4f", mu), collapse = "")))
        cat(sprintf("             %-26s spread/within-chain SD = %.2f\n", "",
                    (max(mu) - min(mu)) / sw))
      }
      cat("           A spread ratio well under ~0.3 means the disagreement is small\n")
      cat("           next to the posterior width: reportable with the diagnostic\n")
      cat("           declared. Larger than that, reparameterise.\n")
    }
  } else {
    cat("  VERDICT: reported coefficients are CLEAN (R-hat and ESS both within",
        "threshold).\n")
    cat("           The model-level flag comes from the nuisance structure only.\n")
    cat("           These estimates can be reported with the diagnostic declared.\n")
  }

  rm(fit, drw, s); invisible(gc(verbose = FALSE))
}

# Run ----------------------------------------------------------------------

cat("\nPer-parameter convergence check — cached Figure 2 fits, no refitting\n")
cat("Thresholds: R-hat <=", RHAT_MAX, "and ESS >=", ESS_MIN, "per chain\n")
for (m in MODELS) check_one(m)

cat("\n", strrep("=", 74), "\n", sep = "")
cat("Reading this: a model whose b_* coefficients pass while sd_*/cor_*\n")
cat("fail is reportable as it stands — those are variance components, not\n")
cat("the estimates in the text.\n\n")
cat("A failing b_* splits two ways. Failing on ESS means the chains mix\n")
cat("slowly and more iterations fix it. Failing on R-hat alone, with ESS\n")
cat("already adequate, means the chains disagree; more iterations will not\n")
cat("fix that and can make it look worse, because longer chains resolve the\n")
cat("disagreement more sharply. The per-chain means printed above say how\n")
cat("big the disagreement is relative to the posterior width.\n\n")
cat("tail ESS is the one that governs the 95% CrI bounds, so it is the\n")
cat("number that matters for an interval sitting close to zero.\n")
