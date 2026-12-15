###########################################################################
# MetaCardio — Analysis pipeline
#
# Runs the analysis scripts in Scripts/ in paper order and collects every
# value needed for reporting. Each script can also be run on its own.
#
# Data:     preprocessed CSVs in Data/ (from the Python preprocessing)
# Requires: working directory = the Analysis/ project root
# Output:   Figures/*.png
#           Results/MetaCardio_pipeline_log.txt  (full console output)
#           Results/MetaCardio_reporting.txt     (reporting blocks only)
#
# Permutation tests and model fits are cached in Data/*.RData; with the
# caches present the whole pipeline runs in a few minutes.
###########################################################################

# Options -----------------------------------------------------------------
# Set a step to FALSE to skip it. Each step reads its inputs from disk, so
# any subset of steps can run on its own.
# The list is in DEPENDENCY order, not name order: a step that another step
# reads from disk comes first (04a before 04, and 08 before 06, which needs
# the window SDs 08 writes).
run_steps <- c(
  "01_behaviour"               = TRUE,   # Figure 2 (brms models)
  "02_hr_timeseries"           = TRUE,   # Figure 3
  "03_coupling_permutation"    = TRUE,   # Figure 4 + supp. within-stimulus figure
  "04a_mratio"                 = TRUE,   # M-ratio fits (HMeta-d) for Figure 5
  "04_individual_differences"  = TRUE,   # Figure 5
  "05_supplementary"           = TRUE,   # Supplementary figure (emotion x HR) and table
  "05b_supp_volatility_cuevalidity" = TRUE, # Supp. figure: rating-locked HR by volatility / cue validity
  "08_effectsizes"             = TRUE,   # Effect sizes and CIs for every test
  "06_sensitivity_power"       = TRUE,   # Sensitivity analysis (sample-size justification)
  "07_reliability"             = TRUE,   # Split-half reliability of the ID measures
  "09_ceiling_check"           = TRUE,   # Confidence-ceiling check on HR x precision
  "10_hrv_companion"           = TRUE    # RMSSD vs mean HR; M-ratio regression with HR
)

save_log          <- TRUE   # write full console output to Results/
print_report_last <- TRUE   # repeat all reporting blocks at the end
install_missing   <- FALSE  # TRUE = install missing packages; FALSE = stop and list them

###########################################################################

if (!file.exists("MetaCardio_pipeline.R")) {
  stop("Run this from the Analysis/ project root so that file paths resolve.")
}

# Packages ----------------------------------------------------------------
required_pkgs <- c("dplyr", "tidyr", "tibble", "stringr", "purrr", "ggplot2",
                   "patchwork", "gghalves", "ez", "lme4", "lmerTest",
                   "progressr", "BayesFactor", "rjags", "coda", "metaSDT",
                   "brms", "cmdstanr", "ordbetareg")
missing_pkgs <- required_pkgs[!vapply(required_pkgs, requireNamespace,
                                      logical(1), quietly = TRUE)]
if (length(missing_pkgs) > 0 && !install_missing) {
  stop("Missing packages: ", paste(missing_pkgs, collapse = ", "),
       "\nInstall them, or set install_missing <- TRUE at the top of this file.")
}
if (length(missing_pkgs) > 0) {
  message("Installing missing packages: ", paste(missing_pkgs, collapse = ", "))
  # gghalves has been archived on CRAN; install its last release from the archive
  if ("gghalves" %in% missing_pkgs) {
    install.packages("https://cran.r-project.org/src/contrib/Archive/gghalves/gghalves_0.1.4.tar.gz",
                     repos = NULL, type = "source")
  }
  # metaSDT is not on CRAN; rjags also needs the JAGS program installed
  # (https://mcmc-jags.sourceforge.io)
  if ("metaSDT" %in% missing_pkgs) {
    if (!requireNamespace("remotes", quietly = TRUE)) install.packages("remotes")
    remotes::install_github("craddm/metaSDT")
  }
  # cmdstanr is not on CRAN; it also needs CmdStan (cmdstanr::install_cmdstan())
  if ("cmdstanr" %in% missing_pkgs) {
    install.packages("cmdstanr",
                     repos = c("https://stan-dev.r-universe.dev", getOption("repos")))
  }
  other <- setdiff(missing_pkgs, c("gghalves", "metaSDT", "cmdstanr"))
  if (length(other) > 0) install.packages(other)
}

# Non-interactive runs (Rscript): send plots to a throwaway PNG device, since
# the default PDF device cannot render the figure font.
if (!interactive()) grDevices::png(tempfile(fileext = ".png"))

# Run ---------------------------------------------------------------------
dir.create("Results", showWarnings = FALSE)
log_path    <- file.path("Results", "MetaCardio_pipeline_log.txt")
report_path <- file.path("Results", "MetaCardio_reporting.txt")

steps   <- names(run_steps)[run_steps]
reports <- list()
failed  <- character(0)

if (save_log) cat(sprintf("MetaCardio pipeline — %s\n", format(Sys.time())), file = log_path)

for (step in steps) {
  step_header <- sprintf("\n\n##########  RUNNING: %s  ##########\n\n", step)
  cat(step_header)

  # sink() captures printed output only. Warnings and messages (from lmer,
  # ezANOVA, ggplot, ...) go to the message stream and would be lost from
  # the log, so they are caught here and printed into the same stream.
  step_out <- tempfile(fileext = ".txt")
  sink(step_out, split = TRUE)
  ok <- tryCatch({
    withCallingHandlers(
      source(file.path("Scripts", paste0(step, ".R")),
             local = new.env(parent = globalenv())),
      warning = function(w) {
        cat("Warning:", conditionMessage(w), "\n")
        invokeRestart("muffleWarning")
      },
      message = function(m) {
        cat(conditionMessage(m))
        invokeRestart("muffleMessage")
      })
    TRUE
  }, error = function(e) {
    cat("\n!!", step, "failed:", conditionMessage(e), "\n")
    FALSE
  }, finally = sink())

  if (save_log) {
    cat(step_header, file = log_path, append = TRUE)
    file.append(log_path, step_out)
  }

  # Keep everything from the step's REPORTING header onwards
  out   <- readLines(step_out, warn = FALSE)
  start <- grep("^REPORTING", out)
  if (ok && length(start) > 0) reports[[step]] <- out[(start[1] - 1):length(out)]

  # The steps are independent (each reads its inputs from disk), so a failed
  # step is recorded and the remaining steps still run.
  if (!ok) failed <- c(failed, step)
}

writeLines(unlist(reports, use.names = FALSE), report_path)

if (print_report_last) {
  cat("\n\n##########################################################\n")
  cat("##########  ALL REPORTING VALUES  ##########################\n")
  cat("##########################################################\n")
  cat(unlist(reports, use.names = FALSE), sep = "\n")
}

# The summary goes to the console and to the log, so that the log records
# which steps ran and which failed.
summary_lines <- c(
  sprintf("Pipeline finished %s: %d of %d selected steps ran successfully.",
          format(Sys.time()), length(steps) - length(failed), length(steps)),
  if (length(failed) > 0) paste("Failed steps:", paste(failed, collapse = ", ")),
  "Figures:   Figures/",
  paste("Reporting:", report_path),
  if (save_log) paste("Full log: ", log_path)
)
cat("\n", paste(summary_lines, collapse = "\n"), "\n", sep = "")
if (save_log) cat("\n", paste(summary_lines, collapse = "\n"), "\n",
                  sep = "", file = log_path, append = TRUE)
