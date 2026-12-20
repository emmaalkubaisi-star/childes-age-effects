# RQ1MixedModels.R
#
# The mixed-model check of RQ1 (RQ1_methods_and_plots.docx, 1.3, "Mixed model as a check"). It is a check, not one
# of the RQ1 tests. The Python program (rq1\RQ1MixedModel.py, run by main-rq1.py) calls it with
#     Rscript RQ1MixedModels.R <input.csv> <output.csv>
# and it can also be run on its own the same way. Needs the R packages lme4 and lmerTest; pbkrtest is used for the
# Kenward-Roger p if it is installed:
#     install.packages(c("lme4", "lmerTest", "pbkrtest"))
#
# Input: one row per sample, with the columns
#     key      which test the row belongs to (for example 'Wells|NDW'); one model per key
#     child    the child
#     age      age in months
#     value    the measure
# Python sends the same samples and children as rmcorr: every used sample with a value, from the children with at
# least 2 of them.
#
# The model: value ~ age_c + (1 + age_c | child), age_c = age minus the mean age of the key's samples, REML, lme4.
# The age slope gets its p-value with Satterthwaite degrees of freedom (lmerTest), and with Kenward-Roger as well if
# pbkrtest is installed; its 95% CI is the Wald interval.
#
# If the model is singular (the spread of the children's slopes estimated as zero, or a correlation of +-1), does
# not converge, or cannot be fitted at all (lmer stops with an error, for example when there are not more samples
# than random effects), the next simpler model is used:
#     1. random slope            (1 + age_c | child)   own level and own rate per child
#     2. random slope, no corr   (1 + age_c || child)  the same, without the link between level and rate
#     3. random level only       (1 | child)           own level per child, one shared rate
# If the last form is also singular or does not converge, it is kept and the reason is added to its name. If R
# stops with an error for one key (for example every form stops with an error), that key gets NA and the form
# 'failed: <the error>', the notes say why the forms before it were dropped, and the other keys still run.
#
# Output:
#     <output.csv>            one row per key: slope (per month), se, ci_low, ci_high, df, p (Satterthwaite),
#                             p_kenward_roger (NA without pbkrtest), form, notes (the forms dropped and why),
#                             children, samples
#     <output>_versions.txt   the R, lme4, lmerTest and pbkrtest versions

suppressPackageStartupMessages({
  library(lme4)
  library(lmerTest)
})
HAVE_KR <- requireNamespace("pbkrtest", quietly = TRUE)

FORMS <- list(
  "random slope"          = value ~ age_c + (1 + age_c | child),
  "random slope, no corr" = value ~ age_c + (1 + age_c || child),
  "random level only"     = value ~ age_c + (1 | child))


# Fit one form. Returns the model, whether it is usable (converged and not singular), and why not. If lmer stops
# with an error, the model is NULL and why is 'error: <the error>'.
fit_one <- function(d, form) {
  warns <- character(0)
  m <- tryCatch(withCallingHandlers(
    suppressMessages(lmer(form, data = d, REML = TRUE,
                          control = lmerControl(optimizer = "bobyqa", optCtrl = list(maxfun = 2e5)))),
    warning = function(w) {
      warns <<- c(warns, conditionMessage(w))
      invokeRestart("muffleWarning")
    }), error = function(e) e)
  if (inherits(m, "error"))
    return(list(m = NULL, ok = FALSE, why = paste0("error: ", gsub("[\r\n]+", " ", conditionMessage(m)))))
  converged <- length(m@optinfo$conv$lme4$messages) == 0 && length(warns) == 0
  singular <- isSingular(m)
  why <- if (singular) "singular" else if (!converged) "did not converge" else ""
  list(m = m, ok = converged && !singular, why = why)
}


# Fit the model of one key with the fallback. Returns its one row.
fit_key <- function(d) {
  d$age_c <- d$age - mean(d$age)
  used <- NA
  notes <- character(0)
  for (name in names(FORMS)) {
    f <- fit_one(d, FORMS[[name]])
    if (f$ok) {
      used <- name
      break
    }
    notes <- c(notes, paste0(name, ": ", f$why))
  }
  if (is.null(f$m))                                 # the last form stopped with an error too: no model at all
    return(failed_key(d, sub("^error: ", "", f$why), notes[-length(notes)]))
  if (is.na(used)) used <- paste0(name, " (", f$why, ")")
  co <- summary(f$m, ddf = "Satterthwaite")$coefficients["age_c", ]
  p_kr <- NA_real_
  if (HAVE_KR) {
    p_kr <- tryCatch(summary(f$m, ddf = "Kenward-Roger")$coefficients["age_c", "Pr(>|t|)"],
                     error = function(e) NA_real_)
  }
  ci <- tryCatch(confint(f$m, parm = "age_c", method = "Wald"), error = function(e) c(NA_real_, NA_real_))
  data.frame(key = d$key[1], slope = unname(co["Estimate"]), se = unname(co["Std. Error"]), ci_low = ci[1],
             ci_high = ci[2], df = unname(co["df"]), p = unname(co["Pr(>|t|)"]), p_kenward_roger = p_kr,
             form = used, notes = paste(notes, collapse = " | "), children = length(unique(d$child)),
             samples = nrow(d), row.names = NULL)
}


# The row of a key that R could not fit at all: NA, with the error as the form. notes: why the forms before the last
# one were dropped (none if the error came before any form was tried).
failed_key <- function(d, why, notes = character(0)) {
  data.frame(key = d$key[1], slope = NA_real_, se = NA_real_, ci_low = NA_real_, ci_high = NA_real_, df = NA_real_,
             p = NA_real_, p_kenward_roger = NA_real_, form = paste0("failed: ", gsub("[\r\n]+", " ", why)),
             notes = paste(notes, collapse = " | "), children = length(unique(d$child)), samples = nrow(d), row.names = NULL)
}


args <- commandArgs(trailingOnly = TRUE)
if (length(args) != 2) stop("Usage: Rscript RQ1MixedModels.R <input.csv> <output.csv>")
data <- read.csv(args[1], stringsAsFactors = FALSE, colClasses = c(key = "character", child = "character"))
rows <- lapply(split(data, factor(data$key, levels = unique(data$key))),
               function(d) tryCatch(fit_key(d), error = function(e) failed_key(d, conditionMessage(e))))
write.csv(do.call(rbind, rows), args[2], row.names = FALSE)
writeLines(c(R.version.string,
             paste("lme4", as.character(packageVersion("lme4"))),
             paste("lmerTest", as.character(packageVersion("lmerTest"))),
             if (HAVE_KR) paste("pbkrtest", as.character(packageVersion("pbkrtest"))) else "pbkrtest not installed"),
           sub("\\.csv$", "_versions.txt", args[2]))
