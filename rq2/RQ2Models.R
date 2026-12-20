# RQ2Models.R
#
# The RQ2 mixed models (RQ2_methods_and_plots.docx, 1.3). The Python program (rq2\MixedModels.py) calls it with
#     Rscript RQ2Models.R <input.csv> <output.csv> [workers]
# and it can also be run on its own the same way. Needs the R packages lme4 and lmerTest, pbkrtest when a key asks
# for Kenward-Roger, and future and future.apply when workers is above 1:
#     install.packages(c("lme4", "lmerTest", "pbkrtest", "future", "future.apply"))
# workers (default 1): how many R sessions fit the models at the same time. The results are the same, in the same
# order, for any number of workers.
#
# Input: one row per sample, with the columns
#     key      which model the row belongs to (for example 'A|MLU|main'); one model per key
#     second   0 = the pair's first corpus, 1 = its second corpus
#     child    the child (corpus + child name, so the two corpora never share a child)
#     age      age on the pair's z scale, counted from the middle of the shared ages (or from another age, for the
#              level checks)
#     value    the measure on the pair's z scale
#     random   'slope' (the children have several ages: pairs A and C) or 'level' (about one age: pair B)
#     begin    (optional) the start of the shared ages on the same age scale, the same in every row of a key; it
#              gives the term 'level_start' (the band test). Without it, or when it is NA, 'level_start' is NA.
#     end      (optional) the end of the shared ages, in the same way; it gives the term 'level_end'.
#     kenward_roger  (optional) 1 = also give the Kenward-Roger standard error, df and p of every term of this key
#              (the Kenward-Roger check); 0, NA or no column = not.
#
# The model: value ~ age * second + (1 + age | child), REML, lme4. With age counted from the middle of the shared
# ages, the term 'second' is the difference in level at the middle (second corpus minus first) and 'age:second' the
# difference in rate; 'second' + 'age:second' x begin and 'second' + 'age:second' x end are the differences at the
# start and at the end of the shared ages (the band test, RQ2Analysis). p-values and degrees of freedom:
# Satterthwaite (lmerTest).
#
# Kenward-Roger (keys with kenward_roger = 1): the same model and the same estimates; the standard error comes from
# the covariance matrix of the fixed effects as pbkrtest adjusts it for small samples (vcovAdj), and the df from
# pbkrtest's Lb_ddf. These are the numbers of lmerTest's contest1D(ddf = "Kenward-Roger"); the adjusted matrix is
# worked out once per model. If pbkrtest cannot adjust a model, its Kenward-Roger columns are NA and a note says why.
#
# If the model is singular (a spread of the children's levels or rates estimated as zero, or a level-rate link of
# +-1), does not converge, or cannot be fitted at all (lmer stops with an error, for example when there are not more
# samples than random effects), the next simpler form is used, decided in advance:
#     1. random slope            (1 + age | child)   own level and own rate per child
#     2. random slope, no corr   (1 + age || child)  the same, without the link between level and rate
#     3. random level only       (1 | child)         own level per child, one shared rate
# 'level' keys use form 3 only. If the last form is also singular or does not converge, it is kept and the reason
# is added to its name, for example 'random level only (singular)'. If the last form also stops with an error, the
# key gets no numbers (see below).
#
# One model that cannot be fitted never stops the others:
#   - if lme4 drops a term because the data cannot separate it from the others (for example every child of one
#     corpus at the same age, so 'rate' cannot be told apart from 'level'), the model is not the planned one, so
#     all four terms of that key get NA and a note says which term was dropped;
#   - if R stops with an error for one key (for example every form stops with an error), all four terms of that key
#     get NA, the form is 'failed: <the error>', the notes say why the forms before it were dropped, and the key has
#     no residuals.
# In both cases 'age_second', 'level_start' and 'level_end' are NA too, and so are the Kenward-Roger columns.
# The Python side (rq2\Difference.py, why_unusable) then lists these terms in the sheet Not done.
#
# Output:
#     <output.csv>            one row per key and term: 'intercept' (the first corpus at age 0), 'age' (the first
#                             corpus's rate), 'level' (second minus first at age 0), 'rate' (second minus first,
#                             rate), 'age_second' (the second corpus's own rate = age + rate, with its own
#                             standard error and Satterthwaite df from lmerTest's contest1D), and 'level_start' and
#                             'level_end' (second minus first at the start and at the end of the shared ages =
#                             level + rate x begin, level + rate x end, also from contest1D):
#                             estimate, standard error, Satterthwaite df, p, the form used, notes on the forms that
#                             were dropped, the numbers of children and samples, and se_kr, df_kr and p_kr (the
#                             Kenward-Roger standard error, df and p; NA for keys that did not ask for them)
#     <output>_residuals.csv  one row per input row: key, row (its place in the input, from 1), fitted, residual
#     <output>_versions.txt   the R, lme4 and lmerTest versions, and the pbkrtest version when a key asked for
#                             Kenward-Roger

suppressPackageStartupMessages({
  library(lme4)
  library(lmerTest)
})

FORMS <- list(
  "random slope"          = value ~ age * second + (1 + age | child),
  "random slope, no corr" = value ~ age * second + (1 + age || child),
  "random level only"     = value ~ age * second + (1 | child))
TERMS <- c(intercept = "(Intercept)", age = "age", level = "second", rate = "age:second")
NO_NUMBERS <- c(NA_real_, NA_real_, NA_real_, NA_real_)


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


# The weights of one linear combination of the fixed effects, one per fixed effect (0 for the terms not named).
weights_of <- function(m, weights) {
  L <- setNames(rep(0, length(fixef(m))), names(fixef(m)))
  L[names(weights)] <- weights
  L
}


# One linear combination of the fixed effects (weights by term name), with its own SE and Satterthwaite df.
# Returns estimate, SE, df and p; NA if a weight is NA.
contrast <- function(m, weights) {
  if (any(is.na(weights))) return(NO_NUMBERS)
  k <- contest1D(m, weights_of(m, weights), ddf = "Satterthwaite")
  c(k[["Estimate"]], k[["Std. Error"]], k[["df"]], k[["Pr(>|t|)"]])
}


# Kenward-Roger for one model: pbkrtest's adjusted covariance matrix of the fixed effects, worked out once. Returns
# a function of the weights (as in contrast()) that gives estimate, SE, df and p with Kenward-Roger.
kenward_roger <- function(m) {
  v_adjusted <- pbkrtest::vcovAdj(m)                 # keeps the parts that Lb_ddf needs as attributes
  v_plain <- as.matrix(v_adjusted)
  v_model <- vcov(m)
  function(weights) {
    if (any(is.na(weights))) return(NO_NUMBERS)
    L <- weights_of(m, weights)
    estimate <- sum(L * fixef(m))
    se <- sqrt(drop(t(L) %*% v_plain %*% L))
    df <- pbkrtest::Lb_ddf(L = L, V0 = v_model, Vadj = v_adjusted)
    c(estimate, se, df, 2 * pt(abs(estimate / se), df, lower.tail = FALSE))
  }
}


# Whether a key asks for Kenward-Roger (its kenward_roger column is 1).
wants_kenward_roger <- function(d) {
  "kenward_roger" %in% names(d) && isTRUE(as.numeric(d$kenward_roger[1]) == 1)
}


# Fit the model of one key with the fallback. Returns its rows (one per term) and its residuals.
fit_key <- function(d) {
  names_to_try <- if (d$random[1] == "slope") names(FORMS) else "random level only"
  used <- NA
  notes <- character(0)
  for (name in names_to_try) {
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
  co <- summary(f$m, ddf = "Satterthwaite")$coefficients
  i <- match(TERMS, rownames(co))                  # NA for a term that lme4 dropped
  if (any(is.na(i))) {
    # without that term the model is not the planned one (the other terms change meaning), so all four get NA
    notes <- c(notes, paste0("lme4 dropped ", paste(names(TERMS)[is.na(i)], collapse = ", "),
                             ": the data cannot separate it from the other terms, so no term is reported"))
    i <- rep(NA_integer_, length(TERMS))
  }
  # three combinations of the terms, each with its own SE and df (NA if a term is missing): the second corpus's own
  # rate (age + age:second) and the gaps at the start and at the end of the shared ages (second + age:second x
  # begin, second + age:second x end)
  extra <- rbind(NO_NUMBERS, NO_NUMBERS, NO_NUMBERS)
  # Kenward-Roger SE, df and p of the four terms and the three combinations, in the order of the output
  kr <- matrix(NA_real_, nrow = length(TERMS) + 3, ncol = 3)
  if (!any(is.na(i))) {
    begin <- if ("begin" %in% names(d)) suppressWarnings(as.numeric(d$begin[1])) else NA_real_
    end <- if ("end" %in% names(d)) suppressWarnings(as.numeric(d$end[1])) else NA_real_
    combinations <- list(setNames(c(1, 1), c(TERMS[["age"]], TERMS[["rate"]])),
                         setNames(c(1, begin), c(TERMS[["level"]], TERMS[["rate"]])),
                         setNames(c(1, end), c(TERMS[["level"]], TERMS[["rate"]])))
    extra <- do.call(rbind, lapply(combinations, function(w) contrast(f$m, w)))
    if (wants_kenward_roger(d)) {
      one_term <- lapply(unname(TERMS), function(t) setNames(1, t))
      kr <- tryCatch({
        k <- kenward_roger(f$m)
        do.call(rbind, lapply(c(one_term, combinations), k))[, 2:4, drop = FALSE]
      }, error = function(e) {
        notes <<- c(notes, paste0("Kenward-Roger not worked out: ", gsub("[\r\n]+", " ", conditionMessage(e))))
        kr
      })
    }
  }
  terms <- data.frame(key = d$key[1], term = c(names(TERMS), "age_second", "level_start", "level_end"),
                      estimate = c(co[i, "Estimate"], extra[, 1]), se = c(co[i, "Std. Error"], extra[, 2]),
                      df = c(co[i, "df"], extra[, 3]), p = c(co[i, "Pr(>|t|)"], extra[, 4]), form = used,
                      notes = paste(notes, collapse = " | "), children = length(unique(d$child)), samples = nrow(d),
                      se_kr = kr[, 1], df_kr = kr[, 2], p_kr = kr[, 3], row.names = NULL)
  residuals <- data.frame(key = d$key, row = d$row, fitted = fitted(f$m), residual = residuals(f$m))
  list(terms = terms, residuals = residuals)
}


# The rows of a key that R could not fit at all: NA for every term, the error as the form, no residuals. notes: why
# the forms before the last one were dropped (none if the error came before any form was tried).
failed_key <- function(d, why, notes = character(0)) {
  terms <- data.frame(key = d$key[1], term = c(names(TERMS), "age_second", "level_start", "level_end"),
                      estimate = NA_real_,
                      se = NA_real_, df = NA_real_, p = NA_real_, form = paste0("failed: ", gsub("[\r\n]+", " ", why)),
                      notes = paste(notes, collapse = " | "), children = length(unique(d$child)), samples = nrow(d), se_kr = NA_real_,
                      df_kr = NA_real_, p_kr = NA_real_, row.names = NULL)
  residuals <- data.frame(key = character(0), row = integer(0), fitted = numeric(0), residual = numeric(0))
  list(terms = terms, residuals = residuals)
}


# fit_key, but an error in one key gives that key's failed rows instead of stopping every model.
fit_key_safely <- function(d) {
  tryCatch(fit_key(d), error = function(e) failed_key(d, conditionMessage(e)))
}


args <- commandArgs(trailingOnly = TRUE)
if (!(length(args) %in% c(2, 3))) stop("Usage: Rscript RQ2Models.R <input.csv> <output.csv> [workers]")
workers <- if (length(args) == 3) as.integer(args[3]) else 1L
data <- read.csv(args[1], stringsAsFactors = FALSE, colClasses = c(key = "character", child = "character"))
data$row <- seq_len(nrow(data))
keys <- split(data, factor(data$key, levels = unique(data$key)))
with_kenward_roger <- any(vapply(keys, wants_kenward_roger, logical(1)))
if (with_kenward_roger && !requireNamespace("pbkrtest", quietly = TRUE))
  stop("The Kenward-Roger check needs the R package pbkrtest: in R, install.packages(\"pbkrtest\")")
packages <- c("lme4", "lmerTest", if (with_kenward_roger) "pbkrtest")
if (workers > 1) {
  suppressPackageStartupMessages(library(future.apply))
  future::plan(future::multisession, workers = workers)
  fits <- future_lapply(keys, fit_key_safely, future.packages = packages)
  future::plan(future::sequential)
} else {
  fits <- lapply(keys, fit_key_safely)
}
write.csv(do.call(rbind, lapply(fits, `[[`, "terms")), args[2], row.names = FALSE)
write.csv(do.call(rbind, lapply(fits, `[[`, "residuals")), sub("\\.csv$", "_residuals.csv", args[2]),
          row.names = FALSE)
versions <- c(R.version.string, vapply(packages, function(p) paste(p, as.character(packageVersion(p))), ""))
writeLines(unname(versions), sub("\\.csv$", "_versions.txt", args[2]))
