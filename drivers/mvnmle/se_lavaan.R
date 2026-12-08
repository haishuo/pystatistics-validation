#!/usr/bin/env Rscript
# lavaan reference for mvnmle standard errors (saturated MVN, FIML).
#
# One job: fit the saturated model (all means, variances, covariances free) to
# each dataset in the input JSON with lavaan and write estimates and standard
# errors in pystatistics' parameter order. Data arrive from the Python driver,
# so both engines fit byte-identical matrices; this script draws no random
# numbers.
#
# Options: missing = "ml", estimator = "ML", information = "observed",
# observed.information = <per call>, fixed.x = FALSE. "h1" is the analytic
# observed information of the unrestricted model -- the quantity
# MVNSolution.vcov inverts, and the reference. "hessian" (numerical
# differentiation of the gradient) is requested only by the autodiff check, to
# document how far it drifts on ill-conditioned fits.
#
# Parameter order: means, then vech(Sigma) row by row through the lower
# triangle (np.tril_indices order), labelled mean[a], var[a], cov[a,b].
#
# Usage: Rscript se_lavaan.R IN.json OUT.json
#   IN.json:  {"observed_information": "h1" | "hessian",
#              "datasets": {name: {"names": [...], "data": [[...] | null]}}}
#   OUT.json: {name: {parameter_names, estimates, standard_errors,
#                     correlation, correlation_standard_errors, converged},
#              "meta": {...}}

suppressMessages({
  library(lavaan)
  library(jsonlite)
})

args <- commandArgs(trailingOnly = TRUE)
if (length(args) != 2) stop("usage: Rscript se_lavaan.R IN.json OUT.json")
inp <- fromJSON(args[1], simplifyVector = TRUE)
obs_info <- inp$observed_information
if (!(obs_info %in% c("h1", "hessian"))) stop("observed_information must be h1 or hessian")

fit_one <- function(d) {
  v <- colnames(d)
  if (!identical(v, make.names(v))) stop("column names must be syntactic: ", paste(v, collapse = ","))
  p <- length(v)
  pr <- combn(v, 2)
  model <- paste(c(paste(v, "~~", v),
                   paste(pr[1, ], "~~", pr[2, ]),
                   paste(v, "~ 1")), collapse = "\n")
  fit <- lavaan(model, data = d, missing = "ml", estimator = "ML",
                information = "observed", observed.information = obs_info,
                se = "standard", fixed.x = FALSE)
  if (!lavInspect(fit, "converged")) stop("lavaan did not converge")
  pe <- parameterEstimates(fit)
  ss <- standardizedSolution(fit)
  pick <- function(tab, a, b, op, col) {
    m <- tab$op == op & ((tab$lhs == a & tab$rhs == b) | (tab$lhs == b & tab$rhs == a))
    if (sum(m) != 1) stop("ambiguous or missing parameter ", a, op, b)
    tab[[col]][m]
  }
  labels <- paste0("mean[", v, "]")
  est <- sapply(v, function(a) pe$est[pe$lhs == a & pe$op == "~1"])
  se <- sapply(v, function(a) pe$se[pe$lhs == a & pe$op == "~1"])
  corr <- corr_se <- matrix(0, p, p)
  diag(corr) <- 1
  for (i in seq_len(p)) for (j in seq_len(i)) {
    a <- v[i]; b <- v[j]
    labels <- c(labels, if (i == j) paste0("var[", a, "]") else paste0("cov[", a, ",", b, "]"))
    est <- c(est, pick(pe, a, b, "~~", "est"))
    se <- c(se, pick(pe, a, b, "~~", "se"))
    if (i != j) {
      corr[i, j] <- corr[j, i] <- pick(ss, a, b, "~~", "est.std")
      corr_se[i, j] <- corr_se[j, i] <- pick(ss, a, b, "~~", "se")
    }
  }
  list(parameter_names = labels, estimates = unname(est),
       standard_errors = unname(se), correlation = corr,
       correlation_standard_errors = corr_se,
       converged = TRUE, loglik = as.numeric(logLik(fit)),
       iterations = lavInspect(fit, "iterations"))
}

out <- list()
for (nm in names(inp$datasets)) {
  ds <- inp$datasets[[nm]]
  m <- ds$data  # jsonlite simplifies equal-length rows to a matrix, null -> NA
  if (!is.matrix(m) || ncol(m) != length(ds$names)) stop(nm, ": data is not an n x p matrix")
  storage.mode(m) <- "double"
  d <- as.data.frame(m)
  colnames(d) <- ds$names
  t0 <- proc.time()[["elapsed"]]
  res <- fit_one(d)
  res$wall_s <- proc.time()[["elapsed"]] - t0
  out[[nm]] <- res
}
out$meta <- list(
  generator = "drivers/mvnmle/se_lavaan.R",
  r_version = R.version.string,
  lavaan_version = as.character(packageVersion("lavaan")),
  options = paste0("missing='ml', estimator='ML', information='observed', ",
                   "observed.information='", obs_info, "', fixed.x=FALSE")
)
write_json(out, args[2], digits = NA, auto_unbox = TRUE, pretty = TRUE, matrix = "rowmajor")
