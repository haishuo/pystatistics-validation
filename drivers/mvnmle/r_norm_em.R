#!/usr/bin/env Rscript
# Fit + time R's norm::em.norm (EM for the incomplete-data MVN MLE) and emit JSON.
#
# One job: load a CSV matrix (NA = missing) once, run `warmup` discarded fits
# then `reps` timed fits of prelim.norm + em.norm at the given convergence
# criterion, and write the estimates, the observed-data log-likelihood at them
# (norm::loglik.norm), the EM iteration count and the elapsed-time summary.
# prelim.norm (sorting rows by pattern) is inside the timed region: it is part
# of every norm fit, as pattern grouping is part of every pystatistics fit.
#
# Usage: Rscript r_norm_em.R <csv_in> <json_out> <warmup> <reps> <criterion> <maxits>

suppressWarnings(suppressMessages({
  library(norm)
  library(jsonlite)
}))

args <- commandArgs(trailingOnly = TRUE)
if (length(args) != 6) {
  stop("usage: r_norm_em.R <csv_in> <json_out> <warmup> <reps> <criterion> <maxits>")
}
csv_in    <- args[[1]]
json_out  <- args[[2]]
warmup    <- as.integer(args[[3]])
reps      <- as.integer(args[[4]])
criterion <- as.numeric(args[[5]])
maxits    <- as.integer(args[[6]])

data <- as.matrix(read.csv(csv_in, header = FALSE, na.strings = "NA"))
storage.mode(data) <- "double"

fit <- function() {
  s <- prelim.norm(data)
  # showits=TRUE prints "Iterations of EM:" then "1...2...k..."; count them.
  log <- capture.output(theta <- em.norm(s, showits = TRUE,
                                         criterion = criterion, maxits = maxits))
  its <- regmatches(paste(log, collapse = ""), gregexpr("[0-9]+\\.\\.\\.",
                    paste(log, collapse = "")))[[1]]
  list(s = s, theta = theta, iterations = length(its))
}

if (warmup > 0) for (i in seq_len(warmup)) invisible(fit())

times <- numeric(reps)
res <- NULL
for (i in seq_len(reps)) {
  times[i] <- system.time(res <- fit())[["elapsed"]]
}

par <- getparam.norm(res$s, res$theta, corr = FALSE)
ts <- sort(times)
med <- if (reps %% 2 == 1) ts[(reps + 1) %/% 2] else mean(ts[c(reps %/% 2, reps %/% 2 + 1)])

out <- list(
  wall_median_s = med,
  wall_min_s    = ts[1],
  wall_max_s    = ts[reps],
  wall_times_s  = as.numeric(times),
  muhat         = as.numeric(par$mu),
  sigmahat      = as.numeric(t(par$sigma)),       # row-major flatten
  loglik        = as.numeric(loglik.norm(res$s, res$theta)),
  iterations    = as.integer(res$iterations),
  converged     = res$iterations < maxits,
  criterion     = criterion,
  maxits        = maxits,
  norm_version  = as.character(packageVersion("norm")),
  r_version     = R.version.string,
  n             = nrow(data),
  p             = ncol(data)
)
write_json(out, json_out, auto_unbox = TRUE, digits = 12, na = "null")
