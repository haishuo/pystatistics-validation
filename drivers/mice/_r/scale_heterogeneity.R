#!/usr/bin/env Rscript
# R arm of generate_scale_heterogeneity.py.
#
# Usage: Rscript scale_heterogeneity.R <dir> <m> <maxit> <base_seed> <out.json>
# <dir> holds miss_NNNN.csv / full_NNNN.csv (columns x1,x2,x3,b,nom,ord; codes
# 0-based). For each replication: impute with mice defaults (logreg / polyreg /
# polr), pool glm(b ~ x1 + x2 + x3, binomial) with Rubin's rules, score the
# nom / ord imputations against the held-out truth, and count logged events
# (mice drops near-constant or collinear predictors and logs it).

suppressPackageStartupMessages({
  library(mice)
  library(jsonlite)
})

args <- commandArgs(trailingOnly = TRUE)
dir <- args[1]
M <- as.integer(args[2])
MAXIT <- as.integer(args[3])
BASE_SEED <- as.integer(args[4])
out_path <- args[5]

files <- sort(Sys.glob(file.path(dir, "miss_*.csv")))
rows <- vector("list", length(files))
for (k in seq_along(files)) {
  f <- files[k]
  rep <- as.integer(sub(".*_(\\d+)\\.csv$", "\\1", f))
  miss <- read.csv(f)
  full <- read.csv(sub("miss_", "full_", f))
  df <- miss
  df$b <- factor(df$b, levels = c(0, 1))
  df$nom <- factor(df$nom, levels = 0:2)
  df$ord <- factor(df$ord, levels = 0:3, ordered = TRUE)
  imp <- mice(df, m = M, maxit = MAXIT, seed = BASE_SEED + rep, printFlag = FALSE)
  s <- summary(pool(with(imp, glm(b ~ x1 + x2 + x3, family = binomial))),
               conf.int = TRUE)
  acc <- function(col) {
    mean(sapply(seq_len(M), function(i) {
      cc <- complete(imp, i)
      idx <- is.na(miss[[col]])
      mean(as.numeric(as.character(cc[[col]][idx])) == full[[col]][idx])
    }))
  }
  rows[[k]] <- list(
    rep = rep, est = s$estimate, lo = s[["2.5 %"]], hi = s[["97.5 %"]],
    acc_nom = acc("nom"), acc_ord = acc("ord"),
    events = if (is.null(imp$loggedEvents)) 0L else nrow(imp$loggedEvents),
    mice_version = as.character(packageVersion("mice")),
    r_version = R.version.string
  )
}
write_json(rows, out_path, digits = NA, auto_unbox = TRUE)
