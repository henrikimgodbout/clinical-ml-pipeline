# Builds the model's design matrices with the original R preprocessing code
# (no LightGBM needed) so tests/test_parity.py can compare them with Python.
# Usage: Rscript tests/r_design_matrices.R <patients.csv> <output_prefix>
args <- commandArgs(trailingOnly = TRUE)
exprs <- parse("R/get_sepsis_score.R")
for (e in exprs) {  # define the helper functions without loading lightgbm
  if (is.call(e) && identical(e[[1]], as.name("<-")) && grepl("^\\.t7_", deparse(e[[2]]))) eval(e)
}
m <- readRDS("model/Team7_S3_model.rds")
d <- read.csv(args[1], stringsAsFactors = FALSE, na.strings = "")
for (i in seq_along(m$fm)) {
  x <- .t7_design(d, m$fm[[i]], m)
  write.csv(x, sprintf("%s_%d.csv", args[2], i), row.names = FALSE)
}
