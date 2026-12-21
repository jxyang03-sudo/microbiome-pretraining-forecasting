# Export cMD resources to plain files for the Python pipeline (read-only on inputs; writes only new files).
# Usage: Rscript export_tables.R <lib_dir> <raw_dir> <manifest.tsv> <out_dir>
#   <out_dir>/metadata.tsv            selected sampleMetadata columns (all studies)
#   <out_dir>/species/<study>.tsv.gz  species-level rows (|s__ without |t__) x samples, MetaPhlAn percentages
args <- commandArgs(trailingOnly = TRUE)
.libPaths(c(args[1], .Library))
raw <- args[2]; man <- read.delim(args[3], stringsAsFactors = FALSE); out <- args[4]
dir.create(file.path(out, "species"), recursive = TRUE, showWarnings = FALSE)
e <- new.env(); load(file.path(raw, "sampleMetadata.rda"), envir = e); m <- as.data.frame(get(ls(e)[1], envir = e))
cols <- c("study_name", "sample_id", "subject_id", "body_site", "age_category", "days_from_first_collection", "visit_number",
          "study_condition", "disease")
if (file.exists(file.path(out, "metadata.tsv"))) stop("metadata.tsv exists; refusing to overwrite")
write.table(m[, cols], file.path(out, "metadata.tsv"), sep = "\t", quote = FALSE, row.names = FALSE, na = "")
for (i in seq_len(nrow(man))) {
  s <- man$study[i]; f <- file.path(raw, "relab", paste0(s, ".rda")); o <- file.path(out, "species", paste0(s, ".tsv.gz"))
  if (file.exists(o)) stop(paste("exists:", o))
  e <- new.env(); load(f, envir = e); x <- get(ls(e)[1], envir = e)
  if (methods::is(x, "SummarizedExperiment")) { suppressPackageStartupMessages(library(SummarizedExperiment)); x <- assay(x) }
  x <- as.matrix(x)
  keep <- grepl("\\|s__", rownames(x)) & !grepl("\\|t__", rownames(x))
  y <- x[keep, , drop = FALSE]
  con <- gzfile(o, "w"); write.table(cbind(species = rownames(y), as.data.frame(y, check.names = FALSE)), con, sep = "\t", quote = FALSE, row.names = FALSE); close(con)
  cat(s, nrow(y), ncol(y), "\n")
}
cat("exported", nrow(man), "studies\n")
