#!/usr/bin/env Rscript
# Công đoạn 0–5 của Chức năng 4 (QĐ344): RMA của affy trên tệp CEL mới cùng tập tham chiếu, xuất kết quả trung gian của mảng mới.
#
#   Rscript rma_stages.R --new <tệp.CEL[.gz]> --ref-list <ref.txt> --out <thư mục> [--detail <probesets.txt>]
#
# Các bước gọi đúng hàm mà affy::rma dùng (pm → rma.background.correct → normalize.quantiles → log2 → median polish theo
# probeNames, phần median polish do chính affy::rma làm trên PM đã chuẩn hoá) và kiểm cột của mảng mới trùng exprs(affy::rma(...)) trên cùng lô (≤ 1e−6); không khớp thì thoát mã 3.
# μ, σ, α (preprocessCore không trả ra R) tính lại theo rma_background4.c (KDE Epanechnikov, nrd0, 16.384 điểm) và kiểm
# bằng PM hiệu chỉnh của thư viện (bg_check_max_rel). Thêm: dịch chuyển c = μ + ασ² và σ khớp trực tiếp từ đầu ra của
# thư viện (shift_fit, sigma_fit), dùng khi KDE tính lại không trùng.
# Mã thoát: 0 đạt; 2 tham số sai; 3 không phải HG-U133 Plus 2.0 hoặc RMA từng bước khác affy::rma.

suppressPackageStartupMessages({
  library(affy)
  library(preprocessCore)
  library(jsonlite)
})

TOL_RMA <- 1e-6
NPTS <- 16384L

args <- commandArgs(trailingOnly = TRUE)
opt <- list(detail = NA_character_)
i <- 1
while (i <= length(args)) {
  key <- sub("^--", "", args[i]); opt[[gsub("-", "_", key)]] <- args[i + 1]; i <- i + 2
}
if (is.null(opt$new) || is.null(opt$ref_list) || is.null(opt$out)) {
  message("cần --new, --ref-list, --out"); quit(status = 2)
}
dir.create(opt$out, recursive = TRUE, showWarnings = FALSE)
refs <- readLines(opt$ref_list, warn = FALSE)
refs <- refs[nzchar(trimws(refs))]
files <- c(refs, opt$new)
j <- length(files)
sample <- sub("^(GSM[0-9]+).*$", "\\1", basename(opt$new))
if (identical(sample, basename(opt$new))) sample <- sub("\\.CEL(\\.gz)?$", "", basename(opt$new), ignore.case = TRUE)

write_json_meta <- function(meta) {
  writeLines(toJSON(meta, auto_unbox = TRUE, digits = NA, pretty = TRUE, na = "null"), file.path(opt$out, "stages.json"))
}

# ---------------------------------------------------------------- công đoạn 0: đọc CEL
ab <- ReadAffy(filenames = files, verbose = FALSE)
if (cdfName(ab) != "HG-U133_Plus_2") {
  message(sprintf("CDF là %s, cần HG-U133_Plus_2", cdfName(ab))); quit(status = 3)
}
raw_new <- exprs(ab)[, j]
nr <- nrow(ab); nc <- ncol(ab)                      # kích thước chip (1164 × 1164)
img <- matrix(log2(raw_new), nrow = nc, ncol = nr)    # index = x + y·ncol → cột thứ y là một dòng của chip
img <- t(img)
blk <- 4L
nb <- floor(nr / blk); mb <- floor(nc / blk)
small <- matrix(0, nb, mb)
for (a in seq_len(blk)) for (b in seq_len(blk)) {
  small <- small + img[seq(a, by = blk, length.out = nb), seq(b, by = blk, length.out = mb)]
}
write.table(small / blk^2, file.path(opt$out, "image.csv"), sep = ",", row.names = FALSE, col.names = FALSE)

# ---------------------------------------------------------------- công đoạn 1: CDF → PM
pm_all <- pm(ab)
pn <- probeNames(ab)

# ---------------------------------------------------------------- công đoạn 2–5 bằng đúng các hàm của affy::rma
bg <- rma.background.correct(pm_all, copy = TRUE)
qn <- normalize.quantiles(bg, copy = TRUE)
lg <- log2(qn)
ref_rma <- exprs(rma(ab, verbose = FALSE))
# Median polish: đưa PM đã qua nền + quantile của mình vào lại AffyBatch và để affy::rma (không nền, không chuẩn hoá) tự log2
# và tóm tắt. Không dùng preprocessCore::subColSummarizeMedianpolish: bản dựng không đa luồng trên Kaggle trả sai
# (238717_at: 3,30 so với 7,11 của affy::rma và stats::medpolish).
pm(ab) <- qn
summ <- exprs(rma(ab, background = FALSE, normalize = FALSE, verbose = FALSE))
common <- intersect(rownames(summ), rownames(ref_rma))
rma_check <- max(abs(summ[common, j] - ref_rma[common, j]))

# ---------------------------------------------------------------- μ, σ, α theo rma_background4.c
max_density <- function(x) {
  d <- density(x, kernel = "epanechnikov", bw = "nrd0", n = NPTS)
  list(mode = d$x[which.max(d$y)], x = d$x, y = d$y)
}
o <- pm_all[, j]
k1 <- max_density(o)
k2 <- max_density(o[o < k1$mode])
mu <- k2$mode
low <- o[o < mu]
sigma <- sqrt(sum((low - mu)^2) / (length(low) - 1)) * sqrt(2)
k3 <- max_density(o[o > mu] - mu)
alpha <- 1 / k3$mode
adjust <- function(o, shift, s) { a <- o - shift; a + s * dnorm(a / s) / pnorm(a / s) }
bg_kde <- adjust(o, mu + alpha * sigma^2, sigma)
bg_check <- max(abs(bg_kde - bg[, j]) / pmax(abs(bg[, j]), 1e-12))
# c và σ khớp từ đầu ra của thư viện (300 điểm trải đều theo hạng)
idx <- order(o)[unique(round(seq(1, length(o), length.out = 300)))]
loss <- function(p) sum((adjust(o[idx], p[1], exp(p[2])) - bg[idx, j])^2)
fit <- optim(c(mu + alpha * sigma^2, log(sigma)), loss, control = list(reltol = 1e-14, maxit = 5000))
shift_fit <- fit$par[1]; sigma_fit <- exp(fit$par[2])

thin <- function(k, which) {
  keep <- seq(1, length(k$x), by = 32L)
  data.frame(which = which, x = k$x[keep], density = k$y[keep])
}
write.csv(rbind(thin(k1, "m0"), thin(k2, "mu"), thin(k3, "ms")), file.path(opt$out, "kde.csv"), row.names = FALSE)

# ---------------------------------------------------------------- histogram (trục log2) và phân vị tham chiếu
breaks <- seq(0, 17, by = 0.1)
h <- function(v) hist(pmin(pmax(log2(pmax(v, 1)), 0), 17), breaks = breaks, plot = FALSE)$counts
refcols <- seq_len(j - 1)
hist_rows <- list()
for (st in list(list("raw", pm_all), list("bg", bg), list("quantile", qn))) {
  m <- st[[2]]
  ref_counts <- rowMeans(sapply(refcols, function(c) h(m[, c])))
  hist_rows[[st[[1]]]] <- data.frame(stage = st[[1]], bin_left = head(breaks, -1), bin_right = tail(breaks, -1),
                                     count = h(m[, j]), ref_count = ref_counts)
}
write.csv(do.call(rbind, hist_rows), file.path(opt$out, "hist.csv"), row.names = FALSE)
target <- rowMeans(apply(bg, 2, sort))                 # phân phối đích của normalize.quantiles
write.csv(data.frame(q = log2(quantile(target, probs = seq(0, 1, by = 0.001), names = FALSE))),
          file.path(opt$out, "ref_quantiles.csv"), row.names = FALSE)

# ---------------------------------------------------------------- giá trị probeset và chi tiết probe
write.csv(data.frame(probeset = rownames(summ), value = summ[, j]), file.path(opt$out, "probeset.csv"), row.names = FALSE)
detail_ids <- if (!is.na(opt$detail) && file.exists(opt$detail)) readLines(opt$detail, warn = FALSE) else character(0)
detail_ids <- intersect(detail_ids[nzchar(detail_ids)], rownames(summ))
det <- list()
mp_check <- 0
for (p in detail_ids) {
  rows <- which(pn == p)
  mp <- medpolish(lg[rows, , drop = FALSE], trace.iter = FALSE)
  mp_check <- max(mp_check, abs(mp$overall + mp$col[j] - summ[p, j]))
  det[[p]] <- data.frame(probeset = p, probe = seq_along(rows), pm_raw = pm_all[rows, j], pm_bg = bg[rows, j],
                         pm_q = qn[rows, j], pm_log2 = lg[rows, j], probe_effect = mp$row)
}
det_df <- if (length(det)) do.call(rbind, det) else
  data.frame(probeset = character(0), probe = integer(0), pm_raw = numeric(0), pm_bg = numeric(0), pm_q = numeric(0),
             pm_log2 = numeric(0), probe_effect = numeric(0))
write.csv(det_df, file.path(opt$out, "detail.csv"), row.names = FALSE)

meta <- list(sample = sample, cel_file = basename(opt$new), sha256_cel = NA, n_arrays = j, n_ref = j - 1L,
             n_cells = length(raw_new), chip_rows = nr, chip_cols = nc, n_pm = nrow(pm_all), n_probesets = nrow(summ),
             mu = mu, sigma = sigma, alpha = alpha, m0 = k1$mode, m_s = k3$mode, shift_kde = mu + alpha * sigma^2,
             shift_fit = shift_fit, sigma_fit = sigma_fit, bg_check_max_rel = bg_check, rma_check_max_abs = rma_check,
             medpolish_check_max_abs = mp_check, tol_rma = TOL_RMA,
             versions = list(R = R.version.string, affy = as.character(packageVersion("affy")),
                             preprocessCore = as.character(packageVersion("preprocessCore")),
                             hgu133plus2cdf = as.character(packageVersion("hgu133plus2cdf"))))
write_json_meta(meta)
if (rma_check > TOL_RMA) {
  message(sprintf("RMA từng bước khác affy::rma: max |Δ| = %g", rma_check)); quit(status = 3)
}
quit(status = 0)
