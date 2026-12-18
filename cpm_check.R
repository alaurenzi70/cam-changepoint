suppressMessages(library(cpm))
S <- read.csv("seqs.csv"); P <- read.csv("py.csv"); out <- c()
for (r in seq_len(nrow(P))) {
  x <- S$x[S$seq == P$seq[r]]; n0 <- P$n0[r]; N <- n0 + P$t[r]; x <- x[1:N]
  m <- c()
  for (ty in c("Cramer-von-Mises", "Lepage")) {
    D <- detectChangePointBatch(x, cpmType = ty, alpha = 0.05)$Ds
    m <- c(m, max(D[n0:(N - 2)]))
  }
  out <- rbind(out, m)
}
P$r_cvm <- out[,1]; P$r_lep <- out[,2]; write.csv(P, "cmp.csv", row.names = FALSE)
