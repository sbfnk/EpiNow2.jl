# Times estimate_infections() in the R package (rstan) on the first `days` rows
# of test/reference/example_confirmed_full.csv, with an uncertain generation
# time and incubation period as in infections_gradient.jl and R's default
# options (one chain of 250 warmup and 500 post-warmup iterations, the share
# of one chain of R's default four). Prints wall time, gradient evaluations
# (leapfrog steps, warmup included) and gradients per iteration.
#
# Run with: Rscript benchmark/compare_r.R [days] [seed]
#
# Results are in the header of compare_r.jl.
library(EpiNow2)
args <- commandArgs(trailingOnly = TRUE)
days <- if (length(args) >= 1) as.integer(args[1]) else 60L
seed <- if (length(args) >= 2) as.integer(args[2]) else 1L

cases <- read.csv("test/reference/example_confirmed_full.csv")[seq_len(days), ]
cases$date <- as.Date(cases$date)
gt <- Gamma(shape = Normal(1.4, 0.48), rate = Normal(0.38, 0.25), max = 14)
incubation <- LogNormal(
  meanlog = Normal(1.62, 0.064), sdlog = Normal(0.418, 0.069), max = 14
)
set.seed(seed)
elapsed <- system.time(
  fit <- estimate_infections(
    cases,
    generation_time = generation_time_opts(gt),
    delays = delay_opts(incubation + LogNormal(meanlog = 0.5, sdlog = 0.5, max = 14)),
    forecast = forecast_opts(horizon = 14),
    stan = stan_opts(
      samples = 500, warmup = 250, chains = 1, cores = 1, seed = seed,
      save_warmup = TRUE
    ),
    verbose = FALSE
  )
)[["elapsed"]]
sampler <- rstan::get_sampler_params(fit$fit, inc_warmup = TRUE)[[1]]
steps <- sum(sampler[, "n_leapfrog__"])
sampling <- sum(rstan::get_elapsed_time(fit$fit))
cat(sprintf(
  "R %d days: %.0f s (%.0f s in the sampler), %d gradients, %.0f per iteration, %.3f ms per gradient\n",
  days, elapsed, sampling, steps, steps / nrow(sampler), 1000 * sampling / steps
))
