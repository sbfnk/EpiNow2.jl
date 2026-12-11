# Generate reference results from R's EpiNow2 for numerical validation.
# Run from the repository root with: Rscript test/generate_r_reference.R
#
# Every scenario here has a Julia counterpart in test/validate_against_r.jl,
# keyed by the same name. Each fit is a full Stan run, so the whole script
# takes a while; regenerate the references only when the R package changes,
# and record the commit it was run against in reference/r_version.csv.

library(EpiNow2)
library(data.table)

# The first 30 days of example data keep each fit short.
data <- example_confirmed[1:30]

outdir <- file.path("test", "reference")
dir.create(outdir, showWarnings = FALSE)

write.csv(data, file.path(outdir, "input_data.csv"), row.names = FALSE)

desc <- packageDescription("EpiNow2")
write.csv(
  data.frame(
    package = "EpiNow2",
    version = as.character(packageVersion("EpiNow2")),
    commit = Sys.getenv("EPINOW2_R_COMMIT", unset = NA),
    built = desc$Built
  ),
  file.path(outdir, "r_version.csv"), row.names = FALSE
)

save_results <- function(res, prefix) {
  s <- summary(res, type = "parameters")
  outputs <- c(R = "rt", infections = "infections", reported_cases = "reports")
  for (name in names(outputs)) {
    write.csv(
      s[variable == name],
      file.path(outdir, paste0(prefix, "_", outputs[[name]], ".csv")),
      row.names = FALSE
    )
  }
}

stan <- stan_opts(samples = 1000, warmup = 500, chains = 2, seed = 42)
gt_fixed <- gt_opts(LogNormal(meanlog = 1.6, sdlog = 0.5, max = 14))
delay_fixed <- delay_opts(LogNormal(meanlog = 0.5, sdlog = 0.5, max = 10))
no_week <- obs_opts(week_effect = FALSE)

fit <- function(name, description, ...) {
  cat("Running", name, "-", description, "...\n")
  res <- estimate_infections(data, ..., stan = stan, verbose = FALSE)
  save_results(res, name)
}

# ── estimate_infections scenarios ─────────────────────────────────────
# The GP uses gp_opts() defaults throughout, so the basis and boundary
# chosen from the lengthscale prior are part of what is compared.
fit("test1", "simplest model",
    generation_time = gt_opts(Fixed(1)), delays = delay_opts(Fixed(0)),
    obs = no_week)
fit("test2", "with generation time",
    generation_time = gt_fixed, delays = delay_opts(Fixed(0)), obs = no_week)
fit("test3", "with generation time and reporting delay",
    generation_time = gt_fixed, delays = delay_fixed, obs = no_week)
fit("test4", "with day-of-week effect",
    generation_time = gt_fixed, delays = delay_fixed,
    obs = obs_opts(week_effect = TRUE))
fit("test5", "weekly random walk instead of the GP",
    generation_time = gt_fixed, delays = delay_fixed, obs = no_week,
    rt = rt_opts(rw = 7), gp = NULL)
fit("test6", "back-calculation without Rt",
    generation_time = gt_fixed, delays = delay_fixed, obs = no_week,
    rt = NULL)
fit("test7", "Poisson observations",
    generation_time = gt_fixed, delays = delay_fixed,
    obs = obs_opts(family = "poisson", week_effect = FALSE))
# 53,575 cases are reported over these 30 days, so a population of 200,000
# makes susceptible depletion matter.
fit("test8", "population depletion over the whole series",
    generation_time = gt_fixed, delays = delay_fixed, obs = no_week,
    rt = rt_opts(pop = Fixed(200000), pop_period = "all"))
fit("test9", "right-truncation adjustment",
    generation_time = gt_fixed, delays = delay_fixed, obs = no_week,
    truncation = trunc_opts(LogNormal(meanlog = 0.5, sdlog = 0.5, max = 10)))
fit("test10", "uncertain generation time and delay",
    generation_time = gt_opts(LogNormal(
      meanlog = Normal(1.6, 0.1), sdlog = Normal(0.5, 0.05), max = 14
    )),
    delays = delay_opts(LogNormal(
      meanlog = Normal(0.5, 0.1), sdlog = Normal(0.5, 0.05), max = 10
    )),
    obs = no_week)

# ── Secondary model: primary → secondary (e.g. cases → deaths) ───────
# Simulate a secondary series (30% of cases, lognormal delay) so that R
# and Julia fit the *same* primary + secondary data. The simulated data
# is saved alongside the R fit so Julia reads identical observations.
cat("Running secondary test: estimate_secondary...\n")
set.seed(42)
sec_cases <- as.data.table(example_confirmed)[1:60]
sec_primary <- data.table(date = sec_cases$date, primary = sec_cases$confirm)
sec_delay <- delay_opts(LogNormal(meanlog = 1.6, sdlog = 0.5, max = 14))

sim_sec <- simulate_secondary(
  sec_primary,
  delays = sec_delay,
  obs = obs_opts(family = "poisson", scale = Fixed(0.3), week_effect = FALSE)
)
sec_input <- data.table(
  date = sec_primary$date,
  primary = sec_primary$primary,
  secondary = sim_sec$secondary
)
write.csv(sec_input, file.path(outdir, "secondary_input.csv"), row.names = FALSE)

sec_fit <- estimate_secondary(
  sec_input,
  secondary = secondary_opts(type = "incidence"),
  delays = sec_delay,
  obs = obs_opts(family = "poisson", week_effect = FALSE, scale = Normal(0.3, 0.1)),
  burn_in = 14,
  stan = stan,
  verbose = FALSE
)
write.csv(
  get_predictions(sec_fit),
  file.path(outdir, "secondary_predictions.csv"), row.names = FALSE
)

# ── Truncation: estimate reporting delay from snapshots ──────────────
# example_truncated is 5 snapshots of the same series taken at increasingly
# later dates; later snapshots have more complete recent data.
cat("Running truncation test: estimate_truncation...\n")
trunc_fit <- estimate_truncation(
  example_truncated,
  truncation = trunc_opts(
    LogNormal(meanlog = Normal(0, 1), sdlog = Normal(1, 1), max = 10)
  ),
  stan = stan,
  verbose = FALSE
)
# Shared input: snapshots in long format with a snapshot id
trunc_input <- rbindlist(lapply(seq_along(example_truncated), function(i)
  data.table(
    snapshot = i, date = example_truncated[[i]]$date,
    confirm = example_truncated[[i]]$confirm
  )))
write.csv(trunc_input, file.path(outdir, "truncation_input.csv"), row.names = FALSE)
# Fitted truncation parameters: truncation[1] = meanlog, truncation[2] = sdlog
trunc_s <- get_samples(trunc_fit)
trunc_params <- trunc_s[, .(
  mean = mean(value), median = median(value),
  lower_90 = quantile(value, 0.05), upper_90 = quantile(value, 0.95)
), by = variable]
write.csv(
  trunc_params, file.path(outdir, "truncation_params.csv"), row.names = FALSE
)

cat("Done! Reference results saved to", outdir, "\n")
