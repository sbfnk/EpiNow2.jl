# Times the gradient of the log density of the infection model with the
# default ForwardDiff chunks and with the chunk size the sampler uses
# (`EpiNow2._resolve_adtype`), then profiles the latter. The first argument is
# the number of days (default 60).
#
# Run with: julia --project=test benchmark/infections_gradient.jl [days]
#
# Per gradient with R's GP settings (basis_prop = 0.2, boundary_scale = 1.5),
# one thread, default chunks against the sampler chunk size:
#   60 days (27 parameters):  0.36 ms against 0.17 ms
#   120 days (39 parameters): 0.74 ms against 0.52 ms
using EpiNow2, Distributions, ADTypes, ForwardDiff, Profile

days = isempty(ARGS) ? 60 : parse(Int, ARGS[1])
gt = UncertainDistribution(
    (shape, rate) -> Gamma(max(1.0e-6, shape), max(1.0e-6, 1 / rate)),
    [
        truncated(Normal(1.4, 0.48); lower = 0.01),
        truncated(Normal(0.38, 0.25); lower = 0.01),
    ],
    14.0
)
inc = UncertainDistribution(
    (μ, σ) -> LogNormal(μ, σ),
    [Normal(1.62, 0.064), truncated(Normal(0.418, 0.069); lower = 0.01)],
    14.0
)
data = EpiNow2.CSV.read(
    joinpath(pkgdir(EpiNow2), "test", "reference", "example_confirmed_full.csv"),
    EpiNow2.DataFrame
)
data.date = EpiNow2.Date.(data.date)
data = first(data, days)
assembled = EpiNow2.assemble_model(
    EpiNow2.EpiData(data);
    generation_time = gt_opts(gt),
    delays = delay_opts(inc + discretise(LogNormal(0.5, 0.5))),
    truncation = trunc_opts(), rt = rt_opts(), backcalc = backcalc_opts(),
    gp = gp_opts(basis_prop = 0.2, boundary_scale = 1.5), obs = obs_opts(), forecast = forecast_opts(horizon = 14)
)
dynamicppl = EpiNow2.Turing.DynamicPPL
ldp = dynamicppl.LogDensityProblems

function gradient_function(adtype)
    ldf = dynamicppl.LogDensityFunction(
        assembled.model, dynamicppl.getlogjoint_internal, dynamicppl.LinkAll();
        adtype
    )
    θ = fill(0.1, ldp.dimension(ldf))
    return () -> ldp.logdensity_and_gradient(ldf, θ)
end

sampler_adtype = EpiNow2._resolve_adtype(AutoForwardDiff(), assembled.model)
for (name, adtype) in (
        "default chunks" => AutoForwardDiff(),
        "sampler's chunk" => sampler_adtype,
    )
    g = gradient_function(adtype)
    g()
    t = minimum(
        @elapsed(
            for _ in 1:100
                g()
            end
        ) for _ in 1:5
    ) / 100
    println(
        name, " (chunk ", something(first(typeof(adtype).parameters), "default"), "): ",
        round(1000t; digits = 2), " ms per gradient"
    )
end

println(
    "parameters: ",
    ldp.dimension(
        dynamicppl.LogDensityFunction(
            assembled.model, dynamicppl.getlogjoint_internal, dynamicppl.LinkAll()
        )
    )
)
g = gradient_function(sampler_adtype)
Profile.clear()
@profile for _ in 1:1000
    g()
end
Profile.print(; format = :flat, sortedby = :count, mincount = 20)
