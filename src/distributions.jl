# ── Distribution system ───────────────────────────────────────────────────
#
# Uses Distributions.jl directly for fixed delay distributions.
# Only adds thin wrappers for PMF vectors and uncertain parameters.

"""
    NonParametricDist(pmf)

Non-parametric distribution specified as a probability mass function.
`pmf[1]` is the probability of delay 0, `pmf[2]` of delay 1, etc.

Supports `+` for convolution:
```julia
discretise(LogNormal(1.6, 0.5); max=14) + discretise(LogNormal(0.5, 0.3); max=7)
```
"""
struct NonParametricDist
    pmf::Vector{Float64}

    function NonParametricDist(pmf::AbstractVector{<:Real})
        p = Vector{Float64}(pmf)
        sum(p) ≈ 1.0 || throw(ArgumentError("PMF must sum to 1, got $(sum(p))"))
        all(p .>= 0) || throw(ArgumentError("PMF values must be non-negative"))
        return new(p)
    end
end

"""
    UncertainDistribution(constructor, param_priors, max)

A delay distribution with priors on its parameters, used when the delay is
itself uncertain and its parameters are estimated alongside the rest of the
model.

# Fields
- `constructor`: function taking the parameter values and returning a
  `Distribution`, e.g. `(μ, σ) -> LogNormal(μ, σ)`.
- `param_priors`: prior distributions on the parameters, in the order
  `constructor` takes them.
- `max`: maximum delay in days used when discretising.

# Examples

```julia
using EpiNow2, Distributions
UncertainDistribution(
    (μ, σ) -> LogNormal(μ, σ),
    [Normal(1.6, 0.2), truncated(Normal(0.5, 0.1); lower = 0.0)],
    14.0
)
```
"""
struct UncertainDistribution{F <: Function}
    constructor::F
    param_priors::Vector{<:Distribution}
    max::Float64
end

"""
    DelayDistribution

Union type for all delay distribution specifications:
- `Distribution` — a fixed Distributions.jl distribution
- `NonParametricDist` — a discretised PMF
- `UncertainDistribution` — distribution with priors on parameters
"""
const DelayDistribution = Union{Distribution, NonParametricDist, UncertainDistribution}

"""
    CompositeDelay(components)

Several delay distributions convolved in sequence, e.g. incubation period
plus reporting delay. Created by adding delay distributions with `+`;
[`discretise`](@ref) turns it into a single [`NonParametricDist`](@ref).

# Fields
- `components`: the delay distributions, in the order they are convolved.

# Examples

```julia
using EpiNow2
delay = example_incubation_period() + example_reporting_delay()
discretise(delay)
```
"""
struct CompositeDelay
    components::Vector{DelayDistribution}
end

# ── Show methods (matching R's tree format) ──────────────────────────────

_dist_family(::LogNormal) = "lognormal"
_dist_family(::Gamma) = "gamma"
_dist_family(::Normal) = "normal"
_dist_family(::Dirac) = "fixed"
_dist_family(d::Truncated) = _dist_family(d.untruncated)
_dist_family(d::Distribution) = lowercase(string(typeof(d).name.name))

_param_names(::LogNormal) = ["meanlog", "sdlog"]
_param_names(::Gamma) = ["shape", "rate"]
_param_names(::Normal) = ["mean", "sd"]
_param_names(d::Distribution) = ["param_$i" for i in 1:length(params(d))]

_param_values(d::LogNormal) = [d.μ, d.σ]
_param_values(d::Gamma) = [shape(d), 1 / scale(d)]
_param_values(d::Normal) = [d.μ, d.σ]
_param_values(d::Distribution) = collect(params(d))

"""Print a delay distribution in R's indented tree format."""
function _show_tree(io::IO, d::Distribution; indent = 0)
    prefix = "  "^indent
    return if d isa Dirac
        println(io, "$(prefix)- fixed (value: $(d.value))")
    elseif d isa Truncated
        _show_tree(io, d.untruncated; indent = indent)
    else
        println(io, "$(prefix)- $(_dist_family(d)) distribution:")
        for (name, val) in zip(_param_names(d), _param_values(d))
            println(io, "$(prefix)  $(name):")
            println(io, "$(prefix)    $(round(val, digits = 4))")
        end
    end
end

function _show_tree(io::IO, d::UncertainDistribution; indent = 0)
    prefix = "  "^indent
    mean_params = [mean(p) for p in d.param_priors]
    example = d.constructor(mean_params...)

    println(io, "$(prefix)- $(_dist_family(example)) distribution (max: $(Int(d.max))):")
    for (name, prior) in zip(_param_names(example), d.param_priors)
        println(io, "$(prefix)  $(name):")
        prior_inner = prior isa Truncated ? prior.untruncated : prior
        _show_tree(io, prior_inner; indent = indent + 2)
    end
    return
end

function _show_tree(io::IO, d::NonParametricDist; indent = 0)
    prefix = "  "^indent
    n = length(d.pmf)
    m = sum(i * d.pmf[i + 1] for i in 0:(n - 1) if i + 1 <= n)
    return println(io, "$(prefix)- non-parametric distribution (max: $(n - 1), mean: $(round(m, digits = 2)))")
end

# ── Base.show for each type ──

function Base.show(io::IO, d::NonParametricDist)
    n = length(d.pmf)
    m = sum(i * d.pmf[i + 1] for i in 0:(n - 1) if i + 1 <= n)
    return print(io, "NonParametricDist(max=$(n - 1), mean=$(round(m, digits = 2)))")
end

function Base.show(io::IO, ::MIME"text/plain", d::NonParametricDist)
    return _show_tree(io, d)
end

function Base.show(io::IO, d::UncertainDistribution)
    mean_params = [mean(p) for p in d.param_priors]
    example = d.constructor(mean_params...)
    return print(io, "Uncertain $(_dist_family(example))(max=$(Int(d.max)))")
end

function Base.show(io::IO, ::MIME"text/plain", d::UncertainDistribution)
    return _show_tree(io, d)
end

function Base.show(io::IO, d::CompositeDelay)
    parts = [sprint(show, c) for c in d.components]
    return print(io, join(parts, " + "))
end

function _show_tree(io::IO, d::CompositeDelay; indent = 0)
    println(io, "  "^indent, "Composite distribution:")
    for c in d.components
        _show_tree(io, c; indent = indent)
    end
    return
end

function Base.show(io::IO, ::MIME"text/plain", d::CompositeDelay)
    return _show_tree(io, d)
end

# ── Operators ────────────────────────────────────────────────────────────

# NonParametricDist + NonParametricDist: convolve PMFs directly
function Base.:+(a::NonParametricDist, b::NonParametricDist)
    return NonParametricDist(_convolve_pmfs(a.pmf, b.pmf))
end

# General DelayDistribution composition
Base.:+(a::DelayDistribution, b::DelayDistribution) =
    CompositeDelay(DelayDistribution[a, b])
Base.:+(a::CompositeDelay, b::DelayDistribution) =
    CompositeDelay(DelayDistribution[a.components; b])
Base.:+(a::DelayDistribution, b::CompositeDelay) =
    CompositeDelay(DelayDistribution[a; b.components])

# ── Discretisation ───────────────────────────────────────────────────────

"""
    discretise(d::Distribution; max = nothing, cdf_cutoff = 0.001) -> NonParametricDist

Discretise a continuous distribution into a probability mass function using
double interval censoring (matching R's `discretise()`). The result is a
[`NonParametricDist`](@ref), which supports `+` for convolution.

The PMF is 0-indexed: `pmf[1]` = P(delay = 0), `pmf[2]` = P(delay = 1), etc.

# Arguments
- `d`: the delay distribution to discretise.

# Keyword Arguments
- `max`: maximum delay in days. If `nothing` (default), it is the
  `1 - cdf_cutoff` quantile of `d`, rounded up.
- `cdf_cutoff`: tail probability dropped when `max` is not given (default
  0.001).

# Examples

```julia
using EpiNow2, Distributions
discretise(LogNormal(1.6, 0.5); max = 14)
```

```julia
discretise(LogNormal(1.0, 0.5); max = 14) + discretise(LogNormal(0.5, 0.3); max = 7)
```
"""
function discretise(
        d::Distribution;
        max::Union{Int, Nothing} = nothing,
        cdf_cutoff::Float64 = 0.001
    )
    max_val = if !isnothing(max)
        max
    else
        Int(ceil(quantile(d, 1.0 - cdf_cutoff)))
    end

    pmf = discretise_ad(d, max_val)

    # Remove trailing near-zeros
    last_nonzero = findlast(x -> x > 1.0e-10, pmf)
    if !isnothing(last_nonzero)
        pmf = pmf[1:last_nonzero]
    end

    return NonParametricDist(pmf)
end

"""
    discretise(d::NonParametricDist) -> NonParametricDist

Return a copy (already discretised).
"""
discretise(d::NonParametricDist; kwargs...) = NonParametricDist(copy(d.pmf))

"""
    discretise(d::UncertainDistribution; kwargs...)

Throw an `ArgumentError`, as R EpiNow2 does: a PMF needs fixed parameters.
Pass the distribution to [`gt_opts`](@ref) or [`delay_opts`](@ref) as it is,
and the model samples its parameters.
"""
function discretise(d::UncertainDistribution; kwargs...)
    throw(
        ArgumentError(
            "cannot discretise a distribution with uncertain parameters; " *
                "pass it to `gt_opts()` or `delay_opts()` without discretising"
        )
    )
end

# PMF at the prior means of any uncertain parameters, for code that needs a
# single PMF rather than sampling the parameters.
_discretise_at_prior_means(d) = discretise(d)
function _discretise_at_prior_means(d::UncertainDistribution)
    dist = d.constructor((mean(p) for p in d.param_priors)...)
    return discretise(dist; max = Int(d.max))
end
function _discretise_at_prior_means(d::CompositeDelay)
    pmfs = [_discretise_at_prior_means(c).pmf for c in d.components]
    return NonParametricDist(reduce(_convolve_pmfs, pmfs))
end

"""
    discretise(d::Dirac) -> NonParametricDist

Discretise a point mass distribution.
"""
function discretise(d::Dirac; kwargs...)
    v = Int(d.value)
    pmf = v == 0 ? [1.0] : [zeros(v); 1.0]
    return NonParametricDist(pmf)
end

"""
    discretise(d::CompositeDelay; kwargs...) -> NonParametricDist

Discretise a composite delay by convolving component PMFs.
"""
function discretise(d::CompositeDelay; kwargs...)
    pmfs = [discretise(c; kwargs...).pmf for c in d.components]
    return NonParametricDist(reduce(_convolve_pmfs, pmfs))
end

# ── PMF convolution ──────────────────────────────────────────────────────

"""
    convolve_pmfs(a, b) -> NonParametricDist or Vector{Float64}

Convolve two discretised distributions or raw PMF vectors. For
[`NonParametricDist`](@ref) arguments this is the same as `a + b`.

# Arguments
- `a`, `b`: two `NonParametricDist`s, or two PMF vectors indexed from delay
  0.

# Examples

```julia
using EpiNow2
convolve_pmfs([0.5, 0.5], [0.2, 0.8])
```
"""
convolve_pmfs(a::NonParametricDist, b::NonParametricDist) = a + b
convolve_pmfs(a::AbstractVector{<:Real}, b::AbstractVector{<:Real}) =
    _convolve_pmfs(a, b)

function _convolve_pmfs(a::AbstractVector{<:Real}, b::AbstractVector{<:Real})
    na, nb = length(a), length(b)
    return [
        sum(a[i] * b[k - i + 1] for i in max(1, k - nb + 1):min(k, na))
            for k in 1:(na + nb - 1)
    ]
end

# ── AD-safe discretisation ───────────────────────────────────────────────

# Primary-censored CDF (uniform primary event of width one) at 0:n.
function _primary_censored_cdfs(d::Distribution, n::Int)
    pc = CensoredDistributions.primary_censored(d, Distributions.Uniform(0, 1))
    lo, hi = minimum(pc), maximum(pc)
    T = promote_type(Distributions.partype(d), Float64)
    return map(0:n) do k
        k <= lo ? zero(T) : k >= hi ? one(T) : T(cdf(pc, k))
    end
end

# At large shapes the closed form in CensoredDistributions subtracts two nearly
# equal terms and its gamma CDF loses accuracy, which gives negative or zero
# PMF values. Integrating the density over each day avoids both problems and
# works with ForwardDiff. The primary-censored CDF at `t` is the mass below
# `t - 1` plus the mass in `(t - 1, t)` weighted by `t - u`.
function _primary_censored_cdfs(d::Gamma, n::Int)
    T = promote_type(Distributions.partype(d), Float64)
    mass = zeros(T, n)
    weighted = zeros(T, n)
    a, θ = Distributions.shape(d), Distributions.scale(d)
    for j in 0:(n - 1)
        if j == 0 && a < 1
            # The density is unbounded at zero and overflows at the tiny
            # points the quadrature probes. With u = s^(1 / a) the integrand
            # is a smooth function of s.
            h(u) = exp(-u / θ - loggamma(a) - a * log(θ)) / a
            mass[1] = first(quadgk(s -> h(s^(1 / a)), 0, 1))
            weighted[1] = first(quadgk(s -> h(s^(1 / a)) * (1 - s^(1 / a)), 0, 1))
        else
            mass[j + 1] = first(quadgk(u -> pdf(d, u), j, j + 1))
            weighted[j + 1] = first(quadgk(u -> pdf(d, u) * (j + 1 - u), j, j + 1))
        end
    end
    below = cumsum(mass)
    return [zero(T); [weighted[t] + (t > 1 ? below[t - 1] : zero(T)) for t in 1:n]]
end

"""
    discretise_ad(d::Distribution, max_val::Int)

Discretise a continuous distribution into a PMF over delays `0:max_val`
using double interval censoring, normalised to sum to one. AD-compatible
for use inside Turing `@model` functions.

Gamma and lognormal delays have closed-form methods. Other distributions
go through CensoredDistributions.jl.
"""
function discretise_ad(d::Distribution, max_val::Int)
    # Truncating at `max_val + 1` and renormalising is the same as dividing
    # by the sum of the PMF, so the primary-censored CDF is used directly:
    # a truncated distribution would recompute its normalising constant at
    # every boundary. Adjacent delay intervals share a boundary, so the CDF
    # is evaluated once per boundary rather than twice per delay.
    cdfs = _primary_censored_cdfs(d, max_val + 1)
    pmf = map(0:max_val) do k
        p = cdfs[k + 2] - cdfs[k + 1]
        p > 0 ? p : zero(p)
    end
    return pmf ./ sum(pmf)
end

# With a Uniform(0, 1) primary event, the primary-censored CDF of a delay
# with CDF F is H(x) - H(x - 1), where H(t) = ∫₀ᵗ F = t F(t) - E[D; D ≤ t].
# The PMF over 0:max_val is then the second difference of H at the integers.
# For gamma and lognormal delays H has a closed form that ForwardDiff can
# differentiate through, at a fraction of the cost of the generic method.
function _pmf_from_integrated_cdf(H, max_val::Int)
    Hs = map(H, 0:(max_val + 1))
    pmf = map(0:max_val) do j
        before = j == 0 ? zero(eltype(Hs)) : Hs[j]
        p = Hs[j + 2] - 2 * Hs[j + 1] + before
        p > 0 ? p : zero(p)
    end
    return pmf ./ sum(pmf)
end

# P(k + 1, z) follows from P(k, z) by recurrence, so each integer boundary
# needs one evaluation of the incomplete gamma function.
function discretise_ad(d::Gamma, max_val::Int)
    k, θ = Distributions.params(d)
    log_gamma_k1 = loggamma(k + 1)
    return _pmf_from_integrated_cdf(max_val) do t
        t == 0 && return zero(k * θ)
        z = t / θ
        p_k = _gamma_p(k, z)
        p_k1 = p_k - exp(k * log(z) - z - log_gamma_k1)
        t * p_k - k * θ * p_k1
    end
end

function discretise_ad(d::LogNormal, max_val::Int)
    μ, σ = Distributions.params(d)
    mean_delay = exp(μ + σ^2 / 2)
    return _pmf_from_integrated_cdf(max_val) do t
        t == 0 && return zero(μ * σ)
        z = (log(t) - μ) / σ
        t * _normal_cdf(z) - mean_delay * _normal_cdf(z - σ)
    end
end

_normal_cdf(z) = erfc(-z / sqrt(2)) / 2

# Regularised lower incomplete gamma function P(a, z), by series below
# z = a + 1 and by Lentz's continued fraction for 1 - P above, written for
# any real type so that ForwardDiff can differentiate it in `a` and `z`.
function _gamma_p(a, z)
    z <= 0 && return zero(a * z)
    log_prefactor = a * log(z) - z - loggamma(a)
    if z < a + 1
        term = inv(a)
        total = term
        ap = a
        for _ in 1:1000
            ap += 1
            term *= z / ap
            total += term
            abs(term) < abs(total) * 1.0e-16 && break
        end
        return total * exp(log_prefactor)
    end
    tiny = 1.0e-300
    b = z + 1 - a
    c = one(b) / tiny
    dd = inv(b)
    h = dd
    for i in 1:1000
        an = -i * (i - a)
        b += 2
        dd = an * dd + b
        abs(dd) < tiny && (dd = oftype(dd, tiny))
        c = b + an / c
        abs(c) < tiny && (c = oftype(c, tiny))
        dd = inv(dd)
        delta = dd * c
        h *= delta
        _lentz_converged(delta, h) && break
    end
    return 1 - exp(log_prefactor) * h
end

# At an integer `a` a coefficient of the continued fraction is exactly zero
# and the value stops changing while the derivative in `a` has not. The
# partials must therefore converge as well.
_lentz_converged(delta::Real, h::Real) = abs(delta - 1) < 1.0e-16
function _lentz_converged(delta::ForwardDiff.Dual, h::ForwardDiff.Dual)
    hv = ForwardDiff.value(h)
    return _lentz_converged(ForwardDiff.value(delta), hv) && all(
        abs(pd * hv) <= 1.0e-14 * abs(ph) for
            (pd, ph) in zip(ForwardDiff.partials(delta), ForwardDiff.partials(h))
    )
end

# ── Internal helpers ─────────────────────────────────────────────────────

function _moments_to_lognormal(mean, sd)
    σ² = log(1 + (sd / mean)^2)
    μ = log(mean) - σ² / 2
    return (μ, sqrt(σ²))
end
