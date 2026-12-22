"""
    _score_rates(series, name)

Check the data used in a scale-free statistic and promote small integers and
low-precision inputs before taking magnitudes or fourth powers. Change units
only for extreme scales, leaving room for the fourth power and its sum.
"""
function _score_rates(series::AbstractVector{<:Real}, name::String)

    # Two observations are needed even at lag one -
    if length(series) < 2
        throw(ArgumentError("$name must have at least two observations"))
    end

    # Check the converted values before calculating a mean or a magnitude -
    rates = series

    # Widen inputs before taking absolute values or fourth powers.
    if eltype(series) != Float64
        rates = Float64.(series)
    end

    # A nonfinite path would contaminate every average that uses it -
    if !all(isfinite, rates)
        throw(ArgumentError("$name must contain only finite growth rates"))
    end

    # Check variation directly because the computed mean of a constant series can differ from each entry -
    smallest, largest = extrema(abs, rates)

    # Identical magnitudes have no defined correlation.
    if smallest == largest
        throw(ArgumentError("$name must have varying absolute growth rates"))
    end

    # Rescale extreme inputs before squaring and taking fourth powers -
    if largest < 1e-50 || largest > 1e50
        return rates ./ largest
    end
    return rates
end

"""
    _score_statistics(series, lags, name)

Return the magnitude autocorrelation and excess kurtosis for a target or a
simulated path. Reject undefined values before they enter a score or a report.
"""
function _score_statistics(series::Array{Float64,1}, lags::Array{Int64,1}, name::String)

    # Measure persistence on magnitudes and tail weight on signed rates -
    rates = _score_rates(series, name)
    curve = autocor(abs.(rates), lags)
    excess = kurtosis(rates)

    # Both statistics must be defined, even if the kurtosis weight is zero -
    if !all(isfinite, curve) || !isfinite(excess)
        throw(ArgumentError("$name has undefined autocorrelation or kurtosis"))
    end
    return curve, excess
end

"""
    _score_candidate(paths::NamedTuple, acf_observed::Array{Float64,1}, κ_observed::Float64,
        lags::Array{Int64,1}, w_κ::Float64; candidate = "candidate") -> Tuple{Float64,Int64}

Score the simulated paths of one candidate (ϵ, λ) pair against the data. Only paths with at least one jump episode day are scored.
The score of a path is the sum of the squared differences between the autocorrelation of the absolute growth rates in the data
and in the path, plus `w_κ` times the squared difference between the excess kurtosis in the data and in the path.

### Arguments
- `paths::NamedTuple`: The output of `simulate`, with the matrices `growth_rates` and `episodes`
- `acf_observed::Array{Float64,1}`: The autocorrelation of the absolute growth rates in the data, at each lag in `lags`
- `κ_observed::Float64`: The excess kurtosis of the growth rates in the data
- `lags::Array{Int64,1}`: The lags of the autocorrelation
- `w_κ::Float64`: The weight of the kurtosis error in the score

### Returns
- `Tuple{Float64,Int64}`: The sum of the scores of the scored paths, and the number of paths that were scored

### Optional Arguments
- `candidate`: The jump settings used to identify a failed simulation

### Example
```julia
import StatsBase
paths = JumpHMM.simulate(model, 252; number_of_paths = 20, seed = 5660);
lags = collect(1:25);
(total_score, number_scored) = JumpHMM._score_candidate(paths, StatsBase.autocor(abs.(G), lags), StatsBase.kurtosis(G), lags, 0.20);
```
"""
function _score_candidate(paths::NamedTuple, acf_observed::Array{Float64,1}, κ_observed::Float64,
    lags::Array{Int64,1}, w_κ::Float64; candidate::String = "candidate")::Tuple{Float64,Int64}

    # initialize -
    number_of_paths = size(paths.growth_rates, 2);
    total_score = 0.0;
    number_scored = 0;

    # main loop - score each path that has at least one jump episode day -
    for p ∈ 1:number_of_paths
        if any(paths.episodes[:, p])

            # the growth rates of this path -
            g = paths.growth_rates[:, p];

            # the autocorrelation of the absolute growth rates, and the kurtosis, of this path -
            acf_simulated, κ_simulated = _score_statistics(g, lags, "$candidate path $p");

            # the squared error at each lag -
            squared_errors = Array{Float64,1}(undef, length(lags));
            for i ∈ eachindex(lags)
                squared_errors[i] = (acf_observed[i] - acf_simulated[i])^2;
            end

            # the score of this path -
            acf_error = sum(squared_errors);
            κ_error = w_κ * (κ_observed - κ_simulated)^2;
            total_score += acf_error + κ_error;
            number_scored += 1;

            # An overflowing loss is different from a grid with no episode days -
            if !isfinite(total_score)
                throw(ArgumentError("$candidate path $p produced a nonfinite total score"))
            end
        end
    end

    # return -
    return (total_score, number_scored);
end

"""
    tune(model::MyJumpHiddenMarkovModel, growth_rates::Array{Float64,1}; ϵ_range = range(1e-4, 2.5e-2, length = 20),
        λ_range = range(10.0, 160.0, length = 16), number_of_paths::Int64 = 200, number_of_steps::Int64 = 0,
        w_κ::Float64 = 0.20, p_neg::Float64 = model.p_neg, N_tail::Int64 = model.N_tail, acf_lags::Int64 = 25,
        seed::Union{Int64,Nothing} = nothing) -> MyJumpHiddenMarkovModel

Search a grid of jump settings (`ϵ`, `λ`) for the pair whose simulated paths best match the data. For each pair, we simulate paths and
compare them with the data on two things: the autocorrelation of the absolute growth rates, and the excess kurtosis of the growth rates.
The tuned model gets the pair with the lowest mean score. The input model is not changed. If no pair produces a path with a jump episode, we warn
and return the first pair of the grid. Before any simulation, we check that every candidate value and the tail settings are valid jump settings.

### Arguments
- `model::MyJumpHiddenMarkovModel`: The model to tune. We copy it, and we do not change it
- `growth_rates::Array{Float64,1}`: At least two finite growth rates with varying magnitudes

### Returns
- `MyJumpHiddenMarkovModel`: A copy of `model` with the best `ϵ` and `λ`, and with the supplied `p_neg` and effective `N_tail`

### Optional Arguments
- `ϵ_range`: The candidate values of `ϵ`, the probability that a jump episode starts on a given day. Each value is between `0` and `1`. Default: `range(1e-4, 2.5e-2, length = 20)`
- `λ_range`: The candidate values of `λ`, the mean of the Poisson episode length, in trading days. Each value is finite and above `0`. Default: `range(10.0, 160.0, length = 16)`
- `number_of_paths::Int64`: The number of paths to simulate for each pair, at least `1`. Default: `200`
- `number_of_steps::Int64`: The number of days in each path, at least two. If `0`, we use the number of days in `growth_rates`. Default: `0`
- `w_κ::Float64`: The finite, nonnegative weight of the kurtosis error in the score. Default: `0.20`
- `p_neg::Float64`: The probability that a day of a jump episode is in the negative tail, between `0` and `1`. Default: `model.p_neg`
- `N_tail::Int64`: The number of states in each tail that a jump episode can reach, at least `1` and capped at the state count. Default: `model.N_tail`
- `acf_lags::Int64`: The positive number of lags of the autocorrelation. We shorten it if the paths or the data are too short. Default: `25`
- `seed::Union{Int64,Nothing}`: The seed of the global random number generator. If `nothing`, the generator is not reseeded. Default: `nothing`

### Example
```julia
model = JumpHMM.build(JumpHMM.MyJumpHiddenMarkovModel, (growth_rates = G, number_of_states = 100, ν = 5.0));
tuned = JumpHMM.tune(model, G; ϵ_range = range(1e-4, 5e-3, length = 3), λ_range = range(10.0, 160.0, length = 3),
    number_of_paths = 20, seed = 5660);
```
"""
function tune(model::MyJumpHiddenMarkovModel, growth_rates::Array{Float64,1}; ϵ_range = range(1e-4, 2.5e-2, length = 20),
    λ_range = range(10.0, 160.0, length = 16), number_of_paths::Int64 = 200, number_of_steps::Int64 = 0,
    w_κ::Float64 = 0.20, p_neg::Float64 = model.p_neg, N_tail::Int64 = model.N_tail, acf_lags::Int64 = 25,
    seed::Union{Int64,Nothing} = nothing)::MyJumpHiddenMarkovModel

    # check the settings before any simulation. Each comparison is false for NaN, so a NaN value is rejected -
    if (number_of_paths < 1)
        throw(ArgumentError("number_of_paths must be at least 1, got $(number_of_paths)"));
    end
    if (p_neg >= 0.0 && p_neg <= 1.0) == false
        throw(ArgumentError("p_neg must be between 0 and 1, got $(p_neg)"));
    end
    if (N_tail >= 1) == false
        throw(ArgumentError("N_tail must be at least 1, got $(N_tail)"));
    end

    # Use the same effective tail width as the single-asset builder -
    N_tail = min(N_tail, model.number_of_states)

    # Materialize each candidate list once so a single-use iterator survives validation -
    ϵ_range = collect(ϵ_range)
    λ_range = collect(λ_range)

    # Require a trigger candidate before consulting the fallback.
    if isempty(ϵ_range)
        throw(ArgumentError("ϵ_range must contain at least one candidate"))
    end

    # Each probability needs at least one duration candidate -
    if isempty(λ_range)
        throw(ArgumentError("λ_range must contain at least one candidate"))
    end

    # A negative penalty would reward a worse fit -
    if !isfinite(w_κ) || w_κ < 0
        throw(ArgumentError("w_κ must be finite and nonnegative"))
    end

    # Check every probability before drawing any paths -
    for ϵ_candidate ∈ ϵ_range

        # Check the supplied value before conversion -
        if !(ϵ_candidate isa Real && 0 <= ϵ_candidate <= 1)
            throw(ArgumentError("every value of ϵ_range must be between 0 and 1, got $(ϵ_candidate)"));
        end
    end

    # Require representable, positive Poisson means -
    for λ_candidate ∈ λ_range

        # The model stores the mean as a Float64 -
        if !(λ_candidate isa Real && isfinite(Float64(λ_candidate)) && Float64(λ_candidate) > 0.0)
            throw(ArgumentError("every value of λ_range must be finite and greater than 0, got $(λ_candidate)"));
        end
    end

    # simulate as many days as the data has, unless we were told otherwise -
    if (number_of_steps == 0)
        number_of_steps = length(growth_rates);
    end

    # Check the observed and requested horizons independently -
    if length(growth_rates) < 2
        throw(ArgumentError("growth_rates must have at least two observations"))
    end

    # A one-day path has no lag-one pair -
    if number_of_steps < 2
        throw(ArgumentError("number_of_steps must be zero or at least two"))
    end

    # Require a nonempty set of lags -
    if acf_lags < 1
        throw(ArgumentError("acf_lags must be positive"))
    end

    # the autocorrelation needs fewer lags than there are days -
    acf_lags = min(acf_lags, min(length(growth_rates), number_of_steps) - 1);
    lags = collect(1:acf_lags);

    # what the data looks like: autocorrelation of the absolute growth rates, and kurtosis -
    acf_observed, κ_observed = _score_statistics(growth_rates, lags, "growth_rates")

    # Seed only after the target and grid have passed all checks -
    if !isnothing(seed)
        Random.seed!(seed)
    end

    # initialize: until a pair scores, the best pair is the first pair of the grid -
    best_score = Inf;
    best_ϵ = first(ϵ_range);
    best_λ = first(λ_range);

    # main loop - try every pair, ϵ on the outside and λ on the inside -
    for ϵ_candidate ∈ ϵ_range
        for λ_candidate ∈ λ_range

            # a copy of the model with this pair -
            candidate = deepcopy(model);
            candidate.ϵ = Float64(ϵ_candidate);
            candidate.λ = Float64(λ_candidate);
            candidate.p_neg = p_neg;
            candidate.N_tail = N_tail;

            # simulate paths from the candidate, and score the paths that have a jump episode -
            paths = simulate(candidate, number_of_steps; number_of_paths = number_of_paths);
            (total_score, number_scored) = _score_candidate(paths, acf_observed, κ_observed, lags, w_κ;
                candidate = "ϵ=$ϵ_candidate, λ=$λ_candidate");

            # keep this pair if its mean score is the lowest so far -
            if (number_scored > 0)
                mean_score = total_score / number_scored;
                if (mean_score < best_score)
                    best_score = mean_score;
                    best_ϵ = Float64(ϵ_candidate);
                    best_λ = Float64(λ_candidate);
                end
            end
        end
    end

    # warn if no pair produced a path with a jump episode -
    if (isfinite(best_score) == false)
        @warn "tune: no candidate (ϵ, λ) produced any simulated paths with jumps. " *
              "Returning model with (ϵ=$(best_ϵ), λ=$(best_λ)) but this was not " *
              "data-driven. Consider increasing number_of_paths, number_of_steps, or ϵ_range."
    end

    # return a copy of the model with the best pair -
    tuned = deepcopy(model);
    tuned.ϵ = best_ϵ;
    tuned.λ = best_λ;
    tuned.p_neg = p_neg;
    tuned.N_tail = N_tail;
    return tuned;
end
