"""
    _magnitude_acf!(out, series, name)

Fill `out` with Pearson correlations of the two overlapping magnitude series.
Each side of every lag must contain at least two distinct magnitudes.
"""
function _magnitude_acf!(out, series, name::String = "growth_rates")

    # Widen signed integers before taking magnitudes, including the most negative integer -
    magnitude = abs.(Float64.(series))

    # The shortest left and right segments are contained in all smaller-lag segments -
    n = length(magnitude)
    left = view(magnitude, 1:n-length(out))
    right = view(magnitude, length(out)+1:n)

    # Neither side of the lagged correlation can be constant.
    if minimum(left) == maximum(left) || minimum(right) == maximum(right)
        throw(ArgumentError("$name must have varying magnitudes on both sides of every lag"))
    end

    # Compute the correlation between two windows displaced by k days -
    for k in eachindex(out)
        out[k] = cor(view(magnitude, 1:n-k), view(magnitude, k+1:n))

        # An undefined path cannot be included in the average -
        if !isfinite(out[k])
            throw(ArgumentError("$name has an undefined magnitude correlation at lag $k"))
        end
    end
    return out
end

"""
    _log_pair(x, y)

Add two masses represented by their logarithms, including zero masses.
"""
function _log_pair(x::Float64, y::Float64)::Float64

    # Avoid subtracting two negative infinities when neither event can occur -
    if x == -Inf || y == -Inf
        return max(x, y)
    end
    return max(x, y) + log1p(exp(-abs(x - y)))
end

"""
    _log_total(values)

Return the logarithm of a sum of masses from their log values.
"""
function _log_total(values::Array{Float64,1})::Float64

    # An empty collection or an impossible event has zero mass -
    largest = maximum(values; init = -Inf)

    # A set of impossible states has zero total mass.
    if largest == -Inf
        return -Inf
    end

    # Scale all terms relative to the largest contributing term -
    total = 0.0

    # Add the rescaled masses.
    for value in values
        total += exp(value - largest)
    end
    return largest + log(total)
end

"""
    _episode_durations(ϵ, λ, horizon, tolerance)

Compute log probabilities for an ordinary transition and for each positive
episode duration. Pool the upper Poisson tail at the last represented duration.
"""
function _episode_durations(ϵ::Float64, λ::Float64, horizon::Int, tolerance::Float64)

    # A disabled trigger or zero Poisson mean always gives an ordinary transition -
    if ϵ == 0 || λ == 0
        return 0.0, Float64[]
    end

    # Both a missed trigger and a zero-day draw give an ordinary transition -
    ordinary = _log_pair(log1p(-ϵ), log(ϵ) - λ)
    duration = Poisson(λ)
    cutoff = max(1, Int(min(horizon, cquantile(duration, tolerance))))
    starts = [logpdf(duration, k) for k in 1:cutoff]
    starts[end] = logccdf(duration, cutoff - 1) # include every duration at least this long

    # Normalize positive durations independently of the tiny zero-day mass -
    starts .+= log(ϵ) + log(-expm1(-λ)) - _log_total(starts)
    return ordinary, starts
end

"""
    episode_log_scores(model, growth_rates; ϵ=model.ϵ, λ=model.λ, duration_tolerance=1e-12)

Return the one-day predictive log density of each observed growth rate under
the jump simulator. Use the same growth-rate units as the fitted model. Day
one uses the stationary state probabilities. Subsequent forecasts condition
on all preceding observations and integrate over ordinary days, episode starts
and unfinished episodes. For a chronological validation score, fit the model
on the training prefix, pass the complete series, and sum just the validation
days. Durations at least as long as the observed series are equivalent. On longer
series the filter can use a shorter cutoff, assigning at most `duration_tolerance`
of the Poisson probability to that cutoff from above it. The model must have `p_replay = 0.0`.
"""
function episode_log_scores(model::MyJumpHiddenMarkovModel, growth_rates::AbstractVector{<:Real};
        ϵ::Real=model.ϵ, λ::Real=model.λ, duration_tolerance::Real=1e-12)

    # Check the observed data before assigning the first day's density -
    if isempty(growth_rates) || !all(isfinite, growth_rates)
        throw(ArgumentError("growth_rates must contain at least one value and all must be finite"))
    end

    # The duration filter has no state for the contents of a replay buffer -
    if model.p_replay != 0
        throw(ArgumentError("the one-day scores require p_replay = 0.0"))
    end

    # Check the probability and the duration distribution -
    if !(0 <= ϵ <= 1 && isfinite(Float64(λ)) && λ >= 0)
        throw(ArgumentError("ϵ must lie in [0, 1] and λ must be finite and nonnegative"))
    end

    # Only a proper tail probability defines a truncation point -
    if !(0 < Float64(duration_tolerance) < 1)
        throw(ArgumentError("duration_tolerance must lie in (0, 1)"))
    end

    # A state in both tails receives mass from both signs -
    states = model.number_of_states
    tail = zeros(states)
    width = min(model.N_tail, states)
    tail[1:width] .+= model.p_neg / width
    tail[end-width+1:end] .+= (1 - model.p_neg) / width
    log_tail = log.(tail)

    # The first day starts in the stationary law with no forced days remaining -
    horizon = length(growth_rates)
    ordinary, starts = _episode_durations(Float64(ϵ), Float64(λ), horizon, Float64(duration_tolerance))
    eligible = log.(model.stationary)
    remaining = fill(-Inf, length(starts)) # entry r has r forced days still to come
    log_transition = log.(model.transition)
    predicted = similar(eligible)
    emission = similar(eligible)
    laws = [model.emission_μ[s] + model.emission_σ[s] * TDist(model.ν) for s in 1:states]
    scores = Vector{Float64}(undef, horizon)

    # Forecast each observed day before conditioning on its growth rate -
    for (day, value) in enumerate(growth_rates)

        # Evaluate the log density even if a state is unlikely under the forecast -
        for s in 1:states
            emission[s] = _emission_logpdf(laws[s], model, s, Float64(value))
        end

        # From day two on, either choose an ordinary transition or draw a forced tail state -
        if day > 1
            eligible_mass = _log_total(eligible)

            # Accumulate only incoming transitions with positive predictive mass -
            for s in 1:states
                predicted[s] = ordinary + _log_incoming(eligible, log_transition, s)
            end

            # A final forced day retains its state for tomorrow's ordinary transition -
            if !isempty(starts)
                final_day = _log_pair(remaining[1], eligible_mass + starts[1])
                predicted .= _log_pair.(predicted, final_day .+ log_tail)
                tail_density = _log_total(log_tail .+ emission)

                # After today's draw a spell of length r+1 has r days left -
                for r in 1:length(starts)-1
                    remaining[r] = tail_density + _log_pair(remaining[r+1], eligible_mass + starts[r+1])
                end
            end
            eligible .= predicted
        end

        # Combine forecast mass with emission density before scaling the posterior -
        eligible .+= emission
        scores[day] = _log_pair(_log_total(eligible), _log_total(remaining))

        # A finite predictive density is required to update the posterior.
        if !isfinite(scores[day])
            throw(ArgumentError("growth_rates has no representable predictive log density on day $day"))
        end
        eligible .-= scores[day]
        remaining .-= scores[day]
    end
    return scores
end

"""
    episode_acf_grid(model, validation, settings; lag_count=25, number_of_paths=100, seed=5660)

Compare the persistence of absolute growth rates under candidate (trigger probability,
mean duration) pairs. Fit `model` on earlier observations and supply at least
`lag_count + 2` later observations. For each pair, simulate full paths of the
validation length and average the sample correlation at each lag. Return the
observed curve, the simulated mean curve and their mean absolute difference for
each pair, in the supplied order. Every path contributes, including paths without
an episode. With several validation periods, refit the ordinary states before
each period and rank settings by their average error. Each pair starts from the
same `seed`. The caller's random stream is restored when scoring ends.
"""
function episode_acf_grid(model::MyJumpHiddenMarkovModel, validation::AbstractVector{<:Real}, settings;
        lag_count::Int=25, number_of_paths::Int=100, seed::Int=5660)

    # Check that every correlation has at least two pairs -
    if !(1 <= lag_count <= length(validation) - 2)
        throw(ArgumentError("lag_count must leave at least two pairs per lag"))
    end

    # At least one path must contribute to each mean curve -
    if number_of_paths < 1
        throw(ArgumentError("number_of_paths must be positive"))
    end

    # Reject extra parameters and malformed settings before drawing paths -
    candidates = collect(settings)

    # Check all settings before drawing any paths.
    for pair in candidates

        # A pair must supply exactly two numbers in the documented order -
        if !(pair isa Union{Tuple,NamedTuple,Pair,AbstractVector}) || length(pair) != 2 || !all(x isa Real for x in pair)
            throw(ArgumentError("each setting must be a pair of real values (ϵ, λ)"))
        end

        # Verify the trigger and the Poisson mean for every candidate -
        epsilon, duration = pair

        # Validate the trigger probability and the Poisson mean together.
        if !(0 <= epsilon <= 1 && isfinite(Float64(duration)) && duration >= 0)
            throw(ArgumentError("each pair needs ϵ in [0, 1] and finite nonnegative λ"))
        end
    end

    # Calculate the observed curve once for all candidates -
    rates = _score_rates(validation, "validation")
    observed = _magnitude_acf!(zeros(lag_count), rates, "validation")
    trial = deepcopy(model)
    sample_curve = similar(observed)
    rows = similar(candidates, NamedTuple)

    # Restart each setting from the same seed and restore the caller's stream even after an error -
    saved = copy(Random.default_rng())

    # Restore the input stream even when scoring raises an error.
    try

        # Accumulate the simulated curve for each setting in input order -
        for i in eachindex(candidates)
            epsilon, duration = candidates[i]
            trial.ϵ, trial.λ = epsilon, duration
            draws = simulate(trial, length(validation); number_of_paths, seed)
            simulated = zeros(lag_count)

            # A failed path would bias the estimate if it were simply discarded -
            for (index, path) in enumerate(eachcol(draws.growth_rates))
                name = "ϵ=$epsilon, λ=$duration, path $index"
                _magnitude_acf!(sample_curve, _score_rates(path, name), name)
                simulated .+= sample_curve ./ number_of_paths
            end

            # Keep a separate copy of the target with each candidate's error -
            rows[i] = (; epsilon, duration, observed_acf = copy(observed), simulated_acf = simulated,
                error = mean(abs.(simulated .- observed)))
        end
    finally
        copy!(Random.default_rng(), saved)
    end

    # Preserve a tuple of results when the caller supplied a tuple of settings -
    if settings isa Tuple
        return Tuple(rows)
    end
    return rows
end

"""
    episode_fit_score(model, growth_rates; ϵ=model.ϵ, λ=model.λ, lag_count=25,
                      number_of_paths=100, seed=5660, max_candidates=100000, condition_on_episode=true)

Score volatility clustering and excess kurtosis on the same simulated paths, at the length
of the supplied validation growth rates. For positive trigger probability and duration,
retain the first `number_of_paths` draws with a realized episode. Otherwise score ordinary
paths. Set `condition_on_episode=false` to score every draw, including paths without episodes.
The result gives both mean path statistics, their observed targets, the two absolute
errors (averaged over lags for clustering), and the number of paths examined.
The first batch starts from `seed` and later batches continue its stream. The
caller's random stream is restored when scoring ends.
"""
function episode_fit_score(model::MyJumpHiddenMarkovModel, growth_rates::AbstractVector{<:Real};
        ϵ::Real=model.ϵ, λ::Real=model.λ, lag_count::Int=25,
        number_of_paths::Int=100, seed::Int=5660, max_candidates::Int=100000, condition_on_episode::Bool=true)

    # Check the validation length and path budget -
    days = length(growth_rates)

    # Keep two observations on both sides of the largest lag.
    if !(1 <= lag_count <= days - 2)
        throw(ArgumentError("lag_count must leave at least two pairs per lag"))
    end

    # Allow at least as many candidates as requested paths -
    if !(1 <= number_of_paths <= max_candidates)
        throw(ArgumentError("number_of_paths must be positive and at most max_candidates"))
    end

    # Check the trigger probability and the duration -
    if !(0 <= ϵ <= 1 && isfinite(Float64(λ)) && λ >= 0)
        throw(ArgumentError("ϵ must lie in [0, 1] and λ must be finite and nonnegative"))
    end

    # Measure observed persistence and excess kurtosis in consistent units -
    rates = _score_rates(growth_rates, "growth_rates")
    observed_acf = _magnitude_acf!(zeros(lag_count), rates)
    observed_excess = kurtosis(rates)

    # The observed tail target must be defined.
    if !isfinite(observed_excess)
        throw(ArgumentError("growth_rates has undefined excess kurtosis"))
    end

    # A qualifying path needs an episode only under conditional scoring with active jumps -
    trial = deepcopy(model)
    trial.ϵ, trial.λ = ϵ, λ
    require_episode = condition_on_episode && ϵ > 0 && λ > 0
    kept = tried = 0
    sum_acf = zeros(lag_count)
    path_acf = similar(sum_acf)
    sum_excess = 0.0

    # Seed once and restore the caller's stream even when scoring fails -
    saved = copy(Random.default_rng())

    # Protect the input stream while sampling candidate paths.
    try
        Random.seed!(seed)

        # Draw complete batches until enough paths qualify or the budget is spent -
        while kept < number_of_paths && tried < max_candidates
            n = min(number_of_paths, max_candidates - tried)
            draws = simulate(trial, days; number_of_paths = n)

            # Score paths in the same order in which they were drawn -
            for j in 1:n
                tried += 1

                # Exclude paths without an episode only under the conditional criterion -
                if require_episode && !any(view(draws.episodes, :, j))
                    continue
                end

                # Include the candidate and path index in any diagnostic -
                name = "ϵ=$ϵ, λ=$λ, path $tried"
                path = _score_rates(view(draws.growth_rates, :, j), name)
                sum_acf .+= _magnitude_acf!(path_acf, path, name)
                sum_excess += kurtosis(path)

                # Reject a nonfinite contribution before increasing the accepted count -
                if !isfinite(sum_excess)
                    throw(ArgumentError("$name has undefined accumulated excess kurtosis"))
                end

                # Stop at the requested count even if this batch has more paths -
                kept += 1

                # Stop once the requested sample of qualifying paths is complete.
                if kept == number_of_paths
                    break
                end
            end
        end
    finally
        copy!(Random.default_rng(), saved)
    end

    # A candidate limit must never silently reduce the sample size -
    if kept != number_of_paths
        throw(ArgumentError("only $kept qualifying paths in $tried candidates"))
    end

    # Compare the averages of the path statistics with the observed targets -
    simulated_acf = sum_acf ./ kept
    mean_excess = sum_excess / kept
    return (; observed_acf, simulated_acf, observed_excess, mean_excess, kept, tried,
        acf_error = mean(abs.(simulated_acf .- observed_acf)), tail_error = abs(mean_excess - observed_excess))
end
