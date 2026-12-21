function _magnitude_acf!(out, series)
    magnitude = abs.(series)
    for k in eachindex(out)
        out[k] = cor(view(magnitude,1:length(series)-k),view(magnitude,k+1:length(series)))
    end
    return out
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
    isempty(growth_rates) && throw(ArgumentError("supply at least one growth rate"))
    all(isfinite, growth_rates) || throw(ArgumentError("growth rates must be finite"))
    model.p_replay == 0 || throw(ArgumentError("the one-day scores do not follow a replay buffer. Set p_replay to 0.0 on a copy of the model"))
    0 <= ϵ <= 1 || throw(ArgumentError("trigger probability must lie in [0, 1]"))
    isfinite(λ) && λ >= 0 || throw(ArgumentError("mean duration must be finite and nonnegative"))
    0 < duration_tolerance < 1 || throw(ArgumentError("duration tolerance must lie in (0, 1)"))

    states = model.number_of_states
    tail = zeros(states)
    width = min(model.N_tail, states)
    tail[1:width] .+= model.p_neg / width
    tail[end-width+1:end] .+= (1 - model.p_neg) / width
    duration = Poisson(λ)
    # A spell extending beyond the observed horizon has the same likelihood as one ending there.
    horizon = length(growth_rates)
    cutoff = ϵ == 0 || λ == 0 ? 0 : max(1,Int(min(horizon, cquantile(duration, duration_tolerance))))
    starts = [ϵ * pdf(duration, k) for k in 1:cutoff]
    if cutoff > 0
        starts[end] = ϵ * ccdf(duration, cutoff-1)
    end
    ordinary = 1 - sum(starts)

    eligible = copy(model.stationary)
    predicted = similar(eligible)
    # remaining[r] is posterior mass with r forced days still to come.
    remaining = zeros(cutoff)
    emission = similar(eligible)
    laws = [model.emission_μ[s] + model.emission_σ[s] * TDist(model.ν) for s in 1:states]
    scores = Vector{Float64}(undef, horizon)
    for (day, value) in enumerate(growth_rates)
        emission .= logpdf.(laws, value)
        offset = maximum(emission)
        emission .= exp.(emission .- offset)
        if day > 1
            eligible_mass = sum(eligible)
            mul!(predicted, transpose(model.transition), eligible)
            eligible .= ordinary .* predicted
            if cutoff > 0
                # A final forced day keeps its tail state for tomorrow's ordinary transition.
                final_day = remaining[1] + eligible_mass * starts[1]
                eligible .+= final_day .* tail
                tail_density = dot(tail, emission)
                for r in 1:cutoff-1
                    remaining[r] = tail_density * (remaining[r+1] + eligible_mass * starts[r+1])
                end
            end
        end
        eligible .*= emission
        density = sum(eligible) + sum(remaining)
        scores[day] = offset + log(density)
        eligible ./= density
        remaining ./= density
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
each period and rank settings by their average error.
"""
function episode_acf_grid(model::MyJumpHiddenMarkovModel, validation::AbstractVector{<:Real}, settings;
        lag_count::Int=25, number_of_paths::Int=100, seed::Int=5660)
    1 <= lag_count <= length(validation)-2 || throw(ArgumentError("each lag needs at least two pairs"))
    number_of_paths >= 1 || throw(ArgumentError("number_of_paths must be positive"))
    all(isfinite, validation) || throw(ArgumentError("validation observations must be finite"))
    observed = _magnitude_acf!(zeros(lag_count), validation)
    all(isfinite, observed) || throw(ArgumentError("validation magnitudes must vary at each lag"))
    trial = deepcopy(model)
    sample_curve = similar(observed)
    return map(settings) do (epsilon, duration)
        0 <= epsilon <= 1 || throw(ArgumentError("trigger probability must lie in [0, 1]"))
        isfinite(duration) && duration >= 0 || throw(ArgumentError("mean duration must be finite and nonnegative"))
        trial.ϵ, trial.λ = epsilon, duration
        draws = simulate(trial,length(validation); number_of_paths,seed)
        simulated = zeros(lag_count)
        for path in eachcol(draws.growth_rates)
            _magnitude_acf!(sample_curve,path)
            simulated .+= sample_curve ./ number_of_paths
        end
        return (;epsilon,duration,observed_acf=copy(observed),simulated_acf=simulated,
            error=mean(abs.(simulated .- observed)))
    end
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
"""
function episode_fit_score(model::MyJumpHiddenMarkovModel, growth_rates::AbstractVector{<:Real};
        ϵ::Real=model.ϵ, λ::Real=model.λ, lag_count::Int=25,
        number_of_paths::Int=100, seed::Int=5660, max_candidates::Int=100000, condition_on_episode::Bool=true)
    days = length(growth_rates)
    1 <= lag_count <= days-2 || throw(ArgumentError("each lag needs at least two pairs"))
    1 <= number_of_paths <= max_candidates || throw(ArgumentError("invalid path count or candidate limit"))
    all(isfinite, growth_rates) || throw(ArgumentError("growth rates must be finite"))
    0 <= ϵ <= 1 && isfinite(λ) && λ >= 0 || throw(ArgumentError("invalid episode settings"))
    observed_acf = _magnitude_acf!(zeros(lag_count), growth_rates)
    all(isfinite, observed_acf) || throw(ArgumentError("validation magnitudes must vary at each lag"))
    observed_excess = kurtosis(growth_rates)
    trial = deepcopy(model)
    trial.ϵ, trial.λ = ϵ, λ
    require_episode = condition_on_episode && ϵ > 0 && λ > 0
    kept = tried = batch = 0
    sum_acf = zeros(lag_count)
    path_acf = similar(sum_acf)
    sum_excess = 0.0
    while kept < number_of_paths && tried < max_candidates
        n = min(number_of_paths, max_candidates-tried)
        draws = simulate(trial, days; number_of_paths=n, seed=batch == 0 ? seed : nothing)
        batch += 1
        for j in 1:n
            tried += 1
            if require_episode && !any(view(draws.episodes,:,j))
                continue
            end
            path = view(draws.growth_rates,:,j)
            sum_acf .+= _magnitude_acf!(path_acf, path)
            sum_excess += kurtosis(path)
            kept += 1
            kept == number_of_paths && break
        end
    end
    kept == number_of_paths || throw(ArgumentError("only $kept qualifying paths in $tried candidates"))
    simulated_acf = sum_acf ./ kept
    mean_excess = sum_excess / kept
    return (; observed_acf, simulated_acf, observed_excess, mean_excess, kept, tried,
        acf_error=mean(abs.(simulated_acf .- observed_acf)), tail_error=abs(mean_excess-observed_excess))
end
