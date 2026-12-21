"""
    sample_dependence(model::MyGeneralFactorModel, days::Int; seed=nothing, initial_prices=nothing, rf=0.0)

Draw one joint market. The returned `factors` matrix contains the market,
economic and sector paths in fitted order. `G` contains the composed asset
rates and `U` their stock-specific draws. Each row is one day. The factor
state and episode matrices describe the independent coordinates before
mixing. Each own episode flag describes the corresponding stock residual.

With a positive starting price per stock, `prices` also includes the starting
row. Set `rf` to the continuously compounded rate subtracted during fitting.
Without starting prices, `prices` is `nothing`. A seed repeats the joint draw.

```julia
path = JumpHMM.sample_dependence(model, 252; seed = 5660, initial_prices = closing_prices)
```
"""
function sample_dependence(model::MyGeneralFactorModel, days::Int; seed::Union{Nothing,Int} = nothing,
    initial_prices::Union{Nothing,Vector{Float64}} = nothing, rf::Float64 = 0.0)::NamedTuple
    assets = size(model.Θ, 2)
    if days < 1
        throw(ArgumentError("days must be at least one"))
    end
    if !isnothing(initial_prices) && (length(initial_prices) != assets ||
        !all(isfinite, initial_prices) || minimum(initial_prices) <= 0 || !isfinite(rf))
        throw(ArgumentError("supply one finite positive initial price per asset and a finite rf"))
    end
    if !isnothing(seed)
        Random.seed!(seed)
    end

    # Draw the shared coordinates once for the whole panel.
    Z = zeros(days, length(model.factor_models))
    states = zeros(Int, size(Z))
    episodes = falses(size(Z))
    for j in axes(Z, 2)
        path = _generator_path(model.factor_models[j], model.factor_reversals[j], days)
        Z[:, j] = path.growth_rates
        states[:, j] = path.states
        episodes[:, j] = path.episodes
    end
    factors = Z * model.A' .+ model.μ'

    # Compose the asset rates with independent stock-specific draws.
    U = zeros(days, assets)
    own_episodes = falses(days, assets)
    for i in axes(U, 2)
        if !isnothing(model.own_models[i])
            path = _generator_path(model.own_models[i], model.own_reversals[i], days)
            U[:, i] = path.growth_rates
            own_episodes[:, i] = path.episodes
        end
    end
    loadings = vcat(model.Θ[2:end, :], model.Δ)
    G = factors * loadings .+ model.Θ[1, :]' .+ U
    prices = nothing
    if !isnothing(initial_prices)
        prices = zeros(days + 1, assets)
        for i in axes(G, 2)
            prices[:, i] = prices_from_growth_rates(G[:, i], initial_prices[i]; rf = rf, Δt = model.Δt)
        end
    end
    return (G = G, U = U, factors = factors, factor_states = states, factor_episodes = episodes,
        own_episodes = own_episodes, prices = prices)
end

# Draw one path of a factor coordinate or a stock-specific residual. With a reversal model, the generator
# draws shocks, and some days before day one are simulated and dropped so that the running total has settled.
function _generator_path(generator, reversal, days)
    if isnothing(reversal)
        path = simulate(generator, days; number_of_paths = 1)
        return (growth_rates = path.growth_rates[:, 1], states = path.states[:, 1], episodes = path.episodes[:, 1])
    end
    dropped = _reversal_start_days(reversal)
    path = simulate(generator, dropped + days; number_of_paths = 1)
    growth_rates = add_reversal(reversal, path.growth_rates[:, 1])
    kept = dropped+1:dropped+days
    return (growth_rates = growth_rates[kept], states = path.states[kept, 1], episodes = path.episodes[kept, 1])
end

# The training series that a generator describes: the observed series, or its shocks if it has a reversal model.
function _generator_series(series, reversal)
    observed = filter(isfinite, series)
    if isnothing(reversal)
        return observed
    end
    return remove_reversal(reversal, observed)
end

# Leading NaNs mark the period before an asset enters the panel. Refuse gaps after entry:
# joining separated observations would create fictitious one-day HMM transitions.
function _history_start(series, minimum_length)
    first_day = findfirst(!isnan, series)
    if isnothing(first_day) || length(series) - first_day + 1 < minimum_length
        throw(ArgumentError("each asset needs at least $minimum_length consecutive observations"))
    end
    if !all(isfinite, view(series, first_day:length(series)))
        throw(ArgumentError("only leading NaNs are allowed in a stock history"))
    end
    return first_day
end

# Fit every stock over its own contiguous history. Keep the joint solve for balanced panels.
function _fit_factor_loadings(design, response, starts)
    days, assets = size(response)
    if all(==(1), starts)
        if rank(design) != size(design, 2)
            throw(ArgumentError("factor design must have full column rank"))
        end
        loadings = design \ response
        return loadings, response - design * loadings
    end
    loadings = zeros(size(design, 2), assets)
    residuals = fill(NaN, days, assets)
    for i in eachindex(starts)
        rows = starts[i]:days
        X = view(design, rows, :)
        if rank(X) != size(X, 2)
            throw(ArgumentError("factor design must have full column rank over the history of asset $i"))
        end
        y = view(response, rows, i)
        loadings[:, i] = X \ y
        residuals[rows, i] = y - X * loadings[:, i]
    end
    return loadings, residuals
end

function _available_sector_factors(E, labels, starts)
    if all(==(1), starts)
        return sector_factors(E, labels)
    end
    sectors = sort(unique(labels))
    F = zeros(size(E, 1), length(sectors))
    for (s, label) in enumerate(sectors)
        counts = zeros(Int, size(E, 1))
        for i in _sector_members(labels, label)
            rows = starts[i]:size(E, 1)
            F[rows, s] .+= view(E, rows, i)
            counts[rows] .+= 1
        end
        if any(iszero, counts)
            throw(ArgumentError("sector $label needs at least one observed member on every factor date"))
        end
        F[:, s] ./= counts
    end
    return (; sectors, F)
end
