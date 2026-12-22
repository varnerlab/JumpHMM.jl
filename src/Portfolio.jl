"""
    _tune_portfolio_model(model::MyJumpHiddenMarkovModel, growth_rates::Array{Float64,1}, ϵ_range, λ_range,
        number_of_paths::Int64, number_of_steps::Int64, w_κ::Float64, p_neg::Union{Float64,Nothing},
        N_tail::Union{Int64,Nothing}, acf_lags::Int64, seed::Union{Int64,Nothing}) -> MyJumpHiddenMarkovModel

Tune one hidden Markov model of a portfolio with `tune`. If `p_neg` or `N_tail` is `nothing`, we use the value that `model` holds.
Every other argument goes to `tune` as it is.

### Arguments
- `model::MyJumpHiddenMarkovModel`: The model to tune
- `growth_rates::Array{Float64,1}`: The growth rates of the data
- `ϵ_range`: The candidate values of `ϵ`
- `λ_range`: The candidate values of `λ`
- `number_of_paths::Int64`: The number of paths to simulate for each candidate pair
- `number_of_steps::Int64`: The number of days of each simulated path, or `0` for the number of days of the data
- `w_κ::Float64`: The weight of the kurtosis error in the score
- `p_neg::Union{Float64,Nothing}`: The probability that a day of a jump episode is in the negative tail, or `nothing` for `model.p_neg`
- `N_tail::Union{Int64,Nothing}`: The number of states in each tail that a jump episode can reach, or `nothing` for `model.N_tail`
- `acf_lags::Int64`: The number of lags of the autocorrelation
- `seed::Union{Int64,Nothing}`: The seed of the global random number generator, or `nothing` to leave it as it is

### Returns
- `MyJumpHiddenMarkovModel`: The tuned model

### Example
```julia
tuned = JumpHMM._tune_portfolio_model(model, G, [1e-4, 3e-3], [10.0, 100.0], 5, 0, 0.20, nothing, nothing, 25, 15);
```
"""
function _tune_portfolio_model(model::MyJumpHiddenMarkovModel, growth_rates::Array{Float64,1}, ϵ_range, λ_range,
    number_of_paths::Int64, number_of_steps::Int64, w_κ::Float64, p_neg::Union{Float64,Nothing},
    N_tail::Union{Int64,Nothing}, acf_lags::Int64, seed::Union{Int64,Nothing})::MyJumpHiddenMarkovModel

    # use the tail settings of the model, unless we were given others -
    model_p_neg = model.p_neg;
    if (isnothing(p_neg) == false)
        model_p_neg = p_neg;
    end
    model_N_tail = model.N_tail;
    if (isnothing(N_tail) == false)
        model_N_tail = N_tail;
    end

    # return -
    return tune(model, growth_rates; ϵ_range = ϵ_range, λ_range = λ_range, number_of_paths = number_of_paths,
        number_of_steps = number_of_steps, w_κ = w_κ, p_neg = model_p_neg, N_tail = model_N_tail, acf_lags = acf_lags,
        seed = seed);
end

"""
    tune(portfolio::MyPortfolioModel, prices::Array{Float64,2}; tickers_map::Union{Dict{String,Int64},Nothing} = nothing,
        market_col::Union{Int64,Nothing} = nothing, ϵ_range = range(1e-4, 2.5e-2, length = 20),
        λ_range = range(10.0, 160.0, length = 16), number_of_paths::Int64 = 200, number_of_steps::Int64 = 0,
        w_κ::Float64 = 0.20, p_neg::Union{Float64,Nothing} = nothing, N_tail::Union{Int64,Nothing} = nothing,
        acf_lags::Int64 = 25, seed::Union{Int64,Nothing} = nothing) -> MyPortfolioModel

Tune the jump settings `ϵ` and `λ` of each hidden Markov model of a portfolio with `tune`, and return a new portfolio. We turn each price column
into growth rates with `portfolio.rf` and `portfolio.Δt`. The portfolio you give is not changed. The new portfolio shares every part that tuning
does not change with the portfolio you give.

What we tune depends on the dependence model of the portfolio. A copula portfolio tunes the hidden Markov model of each asset. A single-index
portfolio also tunes the market model. A hybrid portfolio tunes the model of each asset, then the market model, and then the models of the assets
that the hybrid model holds, in a second pass. A sector factor portfolio tunes the market model on the market prices, each sector model on its level
series, and each own model on its level series. We turn the level series into growth rates with `rf = 0.0`, because the level series were built with
`rf = 0.0`. The scales `ψ` of the own draws stay as they are. A general factor portfolio tunes on the stored factor coordinates and nonzero own residuals.

We visit the models of the assets in the order of the `marginals` dictionary. Without a `seed`, this order sets which random numbers each model draws.

### Arguments
- `portfolio::MyPortfolioModel`: The portfolio to tune
- `prices::Array{Float64,2}`: The prices, one row per day. The columns are the ones the portfolio was built from

### Returns
- `MyPortfolioModel`: The tuned portfolio

### Optional Arguments
- `tickers_map::Union{Dict{String,Int64},Nothing}`: The column of each ticker in `prices`. If `nothing`, we use `portfolio.tickers_map`. Default: `nothing`
- `market_col::Union{Int64,Nothing}`: The column of the market in `prices`. If `nothing`, we use the column of `portfolio.market_ticker`. Default: `nothing`
- `ϵ_range`: The candidate values of `ϵ`, the probability that a jump episode starts on a given day. Default: `range(1e-4, 2.5e-2, length = 20)`
- `λ_range`: The candidate values of `λ`, the mean of the Poisson episode length, in trading days. Default: `range(10.0, 160.0, length = 16)`
- `number_of_paths::Int64`: The number of paths to simulate for each candidate pair, at least `1`. Default: `200`
- `number_of_steps::Int64`: The number of days of each simulated path. If `0`, we use the number of days of the data. Default: `0`
- `w_κ::Float64`: The weight of the kurtosis error in the score. Default: `0.20`
- `p_neg::Union{Float64,Nothing}`: The probability that a day of a jump episode is in the negative tail. If `nothing`, each model keeps its own value. Default: `nothing`
- `N_tail::Union{Int64,Nothing}`: The number of states in each tail that a jump episode can reach. If `nothing`, each model keeps its own value. Default: `nothing`
- `acf_lags::Int64`: The number of lags of the autocorrelation. We shorten it if the data is too short. Default: `25`
- `seed::Union{Int64,Nothing}`: The seed of the global random number generator, set before each model is tuned. If `nothing`, the generator is not reseeded. Default: `nothing`

### Example
```julia
tuned = JumpHMM.tune(portfolio, P; ϵ_range = [1e-4, 3e-3], λ_range = [10.0, 100.0], number_of_paths = 5, seed = 15);
```
"""
function tune(portfolio::MyPortfolioModel, prices::Array{Float64,2}; tickers_map::Union{Dict{String,Int64},Nothing} = nothing,
    market_col::Union{Int64,Nothing} = nothing, ϵ_range = range(1e-4, 2.5e-2, length = 20),
    λ_range = range(10.0, 160.0, length = 16), number_of_paths::Int64 = 200, number_of_steps::Int64 = 0,
    w_κ::Float64 = 0.20, p_neg::Union{Float64,Nothing} = nothing, N_tail::Union{Int64,Nothing} = nothing,
    acf_lags::Int64 = 25, seed::Union{Int64,Nothing} = nothing)::MyPortfolioModel

    # check the number of paths -
    if (number_of_paths < 1)
        throw(ArgumentError("number_of_paths must be at least 1, got $(number_of_paths)"));
    end

    # initialize - use the stored columns unless we were given others -
    col_map = portfolio.tickers_map;
    if (isnothing(tickers_map) == false)
        col_map = tickers_map;
    end
    rf = portfolio.rf;
    Δt = portfolio.Δt;
    dep = portfolio.dependence;

    # the column of the market: the given one, or the stored one if the portfolio has a market -
    mcol = market_col;
    if (isnothing(mcol) == true && isempty(portfolio.market_ticker) == false)
        if (haskey(col_map, portfolio.market_ticker) == true)
            mcol = col_map[portfolio.market_ticker];
        end
    end

    # tune the hidden Markov model of each asset on its price column, in the order of the marginals dictionary.
    # The own models of a sector factor model are tuned below -
    tuned_marginals = Dict{String,MyJumpHiddenMarkovModel}();
    if !(dep isa Union{MySectorFactorModel,MyGeneralFactorModel})
        for (ticker, model) ∈ portfolio.marginals
            growth_rates = excess_growth_rates(prices[:, col_map[ticker]]; rf = rf, Δt = Δt);
            tuned_marginals[ticker] = _tune_portfolio_model(model, growth_rates, ϵ_range, λ_range, number_of_paths,
                number_of_steps, w_κ, p_neg, N_tail, acf_lags, seed);
        end
    end

    # tune the market model of a dependence model that has one, if we know the market column; otherwise keep it -
    market_tuned = nothing;
    if (isa(dep, MySingleIndexDependenceModel) || isa(dep, MyHybridSingleIndexDependenceModel) || isa(dep, MySectorFactorModel))
        market_tuned = dep.market_model;
        if (isnothing(mcol) == false)
            market_growth_rates = excess_growth_rates(prices[:, mcol]; rf = rf, Δt = Δt);
            market_tuned = _tune_portfolio_model(dep.market_model, market_growth_rates, ϵ_range, λ_range, number_of_paths,
                number_of_steps, w_κ, p_neg, N_tail, acf_lags, seed);
        end
    end

    # single index: a new model with the tuned market model, and everything else shared -
    if (isa(dep, MySingleIndexDependenceModel) == true)
        tuned_dep = MySingleIndexDependenceModel();
        tuned_dep.α = dep.α;
        tuned_dep.β = dep.β;
        tuned_dep.σ_ε = dep.σ_ε;
        tuned_dep.residuals = dep.residuals;
        tuned_dep.residual_method = dep.residual_method;
        tuned_dep.market_model = market_tuned;
        dep = tuned_dep;
    end

    # hybrid: tune the models of the assets that the hybrid model holds, in a second pass after the market, in the order of its
    # marginals dictionary. These tuned models are separate from the tuned marginals of the portfolio -
    if (isa(dep, MyHybridSingleIndexDependenceModel) == true)
        tuned_hybrid_marginals = Dict{String,MyJumpHiddenMarkovModel}();
        for (ticker, model) ∈ dep.marginals
            growth_rates = excess_growth_rates(prices[:, col_map[ticker]]; rf = rf, Δt = Δt);
            tuned_hybrid_marginals[ticker] = _tune_portfolio_model(model, growth_rates, ϵ_range, λ_range, number_of_paths,
                number_of_steps, w_κ, p_neg, N_tail, acf_lags, seed);
        end

        # a new model with the tuned market model and the tuned models of the assets, and everything else shared -
        tuned_dep = MyHybridSingleIndexDependenceModel();
        tuned_dep.α = dep.α;
        tuned_dep.β = dep.β;
        tuned_dep.r² = dep.r²;
        tuned_dep.σ_market = dep.σ_market;
        tuned_dep.μ_asset = dep.μ_asset;
        tuned_dep.σ²_ε = dep.σ²_ε;
        tuned_dep.marginals = tuned_hybrid_marginals;
        tuned_dep.copula = dep.copula;
        tuned_dep.market_model = market_tuned;
        tuned_dep.tickers = dep.tickers;
        tuned_dep.r2_preserve_threshold = dep.r2_preserve_threshold;
        tuned_dep.idiosyncratic_floor = dep.idiosyncratic_floor;
        dep = tuned_dep;
    end

    # sector factor: tune each sector model and each own model on its level series, with rf = 0.0, because we built the levels with rf = 0.0 -
    if (isa(dep, MySectorFactorModel) == true)
        sector_models = Array{MyJumpHiddenMarkovModel,1}();
        for s ∈ eachindex(dep.sector_models)
            sector_growth_rates = excess_growth_rates(dep.sector_levels[:, s]; rf = 0.0, Δt = Δt);
            push!(sector_models, _tune_portfolio_model(dep.sector_models[s], sector_growth_rates, ϵ_range, λ_range,
                number_of_paths, number_of_steps, w_κ, p_neg, N_tail, acf_lags, seed));
        end
        own_models = Array{MyJumpHiddenMarkovModel,1}();
        for i ∈ eachindex(dep.tickers)
            own_growth_rates = excess_growth_rates(dep.own_levels[:, i]; rf = 0.0, Δt = Δt);
            push!(own_models, _tune_portfolio_model(dep.own_models[i], own_growth_rates, ϵ_range, λ_range,
                number_of_paths, number_of_steps, w_κ, p_neg, N_tail, acf_lags, seed));
            tuned_marginals[dep.tickers[i]] = own_models[i];
        end

        # a new model with the tuned hidden Markov models, and everything else shared. We do not recompute ψ -
        tuned_dep = MySectorFactorModel();
        tuned_dep.tickers = dep.tickers;
        tuned_dep.sector = dep.sector;
        tuned_dep.sectors = dep.sectors;
        tuned_dep.sector_index = dep.sector_index;
        tuned_dep.α = dep.α;
        tuned_dep.β = dep.β;
        tuned_dep.δ = dep.δ;
        tuned_dep.r² = dep.r²;
        tuned_dep.ψ = dep.ψ;
        tuned_dep.σ²_own = dep.σ²_own;
        tuned_dep.σ²_u = dep.σ²_u;
        tuned_dep.σ²_m = dep.σ²_m;
        tuned_dep.μ_m = dep.μ_m;
        tuned_dep.β_halflife = dep.β_halflife;
        tuned_dep.β_scale = dep.β_scale;
        tuned_dep.market_model = market_tuned;
        tuned_dep.sector_models = sector_models;
        tuned_dep.own_models = own_models;
        tuned_dep.sector_levels = dep.sector_levels;
        tuned_dep.own_levels = dep.own_levels;
        dep = tuned_dep;
    end

    # Fit the jump settings on the same coordinates and residuals as the component models.
    if dep isa MyGeneralFactorModel
        dep = deepcopy(dep)
        for j in eachindex(dep.factor_models)
            dep.factor_models[j] = _tune_portfolio_model(dep.factor_models[j], _generator_series(dep.Z[:, j], dep.factor_reversals[j]), ϵ_range, λ_range,
                number_of_paths, number_of_steps, w_κ, p_neg, N_tail, acf_lags, seed)
        end
        for (i, ticker) in enumerate(portfolio.tickers)
            if !isnothing(dep.own_models[i])
                dep.own_models[i] = _tune_portfolio_model(dep.own_models[i], _generator_series(dep.U[:, i], dep.own_reversals[i]), ϵ_range, λ_range,
                    number_of_paths, number_of_steps, w_κ, p_neg, N_tail, acf_lags, seed)
                tuned_marginals[ticker] = dep.own_models[i]
            end
        end
    end

    # build the tuned portfolio -
    tuned = MyPortfolioModel();
    tuned.tickers = portfolio.tickers;
    tuned.marginals = tuned_marginals;
    tuned.dependence = dep;
    tuned.tickers_map = portfolio.tickers_map;
    tuned.market_ticker = portfolio.market_ticker;
    tuned.rf = portfolio.rf;
    tuned.Δt = portfolio.Δt;

    # return -
    return tuned;
end

"""
    simulate(portfolio::MyPortfolioModel, number_of_steps::Int64; number_of_paths::Int64 = 1000,
        seed::Union{Int64,Nothing} = nothing) -> Dict{String,NamedTuple}

Simulate joint growth rates for each asset. The dependence model determines the meaning of the state and episode matrices.

- The default general factor model reports zero stock states. An episode marks a jump in the stock residual
  or a shared coordinate that contributes to the stock. The market has the states and episode flags of the first coordinate.
- A copula portfolio reorders each marginal path by the ranks of its copula draws. States and episodes retain the original order.
- Single-index and hybrid models return zero states and false episode flags. A hybrid path drops day one, leaving `number_of_steps - 1` days.
- A sector factor model reports zero stock states. A stock is in an episode if its market, sector or own model is in an episode.
  The market retains its own states and episode flags.

### Arguments
- `portfolio::MyPortfolioModel`: The fitted portfolio
- `number_of_steps::Int64`: The number of days to draw, at least three for a hybrid portfolio and at least one otherwise

### Returns
- `Dict{String,NamedTuple}`: One entry per asset, plus the market for the general and sector factor models. Each entry has one row per retained day and one column per path.
    - `growth_rates::Array{Float64,2}`: The simulated growth rates
    - `states::Array{Int64,2}`: The state on each day
    - `episodes::AbstractMatrix{Bool}`: The daily episode flags, stored as a `BitMatrix` for the general factor model

### Optional Arguments
- `number_of_paths::Int64`: The number of paths to simulate, at least `1`. Default: `1000`
- `seed::Union{Int64,Nothing}`: A seed repeats the joint draws. A sector portfolio uses a separate stream for each path and component, taking one parent seed from the caller only when `seed` is `nothing`. Other portfolios reseed the caller's stream when given an integer. Default: `nothing`

### Example
```julia
paths = JumpHMM.simulate(portfolio, 252; number_of_paths = 100, seed = 5660);
```
"""
function simulate(portfolio::MyPortfolioModel, number_of_steps::Int64; number_of_paths::Int64 = 1000,
    seed::Union{Int64,Nothing} = nothing)::Dict{String,NamedTuple}

    # check the number of days and the number of paths -
    if (number_of_steps < 1)
        throw(ArgumentError("number_of_steps must be at least 1, got $(number_of_steps)"));
    end
    if (number_of_paths < 1)
        throw(ArgumentError("number_of_paths must be at least 1, got $(number_of_paths)"));
    end

    # check the dependence model, before we touch the random number generator -
    dep = portfolio.dependence;
    is_known = (isa(dep, MyGaussianCopulaModel) || isa(dep, MyStudentTCopulaModel) || isa(dep, MyVineCopulaModel) ||
        isa(dep, MySingleIndexDependenceModel) || isa(dep, MyHybridSingleIndexDependenceModel) || isa(dep, MySectorFactorModel) || isa(dep, MyGeneralFactorModel));
    if (is_known == false)
        throw(ArgumentError("unsupported dependence model: $(typeof(dep))"));
    end

    # The hybrid model removes day one and estimates a variance from the retained observations.
    if dep isa MyHybridSingleIndexDependenceModel && number_of_steps < 3
        throw(ArgumentError("number_of_steps must be at least 3 for a hybrid portfolio"));
    end

    # Sector portfolios use separate component streams and leave the caller's seed alone.
    if !isnothing(seed) && !(dep isa MySectorFactorModel)
        Random.seed!(seed);
    end

    # initialize -
    tickers = portfolio.tickers;
    number_of_assets = length(tickers);
    results = Dict{String,NamedTuple}();

    # copula: simulate each asset on its own, then put its growth rates in the order the copula gives -
    if (isa(dep, MyGaussianCopulaModel) || isa(dep, MyStudentTCopulaModel) || isa(dep, MyVineCopulaModel))
        for ticker ∈ tickers
            results[ticker] = (growth_rates = Array{Float64,2}(undef, number_of_steps, number_of_paths),
                states = Array{Int64,2}(undef, number_of_steps, number_of_paths),
                episodes = Array{Bool,2}(undef, number_of_steps, number_of_paths));
        end
        for p ∈ 1:number_of_paths

            # draw the uniform numbers of every asset for this path -
            U = sample_dependence(dep, number_of_steps);
            for j ∈ 1:number_of_assets
                ticker = tickers[j];

                # one path of this asset: sort its growth rates, then place them by the ranks of the uniform numbers -
                path = simulate(portfolio.marginals[ticker], number_of_steps; number_of_paths = 1);
                sorted_growth_rates = sort(path.growth_rates[:, 1]);
                ranks = ordinalrank(U[:, j]);
                results[ticker].growth_rates[:, p] = sorted_growth_rates[ranks];
                results[ticker].states[:, p] = path.states[:, 1];
                results[ticker].episodes[:, p] = path.episodes[:, 1];
            end
        end

    # single index: the growth rates come from the dependence model, and the paths have no states or episodes -
    elseif (isa(dep, MySingleIndexDependenceModel) == true)
        for ticker ∈ tickers
            results[ticker] = (growth_rates = Array{Float64,2}(undef, number_of_steps, number_of_paths),
                states = zeros(Int64, number_of_steps, number_of_paths),
                episodes = fill(false, number_of_steps, number_of_paths));
        end
        for p ∈ 1:number_of_paths
            sample = sample_dependence(dep, number_of_steps);
            for j ∈ 1:number_of_assets
                results[tickers[j]].growth_rates[:, p] = sample[:, j];
            end
        end

    # hybrid: the same, but the sample has one day fewer -
    elseif (isa(dep, MyHybridSingleIndexDependenceModel) == true)
        number_of_days = number_of_steps - 1;
        for ticker ∈ dep.tickers
            results[ticker] = (growth_rates = Array{Float64,2}(undef, number_of_days, number_of_paths),
                states = zeros(Int64, number_of_days, number_of_paths),
                episodes = fill(false, number_of_days, number_of_paths));
        end
        for p ∈ 1:number_of_paths
            sample = sample_dependence(dep, number_of_steps);
            for j ∈ eachindex(dep.tickers)
                results[dep.tickers[j]].growth_rates[:, p] = sample[:, j];
            end
        end

    # Coordinate one is the market. Ignore exposures due only to regression roundoff.
    elseif dep isa MyGeneralFactorModel
        for ticker in vcat(tickers, portfolio.market_ticker)
            results[ticker] = (growth_rates = zeros(number_of_steps, number_of_paths),
                states = zeros(Int, number_of_steps, number_of_paths), episodes = falses(number_of_steps, number_of_paths))
        end
        # Convert loadings to typical contributions in the units of each stock.
        exposure = dep.A' * vcat(dep.Θ[2:end, :], dep.Δ)
        exposure .*= std(dep.Z; dims = 1)'
        tolerance = zeros(length(tickers))

        # Compute a separate roundoff threshold for each stock.
        for i in eachindex(tickers)
            own = filter(isfinite, dep.U[:, i])
            scale = max(norm(view(exposure, :, i)), std(own))
            tolerance[i] = 32 * eps(Float64) * scale
        end
        for p in 1:number_of_paths
            draw = sample_dependence(dep, number_of_steps)
            market = results[portfolio.market_ticker]
            market.growth_rates[:, p] = draw.factors[:, 1]
            market.states[:, p] = draw.factor_states[:, 1]
            market.episodes[:, p] = draw.factor_episodes[:, 1]
            for (i, ticker) in enumerate(tickers)
                results[ticker].growth_rates[:, p] = draw.G[:, i]
                flags = view(results[ticker].episodes, :, p)
                flags .= draw.own_episodes[:, i]
                for j in axes(exposure, 1)

                    # Only a measurable contribution can flag an asset episode.
                    if abs(exposure[j, i]) > tolerance[i]
                        flags .|= view(draw.factor_episodes, :, j)
                    end
                end
            end
        end

    # Use the parent seed and path index to identify the random streams of each sector portfolio.
    elseif dep isa MySectorFactorModel

        # An unseeded call consumes one seed from the caller's stream.
        if isnothing(seed)
            seed = rand(Int64);
        end

        # Allocate one output for each asset and for the market.
        for ticker ∈ vcat(tickers, portfolio.market_ticker)
            results[ticker] = (growth_rates = Array{Float64,2}(undef, number_of_steps, number_of_paths),
                states = zeros(Int64, number_of_steps, number_of_paths),
                episodes = fill(false, number_of_steps, number_of_paths));
        end

        # Isolate the component seeds even if a generator rejects a draw.
        caller_state = copy(Random.default_rng());

        # Restore the caller stream on both success and failure.
        try

            # Generate the market and all stocks jointly for each path.
            for p ∈ 1:number_of_paths

                # Simulate and combine the sector, residual and market components.
                draws = _sector_draws(dep, number_of_steps, seed, p);
                sample = compose(dep, draws);

                # Assign each stock its own column of the joint draw.
                for j ∈ eachindex(dep.tickers)

                    # Stock states remain zero because each stock combines several generators.
                    results[dep.tickers[j]].growth_rates[:, p] = sample.G[:, j];
                    results[dep.tickers[j]].episodes[:, p] = sample.name_episodes[:, j];
                end

                # The market has a single generator with its own states.
                results[portfolio.market_ticker].growth_rates[:, p] = draws.g_m;
                results[portfolio.market_ticker].states[:, p] = draws.m_states;
                results[portfolio.market_ticker].episodes[:, p] = draws.episodes;
            end
        finally

            # Resume the stream after any unseeded parent draw.
            copy!(Random.default_rng(), caller_state);
        end
    end

    # return -
    return results;
end

"""
    validate(portfolio::MyPortfolioModel, prices::Array{Float64,2}; tickers_map::Union{Dict{String,Int64},Nothing} = nothing,
        number_of_paths::Int64 = 1000, α::Float64 = 0.05, acf_lags::Int64 = 25,
        seed::Union{Int64,Nothing} = nothing) -> Dict{String,MyValidationReportModel}

A general factor portfolio validates each nonzero stock residual against its fitted training series. A sector factor portfolio
validates each own model on its level series with `rf = 0.0`. Both use the stored fit and visit stocks in ticker order.

Other portfolios validate each asset against the growth rates of its price column using `portfolio.rf` and `portfolio.Δt`.
These models visit assets in the order of the `marginals` dictionary. Without a `seed`, the visit order sets which numbers each model draws.

### Arguments
- `portfolio::MyPortfolioModel`: The portfolio to validate
- `prices::Array{Float64,2}`: The prices, one row per day. The columns are the ones the portfolio was built from

### Returns
- `Dict{String,MyValidationReportModel}`: One report per validated model, keyed by ticker

### Optional Arguments
- `tickers_map::Union{Dict{String,Int64},Nothing}`: The column of each ticker in `prices`. If `nothing`, we use `portfolio.tickers_map`. Default: `nothing`
- `number_of_paths::Int64`: The number of paths to simulate for each asset, at least `1`. Default: `1000`
- `α::Float64`: The cutoff for the independent-sample diagnostics, strictly between zero and one. A path passes when its p-value exceeds `α`. Serial dependence can change the pass rate. Default: `0.05`
- `acf_lags::Int64`: The number of lags of the autocorrelation. We shorten it if the data is too short. Default: `25`
- `seed::Union{Int64,Nothing}`: The seed of the global random number generator, set before each asset is validated. If `nothing`, the generator is not reseeded. Default: `nothing`

### Example
```julia
reports = JumpHMM.validate(portfolio, P; number_of_paths = 100, seed = 18);
```
"""
function validate(portfolio::MyPortfolioModel, prices::Array{Float64,2}; tickers_map::Union{Dict{String,Int64},Nothing} = nothing,
    number_of_paths::Int64 = 1000, α::Float64 = 0.05, acf_lags::Int64 = 25,
    seed::Union{Int64,Nothing} = nothing)::Dict{String,MyValidationReportModel}

    # Check the cutoff even when every stock residual is deterministic.
    _check_significance(α);

    # check the number of paths -
    if (number_of_paths < 1)
        throw(ArgumentError("number_of_paths must be at least 1, got $(number_of_paths)"));
    end

    # initialize - use the stored columns unless we were given others -
    col_map = portfolio.tickers_map;
    if (isnothing(tickers_map) == false)
        col_map = tickers_map;
    end
    dep = portfolio.dependence;
    reports = Dict{String,MyValidationReportModel}();

    # sector factor: check each own model on its level series -
    if (isa(dep, MySectorFactorModel) == true)
        for i ∈ eachindex(dep.tickers)
            growth_rates = excess_growth_rates(dep.own_levels[:, i]; rf = 0.0, Δt = portfolio.Δt);
            reports[dep.tickers[i]] = validate(dep.own_models[i], growth_rates; number_of_paths = number_of_paths, α = α,
                acf_lags = acf_lags, seed = seed);
        end
    elseif dep isa MyGeneralFactorModel
        for (i, ticker) in enumerate(portfolio.tickers)
            if !isnothing(dep.own_models[i])
                reports[ticker] = validate(dep.own_models[i], _generator_series(dep.U[:, i], dep.own_reversals[i]); number_of_paths = number_of_paths,
                    α = α, acf_lags = acf_lags, seed = seed)
            end
        end
    else
        # every other dependence model: check the hidden Markov model of each asset on its price column, in the order of the
        # marginals dictionary. Without a seed, this order sets which random numbers each model draws -
        for (ticker, model) ∈ portfolio.marginals
            growth_rates = excess_growth_rates(prices[:, col_map[ticker]]; rf = portfolio.rf, Δt = portfolio.Δt);
            reports[ticker] = validate(model, growth_rates; number_of_paths = number_of_paths, α = α,
                acf_lags = acf_lags, seed = seed);
        end
    end

    # return -
    return reports;
end
