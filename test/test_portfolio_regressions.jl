
# Check the fitted location and variance in both hybrid scaling branches.
@testset "Hybrid residuals and controls (#31, #39)" begin

    # The stock moves are orthogonal to the alternating market moves.
    P = [2. 4.; 1. 2.; 2. 1.; 1. 2.; 2. 4.]
    Q = copy(P)
    Q[:, 2] .*= 2.0 .^ (0:4) # increase each log return by log(2)
    data = (prices = P, tickers = ["M", "A"], market = "M", number_of_states = 1, ν = 5.0, Δt = 1.0)
    T = JumpHMM.MyHybridSingleIndexDependenceModel

    # Compare the residual target and the marginal variance target.
    for threshold in (0.0, 0.8)

        # Common innovations isolate the location shift from the market and residual draws.
        settings = merge(data, (r2_preserve_threshold = threshold,))
        model = JumpHMM.build(T, settings)
        shifted = JumpHMM.build(T, merge(settings, (prices = Q,)))
        Random.seed!(267)
        x = JumpHMM.sample_dependence(model, 100)
        Random.seed!(267)
        y = JumpHMM.sample_dependence(shifted, 100)
        @test all(isfinite, x)
        @test std(x) > 0
        @test y - x ≈ fill(log(2.0), size(x))

        # A zero threshold selects the fitted residual variance even at zero market exposure.
        if threshold == 0.0
            @test var(x) ≈ var(JumpHMM.excess_growth_rates(P[:, 2]; Δt = 1.0))
        end
    end

    # Reject bad controls before generating any paths.
    for value in (NaN, Inf, -0.1, 1.1)
        @test_throws ArgumentError JumpHMM.build(T, merge(data, (r2_preserve_threshold = value,)))
        @test_throws ArgumentError JumpHMM.build(T, merge(data, (idiosyncratic_floor = value,)))
    end

    # Dropping the first day must leave enough days to estimate the sample variance.
    hybrid = JumpHMM.build(T, data)
    portfolio = JumpHMM.build(JumpHMM.MyPortfolioModel, merge(data, (dependence = T,)))
    state = copy(Random.default_rng())
    @test_throws ArgumentError JumpHMM.sample_dependence(hybrid, 2)
    @test_throws ArgumentError JumpHMM.simulate(portfolio, 2; number_of_paths = 1, seed = 5)
    @test rand() == rand(state)
    @test all(isfinite, JumpHMM.sample_dependence(hybrid, 3))
end

# Check the shared portfolio inputs and the conditions for an identifiable market regression.
@testset "Portfolio inputs (#26, #41, #46, #56, #57, #59)" begin

    # A portfolio must map each price column to exactly one ticker.
    P = [10. 50.; 11. 49.; 10. 51.; 9. 53.; 12. 50.]
    data = (prices = P, tickers = ["M", "A"], number_of_states = 2, ν = 5.0)
    T = JumpHMM.MyPortfolioModel
    copula = merge(data, (dependence = JumpHMM.MyGaussianCopulaModel,))
    @test_throws ArgumentError JumpHMM.build(T, merge(copula, (tickers = ["A", "A"],)))
    @test_throws ArgumentError JumpHMM.build(T, merge(copula, (prices = -P,)))
    @test_throws ArgumentError JumpHMM.build(T, merge(copula, (rf = Inf,)))

    # Reject nonpositive and nonfinite time steps before annualizing.
    for dt in (-1.0, 0.0, Inf, NaN)
        @test_throws ArgumentError JumpHMM.build(T, merge(copula, (Δt = dt,)))
    end

    # A perfect market tracker skips child validation, so the wrapper must check the cutoff.
    tracker = P[:, [1, 1]]
    factor = JumpHMM.build(T, merge(data, (prices = tracker, market = "M")))
    @test isempty(factor.marginals)
    @test_throws ArgumentError JumpHMM.validate(factor, tracker; α = NaN)

    # A copula cannot use a sector fit or a regression residual method.
    for options in ((sector = ["A"],), (sector_options = (misspelled = 1,),), (residual_method = :typo,))
        @test_throws ArgumentError JumpHMM.build(T, merge(copula, options))
    end

    # The single index needs a market and at least one stock.
    S = JumpHMM.MySingleIndexDependenceModel
    @test_throws ArgumentError JumpHMM.build(T, merge(data, (prices = P[:, 1:1], tickers = ["M"], market = "M", dependence = S)))
    repeated = (prices = P[:, [1, 2, 2]], tickers = ["M", "A", "A"], market = "M", number_of_states = 2, ν = 5.0)
    @test_throws ArgumentError JumpHMM.build(JumpHMM.MyHybridSingleIndexDependenceModel, repeated)

    # Regression and generator must use the same finite history with an identifiable market slope.
    inputs = (growth_rates = hcat([1.0, 2, 4]), market_growth_rates = [1.0, 2, 3], number_of_states = 2, ν = 5.0)
    prices = [100.0, 99, 101, 102]
    @test_throws ArgumentError JumpHMM.build(S, merge(inputs, (growth_rates = hcat([1.0, NaN, 2]),)))
    @test_throws ArgumentError JumpHMM.build(S, merge(inputs, (market_growth_rates = [1.0, Inf, 2], market_prices = prices)))
    @test_throws ArgumentError JumpHMM.build(S, merge(inputs, (market_growth_rates = fill(0.1, 3), market_prices = prices)))
    @test_throws ArgumentError JumpHMM.build(S, merge(inputs, (market_prices = prices[1:3],)))
    @test_throws ArgumentError JumpHMM.build(S, merge(inputs, (market_prices = prices,)))
end

# Check sector fits with supplied generators and draws assembled from separate paths.
@testset "Sector fits and composition (#33, #41–43, #45, #57–58)" begin

    # Two assets share a sector shock, and the market has a nonzero mean.
    rng = Xoshiro(13)
    market = 2 .+ randn(rng, 300)
    assets = market .+ randn(rng, 300) .+ randn(rng, 300, 2)
    P = 100 .* exp.(cumsum(hcat(market, assets), dims = 1) ./ 252) # convert annual rates to daily changes
    labels = ["S", "S"]
    scales = [0.5, 0.0]
    data = (prices = P, market = "M", tickers = ["M", "A", "B"], sector = labels, number_of_states = 5, ν = 5.0)
    T = JumpHMM.MySectorFactorModel
    model = JumpHMM.build(T, merge(data, (β_scale = scales, β_halflife = 1.0)))
    rates = JumpHMM.excess_growth_rates(P[:, 1])
    drift = (0.5^2 / 3) * (var(rates) + mean(rates)^2) # a one-day half-life gives a/(2-a) = 1/3
    @test drift + model.ψ[1]^2 * model.σ²_u[1] ≈ model.σ²_own[1]
    @test JumpHMM.own_scales(model) == model.ψ
    draws = JumpHMM.sample_draws(model, 8; seed = 2)
    one = JumpHMM.compose_name(model, draws, 1)
    expected = model.α[1] .+ one.β_path .* draws.g_m .+ model.δ[1] .* draws.F[:, 1] .+ model.ψ[1] .* draws.E[:, 1]
    @test one.g ≈ expected

    # The portfolio must retain its original asset list, market and price columns.
    @test_throws ArgumentError JumpHMM.build(T, merge(data, (tickers = ["M", "A", "A"],)))

    # Nested options cannot redefine the portfolio.
    for options in ((market = "A",), (tickers = ["M", "B", "A"],), (prices = P[:, [1, 3, 2]],), (sector = labels,))
        @test_throws ArgumentError JumpHMM.build(JumpHMM.MyPortfolioModel, merge(data, (dependence = T, sector_options = options)))
    end

    # Prefit generators do not remove the need for identifiable regressions or valid settings.
    given = merge(data, (market_model = model.market_model, sector_models = model.sector_models, own_models = model.own_models))
    constant = copy(P)
    constant[:, 1] .= 100.0
    @test_throws ArgumentError JumpHMM.build(T, merge(given, (prices = constant,)))

    # Validate all settings before inspecting any supplied generator.
    for settings in ((ν = NaN,), (number_of_states = 0,), (min_obs = 1,), (intercept_pull = Inf,), (β_halflife = Inf,),
        (β_scale = [-0.1, 0.0],), (β_scale = [0.0, NaN],))
        @test_throws ArgumentError JumpHMM.build(T, merge(given, settings))
    end

    # Check the same domains when changing coefficients or composing a single asset.
    @test_throws ArgumentError JumpHMM.with_parameters(model; α = [NaN, 0.0])
    @test_throws ArgumentError JumpHMM.with_parameters(model; β_halflife = Inf)
    @test_throws ArgumentError JumpHMM.compose_name(model, draws, 1; α = Inf)
    @test_throws ArgumentError JumpHMM.compose_name(model, draws, 1; β_scale = -0.1)
    @test_throws ArgumentError JumpHMM.own_scale(1.0, 0.0, 0.0)
    @test_throws ArgumentError JumpHMM.own_scale(1.0, 1.0, NaN)

    # Check every layer before singleton dimensions can broadcast across dates.
    for layer in ((episodes = [true],), (own_episodes = trues(1, 2),), (sector_episodes = trues(1, 1),),
        (Z = zeros(8, 3),), (F = zeros(8, 2),), (E = zeros(8, 3),), (m_states = [1],))
        @test_throws ArgumentError JumpHMM.compose(model, merge(draws, layer))
    end

    # Reusing the caller's input buffers leaves the fitted sector and drift unchanged.
    scales[1] = 0.0
    labels[1] = "T"
    @test model.sector == ["S", "S"]
    @test model.β_scale == [0.5, 0.0]
    @test JumpHMM.compose_name(model, draws, 1) == one
end

# Check ownership of the caller's stream and separation of sector portfolio paths.
@testset "Sector portfolio seeds (#37, #38)" begin

    # Use two stocks with positive covariance after removing the market.
    rng = Xoshiro(13)
    market = randn(rng, 300)
    assets = market .+ randn(rng, 300) .+ randn(rng, 300, 2)
    P = 100 .* exp.(cumsum(hcat(market, assets), dims = 1) ./ 252) # convert annual rates to daily changes
    data = (prices = P, market = "M", tickers = ["M", "A", "B"], sector = ["S", "S"], number_of_states = 5, ν = 5.0)
    portfolio = JumpHMM.build(JumpHMM.MyPortfolioModel, merge(data, (dependence = JumpHMM.MySectorFactorModel,)))

    # An unseeded call draws one parent seed and restores the stream after that draw.
    Random.seed!(4)
    first = JumpHMM.simulate(portfolio, 20; number_of_paths = 2)
    after = rand()
    Random.seed!(4)
    @test JumpHMM.simulate(portfolio, 20; number_of_paths = 2) == first
    Random.seed!(4)
    rand(Int64)
    @test rand() == after

    # These parent seeds formerly repeated a whole path in two calls of 1,000 paths each.
    state = copy(Random.default_rng())
    a = JumpHMM.simulate(portfolio, 20; number_of_paths = 1000, seed = 128)
    b = JumpHMM.simulate(portfolio, 20; number_of_paths = 1000, seed = 129)
    @test rand() == rand(state)

    # The market and each stock must differ across these two paths.
    for ticker in keys(a)
        @test a[ticker].growth_rates[:, 751] != b[ticker].growth_rates[:, 104]
    end

    # A shorter simulation with the same parent seed keeps its first path.
    repeated = JumpHMM.simulate(portfolio, 20; number_of_paths = 1, seed = 128)
    @test repeated["M"].growth_rates[:, 1] == a["M"].growth_rates[:, 1]
end
