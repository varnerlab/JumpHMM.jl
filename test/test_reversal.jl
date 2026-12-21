@testset "reversal model" begin
    rng = Xoshiro(71)
    shocks = randn(rng, 3000)
    truth = JumpHMM.build(JumpHMM.MyReversalModel, (μ = 0.3, a = -0.1, κ = 0.02, ρ = 0.95))

    # adding the reversal and then removing it gives the shocks back -
    g = JumpHMM.add_reversal(truth, shocks; first_growth_rate = 1.1)
    @test length(g) == 3000
    back = JumpHMM.remove_reversal(truth, [1.1; g])
    @test back ≈ shocks

    # the first two days by hand -
    @test g[1] ≈ 0.3 + (-0.1) * (1.1 - 0.3) - 0.02 * (1.1 - 0.3) + shocks[1]
    pull = 0.95 * (1.1 - 0.3) + (g[1] - 0.3)
    @test g[2] ≈ 0.3 + (-0.1) * (g[1] - 0.3) - 0.02 * pull + shocks[2]

    # without a lag-one term and a pull, the growth rate is the mean plus the shock -
    none = JumpHMM.build(JumpHMM.MyReversalModel, (μ = 0.3, a = 0.0, κ = 0.0, ρ = 0.95))
    @test JumpHMM.add_reversal(none, shocks) ≈ 0.3 .+ shocks

    # the variance ratio is one for independent days, on average, after the finite-sample correction -
    ratios = [JumpHMM.variance_ratio(randn(rng, 2000), 63) for _ ∈ 1:400]
    @test abs(mean(ratios) - 1.0) < 0.03
    @test JumpHMM.variance_ratio(g, 63) < 0.85
    @test_throws ArgumentError JumpHMM.variance_ratio(g, 0)
    @test_throws ArgumentError JumpHMM.variance_ratio(g, 3000)

    # a joint fit recovers the reversal of several series, and finds none in independent series -
    group = [JumpHMM.add_reversal(truth, randn(rng, 2500)) for _ ∈ 1:30]
    fitted = JumpHMM.estimate_reversal(group)
    @test length(fitted) == 30
    @test all(m -> m.κ == fitted[1].κ && m.ρ == fitted[1].ρ, fitted)
    @test abs(mean([m.μ for m ∈ fitted]) - 0.3) < 0.05
    after = mean([JumpHMM.variance_ratio(JumpHMM.remove_reversal(fitted[i], group[i]), 63) for i ∈ 1:30])
    before = mean([JumpHMM.variance_ratio(group[i], 63) for i ∈ 1:30])
    @test abs(after - 1.0) < 0.1
    @test before < 0.8
    @test JumpHMM.estimate_reversal([randn(rng, 2500) for _ ∈ 1:30])[1].κ <= 0.002

    @test_throws ArgumentError JumpHMM.build(JumpHMM.MyReversalModel, (μ = 0.0, a = 1.0, κ = 0.0, ρ = 0.95))
    @test_throws ArgumentError JumpHMM.build(JumpHMM.MyReversalModel, (μ = 0.0, a = 0.0, κ = -0.1, ρ = 0.95))
    @test_throws ArgumentError JumpHMM.build(JumpHMM.MyReversalModel, (μ = 0.0, a = 0.0, κ = 0.0, ρ = 1.0))
    @test_throws ArgumentError JumpHMM.build(JumpHMM.MyReversalModel, (μ = 0.0, a = 0.0, κ = 0.0))
    @test_throws ArgumentError JumpHMM.remove_reversal(truth, [1.0])
    @test_throws ArgumentError JumpHMM.estimate_reversal([randn(rng, 100)])
end

@testset "general factor model with replay and reversal" begin
    rng = Xoshiro(815)
    days = 700
    market = randn(rng, days)
    x = randn(rng, days, 1)
    G = market * [0.2 0.7 1.2 0.8] + randn(rng, days, 4)
    G[1:60, 2] .= NaN
    data = (growth_rates = G, market_growth_rates = market, economic_factors = x, sector = ["B", "A", "B", "A"],
        hmm_options = (number_of_states = 8, ν = 5.0))
    base = JumpHMM.build(MyGeneralFactorModel, data)
    options = (N_range = [5, 10], p_range = [0.0, 0.6], number_of_paths = 3, acf_lags = 20, seed = 6)
    both = JumpHMM.build(MyGeneralFactorModel, merge(data, (reversal = true, replay = true, replay_options = options)))

    # the factors and loadings do not depend on the generators -
    @test both.Θ == base.Θ
    @test both.Z == base.Z
    @test isequal(both.U, base.U)

    # without the two keys, nothing changes -
    @test all(isnothing, base.factor_reversals)
    @test all(isnothing, base.own_reversals)
    @test all(m -> m.p_replay == 0.0, base.factor_models)
    @test JumpHMM.sample_dependence(JumpHMM.build(MyGeneralFactorModel, merge(data, (reversal = false, replay = false))), 20; seed = 3).G ==
        JumpHMM.sample_dependence(base, 20; seed = 3).G

    # each generator is fitted to the shocks that remain after the reversal, and the replay settings come from the grid -
    @test sum(both.factor_models[1].emission_n) == days - 1
    @test sum(both.own_models[2].emission_n) == days - 61
    @test all(m -> m.p_replay ∈ [0.0, 0.6], both.factor_models)
    again = JumpHMM.build(MyGeneralFactorModel, merge(data, (reversal = true, replay = true, replay_options = options)))
    @test [m.p_replay for m ∈ again.own_models] == [m.p_replay for m ∈ both.own_models]
    @test [m.N_buffer for m ∈ again.own_models] == [m.N_buffer for m ∈ both.own_models]

    # the draw has the usual shape and repeats with its seed -
    draw = JumpHMM.sample_dependence(both, 30; seed = 42, initial_prices = fill(100.0, 4))
    @test size(draw.G) == (30, 4)
    @test size(draw.factor_states) == (30, 4)
    @test draw.G == JumpHMM.sample_dependence(both, 30; seed = 42).G
    @test draw.G ≈ draw.factors * vcat(both.Θ[2:end, :], both.Δ) .+ both.Θ[1, :]' .+ draw.U
    long = JumpHMM.sample_dependence(both, 100_000; seed = 1)
    @test maximum(abs.(mean(long.U; dims = 1))) < 0.05

    # the portfolio passes the keys on, and tunes and validates on the same shocks -
    prices = 100 .* exp.(vcat(zeros(1, 5), cumsum(hcat(market, replace(G, NaN => 0.0)); dims = 1)) ./ 252)
    pf = JumpHMM.build(MyPortfolioModel, (prices = prices, tickers = ["m", "a", "b", "c", "d"], market = "m", economic_factors = x,
        sector = ["B", "A", "B", "A"], number_of_states = 8, ν = 5.0, reversal = true, replay = true, replay_options = options))
    @test pf.dependence.factor_reversals[1] isa JumpHMM.MyReversalModel
    tuned = JumpHMM.tune(pf, prices; ϵ_range = [0.0], λ_range = [1.0], number_of_paths = 2, acf_lags = 2, seed = 11)
    @test tuned.dependence.own_models[1].p_replay == pf.dependence.own_models[1].p_replay
    @test length(JumpHMM.validate(pf, prices; number_of_paths = 2, acf_lags = 2, seed = 11)) == 4
    @test_throws ArgumentError JumpHMM.build(MyPortfolioModel, (prices = prices, tickers = ["m", "a", "b", "c", "d"], number_of_states = 8, ν = 5.0,
        dependence = MyGaussianCopulaModel, replay = true))
    @test_throws ArgumentError JumpHMM.build(MyGeneralFactorModel, merge(data, (replay_options = (paths = 3,), replay = true)))
end
