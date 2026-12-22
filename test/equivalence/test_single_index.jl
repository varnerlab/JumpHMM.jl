@testset "single-index models and the hybrid location correction relative to 0.4.1" begin
    P = inputs["prices"]
    GA = JumpHMM.excess_growth_rates(P; rf = 0.0, Δt = 1/252)

    # the single-index model, with both residual methods -
    for method in [:bootstrap, :gaussian]
        prefix = "sim/" * String(method)
        sim = JumpHMM.build(JumpHMM.MySingleIndexDependenceModel, (
            growth_rates = GA[:, 2:13], market_growth_rates = GA[:, 1], market_prices = P[:, 1],
            number_of_states = 20, ν = 5.0, residual_method = method))
        @test sim.α == reference[prefix * "/α"]
        @test sim.β == reference[prefix * "/β"]
        @test sim.σ_ε == reference[prefix * "/σ_ε"]
        Random.seed!(12)
        @test JumpHMM.sample_dependence(sim, 200) == reference[prefix * "/sample"]
    end

    # the hybrid single-index model -
    h = JumpHMM.build(JumpHMM.MyHybridSingleIndexDependenceModel, (
        tickers = inputs["tickers"], prices = P, market = "SPY", number_of_states = 20, ν = 5.0))
    @test h.α == reference["hybrid/α"]
    @test h.β == reference["hybrid/β"]
    @test h.r² == reference["hybrid/r²"]
    @test h.σ_market == reference["hybrid/σ_market"]

    # Removing the training mean shifts each column by its own scaled location.
    @test h.μ_asset == vec(mean(GA[:, 2:end], dims = 1))
    shift = hybrid_location_shift(h, 200, 13, 1)
    Random.seed!(13)
    @test isapprox(JumpHMM.sample_dependence(h, 200), reference["hybrid/sample"] .- shift; atol = 1e-10, rtol = 0.0)

    # the hybrid model with settings that run the R2-preserving branch and the beta clip -
    hb = JumpHMM.build(JumpHMM.MyHybridSingleIndexDependenceModel, (
        tickers = inputs["tickers"], prices = P, market = "SPY", number_of_states = 20, ν = 5.0,
        r2_preserve_threshold = 0.45, idiosyncratic_floor = 0.7))
    @test hb.α == reference["hybrid_branches/α"]
    @test hb.β == reference["hybrid_branches/β"]
    @test hb.r² == reference["hybrid_branches/r²"]
    @test hb.σ_market == reference["hybrid_branches/σ_market"]

    # Removing the training mean shifts each column by its own scaled location.
    @test hb.μ_asset == vec(mean(GA[:, 2:end], dims = 1))
    shift = hybrid_location_shift(hb, 200, 14, 1)
    Random.seed!(14)
    @test isapprox(JumpHMM.sample_dependence(hb, 200), reference["hybrid_branches/sample"] .- shift; atol = 1e-10, rtol = 0.0)
end
