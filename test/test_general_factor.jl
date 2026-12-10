@testset "General factor identification and joint simulation" begin
    rng = MersenneTwister(814)
    T = 400
    market = randn(rng, T)
    x = reshape(0.6 .* market + randn(rng, T), :, 1)
    G = market * [0.2 0.7 1.2 0.8] + x * [0.1 0.0 -0.4 0.2] + randn(rng, T, 4)
    sector = ["B", "A", "B", "A"]
    options = (number_of_states = 8, ν = 5.0)
    data = (growth_rates = G, market_growth_rates = market, economic_factors = x,
            sector = sector, hmm_options = options)
    m = JumpHMM.build(MyGeneralFactorModel, data)
    X = hcat(ones(T), market, x)
    E = G - X * ((X' * X) \ (X' * G))
    B = Float64.(sector .== ["A" "B"])
    F = ((B' * B) \ (B' * E'))'
    @test m.sectors == ["A","B"]
    @test m.Δ ≈ (F' * F) \ (F' * E)
    @test X * m.Θ + F * m.Δ + m.U ≈ G
    @test m.Z * m.A' .+ m.μ' ≈ hcat(market, x, F)
    @test cov(m.Z) ≈ I
    initial = fill(100.0, 4)
    draw = JumpHMM.sample_dependence(m, 30; seed = 42, initial_prices = initial)
    @test draw.G == JumpHMM.sample_dependence(m, 30; seed = 42).G
    @test draw.G ≈ draw.factors * vcat(m.Θ[2:end,:], m.Δ) .+ m.Θ[1,:]' .+ draw.U
    @test JumpHMM.excess_growth_rates(draw.prices) ≈ draw.G
    raw = JumpHMM.build(MyGeneralFactorModel, merge(data,(cholesky_step=false,)))
    @test raw.Z ≈ hcat(market,x,F)
    single = JumpHMM.build(MyGeneralFactorModel,(growth_rates=G,market_growth_rates=market,hmm_options=options))
    @test size(single.Δ) == (0,4)
    singleton = JumpHMM.build(MyGeneralFactorModel,merge(data,(sector=["A","A","A","B"],)))
    @test singleton.own_models[4] === nothing
    @test all(iszero, JumpHMM.sample_dependence(singleton, 3).U[:,4])
    @test_throws ArgumentError JumpHMM.build(MyGeneralFactorModel, merge(data,(economic_factors=hcat(x,x),)))
    @test_throws ArgumentError JumpHMM.build(MyGeneralFactorModel, merge(data,(sector=["A"],)))
    @test_throws ArgumentError JumpHMM.sample_dependence(m, 1; initial_prices=[0.0])

    # Exercise the default through the portfolio interface with the market in column two.
    prices = 100 .* exp.(vcat(zeros(1,5), cumsum(hcat(G[:,1],market,G[:,2:end]);dims=1)) ./ 252)
    pf = JumpHMM.build(MyPortfolioModel, (prices=prices,tickers=["a","m","b","c","d"],market="m",
        economic_factors=x,sector=sector,number_of_states=8,ν=5.0))
    @test pf.dependence isa MyGeneralFactorModel
    joint = JumpHMM.simulate(pf,30;number_of_paths=2,seed=90)
    @test size(joint["b"].growth_rates) == (30,2)
    @test joint["a"].growth_rates[:,1] == JumpHMM.sample_dependence(pf.dependence,30;seed=90).G[:,1]
    @test all(>(0), joint["m"].states)
    tuned = JumpHMM.tune(pf, prices; ϵ_range=[0.0], λ_range=[1.0], number_of_paths=2, acf_lags=2, seed=11)
    @test tuned.dependence.factor_models[1].ϵ == 0.0
    @test pf.dependence.factor_models[1].ϵ == 1e-4
    @test tuned.marginals["b"] === tuned.dependence.own_models[2]
    @test length(JumpHMM.validate(pf,prices;number_of_paths=2,acf_lags=2,seed=11)) == 4
end

@testset "General factor model with staggered listings" begin
    rng = MersenneTwister(167)
    days = 240
    market = randn(rng, days)
    x = randn(rng, days, 1)
    G = randn(rng, days, 4)
    G[1:40, 2] .= NaN
    G[1:75, 3] .= NaN
    sector = ["A","A","B","B"]
    inputs = (growth_rates=G, market_growth_rates=market, economic_factors=x,
        sector=sector, hmm_options=(number_of_states=8, ν=5.0))
    m = JumpHMM.build(MyGeneralFactorModel, inputs)
    X = hcat(ones(days),market,x)
    E = G - X * m.Θ
    F = (m.Z * m.A' .+ m.μ')[:,3:4]
    for i in axes(G,2)
        rows = findall(isfinite,G[:,i])
        @test m.Θ[:,i] ≈ X[rows,:] \ G[rows,i]
        @test m.Δ[:,i] ≈ F[rows,:] \ E[rows,i]
        @test m.U[rows,i] ≈ E[rows,i] - F[rows,:]*m.Δ[:,i]
        @test sum(m.own_models[i].emission_n) == length(rows)
    end
    @test F[1:40,1] ≈ E[1:40,1]
    @test F[41:end,1] ≈ vec(mean(E[41:end,1:2];dims=2))
    @test F[1:75,2] ≈ E[1:75,4]
    @test all(isnan, m.U[1:40,2])
    @test all(isfinite, JumpHMM.sample_dependence(m,8;seed=22).G)

    # The price interface must preserve each entry date. An internal gap would
    # invent a one-step transition and a sector absent on a date has no mean.
    P = [JumpHMM.prices_from_growth_rates(market,100.0) fill(NaN,days+1,4)]
    for i in axes(G,2)
        start = findfirst(isfinite,G[:,i])
        P[start:end,i+1] = JumpHMM.prices_from_growth_rates(G[start:end,i],100.0)
    end
    args = (prices=P, tickers=["SPY","A1","A2","B1","B2"],market="SPY",
        number_of_states=8,ν=5.0,economic_factors=x,sector=sector)
    pf = JumpHMM.build(MyPortfolioModel,args)
    @test pf.dependence.Θ ≈ m.Θ
    @test length(JumpHMM.validate(pf,P;number_of_paths=2,acf_lags=2,seed=12)) == 4
    tuned = JumpHMM.tune(pf,P;ϵ_range=[0.0],λ_range=[1.0],number_of_paths=2,acf_lags=2,seed=12)
    @test tuned.marginals["A2"].ϵ == 0
    P[2,2] = NaN
    @test_throws ArgumentError JumpHMM.build(MyPortfolioModel,args)
    @test_throws ArgumentError JumpHMM.build(MyGeneralFactorModel,merge(inputs,(sector=["A","B","B","A"],)))
    G[100,2] = NaN
    @test_throws ArgumentError JumpHMM.build(MyGeneralFactorModel,inputs)
end
