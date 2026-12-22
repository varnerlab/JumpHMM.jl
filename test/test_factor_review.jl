@testset "Identification and calibration streams" begin

    # A nearly redundant factor still needs unit variance after whitening (#22).
    rng = Xoshiro(1)
    g = randn(rng, 500)
    x = g + 1e-8 * randn(rng, 500)
    G = hcat(randn(rng, 500))
    panel = (growth_rates=G, market_growth_rates=g)
    mixed = build(MyGeneralFactorModel, merge(panel, (economic_factors=hcat(x),)))
    @test cov(mixed.Z) ≈ I
    @test mixed.Z * mixed.A' .+ mixed.μ' ≈ hcat(g, x)

    # A sector whose members cancel has no loading to estimate (#23).
    m = Float64.(rand(rng, -4:4, 200))
    e = Float64.(rand(rng, -4:4, 200))
    @test_throws ArgumentError build(MyGeneralFactorModel, (growth_rates=hcat(m+e,m-e),
        market_growth_rates=m, sector=["S","S"], cholesky_step=false))

    # A market tracker must ignore jumps of a factor to which it has zero exposure (#44).
    P = prices_from_growth_rates(g, 100.)

    # Check both raw and whitened coordinates.
    for whiten in (false, true)
        p = build(MyPortfolioModel, (prices=hcat(P,P), tickers=["M","A"], market="M",
            economic_factors=randn(rng,500,1), number_of_states=8, ν=5., cholesky_step=whiten))
        p.dependence.factor_models[1].ϵ = 0.
        p.dependence.factor_models[2].ϵ = 1.
        draw = simulate(p, 50; number_of_paths=1, seed=1)
        @test draw["A"].growth_rates ≈ draw["M"].growth_rates
        @test !any(draw["A"].episodes)
    end

    # Check the tuning switch and the unseeded wrapper before generating streams.
    options = (N_range=[5], p_range=[0.,0.6], number_of_paths=2, acf_lags=5, seed=nothing)
    @test_throws ArgumentError build(MyGeneralFactorModel, merge(panel, (replay_options=options,)))
    @test build(MyGeneralFactorModel, merge(panel, (replay=true, replay_options=options))).factor_models[1].p_replay in options.p_range

    # Tuning streams differ from the study seeds and from neighboring fits (#8, #21, #36).
    seeds = [JumpHMM._replay_seed(parent, k) for parent in 5660:5661 for k in 1:501]
    @test allunique(seeds)
    @test isempty(intersect(seeds, 5661:6660))
    @test JumpHMM._replay_seed(nothing, 1) === nothing
    fixed = merge(options, (seed=5660,))
    fitted = build(MyGeneralFactorModel, merge(panel, (replay=true, replay_options=fixed)))
    baseline = build(MyGeneralFactorModel, panel)
    independent = tune_replay(baseline.factor_models[1], baseline.Z[:,1]; N_range=[5], p_range=options.p_range,
        number_of_paths=2, acf_lags=5, seed=first(seeds))
    @test independent.p_replay == fitted.factor_models[1].p_replay
end

@testset "Grouped reversal with staggered histories and simultaneous reads" begin

    # Leave a deterministic stock between the two fitted residuals (#73).
    rng = Xoshiro(22)
    market = randn(rng, 320)
    x = randn(rng, 320, 1)
    G = hcat(randn(rng, 320), market, randn(rng, 320))
    G[1:51,3] .= NaN
    panel = (growth_rates=G, market_growth_rates=market, economic_factors=x)
    model = build(MyGeneralFactorModel, merge(panel, (reversal=true, hmm_options=(ϵ=0.15, λ=3.),)))
    @test isnothing(model.own_models[2])
    @test isnothing(model.own_reversals[2])
    factors = estimate_reversal([model.Z[:,j] for j in axes(model.Z, 2)])
    residuals = estimate_reversal([model.U[:,1], model.U[52:end,3]])

    # Compare the fitted parameters within each group.
    for (actual, expected) in ((model.factor_reversals, factors), (model.own_reversals[[1,3]], residuals))

        # Compare both groups to independent fits over the available dates.
        for (r, ref) in zip(actual, expected)
            @test (r.μ, r.a, r.κ, r.ρ) == (ref.μ, ref.a, ref.κ, ref.ρ)
        end
    end

    # Reconstruct the first coordinate and align the retained rates, states and episode flags.
    days = 80
    first_draw = sample_dependence(model, days; seed=0)
    dropped = JumpHMM._reversal_start_days(first(factors))
    raw = simulate(first(model.factor_models), dropped + days; number_of_paths=1, seed=0)
    kept = dropped+1:dropped+days # omit the prehistory in all three outputs
    restored = add_reversal(first(factors), vec(raw.growth_rates))
    @test first_draw.factors[:,1] ≈ model.μ[1] .+ model.A[1,1] .* restored[kept]
    @test first_draw.factor_states[:,1] == raw.states[kept,1]
    @test first_draw.factor_episodes[:,1] == raw.episodes[kept,1]
    @test any(first_draw.factor_episodes[:,1])

    # Compare complete seeded draws under serial and threaded execution.
    seeds = [0, 5661, 5662, 5663, 5664, 88001, 88002, 88003]
    serial = [sample_dependence(model, days; seed=s) for s in seeds]
    concurrent = similar(serial)

    # Read the same fit from multiple tasks using the serial seeds.
    Threads.@threads for i in eachindex(seeds)
        concurrent[i] = sample_dependence(model, days; seed=seeds[i])
    end
    @test concurrent == serial

    # Check every active generator for both default and partial option tuples.
    for recall in (0, 2)
        data = panel

        # Supply just one key on the second fit.
        if recall > 0
            data = merge(panel, (hmm_options=(N_recall=recall,),))
        end
        fit = build(MyGeneralFactorModel, data)

        # The deterministic stock contributes no generator.
        for m in filter(!isnothing, vcat(fit.factor_models, fit.own_models))
            @test (m.number_of_states, m.ν, m.ϵ, m.λ, m.N_tail, m.p_neg, m.Δt, m.N_recall) ==
                (100, 5., 1e-4, 100., 5, 0.52, 1/252, recall)
        end
    end
end

@testset "Finite sector reference comparisons" begin

    # The reference helper is loaded by runtests in both bounds-check modes (#73).
    @test !centered_columns_match(hcat([NaN]), zeros(1,1), [1.], [0.])
end
