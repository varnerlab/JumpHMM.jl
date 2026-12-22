@testset "Reversal calibration and warm-up" begin

    # Every ordering of four observations has the same probability under exchangeability (#3).
    samples = [Float64[i,j,k,l] for i in 1:4 for j in 1:4 for k in 1:4 for l in 1:4 if allunique((i,j,k,l))]

    # Check all possible horizons for this sample.
    for k in 1:3
        @test mean(variance_ratio(g, k) for g in samples) ≈ 1
    end

    # A change of units must leave the ratio unchanged (#48).
    x = [1.0, 3.0, -2.0, 4.0]

    # Include units that would overflow or underflow direct squares.
    for scale in (1e-200, 1.0, 1e200)
        @test variance_ratio(x .* scale, 1) == 1
        @test variance_ratio(x .* scale, 2) ≈ variance_ratio(x, 2)
    end

    # The grid must have a finite objective and stable dynamics for every member (#19, #47).
    @test_throws ArgumentError variance_ratio(fill(0.1, 225), 63)
    @test_throws ArgumentError estimate_reversal([fill(0.1, 225)])
    g = (-0.84375) .^ (0:4)
    κ = JumpHMM.autocor(g, [1])[1] + 0.84375 # constant innovations at zero decay

    # The same geometric series can give slightly different lag estimates across BLAS libraries.
    for pull in (prevfloat(κ), κ, nextfloat(κ))
        @test_throws ArgumentError estimate_reversal([g]; horizons = [2], κ_range = [pull], ρ_range = [0.0])
    end

    # Resolved variation remains usable even with a small change of units.
    varied = copy(g)
    varied[end] += 1e-8
    @test only(estimate_reversal([varied .* 1e-100]; horizons = [2], κ_range = [κ], ρ_range = [0.0])).κ == κ

    # Reject explosive joint coefficients in both standalone and grouped models.
    @test_throws ArgumentError build(MyReversalModel, (μ=0., a=-0.9, κ=0.2, ρ=0.))
    alternating = repeat([-1.,1.], 100)
    @test_throws ArgumentError estimate_reversal([alternating]; κ_range = [0.5])
    reversal = only(estimate_reversal([alternating]))
    @test reversal.κ < (1 + reversal.a) * (1 + reversal.ρ)
    @test_throws ArgumentError remove_reversal(reversal, [1., NaN])
    @test_throws ArgumentError add_reversal(reversal, [Inf])
    @test_throws ArgumentError add_reversal(reversal, x; first_growth_rate = NaN)
    @test_throws ArgumentError variance_ratio([1., 2., Inf], 1)

    # The retained variance under independent shocks is the accumulated impulse energy (#20).
    dropped = JumpHMM._reversal_start_days(reversal)
    response = add_reversal(reversal, [1.; zeros(max(30000, dropped))])
    @test sum(abs2, response[1:dropped+1]) >= 0.9999 * sum(abs2, response)

    # Reproduce the first emission after exactly 250 discarded states (#5).
    m = build(MyJumpHiddenMarkovModel, (growth_rates=randn(Xoshiro(6), 200),
        number_of_states=10, ν=5., N_buffer=10, p_replay=0.8))
    Random.seed!(0)
    rows = [JumpHMM.Categorical(m.transition[i,:]) for i in 1:10]
    initial = JumpHMM.Categorical(m.stationary)
    state = rand(initial)
    history = [rand(initial) for _ in 1:10]

    # Simulate the warm-up followed by the first retained transition.
    for t in 1:251
        state = JumpHMM._ordinary_state(state, rows, history, m.p_replay, 0)
        history[mod1(t,10)] = state # the last transition selects day one
    end
    expected = sample_emission(m, state) - JumpHMM._replay_shift(m)
    @test only(simulate(m, 1; number_of_paths=1, seed=0).growth_rates) == expected

    # Compare the two default grids against exact rational ceilings (#5, #6).
    for thousandths in (950, 970, 980, 985, 990, 995)
        r = build(MyReversalModel, (μ=0., a=-0.1, κ=0.004, ρ=thousandths / 1000))
        @test JumpHMM._reversal_start_days(r) == cld(5000, 1000 - thousandths)
    end

    # Check all active replay settings against integer ceilings.
    for n in (5, 10, 21, 42, 63, 126), p in (20, 40, 50, 60, 70, 80, 85, 90, 95)
        @test JumpHMM._warmup_count(n, p / 100) == cld(500n, 100 - p)
    end
end

@testset "Replay streams and buffer history" begin

    # Score each pair independently and compare with both grid orders (#4).
    g = randn(Xoshiro(3), 200)
    model = build(MyJumpHiddenMarkovModel, (growth_rates=g, number_of_states=5, ν=5., N_buffer=5))
    probabilities = [0., 0.2, 0.5]
    target = JumpHMM.autocor(abs.(g), 1:10)
    scores = Float64[]

    # Restart each candidate with the same innovations.
    for p in probabilities
        model.p_replay = p
        paths = simulate(model, 200; number_of_paths=4, seed=5660)
        acf = mean(JumpHMM.autocor(abs.(y), 1:10) for y in eachcol(paths.growth_rates))
        push!(scores, mean(abs.(acf - target)))
    end

    # The order of the candidates must not change the winner.
    for grid in (probabilities, reverse(probabilities))
        fit = tune_replay(model, g; N_range=[5], p_range=grid, acf_lags=10, number_of_paths=4, seed=5660)
        @test fit.p_replay == probabilities[argmin(scores)]
    end

    # Each batched path must match a separate call continuing the same stream (#10).
    batch = simulate(model, 33; number_of_paths=3, seed=7)
    Random.seed!(7)

    # Compare consecutive calls with the corresponding batch columns.
    for i in 1:3
        path = simulate(model, 33; number_of_paths=1)
        @test batch.growth_rates[:, i] == vec(path.growth_rates)
    end

    # A one-slot buffer has an exact Markov transition law, even with long spells (#7).
    jump = build(MyJumpHiddenMarkovModel, (growth_rates=[-2.,1.,-1.,3.,-2.,2.], number_of_states=2,
        ν=5., N_tail=1, p_neg=1., ϵ=0.5, λ=2., p_replay=0.8, N_buffer=1))
    a = jump.ϵ * (-expm1(-jump.λ))
    A = 0.2 .* jump.transition .+ 0.4 # mirror choice is uniform with two states
    eligible = (I - (1-a)*A') \ [a, 0.]
    plain = (I - (1-a)*jump.transition') \ [a, 0.]
    @test replay_distribution(jump) ≈ A' * eligible
    @test dot(A' * eligible, jump.emission_μ) - JumpHMM._replay_shift(jump) ≈ dot(jump.transition' * plain, jump.emission_μ)

    # A longer buffer can reach across several ordinary days and positive episodes.
    jump.N_buffer = 5
    paths = simulate(jump, 150000; number_of_paths=1, seed=13)
    @test mean(paths.states[.!paths.episodes] .== 1) ≈ replay_distribution(jump)[1] atol=0.01

    # The first retained day should have the stationary law for one-slot replay (#20).
    persistent = build(MyJumpHiddenMarkovModel, (growth_rates=repeat([-1.,0.,1.]; inner=100),
        number_of_states=3, ν=5., p_replay=0.5, N_buffer=1))
    states = simulate(persistent, 1; number_of_paths=20000, seed=7).states
    @test mean(states .== 2) ≈ replay_distribution(persistent)[2] atol=0.015
    @test_throws ArgumentError simulate(persistent, 1; extra_warmup=-1)

    # Reject malformed targets and grids before reseeding or allocating (#21, #67).
    for values in (fill(0.1, 20), repeat([-1.,1.], 10), [0.,1.,NaN])
        @test_throws ArgumentError tune_replay(model, values; N_range=[1], p_range=[0.])
    end
    Random.seed!(8)
    expected = rand()
    Random.seed!(8)
    @test_throws ArgumentError tune_replay(model, g; N_range=[1.,2.5], p_range=[0.], seed=11)
    @test_throws ArgumentError tune_replay(model, g; acf_lags=0, seed=11)
    model.N_buffer = 252
    model.p_replay = prevfloat(1.)
    @test_throws ArgumentError simulate(model, 1; number_of_paths=1, seed=1)
    @test rand() == expected

    # A disabled buffer must require constant storage and preserve the draw sequence (#68).
    model.p_replay = 0.
    short = simulate(model, 1; number_of_paths=1, seed=4)
    model.N_buffer = 1_000_000
    bytes = @allocated simulate(model, 1; number_of_paths=1, seed=4)
    @test bytes < 1_000_000
    @test simulate(model, 1; number_of_paths=1, seed=4) == short
end
