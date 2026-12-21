@testset "replay buffer" begin
    G = reference["finance/G_spy"]
    T = JumpHMM.MyJumpHiddenMarkovModel
    settings = (growth_rates = G, number_of_states = 20, ν = 5.0)
    plain = JumpHMM.build(T, settings)
    model = JumpHMM.build(T, merge(settings, (N_buffer = 10, p_replay = 0.8, N_recall = 0)))

    # replay is off by default, and it changes no estimate -
    @test plain.p_replay == 0.0
    @test model.N_buffer == 10
    @test model.p_replay == 0.8
    @test model.N_recall == 0

    # recall is perfect by default -
    @test plain.N_recall == 0
    @test model.transition == plain.transition
    @test model.emission_μ == plain.emission_μ

    # a buffer length and a recall error without a replay probability give the same paths as the default model -
    unused = JumpHMM.build(T, merge(settings, (N_buffer = 63, N_recall = 5)))
    @test JumpHMM.simulate(unused, 50; number_of_paths = 3, seed = 4) == JumpHMM.simulate(plain, 50; number_of_paths = 3, seed = 4)

    # bad settings are rejected -
    @test_throws ArgumentError JumpHMM.build(T, merge(settings, (N_buffer = 0,)))
    @test_throws ArgumentError JumpHMM.build(T, merge(settings, (p_replay = -0.1,)))
    @test_throws ArgumentError JumpHMM.build(T, merge(settings, (p_replay = 1.0,)))
    @test_throws ArgumentError JumpHMM.build(T, merge(settings, (p_replay = NaN,)))
    @test_throws ArgumentError JumpHMM.build(T, merge(settings, (N_recall = -1,)))
    @test_throws ArgumentError JumpHMM.build(T, merge(settings, (N_recall = 20,)))
    @test_throws ArgumentError JumpHMM.build(T, merge(settings, (N_recall = 2.0,)))

    # the long-run share of each state solves the balance equation of the replay rule -
    share = JumpHMM.replay_distribution(model)
    @test sum(share) ≈ 1.0
    @test all(share .>= 0.0)
    @test share ≈ 0.8 .* (share .+ reverse(share)) ./ 2 .+ 0.2 .* (model.transition' * share)
    @test JumpHMM.replay_distribution(plain) ≈ plain.stationary

    # a long path visits the states in those shares and keeps the average growth rate of the fitted model -
    long = JumpHMM.simulate(model, 400_000; number_of_paths = 1, seed = 8)
    observed_share = [mean(long.states .== k) for k ∈ 1:20]
    @test maximum(abs.(observed_share .- share)) < 0.005
    @test abs(mean(long.growth_rates) - dot(plain.stationary, plain.emission_μ)) < 0.02 * std(G)

    # replay makes large moves follow large moves -
    ordinary = JumpHMM.simulate(plain, 400_000; number_of_paths = 1, seed = 8)
    @test JumpHMM.autocor(abs.(long.growth_rates[:, 1]), [5])[1] > JumpHMM.autocor(abs.(ordinary.growth_rates[:, 1]), [5])[1] + 0.05

    # the start state, the seed, and the jump episodes work as they do without replay -
    started = JumpHMM.simulate(model, 5; number_of_paths = 4, start = 7, seed = 2)
    @test all(started.states[1, :] .== 7)
    with_jumps = JumpHMM.build(T, merge(settings, (N_buffer = 10, p_replay = 0.8, ϵ = 0.05, λ = 10.0, N_tail = 2)))
    first_call = JumpHMM.simulate(with_jumps, 300; number_of_paths = 5, seed = 11)
    @test first_call == JumpHMM.simulate(with_jumps, 300; number_of_paths = 5, seed = 11)
    @test any(first_call.episodes)
    @test !any(first_call.episodes[1, :])
    @test all(k -> k ∈ (1, 2, 19, 20), first_call.states[first_call.episodes])

    # the one-day forecast of a replay model depends on its buffer, which the filter does not follow -
    @test_throws ArgumentError JumpHMM.episode_log_scores(model, G)
end

@testset "replayed states come from the buffer" begin

    # with ten states in the buffer, a replayed day repeats one of them or its mirror -
    buffer = [3, 3, 5, 5, 5, 5, 5, 5, 5, 5]
    Random.seed!(3)
    draws = [JumpHMM._replay_state(buffer, 20, 0) for _ ∈ 1:20_000]
    @test sort(unique(draws)) == [3, 5, 16, 18]
    @test abs(mean(draws .== 3) - 0.1) < 0.01
    @test abs(mean(draws .== 16) - 0.4) < 0.02

    # with a recall error of one state, a replayed day can also land one state away -
    draws = [JumpHMM._replay_state(buffer, 20, 1) for _ ∈ 1:20_000]
    @test sort(unique(draws)) == [2, 3, 4, 5, 6, 15, 16, 17, 18, 19]
    @test abs(mean(draws .== 5) - 0.8 / 6) < 0.01
    @test abs(mean(draws .== 4) - (0.8 + 0.2) / 6) < 0.01

    # a step past the lowest or the highest state turns back -
    @test [JumpHMM._recalled_state(2, step, 20) for step ∈ -3:3] == [2, 1, 1, 2, 3, 4, 5]
    @test [JumpHMM._recalled_state(19, step, 20) for step ∈ -3:3] == [16, 17, 18, 19, 20, 20, 19]
    @test all(1 <= JumpHMM._recalled_state(s, step, 20) <= 20 for s ∈ 1:20 for step ∈ -19:19)

    # the buffer overwrites its oldest day -
    small = [1, 2, 3]
    oldest = 1
    for s ∈ [7, 8, 9, 10]
        oldest = JumpHMM._store_state!(small, oldest, s)
    end
    @test small == [10, 8, 9]
    @test oldest == 2
end

@testset "imperfect recall" begin
    G = reference["finance/G_spy"]
    settings = (growth_rates = G, number_of_states = 20, ν = 5.0, N_buffer = 10, p_replay = 0.8)
    perfect = JumpHMM.build(JumpHMM.MyJumpHiddenMarkovModel, merge(settings, (N_recall = 0,)))
    model = JumpHMM.build(JumpHMM.MyJumpHiddenMarkovModel, merge(settings, (N_recall = 3,)))

    # a long path visits the states in the computed shares and keeps the average growth rate of the fitted model -
    share = JumpHMM.replay_distribution(model)
    @test sum(share) ≈ 1.0
    long = JumpHMM.simulate(model, 400_000; number_of_paths = 1, seed = 8)
    @test maximum(abs.([mean(long.states .== k) for k ∈ 1:20] .- share)) < 0.005
    @test abs(mean(long.growth_rates) - dot(model.stationary, model.emission_μ)) < 0.02 * std(G)

    # large moves still follow large moves, and a month visits more states than it does with perfect recall -
    @test JumpHMM.autocor(abs.(long.growth_rates[:, 1]), [5])[1] > 0.05
    exact = JumpHMM.simulate(perfect, 400_000; number_of_paths = 1, seed = 8)
    visited = [length(unique(long.states[t:t+20, 1])) for t ∈ 1:21:399_000]
    visited_exact = [length(unique(exact.states[t:t+20, 1])) for t ∈ 1:21:399_000]
    @test mean(visited) > mean(visited_exact) + 2
end

@testset "tune_replay" begin
    G = reference["finance/G_spy"]
    T = JumpHMM.MyJumpHiddenMarkovModel
    model = JumpHMM.build(T, (growth_rates = G, number_of_states = 20, ν = 5.0, ϵ = 0.01, λ = 20.0))
    tuned = JumpHMM.tune_replay(model, G; N_range = [5, 20], p_range = [0.0, 0.6, 0.8], number_of_paths = 5, acf_lags = 30, seed = 1)
    @test tuned.N_buffer ∈ [5, 20]
    @test tuned.p_replay ∈ [0.0, 0.6, 0.8]
    @test tuned.ϵ == 0.01
    @test tuned.N_recall == model.N_recall
    @test model.p_replay == 0.0

    # growth rates in random order have no clustering, so replay stays off or weak -
    shuffled = shuffle(Xoshiro(5), G)
    ordinary = JumpHMM.build(T, (growth_rates = shuffled, number_of_states = 20, ν = 5.0))
    @test JumpHMM.tune_replay(ordinary, shuffled; N_range = [10], p_range = [0.0, 0.5, 0.8], number_of_paths = 20, acf_lags = 30, seed = 1).p_replay == 0.0

    # the search finds the replay probability that made the data -
    truth = deepcopy(ordinary)
    truth.N_buffer = 10
    truth.p_replay = 0.8
    made = JumpHMM.simulate(truth, 20_000; number_of_paths = 1, seed = 9).growth_rates[:, 1]
    refit = JumpHMM.build(T, (growth_rates = made, number_of_states = 20, ν = 5.0))
    @test JumpHMM.tune_replay(refit, made; N_range = [10], p_range = [0.0, 0.4, 0.8, 0.95], number_of_paths = 5, acf_lags = 60, seed = 2).p_replay == 0.8

    @test_throws ArgumentError JumpHMM.tune_replay(model, G; N_range = [0])
    @test_throws ArgumentError JumpHMM.tune_replay(model, G; p_range = [1.0])
    @test_throws ArgumentError JumpHMM.tune_replay(model, G; number_of_paths = 0)
end
