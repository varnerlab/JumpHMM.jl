using Distributions
using HypothesisTests
using StatsBase: kurtosis

@testset "Ordinary and episode forecasts on sparse chains (#30, #34, #35, #54)" begin

    # Only the absorbing state is reachable from a stationary start -
    m = JumpHMM.build(MyJumpHiddenMarkovModel, (growth_rates = [-1.0, 0.0, 1.0], number_of_states = 2, ν = 5.0))
    x = [0.0, 1.0]
    law = m.emission_μ[2] + m.emission_σ[2] * TDist(m.ν)
    @test JumpHMM.forward_filter(m, x) == [0.0 1.0; 0.0 1.0]
    @test JumpHMM.log_likelihood(m, x) ≈ sum(logpdf.(law, x))

    # Reject missing evidence and impossible Viterbi paths -
    for routine in (JumpHMM.decode, JumpHMM.log_likelihood, JumpHMM.forward_filter)
        @test_throws ArgumentError routine(m, [0.0, NaN])
    end
    @test_throws ArgumentError JumpHMM.decode(m, [Inf, 0.0])
    @test_throws ArgumentError JumpHMM.decode(m, [0.0, -Inf])

    # A zero-length episode is the only way to stay in the upper state on day two -
    g = [-1.001, -1.0, 1.0, 1.001]
    model = JumpHMM.build(MyJumpHiddenMarkovModel, (growth_rates = g, number_of_states = 2, ν = 5.0,
        N_tail = 1, p_neg = 1.0, ϵ = 1.0, λ = 40.0))
    value = model.emission_μ[2]
    densities = pdf.(TDist(5.0), (value .- model.emission_μ) ./ model.emission_σ) ./ model.emission_σ
    q = exp(-model.λ)
    expected = log(q * densities[2] + (1 - q) * densities[1])

    # The day-two forecast must be independent of the length of the remaining history -
    for days in (2, 200)
        @test JumpHMM.episode_log_scores(model, fill(value, days))[2] ≈ expected atol = 1e-12
    end

    # A much larger density in the unreachable state must not hide the reachable one -
    steep = JumpHMM.build(MyJumpHiddenMarkovModel, (growth_rates = g, number_of_states = 2, ν = 1000.0))
    upper = steep.emission_μ[2] + steep.emission_σ[2] * TDist(steep.ν)
    @test JumpHMM.episode_log_scores(steep, [-1.0, 1.0]) ≈ logpdf.(upper, [-1.0, 1.0])
end

@testset "Student-t log density at extreme scales (#63)" begin

    # Use wider arithmetic for an independent one-day posterior -
    g = [-2.0, 1.0, -1.0, 3.0, -2.0, 2.0]
    m = JumpHMM.build(MyJumpHiddenMarkovModel, (growth_rates = g, number_of_states = 2, ν = 5.0))
    x = 1e200
    w = [p * pdf(TDist(m.ν), (big(x) - μ) / σ) / σ for (p, μ, σ) in zip(m.stationary, m.emission_μ, m.emission_σ)]
    @test JumpHMM.log_likelihood(m, [x]) ≈ Float64(log(sum(w)))
    @test JumpHMM.forward_filter(m, [x])[1, :] ≈ Float64.(w / sum(w))
    @test JumpHMM.decode(m, [x]) == [argmax(w)]
    @test only(JumpHMM.episode_log_scores(m, [x])) ≈ Float64(log(sum(w)))

    # At large degrees of freedom the unit-scale density approaches the normal density -
    m = JumpHMM.build(MyJumpHiddenMarkovModel, (growth_rates = [-1.0, 0.0, 1.0], number_of_states = 1, ν = 1e16))
    @test JumpHMM.log_likelihood(m, [0.0, 1.0]) ≈ sum(logpdf.(Normal(), [0.0, 1.0]))
end

@testset "Seed ownership and episode statistics (#11, #61)" begin

    # The default scoring seed must not change the caller's next draw, even after failure -
    g = [-2.0, 1.0, -1.0, 0.0, 2.0, 3.0]
    m = JumpHMM.build(MyJumpHiddenMarkovModel, (growth_rates = g, number_of_states = 2, N_tail = 1, ν = 5.0))
    Random.seed!(17)
    saved = copy(Random.default_rng())
    base = JumpHMM.episode_fit_score(m, g; lag_count = 1, number_of_paths = 2)
    @test rand() == rand(saved)
    JumpHMM.episode_acf_grid(m, g, [(0.0, 0.0)]; lag_count = 1, number_of_paths = 2)
    @test rand() == rand(saved)
    @test_throws ArgumentError JumpHMM.episode_fit_score(m, g; ϵ = 1e-20, λ = 1.0, lag_count = 1,
        number_of_paths = 1, max_candidates = 1)
    @test rand() == rand(saved)

    # Reject constant magnitudes on either side of any requested lag -
    for x in (fill(0.1, 7), [ones(6); 2.0], [2.0; ones(6)])
        @test_throws ArgumentError JumpHMM.episode_fit_score(m, x; lag_count = 1, number_of_paths = 1)
        @test_throws ArgumentError JumpHMM.episode_acf_grid(m, x, [(0.0, 0.0)]; lag_count = 1, number_of_paths = 1)
    end

    # Signed integers must be widened before taking the magnitude -
    data = Int8[-128, 1, -2, 4, -3]
    result = JumpHMM.episode_fit_score(m, data; lag_count = 1, number_of_paths = 1)
    @test only(result.observed_acf) ≈ -0.7703356587310265

    # Fourth moments can overflow or underflow even when the standardized statistic is ordinary -
    for x in (Float16.(10g), 1e80g, 1e-100g, 1e200g, 1e-200g)
        row = JumpHMM.episode_fit_score(m, x; lag_count = 1, number_of_paths = 2)
        @test row.observed_excess ≈ base.observed_excess
        @test row.tail_error ≈ base.tail_error
        @test row.observed_acf ≈ base.observed_acf
    end

    # Only pairs of real values define grid settings -
    for bad in ([(0.1, 3.0, 0.0)], [(0.1,)], [(0.1, "x")])
        @test_throws ArgumentError JumpHMM.episode_acf_grid(m, g, bad; lag_count = 1, number_of_paths = 1)
    end

    # A large but finite scale produces out-of-range draws that must fail the whole evaluation -
    extreme = deepcopy(m)
    extreme.emission_σ .= floatmax(Float64)
    observed = repeat(g, 20)
    @test_throws ArgumentError JumpHMM.episode_fit_score(extreme, observed; lag_count = 1, number_of_paths = 1)
    @test_throws ArgumentError JumpHMM.episode_acf_grid(extreme, observed, [(0.0, 0.0)]; lag_count = 1, number_of_paths = 1)

    # A path with a nonfinite observation cannot contribute to a candidate score -
    broken = (growth_rates = reshape([1.0, NaN, 0.0], 3, 1), episodes = trues(3, 1))
    @test_throws ArgumentError JumpHMM._score_candidate(broken, [0.0], 0.0, [1], 0.2)
end

@testset "Preflight checks on tuning and validation (#55, #56, #61)" begin

    # All rejected targets and settings must leave the caller's random stream untouched -
    g = [-2.0, 1.0, -1.0, 0.0, 2.0, 3.0]
    m = JumpHMM.build(MyJumpHiddenMarkovModel, (growth_rates = g, number_of_states = 2, N_tail = 1, ν = 5.0))
    Random.seed!(27)
    saved = copy(Random.default_rng())

    # Every target needs at least two finite observations and variation in magnitude -
    for x in (Float64[], [1.0], [g; NaN], [g; Inf], fill(0.1, 7), [1.0, -1.0, 1.0])
        @test_throws ArgumentError JumpHMM.tune(m, x; ϵ_range = [1.0], λ_range = [2.0], seed = 1, number_of_paths = 1)
        @test_throws ArgumentError JumpHMM.validate(m, x; seed = 1, number_of_paths = 1)
    end

    # Lag counts and grid dimensions must allow at least one comparison -
    @test_throws ArgumentError JumpHMM.tune(m, g; ϵ_range = 2.0:1.0, seed = 1)
    @test_throws ArgumentError JumpHMM.tune(m, g; λ_range = Float64[], seed = 1)
    @test_throws ArgumentError JumpHMM.tune(m, g; acf_lags = 0, seed = 1)
    @test_throws ArgumentError JumpHMM.tune(m, g; number_of_steps = 1, seed = 1)
    @test_throws ArgumentError JumpHMM.validate(m, g; acf_lags = 0, seed = 1)

    # Negative or nonfinite weights have no meaning as penalties -
    for weight in (-1.0, NaN, Inf)
        @test_throws ArgumentError JumpHMM.tune(m, g; ϵ_range = [1.0], λ_range = [2.0], w_κ = weight, seed = 1)
    end

    # Diagnostic cutoffs must be probabilities strictly between zero and one -
    for α in (-0.1, 0.0, 1.0, 1.1, NaN, Inf)
        @test_throws ArgumentError JumpHMM.validate(m, g; α = α, number_of_paths = 1, seed = 1)
    end
    @test rand() == rand(saved)

    # A zero weight scores clustering alone, and extreme units must leave the target unchanged -
    @test JumpHMM.tune(m, 1e100g; ϵ_range = [1.0], λ_range = [10.0], w_κ = 0.0, seed = 1).ϵ == 1.0
    @test JumpHMM.validate(m, 1e-100g; number_of_paths = 1, seed = 1).kurtosis_emp ≈ kurtosis(g)

    # The builder and tuner both store the effective tail width -
    tuned = JumpHMM.tune(m, g; ϵ_range = [1.0], λ_range = [10.0], N_tail = 5, seed = 1)
    @test tuned.N_tail == m.number_of_states
end

@testset "Empirical distances (#32, #62)" begin

    # Duplicating a sample changes no mass, while inserting a midpoint moves one third of the mass -
    x = [0.0, 2.0]
    @test JumpHMM.wasserstein_distance(x, repeat(x, 2)) == 0.0
    @test JumpHMM.wasserstein_distance(x, [0.0, 1.0, 2.0]) ≈ 1 / 3
    @test JumpHMM.wasserstein_distance([0.0, 0.0], [1e308, 1e308]) == 1e308
    @test JumpHMM.wasserstein_distance([-1e308, 1e308], [1e308]) == 1e308
    @test JumpHMM.hellinger_distance([-1e308], [1e308]) == 1.0

    # Adjacent subnormals leave no representable interior Float64 edges -
    step = nextfloat(0.0)
    @test JumpHMM.hellinger_distance([0.0], [step]) == 1.0
    @test JumpHMM.wasserstein_distance([0.0], [step, step]) == step

    # Samples of size 2401 have 49 equal-width bins, so 1 belongs in the second bin -
    x = [0.0; fill(1.0, 2399); 49.0]
    y = [0.0; fill(1.5, 2399); 49.0]
    @test JumpHMM.hellinger_distance(x, y) == 0.0
    below = [0.0; fill(prevfloat(1.0), 2399); 49.0]
    overlap = (sqrt(2400.0) + 1) / 2401 # shared mass at zero and the final edge
    @test JumpHMM.hellinger_distance(x, below) ≈ sqrt(1 - overlap)

    # Undefined samples cannot define a probability distribution -
    for distance in (JumpHMM.wasserstein_distance, JumpHMM.hellinger_distance), bad in (Float64[], [NaN], [Inf])
        @test_throws ArgumentError distance(bad, [0.0])
        @test_throws ArgumentError distance([0.0], bad)
    end
end

@testset "Shared Anderson-Darling normalization (#69)" begin

    # Reuse a test of the same sample sizes and compare the complete p-values, including ties -
    x = [1.0, 2.0, 3.0, 2.0, 3.0]
    initial = KSampleADTest(x, reverse(x))

    # The second path has its own pooled observations and ranks -
    for y in (x, reverse(x), [1.5, 2.0, 2.0, 7.0, 8.0])
        @test JumpHMM._ad_pvalue(x, y, initial) == pvalue(KSampleADTest(x, y))
    end

    # All paths in validation must reproduce the corresponding independent calls -
    model = JumpHMM.build(MyJumpHiddenMarkovModel, (growth_rates = x, number_of_states = 2, ν = 5.0))
    report = JumpHMM.validate(model, x; number_of_paths = 4, seed = 7)
    paths = JumpHMM.simulate(model, length(x); number_of_paths = 4, seed = 7)
    @test report.ad_pvalue == [pvalue(KSampleADTest(x, y)) for y in eachcol(paths.growth_rates)]
end
