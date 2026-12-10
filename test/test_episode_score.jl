using Distributions

@testset "Predictive density of the jump simulator" begin
    m = build(MyJumpHiddenMarkovModel,(growth_rates=randn(Xoshiro(261),400),
        number_of_states=3, ν=5., N_tail=2, p_neg=.7))
    y = [.13,-.72,1.1,-.25,.6]
    laws = m.emission_μ .+ m.emission_σ .* Ref(TDist(m.ν))
    tail = [.35,.5,.15] # The middle state belongs to both tails.

    # Independently enumerate each possible start, duration, and state.
    function enumerated(history, e, λ)
        T = length(history)
        function rest(day, previous)
            day > T && return 1.
            emission = pdf.(laws,history[day])
            continuation = [rest(day+1,s) for s in 1:3]
            law = Poisson(λ)
            density = (1-e+e*pdf(law,0)) * dot(m.transition[previous,:],emission .* continuation)
            forced_density = 1.
            for duration in 1:T-day+1
                last = day + duration - 1
                mass = last == T ? ccdf(law,duration-1) : pdf(law,duration)
                end_emission = pdf.(laws,history[last])
                following = [rest(last+1,s) for s in 1:3]
                density += e * mass * forced_density * dot(tail,end_emission .* following)
                forced_density *= dot(tail,end_emission)
            end
            return density
        end
        return sum(m.stationary[s]*pdf(laws[s],history[1])*rest(2,s) for s in 1:3)
    end
    for e in (0.,.06,1.), λ in (0.,.8,100.)
        scores = episode_log_scores(m,y; ϵ=e,λ=λ)
        for t in eachindex(y)
            @test sum(scores[1:t]) ≈ log(enumerated(y[1:t],e,λ)) atol=1e-11
        end
    end
    @test sum(episode_log_scores(m,y; ϵ=0.)) ≈ log_likelihood(m,y)
    history = randn(Xoshiro(126),600)
    @test episode_log_scores(m,history;ϵ=.1,λ=5.,duration_tolerance=1e-10) ≈
        episode_log_scores(m,history;ϵ=.1,λ=5.,duration_tolerance=1e-14) atol=1e-8
    @test_throws ArgumentError episode_log_scores(m, Float64[])
    @test_throws ArgumentError episode_log_scores(m, [NaN])
    @test_throws ArgumentError episode_log_scores(m, y; ϵ=1.1)
    @test_throws ArgumentError episode_log_scores(m, y; λ=-1.)
end

@testset "Absolute-return correlation grid" begin
    x = randn(Xoshiro(254),100)
    m = build(MyJumpHiddenMarkovModel,(growth_rates=x[1:80],number_of_states=5,ν=5.))
    settings = [(0.,0.),(.005,10.)]
    rows = episode_acf_grid(m,x[81:end],settings;lag_count=3,number_of_paths=6,seed=4)
    for row in rows
        trial = deepcopy(m)
        trial.ϵ, trial.λ = row.epsilon,row.duration
        paths = simulate(trial,20;number_of_paths=6,seed=4)
        expected = [mean(cor(abs.(g[1:end-k]),abs.(g[k+1:end])) for g in eachcol(paths.growth_rates)) for k in 1:3]
        @test row.simulated_acf ≈ expected
        @test row.error ≈ mean(abs.(expected-row.observed_acf))
    end
    @test_throws ArgumentError episode_acf_grid(m, ones(30),settings)
end

@testset "Clustering and fat tails on the same paths" begin
    g = randn(Xoshiro(37),150)
    m = build(MyJumpHiddenMarkovModel,(growth_rates=g[1:100],number_of_states=7,ν=5.))
    validation = g[101:end]
    for epsilon in (0., .035)
        trial = deepcopy(m)
        trial.ϵ, trial.λ = epsilon, 4.
        result = episode_fit_score(m,validation;ϵ=epsilon,λ=4.,lag_count=4,number_of_paths=12,seed=31)
        kept = Vector{Float64}[]
        tried = 0
        while length(kept) < 12
            draw = simulate(trial,50;number_of_paths=12,seed=tried == 0 ? 31 : nothing)
            for i in axes(draw.episodes,2)
                tried += 1
                if epsilon == 0 || any(draw.episodes[:,i])
                    push!(kept,draw.growth_rates[:,i])
                end
                length(kept)==12 && break
            end
        end
        expected = [mean(cor(abs.(x[1:end-k]),abs.(x[k+1:end])) for x in kept) for k in 1:4]
        @test result.simulated_acf ≈ expected
        @test result.tried == tried
        @test result.mean_excess ≈ mean(kurtosis.(kept))
        @test result.tail_error ≈ abs(mean(kurtosis.(kept))-kurtosis(validation))
    end
    @test_throws ArgumentError episode_fit_score(m,validation;ϵ=1e-20,λ=1.,number_of_paths=2,max_candidates=2)
end

@testset "Unconditional calibration includes every draw" begin
    g = randn(Xoshiro(88), 120)
    model = build(MyJumpHiddenMarkovModel, (growth_rates=g, number_of_states=6, ν=5.0, ϵ=0.005, λ=8.0))
    draws = simulate(model, length(g); number_of_paths=40, seed=79)
    @test 0 < count(any(draws.episodes; dims=1)) < 40
    score = episode_fit_score(model, g; lag_count=3, number_of_paths=40, seed=79, condition_on_episode=false)
    @test score.kept == score.tried == 40
    @test score.mean_excess ≈ mean(kurtosis(x) for x in eachcol(draws.growth_rates))
    @test score.simulated_acf ≈ [mean(cor(abs.(x[1:end-k]), abs.(x[k+1:end])) for x in eachcol(draws.growth_rates)) for k in 1:3]
end
