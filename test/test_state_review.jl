@testset "Observed prices and rates" begin

    # A missing listing date is allowed only before the first observed close (#26).
    prices = [NaN 1.; 2. 2.; 3. 3.]
    @test isnan(excess_growth_rates(prices)[1,1])
    @test_throws ArgumentError excess_growth_rates([1., NaN, 2.])
    @test_throws ArgumentError excess_growth_rates([-1., -2.])
    @test_throws ArgumentError excess_growth_rates([1. 0.; 0. Inf])
    @test_throws ArgumentError excess_growth_rates([1.,2.]; rf=Inf)
    @test_throws ArgumentError prices_from_growth_rates([1.], 1.; rf=NaN)
    @test_throws ArgumentError prices_from_growth_rates([Inf], 1.)
    base = (growth_rates=[-1.,1.], number_of_states=2, ν=5.)

    # Check both directions of conversion and the model builder.
    for value in (0., -1., Inf, NaN)
        @test_throws ArgumentError prices_from_growth_rates([0.], value)
        @test_throws ArgumentError prices_from_growth_rates([0.], 1.; Δt=value)
        @test_throws ArgumentError excess_growth_rates([1.,2.]; Δt=value)
        @test_throws ArgumentError build(MyJumpHiddenMarkovModel, merge(base, (Δt=value,)))
    end

    # Compare against high-precision log differences and test each reconstructed price (#27).
    for values in ([100., nextfloat(100.)], [1e-200, 1e200, 1e-200])
        rates = Float64.(diff(log.(big.(values))))
        @test excess_growth_rates(values; Δt=1.) ≈ rates rtol=2e-14
        rebuilt = prices_from_growth_rates(rates, first(values); Δt=1.)
        @test all(isapprox.(rebuilt, values; rtol=2e-13))
    end
end

@testset "State support and scales" begin

    # Numeric half-open order puts both signed zeros in the same state (#25, #52).
    @test assign_states([-1.,0.,1.], [-1.,-0.,0.,1.]) == [1,2,2,2]

    # Reject malformed state intervals.
    for edges in (Float64[], [0.], [0.,0.,1.], [1.,0.], [0.,NaN])
        @test_throws ArgumentError assign_states(edges, [0.])
    end

    # Reject rates outside the covered domain.
    for rate in (-1., 3., NaN)
        @test_throws ArgumentError assign_states([0.,1.,2.], [rate])
    end

    # Only a closed class can receive mass, even with a highly informative emission (#24).
    g = [3.,3.001,0.001,0.,-0.001,0.0002,0.0005]
    m = build(MyJumpHiddenMarkovModel, (growth_rates=g, number_of_states=4, ν=5.))
    @test m.stationary == [0.,0.75,0.25,0.]
    @test only(decode(m, [3.])) == 2
    @test forward_filter(m, [3.])[1,4] == 0

    # Reject nonunique or malformed transition laws.
    for T in ([1. 0.;0. 1.], [0.5 NaN;0.5 0.5], [0.4 0.2;0.5 0.5], [-1. 2.;1. 0.], zeros(0,0), ones(2,1))
        @test_throws ArgumentError stationary_distribution(T)
    end
    a, q = 5/32, 2.0^-53
    @test stationary_distribution([1-a a 0.;a 1-a-q q;0. q 1-q]) ≈ fill(1/3,3)
    @test stationary_distribution([1. 1e-20; 1. 0.])[2] ≈ 1e-20
    weak = build(MyJumpHiddenMarkovModel, (growth_rates=[-1.,-1.,0.,-1.,3.,0.,0.,3.,3.,-1.],
        number_of_states=3, ν=5., p_replay=prevfloat(1.)))
    @test replay_distribution(weak) ≈ fill(1/3, 3)

    # Direct estimators require aligned labels and a usable global sample (#40, #53).
    @test_throws ArgumentError estimate_transition([3], 2)
    @test_throws ArgumentError estimate_transition(Int[], 0)
    @test_throws ArgumentError estimate_emissions([1,2], [1.,2.,300.], 2)
    @test_throws ArgumentError estimate_emissions([1,3], [1.,2.], 2)

    # A fallback scale must be estimable from the entire sample.
    for rates in (Float64[], [1.], [1.,1.], [1.,NaN], [1.,Inf])
        @test_throws ArgumentError estimate_emissions(ones(Int, length(rates)), rates, 1)
    end
    @test_throws ArgumentError estimate_emissions([1,2], [1.,2.], 2; min_obs=1)
    base = (growth_rates=[-2.,-1.,1.,2.], number_of_states=4, ν=5.)
    @test_throws ArgumentError build(MyJumpHiddenMarkovModel, merge(base, (min_obs=1,)))

    # Scales must survive extreme units and boundaries must remain distinct (#64).
    for unit in (1e-200, 1e200)
        fit = estimate_emissions([1,1], [unit,2unit], 1)
        @test only(fit.σ) ≈ unit / sqrt(2)
    end
    partition = laplace_boundaries([-1e308,1e308], 2)
    @test partition.b == 1e308
    @test partition.boundaries == [-Inf,0.,Inf]
    @test_throws ArgumentError laplace_boundaries([1.,nextfloat(1.)], 4)

    # Edited probability fields must be checked before the caller's RNG changes (#49–51).
    @test_throws ArgumentError build(MyJumpHiddenMarkovModel, merge(base, (λ=Inf,)))
    active = build(MyJumpHiddenMarkovModel, merge(base, (ϵ=1., N_tail=8)))
    @test active.N_tail == 4

    # Exercise each editable probability independently.
    for key in (:ϵ, :p_neg, :p_replay), value in (NaN, -0.1, 1.1)
        edited = deepcopy(active)
        setproperty!(edited, key, value)
        Random.seed!(15)
        expected = rand()
        Random.seed!(15)
        @test_throws ArgumentError simulate(edited, 5; number_of_paths=1, seed=21)
        @test rand() == expected
    end

    # A tail outside Float64 must be reported instead of silently redrawn (#65).
    heavy = build(MyJumpHiddenMarkovModel, merge(base, (ν=0.01,)))
    @test_throws ArgumentError simulate(heavy, 100000; number_of_paths=1, seed=11)
end
