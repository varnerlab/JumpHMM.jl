
# Use independent distribution formulas for the likelihood and conditional density checks.
using Distributions: TDist, MvTDist, Normal, quantile, logpdf
using StatsBase: corkendall

@testset "Copula fits and numerical limits" begin

    # Verify the same midranks after a permutation of a balanced two-by-two table (#9).
    @testset "Ties" begin
        R = [0.0 0.0; 0.0 1.0; 1.0 0.0; 1.0 1.0]
        @test JumpHMM._uniform_ranks(R) == [0.3 0.3; 0.3 0.7; 0.7 0.3; 0.7 0.7]

        # Every fitted family needs variation in each input column.
        for T ∈ (MyGaussianCopulaModel, MyStudentTCopulaModel, MyVineCopulaModel)
            @test_throws ArgumentError JumpHMM.build(T, (growth_rates = hcat(zeros(4), 1:4),))
            first_fit = JumpHMM.build(T, (growth_rates = R,))
            permuted = JumpHMM.build(T, (growth_rates = R[[4, 2, 3, 1], :],))

            # A vine keeps the same family and parameters. The other models have zero rank correlation.
            if T == MyVineCopulaModel
                pair = first_fit.edges[1][1].copula
                other = permuted.edges[1][1].copula
                @test typeof(pair) == typeof(other)

                # Compare each parameter, including the degrees of freedom of a Student-t edge.
                if typeof(pair) == typeof(other)

                    # Only matching families share a parameter list.
                    for name ∈ fieldnames(typeof(pair))
                        @test getfield(pair, name) == getfield(other, name)
                    end
                end
            else
                @test first_fit.Σ ≈ I
                @test permuted.Σ ≈ I
            end
        end
    end

    # Duplicate columns must leave positive variance in their contrast after repair (#17, #18).
    @testset "Correlation and Student-t likelihood" begin
        R = [3.0 2.0 2.0; 2.0 4.0 4.0; 1.0 1.0 1.0; 4.0 3.0 3.0]
        contrast = [0.0, 1.0, -1.0]

        # Both fits use the same repaired correlation.
        for T ∈ (MyGaussianCopulaModel, MyStudentTCopulaModel)
            model = JumpHMM.build(T, (growth_rates = R,))
            @test dot(contrast, model.Σ * contrast) > 1e-9
            @test all(==(1.0), diag(model.Σ))

            # The chosen degrees of freedom must have a finite likelihood.
            if T == MyStudentTCopulaModel
                @test isfinite(JumpHMM._studentt_copula_loglik(R ./ 5, model.Σ, model.ν))
            end
        end

        # Check the whole search against the joint density on the same matrix, even for opposite ranks.
        R = [2.0 2.0 1.0; 1.0 3.0 2.0; 3.0 1.0 3.0]
        model = JumpHMM.build(MyStudentTCopulaModel, (growth_rates = R,))
        grid = [3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 10.0, 15.0, 20.0, 30.0]
        scores = Float64[]

        # Compute joint minus marginal log densities for each grid point.
        for ν ∈ grid
            x = quantile.(TDist(ν), R ./ 4) # ranks divided by the number of observations plus one
            joint = MvTDist(ν, model.Σ)
            score = sum(logpdf(joint, row) for row ∈ eachrow(x)) - sum(logpdf.(TDist(ν), x))
            push!(scores, score)
            @test JumpHMM._studentt_copula_loglik(R ./ 4, model.Σ, ν) ≈ score
        end
        @test model.ν == grid[argmax(scores)] == 3.0

        # Invalid probabilities, matrices and degrees of freedom must return the failure value.
        S = [1.0 0.0; 0.0 1.0]
        @test JumpHMM._studentt_copula_loglik([0.0 0.4], S, 5.0) == -Inf
        @test JumpHMM._studentt_copula_loglik([0.3 0.4], S, -1.0) == -Inf
        @test JumpHMM._studentt_copula_loglik([0.3 0.4], ones(2, 2), 5.0) == -Inf
    end

    # Use the same weak negative association on every Julia version (#12).
    @testset "Frank sign and AIC" begin
        x = collect(1.0:100.0) / 101
        y = [80, 74, 13, 15, 4, 90, 55, 37, 25, 93, 100, 26, 69, 28, 41, 52, 88, 49, 58, 7,
             82, 53, 56, 47, 24, 50, 97, 81, 12, 96, 31, 23, 5, 11, 2, 46, 62, 32, 78, 72,
             51, 65, 64, 75, 68, 60, 77, 73, 92, 35, 8, 10, 54, 79, 87, 85, 57, 20, 84, 17,
             89, 1, 9, 33, 14, 30, 86, 91, 99, 34, 42, 16, 18, 36, 98, 63, 76, 48, 27, 29,
             19, 59, 22, 38, 94, 66, 61, 71, 40, 3, 21, 83, 95, 6, 43, 45, 70, 39, 67, 44] / 101
        @test -0.001 < corkendall(x, y) < 0
        T = MyFrankBivariateCopulaModel
        @test JumpHMM._bicop_fit(T, x, y).θ == -0.01
        @test JumpHMM._bicop_fit(T, x, 1.0 .- y).θ == 0.01
        @test JumpHMM._bicop_fit(T, [0.2, 0.4, 0.6, 0.8], [0.4, 0.8, 0.2, 0.6]).θ == 0.0
        @test JumpHMM._select_bicop(x, y) isa T
    end

    # Simulate positive and negative Frank pairs using an independent exponential formula (#13, #14).
    @testset "Strong Frank dependence" begin
        rng = Xoshiro(4)
        v, w = rand(rng, 500), rand(rng, 500)

        # The second case requires searching beyond an absolute parameter of fifty.
        for a ∈ (40.0, 75.0)
            b = (1 .- w) .* exp.(-a .* v)
            u = (log.(w .+ b) .- log.(b .+ w .* exp(-a))) ./ a

            # Reflect one coordinate to obtain a negative Frank parameter.
            if a == 75.0
                u = 1 .- u
            end
            fit = JumpHMM.build(MyVineCopulaModel, (growth_rates = hcat(u, v),))
            pair = fit.edges[1][1].copula
            @test pair isa MyFrankBivariateCopulaModel

            # The Frank parameter must attain the sample Kendall correlation.
            if pair isa MyFrankBivariateCopulaModel
                @test JumpHMM._frank_tau(pair.θ) ≈ corkendall(u, v) atol=1e-8
            end
        end

        # The diagonal has a simple density and conditional probability even for large parameters.
        for θ ∈ (40.0, 1000.0)
            pair = JumpHMM.build(MyFrankBivariateCopulaModel, (θ = θ,))
            denominator = 2 - exp(-0.9θ) - exp(-0.1θ)
            @test JumpHMM._bicop_hfunc(pair, 0.9, 0.9) ≈ -expm1(-0.9θ) / denominator
            @test JumpHMM._bicop_logpdf(pair, 0.9, 0.9) ≈ log(-θ * expm1(-θ)) - 2log(denominator)
        end
    end

    # Compare against the closed forms on the diagonal without raising a tail probability to a negative power (#15).
    @testset "Clayton and Gumbel tails" begin
        θ = 40.0
        p = 1e-9
        clayton = JumpHMM.build(MyClaytonBivariateCopulaModel, (θ = θ,))
        s = 2 - p^θ
        @test JumpHMM._bicop_hfunc(clayton, p, p) ≈ s^(-1 - 1/θ)
        @test JumpHMM._bicop_logpdf(clayton, p, p) ≈ log1p(θ) - log(p) - (2 + 1/θ) * log(s)
        gumbel = JumpHMM.build(MyGumbelBivariateCopulaModel, (θ = θ,))
        z = -log(1 - p)
        b = 2^(1/θ)
        @test JumpHMM._bicop_hfunc(gumbel, 1-p, 1-p) ≈ exp((1-b)*z) * b/2
        @test JumpHMM._bicop_logpdf(gumbel, 1-p, 1-p) ≈ (2-b)*z - log(z) + (1-2θ)*log(b) + log(b*z + θ - 1)
    end

    # Invert the lower probability limit and preserve the order of nearby ranks (#16).
    @testset "Inverse probabilities" begin
        clayton = JumpHMM.build(MyClaytonBivariateCopulaModel, (θ = 2.0,))
        @test JumpHMM._bicop_hinv(clayton, 1e-10, 0.9) ≈ 1 / sqrt(1 + (1e-10^(-2/3) - 1) / 0.9^2)
        vine = JumpHMM.build(MyVineCopulaModel, (growth_rates = [1.0 1.0; 2.0 3.0; 3.0 2.0; 4.0 4.0],))
        θ = vine.edges[1][1].copula.θ
        Random.seed!(5764)
        draws = JumpHMM.sample_dependence(vine, 2263)
        Random.seed!(5764)
        innovations = reduce(hcat, [rand(2) for _ ∈ 1:2263])
        u, w = eachrow(innovations)
        exact = @. (1 + u^(-θ) * expm1(-θ/(θ+1) * log(w)))^(-1/θ)
        @test sortperm(draws[:, 2]) == sortperm(exact)
        @test draws[:, 2] ≈ exact rtol=1e-13

        # Distinguish two innovations that were inside the same bisection interval.
        for pair ∈ (clayton, JumpHMM.build(MyGumbelBivariateCopulaModel, (θ = 2.0,)),
                JumpHMM.build(MyFrankBivariateCopulaModel, (θ = -20.0,)))
            u1 = JumpHMM._bicop_hinv(pair, 0.4, 0.7)
            u2 = JumpHMM._bicop_hinv(pair, 0.4 + 1e-12, 0.7)
            @test u2 > u1
            @test JumpHMM._bicop_hfunc(pair, u1, 0.7) ≈ 0.4 atol=1e-14
            lower = JumpHMM._bicop_hinv(pair, 1e-10, 0.7)
            @test lower > 1e-10
            @test JumpHMM._bicop_hfunc(pair, lower, 0.7) ≈ 1e-10 rtol=1e-12
        end
    end

    # Reject unbounded pair parameters and omit unattainable families from the edge search (#28).
    @testset "Parameter domains" begin
        @test_throws ArgumentError JumpHMM.build(MyStudentTBivariateCopulaModel, (ρ = 0.5, ν = Inf))
        u = [0.25, 0.5, 0.75]

        # A perfect positive association needs an infinite parameter for these three families.
        for T ∈ (MyClaytonBivariateCopulaModel, MyGumbelBivariateCopulaModel, MyFrankBivariateCopulaModel)
            @test_throws ArgumentError JumpHMM.build(T, (θ = Inf,))
            @test_throws ArgumentError JumpHMM._bicop_fit(T, u, u)
        end
        @test_throws ArgumentError JumpHMM._bicop_fit(MyFrankBivariateCopulaModel, u, reverse(u))
        @test isfinite(JumpHMM._select_bicop(u, u).ρ)
    end

    # Exercise the rare endpoints in the three samplers (#29).
    @testset "Open interval" begin
        data = (growth_rates = reshape([1.0, 2.0], 2, 1),)
        gaussian = JumpHMM.build(MyGaussianCopulaModel, data)
        student = JumpHMM.build(MyStudentTCopulaModel, data)
        student.ν = 3.0
        vine = JumpHMM.build(MyVineCopulaModel, data)

        # The three states produce an extreme normal, a tiny chi-square and a zero root in Julia 1.13.
        states = [Xoshiro(0x0ffffffc00000000, 0xfffffe3800000800, 0xc3fc832389b499f4, 0xf00001c400000800),
            Xoshiro(0x0e302ee898bdff00, 0x8be1fc939e59d0ce, 0x3a31d3bd03393cd9, 0x85d1d27b06e42fce),
            Xoshiro(0, 1, 2, 0)]
        saved = copy(Random.default_rng())

        # Set the stream immediately before each test draw.
        for (model, state) ∈ zip((gaussian, student, vine), states)
            copy!(Random.default_rng(), state)
            @test 0.0 < only(JumpHMM.sample_dependence(model, 1)) < 1.0
        end
        copy!(Random.default_rng(), saved)
    end

    # Verify unique positive indices and ownership of the conditioning set (#43, #60).
    @testset "Vine edge indices" begin
        copula = JumpHMM.build(MyGaussianBivariateCopulaModel, (ρ = 0.3,))
        indices = [3]
        edge = JumpHMM.build(MyVineEdgeModel, (first = 1, second = 2, conditioned = indices, copula = copula))
        indices[1] = 1
        @test edge.conditioned == [3]

        # Only the complete vine has enough information to check the upper bound.
        vine = JumpHMM.build(MyVineCopulaModel, (growth_rates = [1.0 1.0; 2.0 3.0; 3.0 2.0],))
        vine.edges[1][1].second = 3
        @test_throws ArgumentError JumpHMM.sample_dependence(vine, 1)

        # Reject self-pairs, nonpositive asset numbers, repeated indices and overlap.
        for (i, j, S) ∈ ((1, 1, Int[]), (0, 2, Int[]), (1, -1, Int[]), (1, 2, [0]), (1, 2, [1]), (1, 2, [2]), (1, 2, [3, 3]))
            @test_throws ArgumentError JumpHMM.build(MyVineEdgeModel, (first = i, second = j, conditioned = S, copula = copula))
        end
    end

    # Check independence, singular correlation and the limiting Student-t distributions (#66).
    @testset "Pair copula limits" begin

        # Both families tend continuously to independence.
        for T ∈ (MyClaytonBivariateCopulaModel, MyFrankBivariateCopulaModel)
            pair = JumpHMM.build(T, (θ = 1e-18,))
            @test JumpHMM._bicop_hfunc(pair, 0.4, 0.7) ≈ 0.4
            @test JumpHMM._bicop_hinv(pair, 0.4, 0.7) ≈ 0.4
            @test abs(JumpHMM._bicop_logpdf(pair, 0.4, 0.7)) < 1e-14
        end

        # At its lower bound Gumbel is exactly independent.
        pair = JumpHMM.build(MyGumbelBivariateCopulaModel, (θ = 1.0,))
        @test JumpHMM._bicop_hfunc(pair, 0.4, 0.7) == 0.4
        @test JumpHMM._bicop_hinv(pair, 0.4, 0.7) == 0.4
        @test JumpHMM._bicop_logpdf(pair, 0.4, 0.7) == 0.0

        # The bivariate density is the conditional density divided by the marginal density.
        r = prevfloat(1.0)
        gaussian = JumpHMM.build(MyGaussianBivariateCopulaModel, (ρ = r,))
        student = JumpHMM.build(MyStudentTBivariateCopulaModel, (ρ = r, ν = 5.0))

        # Compare both families at the same nearly singular correlation.
        for (pair, marginal, conditional) ∈ ((gaussian, Normal(), Normal()), (student, TDist(5), TDist(6)))
            x = quantile(marginal, 0.01)
            scale = sqrt((1-r) * (1+r))

            # The scale of the conditional t distribution also depends on the conditioning value.
            if marginal isa TDist
                scale *= sqrt((5 + x^2) / 6)
            end
            expected = logpdf(conditional, (1-r)*x/scale) - log(scale) - logpdf(marginal, x)
            @test JumpHMM._bicop_logpdf(pair, 0.01, 0.01) ≈ expected
        end

        # The conditional median lies between the lower rank and the unconditional median.
        for (ν, v) ∈ ((0.1, 0.01), (0.01, 0.4))
            pair = JumpHMM.build(MyStudentTBivariateCopulaModel, (ρ = 0.5, ν = ν))
            middle = JumpHMM._bicop_hinv(pair, 0.5, v)
            @test v < middle < 0.5

            # Evaluate the inverse check only for valid ranks. An invalid input can stall a quantile routine.
            if v < middle < 0.5
                @test JumpHMM._bicop_hfunc(pair, middle, v) ≈ 0.5
            end
        end

        # A requested quantile beyond the supported range must fail before a NaN propagates.
        extreme = JumpHMM.build(MyStudentTBivariateCopulaModel, (ρ = 0.5, ν = 0.01))
        @test_throws ArgumentError JumpHMM._bicop_hinv(extreme, 0.5, 1e-10)

        # At very large degrees of freedom the Student-t edge approaches the Gaussian edge.
        gaussian = JumpHMM.build(MyGaussianBivariateCopulaModel, (ρ = 0.5,))
        student = JumpHMM.build(MyStudentTBivariateCopulaModel, (ρ = 0.5, ν = 1e18))

        # Check the conditional distribution, quantile and log density.
        for f ∈ (JumpHMM._bicop_hfunc, JumpHMM._bicop_hinv, JumpHMM._bicop_logpdf)
            @test f(student, 0.9, 0.9) ≈ f(gaussian, 0.9, 0.9)
        end
    end
end
