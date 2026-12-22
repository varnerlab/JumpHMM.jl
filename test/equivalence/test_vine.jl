using Random
using StatsBase: ordinalrank, corkendall

"""
    vine_family_label(copula::JumpHMM.AbstractBivariateCopulaModel) -> String

Name the family of a bivariate copula: "gaussian", "studentt", "clayton", "gumbel", or "frank".
"""
function vine_family_label(copula::JumpHMM.AbstractBivariateCopulaModel)::String

    # Map the fitted family to its frozen key.
    if copula isa JumpHMM.MyGaussianBivariateCopulaModel
        return "gaussian";
    elseif copula isa JumpHMM.MyStudentTBivariateCopulaModel
        return "studentt";
    elseif copula isa JumpHMM.MyClaytonBivariateCopulaModel
        return "clayton";
    elseif copula isa JumpHMM.MyGumbelBivariateCopulaModel
        return "gumbel";
    elseif copula isa JumpHMM.MyFrankBivariateCopulaModel
        return "frank";
    end
    error("unknown bivariate copula family $(typeof(copula))");
end

"""
    vine_family_parameters(copula::JumpHMM.AbstractBivariateCopulaModel) -> Array{Float64,1}

Parameters of a bivariate copula: ρ for gaussian; ρ then ν for studentt; θ for the others.
"""
function vine_family_parameters(copula::JumpHMM.AbstractBivariateCopulaModel)::Array{Float64,1}

    # Read the correlation first for elliptical models.
    if copula isa JumpHMM.MyGaussianBivariateCopulaModel
        return [copula.ρ];
    elseif copula isa JumpHMM.MyStudentTBivariateCopulaModel
        return [copula.ρ, copula.ν];
    end
    return [copula.θ];
end

@testset "Vine fit on the original 0.4.1 rank inputs" begin

    # Break the ties as 0.4.1 did for an exact comparison of fitted parameters.
    R = Float64.(mapslices(ordinalrank, reference["finance/G_all"][:, 2:5]; dims = 1))

    vine = JumpHMM.build(JumpHMM.MyVineCopulaModel, (growth_rates = R,))
    families = String[]
    parameters = Float64[]

    # Inspect the fitted trees in order.
    for tree ∈ vine.edges

        # The reference stores one family and its parameters for every edge.
        for edge ∈ tree
            push!(families, vine_family_label(edge.copula))
            append!(parameters, vine_family_parameters(edge.copula))
        end
    end
    @test vine.order == reference["vine/order"]
    @test families == reference["vine/families"]
    @test parameters == reference["vine/parameters"]
    Random.seed!(10)

    # The root is unchanged. The first conditional draw uses the factored Student-t scale.
    root, second = vine.order[1:2]
    draws = JumpHMM.sample_dependence(vine, 200)
    @test draws[:, root] == reference["vine/U"][:, root]
    @test maximum(abs.(draws[:, second] - reference["vine/U"][:, second])) < 1e-13
end

@testset "Bivariate copulas on the original 0.4.1 rank inputs" begin

    # Keep the original ranks fixed while testing the revised numerical formulas.
    ranks = mapslices(ordinalrank, reference["finance/G_all"][:, 2:3]; dims = 1)
    pits = ranks ./ (size(ranks, 1) + 1)
    u0 = pits[:, 1]
    v0 = pits[:, 2]
    cases = Dict("pos" => (u0, v0), "neg" => (u0, 1.0 .- v0))
    families = [("gaussian", JumpHMM.MyGaussianBivariateCopulaModel), ("studentt", JumpHMM.MyStudentTBivariateCopulaModel),
                ("clayton", JumpHMM.MyClaytonBivariateCopulaModel), ("gumbel", JumpHMM.MyGumbelBivariateCopulaModel),
                ("frank", JumpHMM.MyFrankBivariateCopulaModel)]
    grid = [0.05, 0.25, 0.5, 0.75, 0.95]

    # Compare both signs of dependence.
    for case ∈ ["pos", "neg"]
        u, v = cases[case]

        # Match each fitted family with its own reference values.
        for (label, family) ∈ families
            prefix = "bicop/" * label * "/" * case
            c = JumpHMM._bicop_fit(family, u, v)

            # Frank now matches the empirical tau to machine precision. Compare formulas at the old parameter.
            params = reference[prefix * "/parameters"]

            # The other four families still use the historical parameters.
            if label == "frank"
                @test JumpHMM._frank_tau(c.θ) ≈ corkendall(u, v) atol=1e-12
                @test abs(c.θ - only(params)) < 0.01 # width of the old bisection bracket
                c = JumpHMM.build(family, (θ = only(params),))
            else
                @test vine_family_parameters(c) == params
            end

            # Evaluate the same grid of marginal and conditional ranks as 0.4.1.
            logpdf = Float64[]
            hfunc = Float64[]
            hinv = Float64[]

            # Fix the first rank for one row of the grid.
            for a ∈ grid

                # Vary the conditioning rank along that row.
                for b ∈ grid
                    push!(logpdf, JumpHMM._bicop_logpdf(c, a, b))
                    push!(hfunc, JumpHMM._bicop_hfunc(c, a, b))
                    push!(hinv, JumpHMM._bicop_hinv(c, a, b))
                end
            end

            # The revised arithmetic perturbs the last bits of density and probability calculations.
            @test maximum(abs.(logpdf - reference[prefix * "/logpdf"])) < 1e-12
            @test maximum(abs.(hfunc - reference[prefix * "/hfunc"])) < 1e-13

            # The three old numerical inverses stopped at an interval width of 1e-8.
            bound = 1e-13

            # Allow exactly half the old bracket width for those three families.
            if label ∈ ("clayton", "gumbel", "frank")
                bound = 5e-9 # maximum error at the midpoint of the final bracket
            end
            @test maximum(abs.(hinv - reference[prefix * "/hinv"])) < bound
        end
        @test vine_family_label(JumpHMM._select_bicop(u, v)) == reference["bicop/select/" * case]
    end
end
