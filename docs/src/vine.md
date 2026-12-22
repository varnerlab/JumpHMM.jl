# Vine Copula

```@meta
CurrentModule = JumpHMM
```

A vine copula builds the dependence of many assets from copulas of two assets, one on each edge of a sequence of trees. Each edge picks its own copula family. Different pairs of assets can then have different kinds of dependence.

The [`MyVineCopulaModel`](@ref) type holds a C-vine, in which each tree has one center asset linked to every later asset.

## Bivariate copula families
Each edge holds one of five bivariate copula families. All parameters must be finite.

| Type | Parameters | Tail dependence |
|:---|:---|:---|
| [`MyGaussianBivariateCopulaModel`](@ref) | the correlation `ρ`, strictly between `-1` and `1` | none |
| [`MyStudentTBivariateCopulaModel`](@ref) | `-1 < ρ < 1` and `ν > 0` | both tails, with a Gaussian approximation for `ν >= 1e8` |
| [`MyClaytonBivariateCopulaModel`](@ref) | the dependence parameter `θ`, above `0` | lower tail |
| [`MyGumbelBivariateCopulaModel`](@ref) | the dependence parameter `θ`, at least `1` | upper tail for `θ > 1`, independence at `θ = 1` |
| [`MyFrankBivariateCopulaModel`](@ref) | the dependence parameter `θ`, finite | none |

Lower tail dependence means that two assets tend to fall together on their worst days. Upper tail dependence means that two assets tend to rise together on their best days. Each family can also be built from its parameters, for example `JumpHMM.build(JumpHMM.MyClaytonBivariateCopulaModel, (θ = 2.0,))`.

For a manually specified Student-t pair, the calculations use the Gaussian limit when `ν >= 1e8`. For small positive `ν`, a tail quantile can exceed the supported floating-point range. The package raises an `ArgumentError` in that case.

## How build fits the vine
The [`build`](@ref build(::Type{MyVineCopulaModel}, ::NamedTuple)) function fits the vine to a matrix of growth rates, with one row per day and one column per asset. Each column must contain finite values and at least two distinct growth rates.

1. Rank the growth rates within each column, giving equal observations their average rank. Divide by the number of days plus one.
2. For each asset, sum the absolute values of Kendall’s tau with all other assets. Order the assets from largest sum to smallest.
3. In tree ``k``, pair the ``k``-th asset in this order with each later asset. Fit the candidate families using the pair’s Kendall correlation. Select the family with the smallest finite Akaike information criterion, twice the number of parameters minus twice the log-likelihood.
4. Replace each later asset’s rank by its conditional probability given the center asset of this tree. Tree ``k + 1`` then describes the dependence that remains after tree ``k``.

Perfect rank agreement would require infinite Frank, Clayton and Gumbel parameters. The fit skips those candidates. At perfect rank reversal it skips Frank. The Gaussian and Student-t candidates limit the correlation to the interval from `-0.999` to `0.999`. The Student-t fit selects its degrees of freedom by log-likelihood.

A vine of ``d`` assets has ``d - 1`` trees, and tree ``k`` has ``d - k`` edges. The following example assumes `R` has at least two columns.

```julia
vine = JumpHMM.build(JumpHMM.MyVineCopulaModel, (growth_rates = R,));   # R: the growth rates (1/year), days × assets
vine.order                    # the order of the assets in the vine
vine.edges[1][1].copula       # the bivariate copula of the first edge of tree 1
```

Each edge is a [`MyVineEdgeModel`](@ref) with the two assets `first` and `second`, the assets it is conditioned on (`conditioned`), and its bivariate copula (`copula`). Every index must be positive and appear only once in the edge. The edge keeps its own copy of the conditioning indices.

## Sample
The [`sample_dependence`](@ref sample_dependence(::MyVineCopulaModel, ::Int64)) function draws uniform numbers from the vine, with one row per day and one column per asset. For each day, it draws one independent uniform number per asset and passes these uniform numbers through the inverse conditional distributions of the edges, from the last tree back to the first. Each inverse step uses the root rank conditional on the earlier roots. For example, when drawing a third asset, the second tree uses the second asset’s probability rank conditional on the first asset. Version 0.7.1 corrects this step for vines with three or more assets.

The draws come from the global random number generator. A [portfolio](portfolio.md) uses the vine draws as it uses the uniform numbers of the other copulas.

```julia
U = JumpHMM.sample_dependence(vine, 252);   # 252 days × assets, every value strictly between 0 and 1
```
