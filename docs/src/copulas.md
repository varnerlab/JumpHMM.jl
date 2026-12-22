# Copulas

```@meta
CurrentModule = JumpHMM
```

A copula is a joint distribution of uniform numbers, one for each asset. It describes how the assets move together, apart from the distribution of each asset. The package has two copulas for many assets, [`MyGaussianCopulaModel`](@ref) and [`MyStudentTCopulaModel`](@ref), and a vine copula, which the [Vine Copula](vine.md) page describes.

## Build
Both copulas are built from a matrix of growth rates, with one row per day and one column per asset. Supply at least one column, with finite growth rates and at least two distinct values in each column. A constant series has no rank variance, so it cannot be used to fit a correlation.

```julia
R = JumpHMM.excess_growth_rates(prices; rf = 0.0, Δt = 1/252);   # the growth rates (1/year), days × assets
copula = JumpHMM.build(JumpHMM.MyStudentTCopulaModel, (growth_rates = R,));
copula.Σ   # the correlation matrix of the copula
copula.ν   # the degrees of freedom of the copula
```

Rank the growth rates within each asset. Equal values share the average of their ranks, so their order in the data does not break ties. Divide the ranks by the number of days plus one to get values strictly between `0` and `1`. The correlation matrix ``\Sigma`` of the resulting ranks gives the initial estimate for the copula.

The sampler needs a positive definite correlation matrix. If any eigenvalue of ``\Sigma`` falls below `1e-8`, the fit raises every eigenvalue below that threshold to `1e-8`, rescales the matrix to a unit diagonal and checks the result.

For the Student-t copula, the fit chooses the degrees of freedom ``\nu`` with the largest finite log-likelihood among `3, 4, 5, 6, 7, 8, 10, 15, 20, 30`. The fit uses the same Cholesky factor of ``\Sigma`` for every candidate and raises an error if no score is finite. For a single asset every choice gives the same uniform distribution, so the package uses `30`.

## Sample
The [`sample_dependence`](@ref sample_dependence(::MyStudentTCopulaModel, ::Int64)) function draws uniform numbers from a copula, with one row per day and one column per asset. The draws come from the global random number generator. To repeat a sample, call `Random.seed!` first.

```julia
import Random

Random.seed!(5660);
U = JumpHMM.sample_dependence(copula, 252);   # 252 days × assets, every value strictly between 0 and 1
```

In a [portfolio](portfolio.md), we put the simulated growth rates of each asset in the order of the ranks of its column of `U`. Reordering preserves each asset’s simulated values but can break up runs of large or small moves.
