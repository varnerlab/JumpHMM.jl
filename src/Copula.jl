"""
    _open_probability(x::Float64) -> Float64

Move an exact endpoint of a sampled probability to the nearest interior Float64.
"""
function _open_probability(x::Float64)::Float64

    # Reject a failed distribution calculation before the ranks enter a portfolio.
    if !(0.0 <= x <= 1.0)
        throw(ArgumentError("the copula returned an invalid probability, got $(x)"));
    end
    return clamp(x, nextfloat(0.0), prevfloat(1.0));
end

"""
    sample_dependence(model::MyGaussianCopulaModel, number_of_steps::Int64) -> Array{Float64,2}

Draw dependent uniform numbers from a Gaussian copula. We draw correlated standard normal numbers with the correlation matrix
of the model, and then map each normal number to a uniform number with the standard normal cumulative distribution function.
The draws come from the global random number generator. To repeat a sample, call `Random.seed!` first.

### Arguments
- `model::MyGaussianCopulaModel`: The Gaussian copula
- `number_of_steps::Int64`: The number of rows to draw

### Returns
- `Array{Float64,2}`: The uniform numbers, with `number_of_steps` rows (days) and one column per asset. Every value is strictly between `0` and `1`

### Example
```julia
U = JumpHMM.sample_dependence(copula, 250);
```
"""
function sample_dependence(model::MyGaussianCopulaModel, number_of_steps::Int64)::Array{Float64,2}

    # initialize -
    d = size(model.Σ, 1);

    # draw correlated standard normal numbers, one row per step -
    Z = rand(MvNormal(zeros(d), model.Σ), number_of_steps)';

    # map each normal number to a uniform number -
    U = _open_probability.(cdf.(Normal(), Z));

    # return -
    return U;
end

"""
    sample_dependence(model::MyStudentTCopulaModel, number_of_steps::Int64) -> Array{Float64,2}

Draw dependent uniform numbers from a Student-t copula. We draw correlated Student-t numbers with the correlation matrix and the
degrees of freedom of the model, and then map each number to a uniform number with the Student-t cumulative distribution function.
The draws come from the global random number generator. To repeat a sample, call `Random.seed!` first.

### Arguments
- `model::MyStudentTCopulaModel`: The Student-t copula
- `number_of_steps::Int64`: The number of rows to draw

### Returns
- `Array{Float64,2}`: The uniform numbers, with `number_of_steps` rows (days) and one column per asset. Every value is strictly between `0` and `1`

### Example
```julia
U = JumpHMM.sample_dependence(copula, 250);
```
"""
function sample_dependence(model::MyStudentTCopulaModel, number_of_steps::Int64)::Array{Float64,2}

    # initialize -
    d = size(model.Σ, 1);
    dist = MvTDist(model.ν, zeros(d), PDMats.PDMat(Symmetric(model.Σ)));

    # draw correlated Student-t numbers, one row per step -
    Z = rand(dist, number_of_steps)';

    # map each Student-t number to a uniform number -
    U = _open_probability.(cdf.(TDist(model.ν), Z));

    # return -
    return U;
end

"""
    _check_copula_growth_rates(growth_rates::Array{Float64,2})

Throw an `ArgumentError` if the growth rates cannot be used to fit a copula: no column, fewer than two rows, a constant column or a nonfinite value.
One column is allowed. It gives a copula of one asset, and a vine copula with no edges.

### Arguments
- `growth_rates::Array{Float64,2}`: The growth rates, one row per day and one column per asset

### Returns
- `Nothing`: The function returns `nothing` if the growth rates can be used

### Example
```julia
JumpHMM._check_copula_growth_rates([0.5 -0.2; 0.1 0.3; -0.4 0.2]); # no error
```
"""
function _check_copula_growth_rates(growth_rates::Array{Float64,2})::Nothing

    # Check that the input includes at least one asset.
    if size(growth_rates, 2) < 1
        throw(ArgumentError("growth_rates must have at least one column (asset), got $(size(growth_rates, 2))"));
    end

    # At least two observations are needed to establish their order.
    if size(growth_rates, 1) < 2
        throw(ArgumentError("growth_rates must have at least two rows (days), got $(size(growth_rates, 1))"));
    end

    # check: every value is finite -
    for i ∈ eachindex(growth_rates)

        # Reject missing and infinite growth rates.
        if isfinite(growth_rates[i]) == false
            throw(ArgumentError("every value in growth_rates must be finite"));
        end
    end

    # A constant column has no rank variance and cannot define a correlation.
    for j ∈ axes(growth_rates, 2)
        low, high = extrema(view(growth_rates, :, j));

        # Compare values directly so that both signs of zero count as the same rate.
        if low == high
            throw(ArgumentError("growth_rates column $(j) must contain at least two distinct values"));
        end
    end

    # return -
    return nothing;
end

"""
    _uniform_ranks(data::Array{Float64,2}) -> Array{Float64,2}

Replace each column of `data` by its ranks divided by the number of rows plus one. The result is strictly between `0` and `1`
and assigns every tied value its average rank, independent of the order of the rows.

### Arguments
- `data::Array{Float64,2}`: The growth rates, one row per day and one column per asset

### Returns
- `Array{Float64,2}`: The uniform numbers, with the same size as `data`

### Example
```julia
U = JumpHMM._uniform_ranks([0.5 -0.2; 0.1 0.3; -0.4 0.2]); # [3/4 1/4; 2/4 3/4; 1/4 2/4]
```
"""
function _uniform_ranks(data::Array{Float64,2})::Array{Float64,2}

    # initialize -
    n, d = size(data);
    U = Matrix{Float64}(undef, n, d);

    # rank each column, and divide by n + 1 to stay away from 0 and 1 -
    for j ∈ 1:d
        ranks = tiedrank(data[:, j]);
        U[:, j] = ranks ./ (n + 1);
    end

    # return -
    return U;
end

"""
    _valid_correlation(Σ::Array{Float64,2}; tol::Float64 = 1e-8) -> Array{Float64,2}

Return a correlation matrix that can be factored. If the smallest eigenvalue of `Σ` is at least `tol`, we return it as a symmetric matrix.
Otherwise we raise every eigenvalue below `tol` up to `tol` and rescale the matrix to a unit diagonal.

### Arguments
- `Σ::Array{Float64,2}`: The correlation matrix to check

### Returns
- `Array{Float64,2}`: A symmetric, positive definite correlation matrix

### Optional Arguments
- `tol::Float64`: The smallest eigenvalue to keep. Default: `1e-8`

### Example
```julia
Σ = JumpHMM._valid_correlation([1.0 0.99 0.0; 0.99 1.0 0.99; 0.0 0.99 1.0]);
```
"""
function _valid_correlation(Σ::Array{Float64,2}; tol::Float64 = 1e-8)::Array{Float64,2}

    # A rounding-sized Cholesky pivot can hide a zero eigenvalue.
    Σs = Symmetric(Σ);

    # Retain the original entries when every eigenvalue is large enough.
    if eigmin(Σs) >= tol
        return Matrix(Σs);
    end

    # raise the small eigenvalues to tol -
    F = eigen(Σs);
    λ = max.(F.values, tol);
    Σ_fixed = F.vectors * Diagonal(λ) * F.vectors';

    # rescale to a unit diagonal -
    D = Diagonal(1.0 ./ sqrt.(diag(Σ_fixed)));
    result = Matrix(Symmetric(D * Σ_fixed * D));
    result[diagind(result)] .= 1.0;

    # Require a positive variance in every direction after rescaling.
    if !isposdef(Symmetric(result))
        throw(ArgumentError("Σ could not be repaired to a positive definite correlation matrix"));
    end
    return result;
end

"""
    _studentt_copula_loglik(U::Array{Float64,2}, Σ::Array{Float64,2}, ν::Float64) -> Float64

Compute the log-likelihood of the uniform numbers `U` under a Student-t copula with correlation matrix `Σ` and `ν` degrees of
freedom. Each row contributes the log of the joint Student-t density minus the log of the product of the marginal densities.
Invalid probabilities, invalid degrees of freedom, a failed factorization or a nonfinite likelihood give `-Inf`.

### Arguments
- `U::Array{Float64,2}`: The uniform numbers, one row per day and one column per asset
- `Σ::Array{Float64,2}`: The correlation matrix
- `ν::Float64`: The degrees of freedom

### Returns
- `Float64`: The log-likelihood

### Example
```julia
U = JumpHMM._uniform_ranks(GA[:, 2:3]);
ll = JumpHMM._studentt_copula_loglik(U, [1.0 0.5; 0.5 1.0], 5.0);
```
"""
function _studentt_copula_loglik(U::Array{Float64,2}, Σ::Array{Float64,2}, ν::Float64)::Float64

    # The likelihood requires a finite symmetric matrix of the same dimension as the ranks.
    if size(Σ) != (size(U, 2), size(U, 2)) || !issymmetric(Σ) || !all(isfinite, Σ)
        return -Inf;
    end

    # Check the Cholesky pivots before using the lower triangular factor.
    factor = cholesky(Symmetric(Σ); check = false);

    # Reject a failed factorization before the first solve.
    if !issuccess(factor)
        return -Inf;
    end
    return _studentt_copula_loglik(U, factor, ν);
end

"""
    _studentt_copula_loglik(U, factor::Cholesky, ν)

Score one grid point using the Cholesky factor common to every candidate.
"""
function _studentt_copula_loglik(U::Array{Float64,2}, factor::Cholesky, ν::Float64)::Float64

    # Check the degrees of freedom and the uniform numbers before taking quantiles.
    if !isfinite(ν) || ν <= 0.0 || isempty(U) || !(0.0 < minimum(U) && maximum(U) < 1.0)
        return -Inf;
    end

    # Subtract half the log determinant from the joint log normalizing constant.
    n, d = size(U);
    lower = factor.L;
    normalizer = loggamma((ν + d) / 2) - loggamma(ν / 2) - (d / 2) * log(ν * π) - sum(log, diag(lower));
    marginal = TDist(ν);
    x = zeros(d);
    ll = 0.0;

    # Each row contributes the joint log density minus its marginal log densities.
    for i ∈ 1:n
        log_marginals = 0.0;

        # Keep the quantiles until all marginal densities have been evaluated.
        for j ∈ 1:d
            x[j] = quantile(marginal, U[i, j]);
            log_marginals += logpdf(marginal, x[j]);
        end

        # The squared norm of the triangular solve is the nonnegative quadratic form.
        ldiv!(lower, x);
        quad = dot(x, x);
        ll += normalizer - ((ν + d) / 2) * log1p(quad / ν) - log_marginals;

        # An unusable row invalidates the whole candidate.
        if !isfinite(ll)
            return -Inf;
        end
    end
    return ll;
end
