# the five bivariate copula families that we try on every edge of the vine -
const _BICOP_FAMILIES = [MyGaussianBivariateCopulaModel, MyStudentTBivariateCopulaModel, MyClaytonBivariateCopulaModel,
    MyGumbelBivariateCopulaModel, MyFrankBivariateCopulaModel];

"""
    _clamp01(x::Float64) -> Float64

Clamp `x` to the interval from `1e-10` to `1 - 1e-10`, so that logarithms and quantiles of the result stay finite.

### Arguments
- `x::Float64`: The number to clamp

### Returns
- `Float64`: The clamped number

### Example
```julia
x = JumpHMM._clamp01(1.0); # 1 - 1e-10
```
"""
function _clamp01(x::Float64)::Float64

    # A nonfinite conditional rank would contaminate every later tree.
    if !isfinite(x)
        throw(ArgumentError("expected a finite pair copula probability, got $(x)"));
    end
    return clamp(x, 1e-10, 1.0 - 1e-10);
end

"""
    _pair_t_cdf(ν, x)

Compute a Student-t probability. At small degrees of freedom use the smaller of
the two beta arguments so that rounding in the larger argument cannot erase the tail.
"""
function _pair_t_cdf(ν::Float64, x::Float64)::Float64

    # Use the library distribution on the fitting grid.
    if ν >= 2.0
        return cdf(TDist(ν), x);
    end

    # The smaller beta argument is at most one half.
    r = abs(x) / sqrt(ν);

    # Use the squared standardized quantile near the center.
    if r <= 1.0
        center = cdf(Beta(0.5, ν/2), r^2 / (1 + r^2));
        return 0.5 + copysign(0.5 * center, x);
    end

    # A zero beta argument would hide a potentially substantial tail for tiny ν.
    z = inv(r)^2;

    # Guard the lower limit of the representable tail.
    if z == 0.0
        throw(ArgumentError("Student-t tail at ν = $(ν) is outside the supported Float64 range"));
    end
    tail = 0.5 * cdf(Beta(ν/2, 0.5), z / (1 + z));

    # Reflect positive quantiles about the median.
    if x < 0
        return tail;
    end
    return 1.0 - tail;
end

"""
    _pair_t_quantile(ν, p)

Invert the Student-t distribution at an interior rank. For small degrees of freedom
search for the magnitude on a logarithmic scale, without squaring a large quantile.
"""
function _pair_t_quantile(ν::Float64, p::Float64)::Float64

    # The fitting grid uses ordinary Student-t quantiles.
    if ν >= 2.0
        x = quantile(TDist(ν), p);

        # Reject an unusable quantile at the point where it enters the conditional law.
        if !isfinite(x)
            throw(ArgumentError("nonfinite Student-t quantile at ν = $(ν), p = $(p)"));
        end
        return x;
    end

    # Symmetry reduces the calculation to a lower-tail probability.
    if p == 0.5
        return 0.0;
    end
    target = min(p, 1.0 - p);
    lo = 0.0;
    hi = log(sqrt(floatmax(Float64)) * min(1.0, sqrt(ν)));

    # Keep both the squared quantile and the smaller beta argument representable.
    if hi <= lo || _pair_t_cdf(ν, -expm1(hi)) > target
        throw(ArgumentError("Student-t quantile at ν = $(ν), p = $(p) is outside the supported Float64 range"));
    end

    # Halve the bracket for log(1 + abs(x)) until its endpoints coincide to rounding precision.
    for iteration ∈ 1:128
        mid = (lo + hi) / 2;

        # A rounded midpoint at either bracket limit leaves no further refinement.
        if mid == lo || mid == hi
            break;
        end

        # The tail probability decreases as the magnitude increases.
        if _pair_t_cdf(ν, -expm1(mid)) > target
            lo = mid;
        else
            hi = mid;
        end
    end
    return copysign(expm1((lo + hi) / 2), p - 0.5);
end

"""
    _clayton_terms(θ, u, v)

Factor the larger of the two inverse powers out of the Clayton sum. The remaining
logarithm stays small even for very strong lower-tail dependence.
"""
function _clayton_terms(θ::Float64, u::Float64, v::Float64)

    # The power sum equals exp(θ * max(a, b)) times the residual factor.
    a, b = -log(u), -log(v);
    residual = log1p(exp(-θ * abs(a-b)) * (-expm1(-θ * min(a, b))));
    return a, b, residual;
end

"""
    _gumbel_terms(θ, u, v)

Compute the Gumbel power sum raised to the reciprocal exponent without forming powers of negative logarithms.
The log ratio and residual give the two conditional derivatives.
"""
function _gumbel_terms(θ::Float64, u::Float64, v::Float64)

    # Factor the larger logarithm out before taking the power.
    a, b = -log(u), -log(v);
    ratio = log(a / b);
    residual = log1p(exp(-θ * abs(ratio))) / θ;
    radius = max(a, b) * exp(residual);
    return a, b, ratio, residual, radius;
end

"""
    _gumbel_logh(θ, u, v)

Evaluate the unclipped log conditional probability used in the inverse search.
"""
function _gumbel_logh(θ::Float64, u::Float64, v::Float64)::Float64

    # The derivative includes the power (b / radius)^(θ - 1).
    a, b, ratio, residual, radius = _gumbel_terms(θ, u, v);
    return (b - radius) - (θ - 1.0) * (max(0.0, ratio) + residual);
end

"""
    _frank_terms(θ, u, v)

Return the two positive terms in the Frank denominator after dividing out
exp(-θ min(u, v)). The first term is also the scaled numerator of the h-function.
"""
function _frank_terms(θ::Float64, u::Float64, v::Float64)

    # Keep the larger exponential at unit scale even when both original terms underflow.
    first = exp(-θ * max(v-u, 0.0)) * (-expm1(-θ * u));
    second = exp(-θ * max(u-v, 0.0)) * (-expm1(-θ * (1-u)));
    return first, second;
end

"""
    _bicop_hfunc(c::MyGaussianBivariateCopulaModel, u::Float64, v::Float64) -> Float64

Evaluate the h-function of a Gaussian copula. The h-function is the conditional distribution function of the first asset given the second asset, the derivative of the copula with respect to `v`. We map `u` and `v` to standard normal quantiles, and evaluate the closed form with the normal cumulative distribution function. The result is clamped away from `0` and `1`.

### Arguments
- `c::MyGaussianBivariateCopulaModel`: The Gaussian copula
- `u::Float64`: The uniform number of the first asset
- `v::Float64`: The uniform number of the second asset

### Returns
- `Float64`: The conditional probability, strictly between `0` and `1`

### Example
```julia
c = JumpHMM.build(JumpHMM.MyGaussianBivariateCopulaModel, (ρ = 0.5,));
w = JumpHMM._bicop_hfunc(c, 0.3, 0.7);
```
"""
function _bicop_hfunc(c::MyGaussianBivariateCopulaModel, u::Float64, v::Float64)::Float64

    # initialize -
    x = quantile(Normal(), _clamp01(u));
    y = quantile(Normal(), _clamp01(v));
    ρ = c.ρ;

    # return -
    return _clamp01(cdf(Normal(), fma(-ρ, y, x) / sqrt((1.0 - ρ) * (1.0 + ρ))));
end

"""
    _bicop_hfunc(c::MyStudentTBivariateCopulaModel, u::Float64, v::Float64) -> Float64

Evaluate the h-function of a Student-t copula. The h-function is the conditional distribution function of the first asset given the second asset, the derivative of the copula with respect to `v`. We map `u` and `v` to Student-t quantiles, and evaluate the closed form with the Student-t cumulative distribution function with `ν + 1` degrees of freedom. The result is clamped away from `0` and `1`.

### Arguments
- `c::MyStudentTBivariateCopulaModel`: The Student-t copula
- `u::Float64`: The uniform number of the first asset
- `v::Float64`: The uniform number of the second asset

### Returns
- `Float64`: The conditional probability, strictly between `0` and `1`

### Example
```julia
c = JumpHMM.build(JumpHMM.MyStudentTBivariateCopulaModel, (ρ = 0.5, ν = 5.0));
w = JumpHMM._bicop_hfunc(c, 0.3, 0.7);
```
"""
function _bicop_hfunc(c::MyStudentTBivariateCopulaModel, u::Float64, v::Float64)::Float64

    # Read the parameters of the conditional Student-t distribution.
    ν, ρ = c.ν, c.ρ;

    # Use a normal conditional distribution in this limit.
    if ν >= 1e8
        gaussian = build(MyGaussianBivariateCopulaModel, (ρ = ρ,));
        return _bicop_hfunc(gaussian, u, v);
    end

    # Condition on the second asset and factor the variance to retain precision near |ρ| = 1.
    y = _pair_t_quantile(ν, _clamp01(v));
    scale = hypot(sqrt(ν), y) * sqrt((1-ρ) * (1+ρ) / (ν+1));
    x = _pair_t_quantile(ν, _clamp01(u));
    z = fma(-ρ, y, x) / scale;
    return _clamp01(_pair_t_cdf(ν + 1, z));
end

"""
    _bicop_hfunc(c::MyClaytonBivariateCopulaModel, u::Float64, v::Float64) -> Float64

Evaluate the h-function of a Clayton copula. The h-function is the conditional distribution function of the first asset given the second asset, the derivative of the copula with respect to `v`. We evaluate the closed form of the derivative of the Clayton copula with respect to `v`. The result is clamped away from `0` and `1`.

### Arguments
- `c::MyClaytonBivariateCopulaModel`: The Clayton copula
- `u::Float64`: The uniform number of the first asset
- `v::Float64`: The uniform number of the second asset

### Returns
- `Float64`: The conditional probability, strictly between `0` and `1`

### Example
```julia
c = JumpHMM.build(JumpHMM.MyClaytonBivariateCopulaModel, (θ = 2.0,));
w = JumpHMM._bicop_hfunc(c, 0.3, 0.7);
```
"""
function _bicop_hfunc(c::MyClaytonBivariateCopulaModel, u::Float64, v::Float64)::Float64

    # Tiny positive parameters have the independence limit at machine precision.
    θ = c.θ;
    u, v = _clamp01(u), _clamp01(v);

    # At the limit the conditional rank is the marginal rank.
    if θ <= eps(Float64)
        return u;
    end

    # Remove the dominant power before multiplying by the exponent.
    a, b, residual = _clayton_terms(θ, u, v);
    logh = -(1.0 + θ) * (max(a-b, 0.0) + residual / θ);
    return _clamp01(exp(logh));
end

"""
    _bicop_hfunc(c::MyGumbelBivariateCopulaModel, u::Float64, v::Float64) -> Float64

Evaluate the h-function of a Gumbel copula. The h-function is the conditional distribution function of the first asset given the second asset, the derivative of the copula with respect to `v`. We evaluate the closed form of the derivative of the Gumbel copula with respect to `v`. The result is clamped away from `0` and `1`.

### Arguments
- `c::MyGumbelBivariateCopulaModel`: The Gumbel copula
- `u::Float64`: The uniform number of the first asset
- `v::Float64`: The uniform number of the second asset

### Returns
- `Float64`: The conditional probability, strictly between `0` and `1`

### Example
```julia
c = JumpHMM.build(JumpHMM.MyGumbelBivariateCopulaModel, (θ = 1.5,));
w = JumpHMM._bicop_hfunc(c, 0.3, 0.7);
```
"""
function _bicop_hfunc(c::MyGumbelBivariateCopulaModel, u::Float64, v::Float64)::Float64

    # At the lower parameter bound the two ranks are independent.
    if c.θ == 1.0
        return _clamp01(u);
    end

    # Use the same log probability as the inverse calculation.
    return _clamp01(exp(_gumbel_logh(c.θ, _clamp01(u), _clamp01(v))));
end

"""
    _bicop_hfunc(c::MyFrankBivariateCopulaModel, u::Float64, v::Float64) -> Float64

Evaluate the h-function of a Frank copula. The h-function is the conditional distribution function of the first asset given the second asset, the derivative of the copula with respect to `v`. We evaluate the closed form of the derivative of the Frank copula with respect to `v`. The result is clamped away from `0` and `1`. For `θ = 0.0`, the copula is the independence copula, and the h-function returns `u`.

### Arguments
- `c::MyFrankBivariateCopulaModel`: The Frank copula
- `u::Float64`: The uniform number of the first asset
- `v::Float64`: The uniform number of the second asset

### Returns
- `Float64`: The conditional probability, strictly between `0` and `1`

### Example
```julia
c = JumpHMM.build(JumpHMM.MyFrankBivariateCopulaModel, (θ = 4.0,));
w = JumpHMM._bicop_hfunc(c, 0.3, 0.7);
```
"""
function _bicop_hfunc(c::MyFrankBivariateCopulaModel, u::Float64, v::Float64)::Float64

    # Evaluate the formulas with the positive parameter magnitude.
    θ = abs(c.θ);
    u, v = _clamp01(u), _clamp01(v);

    # Reflection changes the sign of the dependence.
    if c.θ < 0.0
        v = 1.0 - v;
    end

    # Use the continuous limit at independence.
    if θ <= eps(Float64)
        return u;
    end

    # Divide the scaled numerator by the sum of two nonnegative terms.
    first, second = _frank_terms(θ, u, v);
    return _clamp01(first / (first + second));
end

"""
    _bicop_hinv(c::MyGaussianBivariateCopulaModel, w::Float64, v::Float64) -> Float64

Evaluate the inverse of the h-function of a Gaussian copula in closed form. The result is clamped away from `0` and `1`.

### Arguments
- `c::MyGaussianBivariateCopulaModel`: The Gaussian copula
- `w::Float64`: The conditional probability to invert
- `v::Float64`: The uniform number of the second asset

### Returns
- `Float64`: The uniform number `u` of the first asset with `_bicop_hfunc(c, u, v) = w`

### Example
```julia
c = JumpHMM.build(JumpHMM.MyGaussianBivariateCopulaModel, (ρ = 0.5,));
u = JumpHMM._bicop_hinv(c, 0.4, 0.7);
```
"""
function _bicop_hinv(c::MyGaussianBivariateCopulaModel, w::Float64, v::Float64)::Float64

    # initialize -
    y = quantile(Normal(), _clamp01(v));
    z = quantile(Normal(), _clamp01(w));
    ρ = c.ρ;

    # invert the closed form -
    x = z * sqrt((1.0 - ρ) * (1.0 + ρ)) + ρ * y;

    # return -
    return _clamp01(cdf(Normal(), x));
end

"""
    _bicop_hinv(c::MyStudentTBivariateCopulaModel, w::Float64, v::Float64) -> Float64

Evaluate the inverse of the h-function of a Student-t copula in closed form. The result is clamped away from `0` and `1`.

### Arguments
- `c::MyStudentTBivariateCopulaModel`: The Student-t copula
- `w::Float64`: The conditional probability to invert
- `v::Float64`: The uniform number of the second asset

### Returns
- `Float64`: The uniform number `u` of the first asset with `_bicop_hfunc(c, u, v) = w`

### Example
```julia
c = JumpHMM.build(JumpHMM.MyStudentTBivariateCopulaModel, (ρ = 0.5, ν = 5.0));
u = JumpHMM._bicop_hinv(c, 0.4, 0.7);
```
"""
function _bicop_hinv(c::MyStudentTBivariateCopulaModel, w::Float64, v::Float64)::Float64

    # Read the parameters of the conditional Student-t distribution.
    ν, ρ = c.ν, c.ρ;

    # Use a normal conditional quantile in this limit.
    if ν >= 1e8
        gaussian = build(MyGaussianBivariateCopulaModel, (ρ = ρ,));
        return _bicop_hinv(gaussian, w, v);
    end

    # Condition on the second asset and factor the variance to retain precision near |ρ| = 1.
    y = _pair_t_quantile(ν, _clamp01(v));
    scale = hypot(sqrt(ν), y) * sqrt((1-ρ) * (1+ρ) / (ν+1));
    z = _pair_t_quantile(ν + 1, _clamp01(w));
    return _clamp01(_pair_t_cdf(ν, z * scale + ρ * y));
end

"""
    _bicop_hinv(c::MyClaytonBivariateCopulaModel, w::Float64, v::Float64) -> Float64

Evaluate the inverse of the h-function of a Clayton copula in closed form.

### Arguments
- `c::MyClaytonBivariateCopulaModel`: The Clayton copula
- `w::Float64`: The conditional probability to invert
- `v::Float64`: The uniform number of the second asset

### Returns
- `Float64`: The uniform number `u` of the first asset with `_bicop_hfunc(c, u, v) = w`

### Example
```julia
c = JumpHMM.build(JumpHMM.MyClaytonBivariateCopulaModel, (θ = 2.0,));
u = JumpHMM._bicop_hinv(c, 0.4, 0.7);
```
"""
function _bicop_hinv(c::MyClaytonBivariateCopulaModel, w::Float64, v::Float64)::Float64

    # The conditional probability equals the first rank at independence.
    θ = c.θ;
    w, v = _clamp01(w), _clamp01(v);

    # At the limit the marginal quantile is the conditional probability.
    if θ <= eps(Float64)
        return w;
    end

    # Solve u^(-θ) = 1 + v^(-θ) * (w^(-θ/(1+θ)) - 1).
    increment = expm1(-θ / (1+θ) * log(w));
    power = -θ * log(v);

    # Compare the exponent with a safe threshold before taking its exponential.
    if power > 500.0

        # Factor out the power of v before it overflows.
        return _clamp01(v * exp(-log(increment + exp(-power)) / θ));
    end
    return _clamp01(exp(-log1p(increment * exp(power)) / θ));
end

"""
    _bicop_hinv(c::MyGumbelBivariateCopulaModel, w::Float64, v::Float64) -> Float64

Evaluate the inverse of the h-function of a Gumbel copula by bisection of its unclipped log probability.

### Arguments
- `c::MyGumbelBivariateCopulaModel`: The Gumbel copula
- `w::Float64`: The conditional probability to invert
- `v::Float64`: The uniform number of the second asset

### Returns
- `Float64`: The uniform number `u` of the first asset with `_bicop_hfunc(c, u, v) = w`

### Example
```julia
c = JumpHMM.build(JumpHMM.MyGumbelBivariateCopulaModel, (θ = 1.5,));
u = JumpHMM._bicop_hinv(c, 0.4, 0.7);
```
"""
function _bicop_hinv(c::MyGumbelBivariateCopulaModel, w::Float64, v::Float64)::Float64

    # Compare the target with the unclipped log probability, including at the lower limit.
    target = log(_clamp01(w));
    v = _clamp01(v);
    lo, hi = _clamp01(0.0), _clamp01(1.0);

    # Independence has an exact inverse, including at both limits.
    if c.θ == 1.0
        return _clamp01(w);
    end

    # Stop only when no representable point lies between the endpoints.
    while nextfloat(lo) < hi
        mid = (lo + hi) / 2;
        logh = _gumbel_logh(c.θ, mid, v);

        # A nonfinite probability must never select a side of the bracket.
        if !isfinite(logh)
            throw(ArgumentError("Gumbel conditional log probability is not finite at θ = $(c.θ)"));
        elseif logh < target
            lo = mid;
        else
            hi = mid;
        end
    end
    return hi;
end

"""
    _bicop_hinv(c::MyFrankBivariateCopulaModel, w::Float64, v::Float64) -> Float64

Evaluate the inverse of the h-function of a Frank copula in closed form. For `θ = 0.0`, the copula is the independence copula, and the inverse returns `w`, clamped away from `0` and `1`.

### Arguments
- `c::MyFrankBivariateCopulaModel`: The Frank copula
- `w::Float64`: The conditional probability to invert
- `v::Float64`: The uniform number of the second asset

### Returns
- `Float64`: The uniform number `u` of the first asset with `_bicop_hfunc(c, u, v) = w`

### Example
```julia
c = JumpHMM.build(JumpHMM.MyFrankBivariateCopulaModel, (θ = 4.0,));
u = JumpHMM._bicop_hinv(c, 0.4, 0.7);
```
"""
function _bicop_hinv(c::MyFrankBivariateCopulaModel, w::Float64, v::Float64)::Float64

    # Evaluate the formulas with the positive parameter magnitude.
    θ = abs(c.θ);
    w, v = _clamp01(w), _clamp01(v);

    # Reflection changes the sign of the dependence.
    if c.θ < 0.0
        v = 1.0 - v;
    end

    # Retain the small increment near independence.
    b = (1.0 - w) * exp(-θ * v);

    # Use log1p when the requested change in probability is small.
    if θ <= eps(Float64)
        return w;
    elseif θ <= 1.0 || w <= b
        return _clamp01(-log1p(w * expm1(-θ) / (w + b)) / θ);
    end

    # Factor exp(-θ * v) from the numerator of exp(-θ * u).
    ratio = (1.0 - w) + w * exp(-θ * (1.0 - v));
    return _clamp01(v + (log(w + b) - log(ratio)) / θ);
end

"""
    _bicop_logpdf(c::MyGaussianBivariateCopulaModel, u::Float64, v::Float64) -> Float64

Evaluate the log of the density of a Gaussian copula at the point `(u, v)`. We use the log-density to compute the AIC of the copula.

### Arguments
- `c::MyGaussianBivariateCopulaModel`: The Gaussian copula
- `u::Float64`: The uniform number of the first asset
- `v::Float64`: The uniform number of the second asset

### Returns
- `Float64`: The log-density

### Example
```julia
c = JumpHMM.build(JumpHMM.MyGaussianBivariateCopulaModel, (ρ = 0.5,));
log_density = JumpHMM._bicop_logpdf(c, 0.3, 0.7);
```
"""
function _bicop_logpdf(c::MyGaussianBivariateCopulaModel, u::Float64, v::Float64)::Float64

    # Subtract the marginal log density from the conditional log density.
    x = quantile(Normal(), _clamp01(u));
    y = quantile(Normal(), _clamp01(v));
    scale = sqrt((1-c.ρ) * (1+c.ρ));
    z = fma(-c.ρ, y, x) / scale;
    return -log(scale) + 0.5 * (x^2 - z^2);
end

"""
    _bicop_logpdf(c::MyStudentTBivariateCopulaModel, u::Float64, v::Float64) -> Float64

Evaluate the log of the density of a Student-t copula at the point `(u, v)`. We use the log-density to compute the AIC of the copula.

### Arguments
- `c::MyStudentTBivariateCopulaModel`: The Student-t copula
- `u::Float64`: The uniform number of the first asset
- `v::Float64`: The uniform number of the second asset

### Returns
- `Float64`: The log-density

### Example
```julia
c = JumpHMM.build(JumpHMM.MyStudentTBivariateCopulaModel, (ρ = 0.5, ν = 5.0));
log_density = JumpHMM._bicop_logpdf(c, 0.3, 0.7);
```
"""
function _bicop_logpdf(c::MyStudentTBivariateCopulaModel, u::Float64, v::Float64)::Float64

    # Read the parameters of the conditional Student-t distribution.
    ν, ρ = c.ν, c.ρ;

    # Use the normal conditional density in this limit.
    if ν >= 1e8
        gaussian = build(MyGaussianBivariateCopulaModel, (ρ = ρ,));
        return _bicop_logpdf(gaussian, u, v);
    end

    # Condition on the second asset and factor the variance to retain precision near |ρ| = 1.
    y = _pair_t_quantile(ν, _clamp01(v));
    scale = hypot(sqrt(ν), y) * sqrt((1-ρ) * (1+ρ) / (ν+1));
    x = _pair_t_quantile(ν, _clamp01(u));
    z = fma(-ρ, y, x) / scale;

    # Subtract the marginal log density from the conditional log density.
    return logpdf(TDist(ν + 1), z) - log(scale) - logpdf(TDist(ν), x);
end

"""
    _bicop_logpdf(c::MyClaytonBivariateCopulaModel, u::Float64, v::Float64) -> Float64

Evaluate the log of the density of a Clayton copula at the point `(u, v)`. We use the log-density to compute the AIC of the copula.

### Arguments
- `c::MyClaytonBivariateCopulaModel`: The Clayton copula
- `u::Float64`: The uniform number of the first asset
- `v::Float64`: The uniform number of the second asset

### Returns
- `Float64`: The log-density

### Example
```julia
c = JumpHMM.build(JumpHMM.MyClaytonBivariateCopulaModel, (θ = 2.0,));
log_density = JumpHMM._bicop_logpdf(c, 0.3, 0.7);
```
"""
function _bicop_logpdf(c::MyClaytonBivariateCopulaModel, u::Float64, v::Float64)::Float64

    # Read the Clayton parameter.
    θ = c.θ;

    # At the limit the density is one.
    if θ <= eps(Float64)
        return 0.0;
    end

    # Cancel the dominant powers analytically.
    a, b, residual = _clayton_terms(θ, _clamp01(u), _clamp01(v));
    return log1p(θ) + min(a, b) - θ * abs(a-b) - (2.0 + 1.0/θ) * residual;
end

"""
    _bicop_logpdf(c::MyGumbelBivariateCopulaModel, u::Float64, v::Float64) -> Float64

Evaluate the log of the density of a Gumbel copula at the point `(u, v)`. We use the log-density to compute the AIC of the copula.

### Arguments
- `c::MyGumbelBivariateCopulaModel`: The Gumbel copula
- `u::Float64`: The uniform number of the first asset
- `v::Float64`: The uniform number of the second asset

### Returns
- `Float64`: The log-density

### Example
```julia
c = JumpHMM.build(JumpHMM.MyGumbelBivariateCopulaModel, (θ = 1.5,));
log_density = JumpHMM._bicop_logpdf(c, 0.3, 0.7);
```
"""
function _bicop_logpdf(c::MyGumbelBivariateCopulaModel, u::Float64, v::Float64)::Float64

    # Read the Gumbel parameter.
    θ = c.θ;

    # Handle the lower parameter bound exactly.
    if θ == 1.0
        return 0.0;
    end

    # Subtract the log radius from both log powers before multiplying by θ - 1.
    a, b, ratio, residual, radius = _gumbel_terms(θ, _clamp01(u), _clamp01(v));
    return a + b - radius - (θ-1) * (abs(ratio) + 2 * residual) + log((θ-1) + radius) - log(radius);
end

"""
    _bicop_logpdf(c::MyFrankBivariateCopulaModel, u::Float64, v::Float64) -> Float64

Evaluate the log of the density of a Frank copula at the point `(u, v)`. We use the log-density to compute the AIC of the copula. For `θ = 0.0`, the copula is the independence copula, whose density is `1`, and we return `0.0`.

### Arguments
- `c::MyFrankBivariateCopulaModel`: The Frank copula
- `u::Float64`: The uniform number of the first asset
- `v::Float64`: The uniform number of the second asset

### Returns
- `Float64`: The log-density

### Example
```julia
c = JumpHMM.build(JumpHMM.MyFrankBivariateCopulaModel, (θ = 4.0,));
log_density = JumpHMM._bicop_logpdf(c, 0.3, 0.7);
```
"""
function _bicop_logpdf(c::MyFrankBivariateCopulaModel, u::Float64, v::Float64)::Float64

    # Evaluate the formulas with the positive parameter magnitude.
    θ = abs(c.θ);
    u, v = _clamp01(u), _clamp01(v);

    # Reflection changes the sign of the dependence.
    if c.θ < 0.0
        v = 1.0 - v;
    end

    # The log density tends to zero at independence.
    if θ <= eps(Float64)
        return 0.0;
    end

    # Cancel the common exponential before taking the logarithm of the denominator.
    first, second = _frank_terms(θ, u, v);
    return log(θ) + log(-expm1(-θ)) - θ * abs(u-v) - 2 * log(first + second);
end

"""
    _bicop_fit(model::Type{MyGaussianBivariateCopulaModel}, u::Array{Float64,1}, v::Array{Float64,1}) -> MyGaussianBivariateCopulaModel

Fit a Gaussian copula to the uniform numbers `u` and `v`. We convert Kendall's tau to the correlation `ρ = sin(π τ / 2)`, and clamp `ρ` to the interval from `-0.999` to `0.999`.

### Arguments
- `model::Type{MyGaussianBivariateCopulaModel}`: The type to fit
- `u::Array{Float64,1}`: The uniform numbers of the first asset
- `v::Array{Float64,1}`: The uniform numbers of the second asset

### Returns
- `MyGaussianBivariateCopulaModel`: The fitted Gaussian copula

### Example
```julia
U = JumpHMM._uniform_ranks(GA[:, 2:3]);
c = JumpHMM._bicop_fit(JumpHMM.MyGaussianBivariateCopulaModel, U[:, 1], U[:, 2]);
```
"""
function _bicop_fit(model::Type{MyGaussianBivariateCopulaModel}, u::Array{Float64,1}, v::Array{Float64,1})::MyGaussianBivariateCopulaModel

    # estimate the correlation from Kendall's tau -
    τ = corkendall(u, v);
    ρ = sin(π / 2.0 * τ);
    ρ = clamp(ρ, -0.999, 0.999);

    # return -
    return build(MyGaussianBivariateCopulaModel, (ρ = ρ,));
end

"""
    _bicop_fit(model::Type{MyStudentTBivariateCopulaModel}, u::Array{Float64,1}, v::Array{Float64,1}) -> MyStudentTBivariateCopulaModel

Fit a Student-t copula to the uniform numbers `u` and `v`. We estimate `ρ` from Kendall's tau as for the Gaussian copula. Then we pick `ν` from `2.5, 3, 4, 5, 6, 8, 10, 15, 20, 30` as the value with the largest log-likelihood.

### Arguments
- `model::Type{MyStudentTBivariateCopulaModel}`: The type to fit
- `u::Array{Float64,1}`: The uniform numbers of the first asset
- `v::Array{Float64,1}`: The uniform numbers of the second asset

### Returns
- `MyStudentTBivariateCopulaModel`: The fitted Student-t copula

### Example
```julia
U = JumpHMM._uniform_ranks(GA[:, 2:3]);
c = JumpHMM._bicop_fit(JumpHMM.MyStudentTBivariateCopulaModel, U[:, 1], U[:, 2]);
```
"""
function _bicop_fit(model::Type{MyStudentTBivariateCopulaModel}, u::Array{Float64,1}, v::Array{Float64,1})::MyStudentTBivariateCopulaModel

    # estimate the correlation from Kendall's tau -
    τ = corkendall(u, v);
    ρ = sin(π / 2.0 * τ);
    ρ = clamp(ρ, -0.999, 0.999);

    # pick the degrees of freedom with the largest log-likelihood -
    best_ν = NaN;
    best_ll = -Inf;

    # Compare only finite log-likelihoods from the pair grid.
    for ν_candidate ∈ [2.5, 3.0, 4.0, 5.0, 6.0, 8.0, 10.0, 15.0, 20.0, 30.0]
        c = build(MyStudentTBivariateCopulaModel, (ρ = ρ, ν = ν_candidate));
        ll = sum(_bicop_logpdf(c, u[i], v[i]) for i ∈ eachindex(u));

        # Keep the best usable grid point.
        if isfinite(ll) && ll > best_ll
            best_ll = ll;
            best_ν = ν_candidate;
        end
    end

    # return -
    return build(MyStudentTBivariateCopulaModel, (ρ = ρ, ν = best_ν));
end

"""
    _bicop_fit(model::Type{MyClaytonBivariateCopulaModel}, u::Array{Float64,1}, v::Array{Float64,1}) -> MyClaytonBivariateCopulaModel

Fit a Clayton copula to the uniform numbers `u` and `v`. We set `θ = 2τ / (1 - τ)` from Kendall's tau, with a floor of `0.01`. If tau is at most `0.01`, we return `θ = 0.02`, which is close to independence.

### Arguments
- `model::Type{MyClaytonBivariateCopulaModel}`: The type to fit
- `u::Array{Float64,1}`: The uniform numbers of the first asset
- `v::Array{Float64,1}`: The uniform numbers of the second asset

### Returns
- `MyClaytonBivariateCopulaModel`: The fitted Clayton copula

### Example
```julia
U = JumpHMM._uniform_ranks(GA[:, 2:3]);
c = JumpHMM._bicop_fit(JumpHMM.MyClaytonBivariateCopulaModel, U[:, 1], U[:, 2]);
```
"""
function _bicop_fit(model::Type{MyClaytonBivariateCopulaModel}, u::Array{Float64,1}, v::Array{Float64,1})::MyClaytonBivariateCopulaModel

    # Estimate Kendall’s tau for the Clayton candidate.
    τ = corkendall(u, v);

    # Retain the near-independence floor for the Clayton candidate.
    if τ ≤ 0.01
        return build(MyClaytonBivariateCopulaModel, (θ = 0.02,));
    end

    # Perfect concordance has no finite parameter in this family.
    if τ >= 1.0
        throw(ArgumentError("perfect concordance has no finite parameter for $(model)"));
    end

    # estimate the parameter from Kendall's tau -
    θ = 2.0 * τ / (1.0 - τ);
    θ = max(θ, 0.01);

    # return -
    return build(MyClaytonBivariateCopulaModel, (θ = θ,));
end

"""
    _bicop_fit(model::Type{MyGumbelBivariateCopulaModel}, u::Array{Float64,1}, v::Array{Float64,1}) -> MyGumbelBivariateCopulaModel

Fit a Gumbel copula to the uniform numbers `u` and `v`. We set `θ = 1 / (1 - τ)` from Kendall's tau, with a floor of `1`. If tau is at most `0.01`, we return `θ = 1`, which is independence.

### Arguments
- `model::Type{MyGumbelBivariateCopulaModel}`: The type to fit
- `u::Array{Float64,1}`: The uniform numbers of the first asset
- `v::Array{Float64,1}`: The uniform numbers of the second asset

### Returns
- `MyGumbelBivariateCopulaModel`: The fitted Gumbel copula

### Example
```julia
U = JumpHMM._uniform_ranks(GA[:, 2:3]);
c = JumpHMM._bicop_fit(JumpHMM.MyGumbelBivariateCopulaModel, U[:, 1], U[:, 2]);
```
"""
function _bicop_fit(model::Type{MyGumbelBivariateCopulaModel}, u::Array{Float64,1}, v::Array{Float64,1})::MyGumbelBivariateCopulaModel

    # Estimate Kendall’s tau for the Gumbel candidate.
    τ = corkendall(u, v);

    # Set the Gumbel candidate to independence for weak or negative association.
    if τ ≤ 0.01
        return build(MyGumbelBivariateCopulaModel, (θ = 1.0,));
    end

    # Perfect concordance has no finite parameter in this family.
    if τ >= 1.0
        throw(ArgumentError("perfect concordance has no finite parameter for $(model)"));
    end

    # estimate the parameter from Kendall's tau -
    θ = 1.0 / (1.0 - τ);
    θ = max(θ, 1.0);

    # return -
    return build(MyGumbelBivariateCopulaModel, (θ = θ,));
end

"""
    _frank_tau(θ::Float64) -> Float64

Compute Kendall's tau of a Frank copula with parameter `θ`, `τ = 1 - 4/θ (1 - D₁(θ))`, where `D₁` is the first Debye function. We use a power series near zero and subtract the exponentially decaying tail from the full Debye integral elsewhere.

### Arguments
- `θ::Float64`: The parameter of the Frank copula

### Returns
- `Float64`: Kendall's tau

### Example
```julia
τ = JumpHMM._frank_tau(4.0);
```
"""
function _frank_tau(θ::Float64)::Float64

    # The odd Taylor series avoids cancellation in the Debye formula near zero.
    a = abs(θ);

    # The omitted terms are negligible on this interval.
    if a <= 0.25
        return θ * evalpoly(θ^2, (1/9, -1/900, 1/52920, -1/2721600, 1/131725440));
    end

    # The full Debye integral from zero to infinity is π²/6.
    integral = π^2 / 6;

    # Subtract the tail of the integral, largest term first.
    for k ∈ 1:200
        term = exp(-k*a) * (a + 1/k) / k;
        integral -= term;

        # Once a term is below rounding precision, all later terms are smaller.
        if term < eps(integral)
            break;
        end
    end
    return sign(θ) * (1.0 - (4.0 / a) * (1.0 - integral / a));
end

"""
    _bicop_fit(model::Type{MyFrankBivariateCopulaModel}, u::Array{Float64,1}, v::Array{Float64,1}) -> MyFrankBivariateCopulaModel

Fit a Frank copula to the uniform numbers `u` and `v`. We find `θ` by bisection on `_frank_tau` so that the copula has the Kendall's tau of the data. For nonzero tau below `0.01` in magnitude we return `θ = ±0.01` with its sign. Zero tau gives independence. Perfect concordance and discordance have no finite Frank parameter.

### Arguments
- `model::Type{MyFrankBivariateCopulaModel}`: The type to fit
- `u::Array{Float64,1}`: The uniform numbers of the first asset
- `v::Array{Float64,1}`: The uniform numbers of the second asset

### Returns
- `MyFrankBivariateCopulaModel`: The fitted Frank copula

### Example
```julia
U = JumpHMM._uniform_ranks(GA[:, 2:3]);
c = JumpHMM._bicop_fit(JumpHMM.MyFrankBivariateCopulaModel, U[:, 1], U[:, 2]);
```
"""
function _bicop_fit(model::Type{MyFrankBivariateCopulaModel}, u::Array{Float64,1}, v::Array{Float64,1})::MyFrankBivariateCopulaModel

    # Preserve the sign of weak dependence and exact independence.
    τ = corkendall(u, v);

    # Keep the historical parameter magnitude for weak nonzero correlations.
    if abs(τ) < 0.01
        return build(MyFrankBivariateCopulaModel, (θ = 0.01 * sign(τ),));
    end

    # Use odd symmetry to solve for a positive parameter.
    target = abs(τ);

    # Exclude perfect and undefined sample correlations.
    if !(target < 1.0)
        throw(ArgumentError("Frank fitting requires a finite Kendall correlation with magnitude below 1"));
    end

    # For positive θ, Kendall's tau exceeds 1 - 4/θ. Use this bound to bracket the target.
    lo, hi = 0.0, 4.0 / (1.0 - target);

    # Invert the positive-parameter relation, then restore the sign.
    for iteration ∈ 1:100
        mid = (lo + hi) / 2;

        # Stop when the endpoints agree at Float64 precision.
        if mid == lo || mid == hi
            break;
        end

        # The positive Frank parameter increases with the magnitude of tau.
        if _frank_tau(mid) < target
            lo = mid;
        else
            hi = mid;
        end
    end
    return build(MyFrankBivariateCopulaModel, (θ = copysign((lo + hi) / 2, τ),));
end

"""
    _select_bicop(u::Array{Float64,1}, v::Array{Float64,1}) -> AbstractBivariateCopulaModel

Choose the bivariate copula for one edge. We omit families that would require an infinite parameter
and keep the smallest finite AIC. The Student-t copula has two parameters, and every other family has one.

### Arguments
- `u::Array{Float64,1}`: The uniform numbers of the first asset
- `v::Array{Float64,1}`: The uniform numbers of the second asset

### Returns
- `AbstractBivariateCopulaModel`: The fitted copula with the smallest AIC

### Example
```julia
U = JumpHMM._uniform_ranks(GA[:, 2:3]);
c = JumpHMM._select_bicop(U[:, 1], U[:, 2]);
```
"""
function _select_bicop(u::Array{Float64,1}, v::Array{Float64,1})::AbstractBivariateCopulaModel

    # initialize -
    best_aic = Inf;
    best_cop = nothing;
    τ = corkendall(u, v);

    # main loop - fit each family, and keep the one with the smallest AIC -
    for family ∈ _BICOP_FAMILIES

        # Only compare candidates with finite parameters at perfect rank agreement.
        if τ >= 1 && family ∈ (MyFrankBivariateCopulaModel, MyClaytonBivariateCopulaModel, MyGumbelBivariateCopulaModel)
            continue;
        elseif τ <= -1 && family == MyFrankBivariateCopulaModel
            continue;
        end
        cop = _bicop_fit(family, u, v);

        # count the parameters -
        number_of_parameters = 1;

        # A Student-t pair also estimates the degrees of freedom.
        if cop isa MyStudentTBivariateCopulaModel
            number_of_parameters = 2;
        end

        # add up the log-density, and stop if it is not finite -
        ll = 0.0;
        valid = true;

        # Sum the log densities over the observed days.
        for i ∈ eachindex(u)
            lp = _bicop_logpdf(cop, u[i], v[i]);

            # Every observation must contribute a finite density on the log scale.
            if isfinite(lp) == false
                valid = false;
                break;
            end
            ll += lp;
        end

        # keep the copula if it has the smallest AIC so far -
        if valid == true
            aic = 2.0 * number_of_parameters - 2.0 * ll;

            # Keep the existing family when the two criteria are equal.
            if aic < best_aic
                best_aic = aic;
                best_cop = cop;
            end
        end
    end

    # A failed fit has no AIC winner.
    if isnothing(best_cop) || !isfinite(best_aic)
        throw(ArgumentError("u and v gave no finite pair copula AIC"));
    end
    return best_cop;
end

"""
    _check_vine_indices(model::MyVineCopulaModel)

Validate the order and the edge indices against the assembled vine before sampling.
"""
function _check_vine_indices(model::MyVineCopulaModel)::Nothing

    # Each asset must occur once in the order and the last asset needs no tree.
    assets = model.number_of_assets;

    # Check the permutation and the number of trees together.
    if assets < 1 || length(model.order) != assets || !isperm(model.order) || length(model.edges) != assets - 1
        throw(ArgumentError("the vine order and tree count must match number_of_assets"));
    end

    # In tree k the root has one edge to each of the later assets.
    for k ∈ eachindex(model.edges)
        tree = model.edges[k];

        # A missing edge would make an inverse conditional distribution undefined.
        if length(tree) != assets - k
            throw(ArgumentError("vine tree $(k) must have $(assets-k) edges"));
        end

        # Check the endpoints and the conditioning indices against the known dimension.
        for j ∈ eachindex(tree)
            edge = tree[j];
            other = model.order[k+j]; # j counts the assets after this root

            # All preceding roots must be in the conditioning set.
            if edge.first != model.order[k] || edge.second != other || edge.conditioned != view(model.order, 1:k-1)
                throw(ArgumentError("indices of vine tree $(k), edge $(j) disagree with the asset order"));
            end
        end
    end
    return nothing;
end

"""
    sample_dependence(model::MyVineCopulaModel, number_of_steps::Int64) -> Array{Float64,2}

Draw dependent uniform numbers from a C-vine copula. For each step we draw one independent uniform number per asset, and push them through the inverse h-functions of the edges, from the last tree back to the first. Then we put the columns back in the order of the assets. The draws come from the global random number generator. To repeat a sample, call `Random.seed!` first.

### Arguments
- `model::MyVineCopulaModel`: The vine copula
- `number_of_steps::Int64`: The number of rows to draw

### Returns
- `Array{Float64,2}`: The uniform numbers, with `number_of_steps` rows (days) and one column per asset. Every value is strictly between `0` and `1`

### Example
```julia
U = JumpHMM.sample_dependence(vine, 250);
```
"""
function sample_dependence(model::MyVineCopulaModel, number_of_steps::Int64)::Array{Float64,2}

    # Validate the assembled vine before consuming random numbers.
    _check_vine_indices(model);

    # Allocate one column per asset in the caller's original order.
    assets = model.number_of_assets
    draws = Matrix{Float64}(undef, number_of_steps, assets)

    # Draw exactly one innovation per asset, including the first root.
    for day in 1:number_of_steps
        innovations = rand(assets)
        innovations[1] = _open_probability(innovations[1])

        # Recover each asset's marginal rank by undoing its conditional distributions.
        for k in 1:assets
            value = innovations[k]

            # Each root innovation is conditional on the preceding roots.
            for tree in (k-1):-1:1
                edge = model.edges[tree][k-tree] # the first edge links the root to the next asset
                value = _bicop_hinv(edge.copula, value, innovations[tree])
            end
            draws[day, model.order[k]] = value
        end
    end
    return draws
end
