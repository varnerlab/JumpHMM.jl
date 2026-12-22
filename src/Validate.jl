"""
    wasserstein_distance(x::Array{Float64,1}, y::Array{Float64,1}) -> Float64

Compute the Wasserstein-1 distance between two nonempty, finite samples.
Each observation carries an equal share of its own sample's mass. Match this
mass in sorted order and sum the mass moved times the distance moved.
For equal sample sizes this is the mean absolute difference of the sorted values.

### Arguments
- `x::Array{Float64,1}`: The first sample
- `y::Array{Float64,1}`: The second sample

### Returns
- `Float64`: The Wasserstein-1 distance between `x` and `y`

### Example
```julia
d = JumpHMM.wasserstein_distance([0.1, -0.2, 0.3], [0.0, 0.2, 0.4]);
```
"""
function wasserstein_distance(x::Array{Float64,1}, y::Array{Float64,1})::Float64

    # Sort each sample once, keeping the input order intact -
    _check_samples(x, y)
    sx = sort(x)
    sy = sort(y)

    # Equal-size samples pair observation by observation, as in the original calculation -
    if length(sx) == length(sy)
        distance = mean(abs.(sx .- sy))

        # A finite average can have an overflowing sum or an overflowing individual gap -
        if isfinite(distance)
            return distance
        end
    end

    # With subnormal gaps, weighting each gap can round every contribution to zero -
    largest = max(abs(sx[1]), abs(sx[end]), abs(sy[1]), abs(sy[end]))

    # Accumulate subnormal contributions at higher precision.
    if largest < floatmin(Float64)
        return Float64(_transport_cost(big.(sx), big.(sy)))
    end

    # Widen the arithmetic if an individual gap overflows -
    distance = _transport_cost(sx, sy)

    # Recompute only distances that exceeded the working range.
    if !isfinite(distance)
        return Float64(_transport_cost(big.(sx), big.(sy)))
    end
    return distance
end

"""
    _transport_cost(x, y)

Integrate the absolute difference of two empirical quantile functions.
The samples must be in increasing order.
"""
function _transport_cost(x::Vector{T}, y::Vector{T}) where T <: AbstractFloat

    # In units of 1/(n*m), every x has m units of mass and every y has n -
    n = Int128(length(x))
    m = Int128(length(y))
    total = T(n * m) # the product of two array lengths fits in Int128
    i = j = 1
    used = Int128(0)
    distance = zero(T)

    # Pair each shared interval of mass exactly once -
    while i <= n && j <= m
        right_x = i * m
        right_y = j * n
        stop = min(right_x, right_y)
        weight = T(stop - used) / total
        distance += weight * abs(x[i] - y[j])
        used = stop

        # Advance both samples when their cumulative masses coincide -
        if right_x == stop
            i += 1
        end

        # Move to the next y when this observation has no mass left -
        if right_y == stop
            j += 1
        end
    end
    return distance
end

"""
    _check_samples(x, y)

Require two empirical distributions with at least one finite observation each
and no missing or infinite values.
"""
function _check_samples(x::Array{Float64,1}, y::Array{Float64,1})

    # Check both arguments before sorting or taking extrema -
    if isempty(x) || isempty(y) || !all(isfinite, x) || !all(isfinite, y)
        throw(ArgumentError("x and y must be nonempty samples of finite values"))
    end
end

"""
    hellinger_distance(x::Array{Float64,1}, y::Array{Float64,1}) -> Float64

Compute the Hellinger distance between two samples. We split the range from the smallest to the largest value of both samples into
equal-width bins, count the values of each sample in each bin, and scale each count to a probability.
Every interior edge belongs to the bin on its right. The last bin includes the largest value.
Use at least 30 bins, rounding the square root of the larger sample size to the nearest integer.
If both samples hold only the same single value, the distance is `0.0`.

### Arguments
- `x::Array{Float64,1}`: The first sample, nonempty with finite values
- `y::Array{Float64,1}`: The second sample, nonempty with finite values

### Returns
- `Float64`: The Hellinger distance between `x` and `y`, from `0.0` for the same bin probabilities to `1.0` for samples with no bin in common

### Example
```julia
d = JumpHMM.hellinger_distance([0.1, -0.2, 0.3], [0.0, 0.2, 0.4]);
```
"""
function hellinger_distance(x::Array{Float64,1}, y::Array{Float64,1})::Float64

    # Ensure both samples have finite extrema -
    _check_samples(x, y)

    # the range that covers both samples -
    lowest = min(minimum(x), minimum(y));
    highest = max(maximum(x), maximum(y));

    # both samples are the same single value, so the distributions are identical -
    if (lowest == highest)
        return 0.0;
    end

    # the number of equal-width bins between the smallest and the largest value -
    number_of_bins = max(30, round(Int, sqrt(max(length(x), length(y)))));

    # Widen the edges when the span overflows or neighboring edges could round to the same value -
    span = highest - lowest

    # Use wider edges when adjacent bins would round to the same value.
    if !isfinite(span) || span <= number_of_bins * max(eps(lowest), eps(highest))
        edges = collect(range(big(lowest), big(highest); length = number_of_bins + 1))
    else
        edges = collect(range(lowest, highest; length = number_of_bins + 1))
    end

    # Both samples use the same rounded edges and include the maximum in the final bin -
    counts_x = zeros(Int64, number_of_bins)
    counts_y = zeros(Int64, number_of_bins)

    # Count observations of the first sample, including the upper endpoint.
    for value in x
        k = min(searchsortedlast(edges, value; lt = <), number_of_bins)
        counts_x[k] += 1
    end

    # The numeric comparison treats both signs of zero as the same edge -
    for value in y
        k = min(searchsortedlast(edges, value; lt = <), number_of_bins)
        counts_y[k] += 1
    end

    # scale each count to a probability -
    px = counts_x ./ sum(counts_x);
    py = counts_y ./ sum(counts_y);

    # the Hellinger distance -
    return sqrt(0.5 * sum((sqrt.(px) .- sqrt.(py)).^2));
end

"""
    _check_significance(α)

Check the cutoff shared by the single-asset and portfolio diagnostics.
"""
function _check_significance(α::Float64)

    # Reject undefined probabilities before any paths are simulated -
    if !(0 < α < 1)
        throw(ArgumentError("α must be strictly between 0 and 1"))
    end
end

"""
    _ad_pvalue(x, y, first_test)

Use the first path's Anderson-Darling normalization for another pair of the
same sizes. Only the pooled ranks and the modified statistic depend on the
observations. Keep the same asymptotic p-value calculation as HypothesisTests.
"""
function _ad_pvalue(x::Array{Float64,1}, y::Array{Float64,1}, first_test::KSampleADTest)::Float64

    # HypothesisTests 0.11 exposes its tie-adjusted rank calculation through adkvals -
    if !isdefined(HypothesisTests, :adkvals) || !hasproperty(first_test, :sizes) ||
        !hasproperty(first_test, :σ) || !hasproperty(first_test, :n) || first_test.sizes != [length(x), length(y)]
        return pvalue(KSampleADTest(x, y))
    end

    # Recompute the tie-adjusted statistic on this path's observations -
    pooled = vcat(x, y)
    levels = unique!(sort!(copy(pooled)))

    # If a future version changes the internal interface, use the public constructor -
    if !applicable(HypothesisTests.adkvals, levels, first_test.n, (x, y)) ||
        !applicable(KSampleADTest, 2, first_test.n, first_test.σ, 0.0, true, 0, pooled, first_test.sizes)
        return pvalue(KSampleADTest(x, y))
    end
    _, modified = HypothesisTests.adkvals(levels, first_test.n, (x, y))

    # The normalization depends only on sample sizes and is the expensive double sum -
    test = KSampleADTest(2, first_test.n, first_test.σ, modified, true, 0, pooled, first_test.sizes)
    return pvalue(test)
end

"""
    validate(model::MyJumpHiddenMarkovModel, growth_rates::Array{Float64,1}; number_of_paths::Int64 = 1000, α::Float64 = 0.05,
        acf_lags::Int64 = 25, seed::Union{Int64,Nothing} = nothing) -> MyValidationReportModel

Simulate paths from the model and compare each path with the data. For each path, we compute the Kolmogorov-Smirnov and Anderson-Darling
p-values, the Wasserstein and Hellinger distances, the mean absolute error in the autocorrelation of the absolute growth rates, and the
excess kurtosis. Each path has as many days as `growth_rates`.
The two p-values use independent-sample reference distributions. When days
are serially dependent, treat the pass rates as descriptive diagnostics.
For inference, simulate the null with matching dependence and repeat any fitting
performed on the reference data.

### Arguments
- `model::MyJumpHiddenMarkovModel`: The model to validate
- `growth_rates::Array{Float64,1}`: At least two finite growth rates with varying magnitudes

### Returns
- `MyValidationReportModel`: The results for each path, and their summaries over the paths

### Optional Arguments
- `number_of_paths::Int64`: The number of paths to simulate, at least `1`. Default: `1000`
- `α::Float64`: A diagnostic cutoff strictly between zero and one. A path passes a test if its p-value is above `α`. Default: `0.05`
- `acf_lags::Int64`: The positive number of lags of the autocorrelation. We shorten it if the data is too short. Default: `25`
- `seed::Union{Int64,Nothing}`: The seed of the global random number generator. If `nothing`, the generator is not reseeded. Default: `nothing`

### Example
```julia
model = JumpHMM.build(JumpHMM.MyJumpHiddenMarkovModel, (growth_rates = G, number_of_states = 100, ν = 5.0, ϵ = 1e-3, λ = 90.0));
report = JumpHMM.validate(model, G; number_of_paths = 20, seed = 9);
```
"""
function validate(model::MyJumpHiddenMarkovModel, growth_rates::Array{Float64,1}; number_of_paths::Int64 = 1000,
    α::Float64 = 0.05, acf_lags::Int64 = 25, seed::Union{Int64,Nothing} = nothing)::MyValidationReportModel

    # Check both the diagnostic cutoff and the lag count before simulation -
    _check_significance(α)

    # Require at least one lag for the comparison.
    if acf_lags < 1
        throw(ArgumentError("acf_lags must be positive"))
    end

    # The observed history must contain a lag-one pair -
    if length(growth_rates) < 2
        throw(ArgumentError("growth_rates must have at least two observations"))
    end

    # check the number of paths -
    if (number_of_paths < 1)
        throw(ArgumentError("number_of_paths must be at least 1, got $(number_of_paths)"));
    end

    # initialize - the data has as many days as the growth rates, and the autocorrelation needs fewer lags than days -
    number_of_steps = length(growth_rates);
    acf_lags = min(acf_lags, number_of_steps - 1);
    lags = collect(1:acf_lags);
    acf_emp, kurtosis_emp = _score_statistics(growth_rates, lags, "growth_rates")

    # simulate the paths; path i is column i -
    paths = simulate(model, number_of_steps; number_of_paths = number_of_paths, seed = seed);

    # initialize - one value per path for each measure -
    ks_pvalue = Array{Float64,1}(undef, number_of_paths);
    ad_pvalue = Array{Float64,1}(undef, number_of_paths);
    wasserstein = Array{Float64,1}(undef, number_of_paths);
    hellinger = Array{Float64,1}(undef, number_of_paths);
    acf_mae = Array{Float64,1}(undef, number_of_paths);
    kurtosis_sim = Array{Float64,1}(undef, number_of_paths);

    # The first path supplies the Anderson-Darling normalization for this validation run -
    first_test = nothing

    # main loop - compare each path with the data -
    for i ∈ 1:number_of_paths
        simulated_growth_rates = paths.growth_rates[:, i];

        # Reject unusable simulations before comparing distributions -
        acf_sim, kurtosis_sim[i] = _score_statistics(simulated_growth_rates, lags, "simulated path $i")
        acf_mae[i] = mean(abs.(acf_emp .- acf_sim))

        # Compute the largest gap between the two empirical distributions -
        ks_pvalue[i] = pvalue(ApproximateTwoSampleKSTest(growth_rates, simulated_growth_rates))

        # Reuse the first path's size-dependent Anderson-Darling normalization -
        if i == 1
            first_test = KSampleADTest(growth_rates, simulated_growth_rates)
            ad_pvalue[i] = pvalue(first_test)
        else
            ad_pvalue[i] = _ad_pvalue(growth_rates, simulated_growth_rates, first_test)
        end

        # the distances -
        wasserstein[i] = wasserstein_distance(growth_rates, simulated_growth_rates);
        hellinger[i] = hellinger_distance(growth_rates, simulated_growth_rates);
    end

    # summarize - add the values one at a time in path order, then divide by the number of paths.
    # We do not call mean on the vectors, because it can add in a different order, and the last digit can change -
    ks_passed = 0;
    ad_passed = 0;
    total_acf_mae = 0.0;
    total_wasserstein = 0.0;
    total_hellinger = 0.0;
    total_kurtosis = 0.0;
    for i ∈ 1:number_of_paths
        if (ks_pvalue[i] > α)
            ks_passed += 1;
        end
        if (ad_pvalue[i] > α)
            ad_passed += 1;
        end
        total_acf_mae += acf_mae[i];
        total_wasserstein += wasserstein[i];
        total_hellinger += hellinger[i];
        total_kurtosis += kurtosis_sim[i];
    end

    # fill the report -
    report = MyValidationReportModel();
    report.ks_pvalue = ks_pvalue;
    report.ad_pvalue = ad_pvalue;
    report.wasserstein = wasserstein;
    report.hellinger = hellinger;
    report.acf_mae = acf_mae;
    report.kurtosis_sim = kurtosis_sim;
    report.kurtosis_emp = kurtosis_emp;
    report.ks_pass_rate = ks_passed / number_of_paths;
    report.ad_pass_rate = ad_passed / number_of_paths;
    report.mean_acf_mae = total_acf_mae / number_of_paths;
    report.mean_wasserstein = total_wasserstein / number_of_paths;
    report.mean_hellinger = total_hellinger / number_of_paths;
    report.mean_kurtosis = total_kurtosis / number_of_paths;
    report.α = α;

    # return -
    return report;
end
