"""
    variance_ratio(growth_rates::Array{Float64,1}, k::Int64) -> Float64

Center the daily growth rates once. Divide the mean square of the overlapping sums of
`k` centered rates by `k` times the daily mean square. Multiplication by `(n - 1) / (n - k)`
makes the average over all permutations exactly one for any nonconstant series of length `n`.
A ratio below one indicates that daily changes tend to offset each other over that horizon.

### Arguments
- `growth_rates::Array{Float64,1}`: The growth rates, one for each day
- `k::Int64`: The horizon, in days. Must be at least `1` and below the number of days

### Returns
- `Float64`: The variance ratio

### Example
```julia
ratio = JumpHMM.variance_ratio(G, 63);
```
"""
function variance_ratio(growth_rates::Array{Float64,1}, k::Int64)::Float64

    # check the horizon -
    number_of_days = length(growth_rates);
    if (k < 1 || k >= number_of_days)
        throw(ArgumentError("k must be at least 1 and below the number of days, got $(k)"));
    end

    # A constant series has no daily variance, even when its computed mean rounds.
    _check_reversal_data(growth_rates, "growth_rates")

    # Check for exact equality before centering can introduce roundoff.
    if allequal(growth_rates)
        throw(ArgumentError("growth_rates must contain at least two distinct values"))
    end

    # A one-day sum is the observation itself.
    if k == 1
        return 1.0
    end

    # Rescale before squaring to keep the ratio independent of the units.
    scaled = growth_rates ./ maximum(abs, growth_rates)
    average = mean(scaled)
    total = zeros(number_of_days + 1);
    daily = 0.0;
    for t ∈ 1:number_of_days
        total[t+1] = total[t] + (scaled[t] - average);
        daily += (scaled[t] - average)^2;
    end
    daily = daily / number_of_days;

    # Each window already uses the same estimated daily mean.
    if !isfinite(daily) || daily <= 0
        throw(ArgumentError("growth_rates have no measurable daily variance"))
    end
    number_of_sums = number_of_days - k + 1;
    sum_of_squares = 0.0;
    for t ∈ 1:number_of_sums
        s = total[t+k] - total[t]; # sum the k days starting at t
        sum_of_squares += s^2;
    end
    horizon = sum_of_squares / number_of_sums;

    # return -
    return (horizon / (k * daily)) * (number_of_days - 1) / (number_of_days - k);
end

"""Check each observation before it enters the reversal recursion."""
function _check_reversal_data(values, name)

    # Report the first bad date in the caller's series.
    for i in eachindex(values)

        # One invalid value would propagate to every later date.
        if !isfinite(values[i])
            throw(ArgumentError("$name must be finite at position $i"))
        end
    end
end

"""
    remove_reversal(model::MyReversalModel, growth_rates::Array{Float64,1}) -> Array{Float64,1}

Compute the shock of each day after the first from observed growth rates. With `y[t]` the growth rate minus the mean `μ`, the shock is
`x[t] = y[t] - a * y[t-1] + κ * d[t-1]`, where the running total `d[t] = ρ * d[t-1] + y[t]` gives less weight to older days.

### Arguments
- `model::MyReversalModel`: The reversal model
- `growth_rates::Array{Float64,1}`: The observed growth rates, at least two

### Returns
- `Array{Float64,1}`: The shocks. There is one fewer than there are growth rates, because the first day has no day before it

### Example
```julia
reversal = JumpHMM.estimate_reversal([G])[1];
shocks = JumpHMM.remove_reversal(reversal, G);
```
"""
function remove_reversal(model::MyReversalModel, growth_rates::Array{Float64,1})::Array{Float64,1}

    # check the growth rates -
    number_of_days = length(growth_rates);
    if (number_of_days < 2)
        throw(ArgumentError("growth_rates must hold at least two values, got $(number_of_days)"));
    end

    # Check every observation before computing shocks.
    _check_reversal_data(growth_rates, "growth_rates")

    # initialize: the running total holds the first day -
    shocks = zeros(number_of_days - 1);
    previous = growth_rates[1] - model.μ;
    d = previous;

    # main loop -
    for t ∈ 2:number_of_days
        y = growth_rates[t] - model.μ;
        shocks[t-1] = y - model.a * previous + model.κ * d;
        d = model.ρ * d + y;
        previous = y;
    end

    # return -
    return shocks;
end

"""
    add_reversal(model::MyReversalModel, shocks::Array{Float64,1}; first_growth_rate::Float64 = model.μ) -> Array{Float64,1}

Turn shocks into growth rates. This is the inverse of `remove_reversal`: each growth rate is the mean, plus the lag-one term, minus the
pull from the running total of earlier days, plus the shock.

### Arguments
- `model::MyReversalModel`: The reversal model
- `shocks::Array{Float64,1}`: The shocks, one for each day

### Returns
- `Array{Float64,1}`: The growth rates, one for each shock

### Optional Arguments
- `first_growth_rate::Float64`: The growth rate of the day before the first shock. Default: the mean `model.μ`

### Example
```julia
paths = JumpHMM.simulate(shock_model, 252; number_of_paths = 1, seed = 5660);
g = JumpHMM.add_reversal(reversal, paths.growth_rates[:, 1]);
```
"""
function add_reversal(model::MyReversalModel, shocks::Array{Float64,1}; first_growth_rate::Float64 = model.μ)::Array{Float64,1}

    # Check the starting value and each innovation before reconstructing the path.
    if !isfinite(first_growth_rate)
        throw(ArgumentError("first_growth_rate must be finite"))
    end
    _check_reversal_data(shocks, "shocks")

    # initialize: the running total holds the day before the first shock -
    growth_rates = zeros(length(shocks));
    previous = first_growth_rate - model.μ;
    d = previous;

    # main loop -
    for t ∈ eachindex(shocks)
        y = model.a * previous - model.κ * d + shocks[t];
        growth_rates[t] = model.μ + y;
        d = model.ρ * d + y;
        previous = y;
    end

    # return -
    return growth_rates;
end

"""
    _reversal_start_days(model::MyReversalModel) -> Int64

Discard at least five decay times. Double the count until the omitted variance
of the growth rate under independent unit-variance shocks is at most 0.01%.

### Arguments
- `model::MyReversalModel`: The reversal model

### Returns
- `Int64`: The number of days to drop

### Example
```julia
JumpHMM._reversal_start_days(JumpHMM.build(JumpHMM.MyReversalModel, (μ = 0.0, a = -0.1, κ = 0.01, ρ = 0.95))); # 100
```
"""
function _reversal_start_days(model::MyReversalModel)::Int64

    # The two rows propagate the previous growth rate and the running total.
    days = _warmup_count(1, model.ρ)
    B = [model.a -model.κ; model.a (model.ρ - model.κ)]
    covariance = reshape((I - kron(B, B)) \ ones(4), 2, 2) # both rows receive the same shock

    # A positive variance is required to measure the omitted fraction.
    if !isfinite(covariance[1, 1]) || covariance[1, 1] <= 0
        throw(ArgumentError("cannot determine the stationary reversal variance"))
    end

    # The discarded initial covariance would contribute B^days * covariance * (B^days)'.
    power = B^days

    # Increase the discarded history until the initial variance is negligible.
    while true
        omitted = (power * covariance * power')[1, 1]

        # Stop once a zero initial condition loses at most one part in ten thousand.
        if abs(omitted) <= 1e-4 * covariance[1, 1]
            return days
        end

        # A further doubling must be representable.
        if !isfinite(omitted) || days > typemax(Int) ÷ 2
            throw(ArgumentError("reversal warm-up exceeds the supported numerical range"))
        end
        days *= 2
        power = power * power
    end
end

"""
    estimate_reversal(series::Array{Array{Float64,1},1}; horizons = [10, 21, 42, 63, 126],
        κ_range = [0.0, 0.002, 0.004, 0.006, 0.008, 0.01, 0.0125, 0.015, 0.02, 0.025, 0.03, 0.04],
        ρ_range = [0.95, 0.97, 0.98, 0.985, 0.99, 0.995]) -> Array{MyReversalModel,1}

Fit a reversal model to each series of a group. Each series has its own mean and its own lag-one autocorrelation. The pull `κ` and the
decay `ρ` are shared by the group, because one series has too few independent long horizons to estimate them. We choose the pair that
brings the variance ratios of the shocks, averaged over the group, closest to `1` at the given horizons.
A pair must be stable for every series. We skip pairs whose shocks vary only by rounding error
at the scale of the centered observations. If no pair is usable, the fit raises an `ArgumentError`.

### Arguments
- `series::Array{Array{Float64,1},1}`: The growth rates of each series. Each series must be longer than the longest horizon plus one day

### Returns
- `Array{MyReversalModel,1}`: The reversal model of each series, in the order of `series`

### Optional Arguments
- `horizons`: The horizons of the variance ratios, in days. Default: `[10, 21, 42, 63, 126]`
- `κ_range`: The candidate values of the pull `κ`, each at least `0`. Default: twelve values from `0.0` to `0.04`
- `ρ_range`: The candidate values of the decay `ρ`, each at least `0` and below `1`. Default: six values from `0.95` to `0.995`

### Example
```julia
models = JumpHMM.estimate_reversal([G[:, 1], G[:, 2], G[:, 3]]);
```
"""
function estimate_reversal(series::Array{Array{Float64,1},1}; horizons = [10, 21, 42, 63, 126],
    κ_range = [0.0, 0.002, 0.004, 0.006, 0.008, 0.01, 0.0125, 0.015, 0.02, 0.025, 0.03, 0.04],
    ρ_range = [0.95, 0.97, 0.98, 0.985, 0.99, 0.995])::Array{MyReversalModel,1}

    # check the inputs -
    if (isempty(series) == true || isempty(horizons) == true || isempty(κ_range) == true || isempty(ρ_range) == true)
        throw(ArgumentError("supply at least one series, one horizon, and one value of κ_range and ρ_range"));
    end

    # Require positive integer horizons before accessing any series.
    for h in horizons

        # A horizon counts whole trading days.
        if !(h isa Int && h > 0)
            throw(ArgumentError("horizons must contain positive integers"))
        end
    end

    # Reject invalid grid points before comparing candidates.
    for κ in κ_range

        # The pull is finite and nonnegative.
        if !(isfinite(κ) && κ >= 0)
            throw(ArgumentError("κ_range must contain finite nonnegative values"))
        end
    end

    # Validate every candidate decay.
    for ρ in ρ_range

        # The running total must forget previous inputs.
        if !(0 <= ρ < 1)
            throw(ArgumentError("ρ_range must lie in [0, 1)"))
        end
    end

    # Validate all members before computing the group objective.
    for i ∈ eachindex(series)

        # Each group member needs a defined lag correlation and every requested horizon.
        _check_reversal_data(series[i], "series[$i]")

        # Each member of the group must have a defined lag correlation.
        if allequal(series[i])
            throw(ArgumentError("series[$i] must contain distinct observations"))
        end

        # Removing the first observation costs one day of history.
        if maximum(horizons) >= length(series[i]) - 1
            throw(ArgumentError("series $(i) has $(length(series[i])) days, and must have at least two more days than horizon $(maximum(horizons))"));
        end
    end

    # the mean and the lag-one autocorrelation of each series -
    averages = zeros(length(series))
    lag_one = zeros(length(series))
    centered_scale = zeros(length(series))

    # Estimate each lag coefficient over its own series.
    for i in eachindex(series)
        values = series[i]
        unit = maximum(abs, values)

        # Preserve the usual arithmetic unless the sum or sum of squares is at risk.
        if unit < sqrt(floatmin(Float64)) || unit > sqrt(floatmax(Float64) / length(values)) / 2
            values = values ./ unit
            averages[i] = mean(values) * unit
        else
            averages[i] = mean(values)
        end
        lag_one[i] = autocor(values, [1])[1]

        # Measure the scale of the centered observations used to compute each shock.
        low, high = extrema(series[i])
        centered_scale[i] = max(high - averages[i], averages[i] - low)
    end

    # initialize -
    best_error = Inf;
    best_κ = first(κ_range);
    best_ρ = first(ρ_range);

    # main loop - try every pair -
    for ρ ∈ ρ_range

        # Both roots of the recursion must be inside the unit circle for every series.
        for κ ∈ κ_range

            # The smallest lag coefficient gives the tightest upper bound.
            if κ >= (1 + minimum(lag_one)) * (1 + ρ)
                continue
            end
            usable = true

            # average the variance ratios of the shocks over the group -
            ratios = zeros(length(horizons));
            for i ∈ eachindex(series)
                candidate = build(MyReversalModel, (μ = averages[i], a = lag_one[i], κ = Float64(κ), ρ = Float64(ρ)));
                shocks = remove_reversal(candidate, series[i]);

                # A constant innovation can acquire a few rounding errors during subtraction.
                low, high = extrema(shocks)
                scale = max(centered_scale[i], abs(low), abs(high))
                tolerance = 16 * eps(Float64) * scale # allow roundoff in the lag and pull terms

                # Only variation resolved at the scale of the recursion can identify a fit.
                if !isfinite(scale) || high - low <= tolerance
                    usable = false
                    break
                end

                # Accumulate the group average for each horizon.
                for h ∈ eachindex(horizons)
                    ratios[h] += variance_ratio(shocks, horizons[h]) / length(series);
                end
            end

            # keep this pair if its variance ratios are the closest to one so far -
            error = mean((ratios .- 1.0) .^ 2);

            # Update the shared pair only if every series contributed.
            if usable && error < best_error
                best_error = error;
                best_κ = Float64(κ);
                best_ρ = Float64(ρ);
            end
        end
    end

    # Do not report the first grid point as a fit when all candidates failed.
    if !isfinite(best_error)
        throw(ArgumentError("no stable reversal candidate has a finite score for every series"))
    end

    # return one model for each series -
    models = Array{MyReversalModel,1}(undef, length(series));
    for i ∈ eachindex(series)
        models[i] = build(MyReversalModel, (μ = averages[i], a = lag_one[i], κ = best_κ, ρ = best_ρ));
    end
    return models;
end
