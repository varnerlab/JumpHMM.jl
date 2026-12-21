"""
    variance_ratio(growth_rates::Array{Float64,1}, k::Int64) -> Float64

Compute the variance ratio of a series at a horizon of `k` days: the variance of the overlapping `k`-day sums divided by `k` times the
daily variance. We divide by `(n - k) / (n - 1)`, the value that `n` days in random order would give on average, so a series with no
correlation in time gives a ratio near `1`. A ratio below `1` means that gains tend to be followed by losses over the horizon.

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

    # running total of the growth rates, measured from their mean -
    average = mean(growth_rates);
    total = zeros(number_of_days + 1);
    daily = 0.0;
    for t ∈ 1:number_of_days
        total[t+1] = total[t] + (growth_rates[t] - average);
        daily += (growth_rates[t] - average)^2;
    end
    daily = daily / number_of_days;

    # variance of the overlapping k-day sums -
    number_of_sums = number_of_days - k + 1;
    sum_of_sums = 0.0;
    sum_of_squares = 0.0;
    for t ∈ 1:number_of_sums
        s = total[t+k] - total[t];
        sum_of_sums += s;
        sum_of_squares += s^2;
    end
    horizon = sum_of_squares / number_of_sums - (sum_of_sums / number_of_sums)^2;

    # return -
    return (horizon / (k * daily)) * (number_of_days - 1) / (number_of_days - k);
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

Compute how many days to simulate and drop before the first day of a path, so that the running total has settled.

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
    return round(Int64, 5.0 / (1.0 - model.ρ));
end

"""
    estimate_reversal(series::Array{Array{Float64,1},1}; horizons = [10, 21, 42, 63, 126],
        κ_range = [0.0, 0.002, 0.004, 0.006, 0.008, 0.01, 0.0125, 0.015, 0.02, 0.025, 0.03, 0.04],
        ρ_range = [0.95, 0.97, 0.98, 0.985, 0.99, 0.995]) -> Array{MyReversalModel,1}

Fit a reversal model to each series of a group. Each series has its own mean and its own lag-one autocorrelation. The pull `κ` and the
decay `ρ` are shared by the group, because one series has too few independent long horizons to estimate them. We choose the pair that
brings the variance ratios of the shocks, averaged over the group, closest to `1` at the given horizons.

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
    for i ∈ eachindex(series)
        if (length(series[i]) <= maximum(horizons) + 1)
            throw(ArgumentError("series $(i) has $(length(series[i])) days, and the longest horizon needs more than $(maximum(horizons) + 1)"));
        end
    end

    # the mean and the lag-one autocorrelation of each series -
    averages = [mean(series[i]) for i ∈ eachindex(series)];
    lag_one = [autocor(series[i], [1])[1] for i ∈ eachindex(series)];

    # initialize -
    best_error = Inf;
    best_κ = first(κ_range);
    best_ρ = first(ρ_range);

    # main loop - try every pair -
    for ρ ∈ ρ_range
        for κ ∈ κ_range

            # average the variance ratios of the shocks over the group -
            ratios = zeros(length(horizons));
            for i ∈ eachindex(series)
                candidate = build(MyReversalModel, (μ = averages[i], a = lag_one[i], κ = Float64(κ), ρ = Float64(ρ)));
                shocks = remove_reversal(candidate, series[i]);
                for h ∈ eachindex(horizons)
                    ratios[h] += variance_ratio(shocks, horizons[h]) / length(series);
                end
            end

            # keep this pair if its variance ratios are the closest to one so far -
            error = mean((ratios .- 1.0) .^ 2);
            if (error < best_error)
                best_error = error;
                best_κ = Float64(κ);
                best_ρ = Float64(ρ);
            end
        end
    end

    # return one model for each series -
    models = Array{MyReversalModel,1}(undef, length(series));
    for i ∈ eachindex(series)
        models[i] = build(MyReversalModel, (μ = averages[i], a = lag_one[i], κ = best_κ, ρ = best_ρ));
    end
    return models;
end
