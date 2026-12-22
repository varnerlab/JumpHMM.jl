"""Check the interval used to annualize or compound a growth rate."""
function _check_time_step(Δt)

    # A time interval must be positive in both directions of conversion.
    if !(isfinite(Δt) && Δt > 0)
        throw(ArgumentError("Δt must be positive and finite"))
    end
end

"""Compute the log price change without losing small differences or extreme ratios."""
function _log_change(previous, current)

    # Subtraction retains the exact difference of nearby floating-point prices.
    difference = current - previous

    # Near equality, compute the logarithm from the relative change.
    if abs(difference) <= sqrt(eps(Float64)) * previous
        return log1p(difference / previous)
    end

    # Use separate logarithms when the price ratio is outside the normal range.
    ratio = current / previous

    # Avoid taking a logarithm of a rounded zero or infinity.
    if !isfinite(ratio) || ratio < floatmin(Float64)
        return log(current) - log(previous)
    end
    return log(ratio)
end

"""
    excess_growth_rates(prices::Array{Float64,1}; rf::Float64 = 0.0, Δt::Float64 = 1/252) -> Array{Float64,1}

Compute the annualized excess growth rates of a price series: `(1/Δt) * ln(P[t+1]/P[t]) - rf`.

### Arguments
- `prices::Array{Float64,1}`: Positive finite prices, one per time step. Leading NaNs mark dates before listing

### Returns
- `Array{Float64,1}`: The growth rates. The array has one fewer element than `prices`

### Optional Arguments
- `rf::Float64`: The risk-free rate, in 1/year. Default: `0.0`
- `Δt::Float64`: The time step, in years. Default: `1/252`

### Example
```julia
growth_rates = JumpHMM.excess_growth_rates([100.0, 101.0, 99.5]; rf = 0.02, Δt = 1/252);
```
"""
function excess_growth_rates(prices::Array{Float64,1}; rf::Float64 = 0.0, Δt::Float64 = 1/252)::Array{Float64,1}

    # Validate the interval and the common risk-free rate before converting prices.
    _check_time_step(Δt)

    # Require a price history and a finite annual risk-free rate.
    if !isfinite(rf) || isempty(prices)
        throw(ArgumentError("supply finite rf and a nonempty prices series"))
    end

    # A stock can have leading missing closes before its first listing.
    start = findfirst(!isnan, prices)

    # At least one closing price must be available.
    if isnothing(start)
        throw(ArgumentError("prices must contain an observed close"))
    end
    growth_rates = fill(NaN, length(prices) - 1)

    # Convert consecutive observed closes to annual rates.
    for i in start:length(prices)

        # Reject invalid closes and internal gaps even when two negatives give a positive ratio.
        if !(isfinite(prices[i]) && prices[i] > 0)
            throw(ArgumentError("prices[$i] must be finite and positive"))
        end

        # The first observed price starts the history without generating a return.
        if i > start
            change = _log_change(prices[i-1], prices[i])
            growth_rates[i-1] = (1.0 / Δt) * change - rf

            # A tiny time step can overflow the reciprocal before multiplication.
            if !isfinite(growth_rates[i-1])
                growth_rates[i-1] = change / Δt - rf # avoid overflow of the reciprocal interval
            end
        end
    end

    # return -
    return growth_rates;
end

"""
    excess_growth_rates(prices::Array{Float64,2}; rf::Float64 = 0.0, Δt::Float64 = 1/252) -> Array{Float64,2}

Compute the annualized excess growth rates of each column of a price matrix.

### Arguments
- `prices::Array{Float64,2}`: The prices. Each row is a time step and each column is an asset

### Returns
- `Array{Float64,2}`: The growth rates. The array has one fewer row than `prices`

### Optional Arguments
- `rf::Float64`: The risk-free rate, in 1/year. Default: `0.0`
- `Δt::Float64`: The time step, in years. Default: `1/252`

### Example
```julia
prices = [100.0 50.0; 101.0 49.0; 99.5 51.0];
growth_rates = JumpHMM.excess_growth_rates(prices; rf = 0.02, Δt = 1/252);
```
"""
function excess_growth_rates(prices::Array{Float64,2}; rf::Float64 = 0.0, Δt::Float64 = 1/252)::Array{Float64,2}

    # Each asset can start on a different date.
    if isempty(prices)
        throw(ArgumentError("prices must contain an observed close"))
    end
    growth_rates = Matrix{Float64}(undef, size(prices, 1) - 1, size(prices, 2))

    # Convert each price history with the same annualization convention.
    for j in axes(prices, 2)
        growth_rates[:, j] = excess_growth_rates(prices[:, j]; rf = rf, Δt = Δt)
    end

    # return -
    return growth_rates;
end

"""
    excess_growth_rates(data::Dict{String,DataFrame}, tickers::Array{String,1}; rf::Float64 = 0.0, Δt::Float64 = 1/252, price_col::Symbol = :close) -> Array{Float64,2}

Compute the annualized excess growth rates of the tickers in a dictionary of price tables.

### Arguments
- `data::Dict{String,DataFrame}`: The price table of each ticker. Every table must have the same number of rows
- `tickers::Array{String,1}`: The tickers to use. Column `j` of the result is `tickers[j]`

### Returns
- `Array{Float64,2}`: The growth rates. The array has one fewer row than each price table

### Optional Arguments
- `rf::Float64`: The risk-free rate, in 1/year. Default: `0.0`
- `Δt::Float64`: The time step, in years. Default: `1/252`
- `price_col::Symbol`: The column of each table that holds the prices. Default: `:close`

### Example
```julia
import DataFrames
data = Dict("AAA" => DataFrames.DataFrame(close = [100.0, 101.0, 99.5]));
growth_rates = JumpHMM.excess_growth_rates(data, ["AAA"]);
```
"""
function excess_growth_rates(data::Dict{String,DataFrame}, tickers::Array{String,1};
    rf::Float64 = 0.0, Δt::Float64 = 1/252, price_col::Symbol = :close)::Array{Float64,2}

    # initialize -
    number_of_prices = nrow(data[tickers[1]]);
    number_of_assets = length(tickers);
    prices = Array{Float64,2}(undef, number_of_prices, number_of_assets);

    # collect the prices of each ticker into a column -
    for j ∈ 1:number_of_assets
        prices[:,j] = data[tickers[j]][!, price_col];
    end

    # return -
    return excess_growth_rates(prices; rf = rf, Δt = Δt);
end

"""
    prices_from_growth_rates(growth_rates::Array{Float64,1}, P₀::Float64; rf::Float64 = 0.0, Δt::Float64 = 1/252) -> Array{Float64,1}

Rebuild a price series from excess growth rates and the first price.

### Arguments
- `growth_rates::Array{Float64,1}`: The annualized excess growth rates
- `P₀::Float64`: The first price

### Returns
- `Array{Float64,1}`: The prices. The array has one more element than `growth_rates`

### Optional Arguments
- `rf::Float64`: The risk-free rate, in 1/year. Default: `0.0`
- `Δt::Float64`: The time step, in years. Default: `1/252`

### Example
```julia
prices = JumpHMM.prices_from_growth_rates([0.1, -0.2], 100.0; rf = 0.02, Δt = 1/252);
```
"""
function prices_from_growth_rates(growth_rates::Array{Float64,1}, P₀::Float64;
    rf::Float64 = 0.0, Δt::Float64 = 1/252)::Array{Float64,1}

    # Invalid inputs would propagate through the entire compounded path.
    _check_time_step(Δt)

    # A price path must start at a finite positive value.
    if !(isfinite(P₀) && P₀ > 0)
        throw(ArgumentError("P₀ must be positive and finite"))
    end

    # Check every rate before beginning the recursion.
    if !isfinite(rf) || !all(isfinite, growth_rates)
        throw(ArgumentError("rf and growth_rates must be finite"))
    end

    # initialize -
    number_of_steps = length(growth_rates);
    prices = Array{Float64,1}(undef, number_of_steps + 1);
    prices[1] = P₀;

    # main loop -
    for i ∈ 1:number_of_steps
        change = (growth_rates[i] + rf) * Δt # convert the annual rate to one price interval
        multiplier = exp(change)

        # Avoid losing a representable price to an extreme or nearly unit multiplier.
        if abs(change) < sqrt(eps(Float64))
            prices[i+1] = prices[i] + prices[i] * expm1(change)
        elseif !isfinite(multiplier) || multiplier < floatmin(Float64)
            prices[i+1] = exp(log(prices[i]) + change)
        else
            prices[i+1] = prices[i] * multiplier
        end
    end

    # return -
    return prices;
end
