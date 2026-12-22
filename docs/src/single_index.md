# Single-Index Models

```@meta
CurrentModule = JumpHMM
```

A single-index model links the assets through one market factor. For each asset ``i``, we regress its growth rate on the growth rate of the market,

```math
g_i(t) = \alpha_i + \beta_i\, g_m(t) + \varepsilon_i(t)
```

where ``\alpha_i`` is the intercept (1/year), ``\beta_i`` is the sensitivity of the asset to the market, and ``\varepsilon_i(t)`` is the residual (1/year). The package has two single-index models, which draw the residuals in different ways.

## Single-index model
The [`MySingleIndexDependenceModel`](@ref) type holds the intercepts, the sensitivities, the residuals, and a hidden Markov model of the market. Its [`build`](@ref build(::Type{MySingleIndexDependenceModel}, ::NamedTuple)) takes the growth rates of the assets and of the market:

```julia
G = JumpHMM.excess_growth_rates(prices; rf = 0.0, Δt = 1/252);   # the growth rates (1/year), days × tickers, market in column 1
model = JumpHMM.build(JumpHMM.MySingleIndexDependenceModel, (
    growth_rates = G[:, 2:end],       # the growth rates of the assets
    market_growth_rates = G[:, 1],    # the growth rates of the market
    market_prices = prices[:, 1],     # optional: the share prices of the market (default nothing)
    number_of_states = 100,
    ν = 5.0,
    residual_method = :bootstrap      # optional: :bootstrap or :gaussian (default :bootstrap)
));
```

We estimate ``\beta_i = \operatorname{cov}(g_i, g_m)/\operatorname{var}(g_m)`` and ``\alpha_i = \bar{g}_i - \beta_i\, \bar{g}_m``, where a bar marks the mean over the days, and keep the residuals. The market and at least one stock must have finite growth rates on the same dates. The market must vary enough to identify both the intercept and the slope.

If supplied, `market_prices` must contain one more observation than `market_growth_rates`. Its price changes must reproduce the market growth rates with the given `rf` and `Δt`. Otherwise we rebuild market prices starting at `100.0`. We fit the market model to the excess growth rates of the resulting prices.

The [`sample_dependence`](@ref sample_dependence(::MySingleIndexDependenceModel, ::Int64)) function simulates one market path from the market model and adds ``\alpha_i + \beta_i\, g_m(t)`` to a residual for each asset. It returns the growth rates of the assets, with one row per day and one column per asset. The key `residual_method` sets how we draw the residuals:

- __Bootstrap:__ With `:bootstrap`, each simulated day takes the residuals of one training day, drawn at random. All the assets use the same training day, which keeps the correlation between their residuals.
- __Gaussian:__ With `:gaussian`, each residual is a normal draw with the standard deviation of the residuals of its asset (`σ_ε`). The residuals of two assets are independent, and all of their co-movement comes from the market term.

## Hybrid single-index model
The [`MyHybridSingleIndexDependenceModel`](@ref) type fits a separate hidden Markov model to each asset. Its [`build`](@ref build(::Type{MyHybridSingleIndexDependenceModel}, ::NamedTuple)) takes a matrix of share prices:

```julia
model = JumpHMM.build(JumpHMM.MyHybridSingleIndexDependenceModel, (
    tickers = tickers,                    # one ticker for each column of prices, the market included
    prices = prices,                      # the share prices (USD/share), one row per day
    market = "SPY",                       # the ticker of the market
    number_of_states = 100,
    ν = 5.0,
    copula = JumpHMM.MyStudentTCopulaModel,   # optional: the copula type for the residuals (default shown)
    r2_preserve_threshold = 0.80,         # use the fitted residual variance at or above this R²
    idiosyncratic_floor = 0.10            # minimum residual share below the threshold
));
```

The build regresses each stock on the market and fits a copula to the residuals. It stores the training mean of each stock, its fitted residual variance and its coefficient of determination ``R_i^2``. Both `r2_preserve_threshold` and `idiosyncratic_floor` must be finite fractions between zero and one, inclusive.

The [`sample_dependence`](@ref sample_dependence(::MyHybridSingleIndexDependenceModel, ::Int64)) function draws a market path and one path per asset. It requires at least three steps so that dropping day one leaves at least two observations to estimate the variance. We subtract each stock's training mean before scaling its path. This keeps the stock's location in the regression term while allowing the average residual to vary from path to path.

Let ``\sigma_m^2`` be the fitted variance of the market and ``\sigma_i^2`` the variance of the retained stock path before scaling.

- At or above `r2_preserve_threshold`, we scale the path to the fitted residual variance. This target is defined even when both the threshold and ``R_i^2`` are zero.
- Below the threshold, the target residual variance is ``\sigma_i^2 - \beta_i^2\sigma_m^2``. If that would leave less than the fraction `idiosyncratic_floor` of ``\sigma_i^2``, we reduce the magnitude of ``\beta_i`` until the residual receives that fraction.

We reorder each scaled path by the ranks of its copula draw and add ``\alpha_i + \beta_i\,g_m(t)`` using the resulting market sensitivity. The output has `number_of_steps - 1` rows.
