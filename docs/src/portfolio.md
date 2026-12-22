# Portfolio

```@meta
CurrentModule = JumpHMM
```

The [`MyPortfolioModel`](@ref) type links assets through a dependence model. One `build` call fits the dependence model and its hidden Markov models from a matrix of share prices. The `tune`, `simulate`, and `validate` functions then work on the whole portfolio.

## Build
The default is the [general factor model](general_factor.md). It requires `tickers`, `prices`, `market`, `number_of_states`, and `ν`. Specify `dependence` to choose another model, as in this copula example.

```julia
import JumpHMM

portfolio = JumpHMM.build(JumpHMM.MyPortfolioModel, (
    tickers = tickers,                            # one ticker for each column of prices
    prices = prices,                              # the share prices (USD/share), one row per day
    dependence = JumpHMM.MyStudentTCopulaModel,   # the type of the dependence model
    number_of_states = 100,
    ν = 5.0,
    rf = 0.0,                                     # optional: the risk-free rate, in 1/year (default 0.0)
    Δt = 1/252                                    # optional: the time step, in years (default 1/252)
));
```

Use a distinct ticker for every price column. Observed share prices and the time step `Δt` must be positive and finite. The risk-free rate `rf` must be finite. Only the general factor model accepts leading `NaN` values for stocks listed after the market history begins.

The dependence model sets which other keys the build needs, and which tickers the portfolio models:

| `dependence` | Needs `market` | Needs `sector` | Assets in `portfolio.tickers` |
|:---|:---|:---|:---|
| `MyGeneralFactorModel` (default) | yes | optional | every ticker except the market |
| `MyGaussianCopulaModel` | no | no | every ticker |
| `MyStudentTCopulaModel` | no | no | every ticker |
| `MyVineCopulaModel` | no | no | every ticker |
| `MySingleIndexDependenceModel` | yes | no | every ticker except the market |
| `MyHybridSingleIndexDependenceModel` | yes | no | every ticker except the market |
| `MySectorFactorModel` | yes | yes | every ticker except the market |

A model that requires `market` needs a column for that ticker and at least one other asset. A sector factor model needs at least two stocks per sector. Only the two factor models accept `sector`, with one label per nonmarket asset. Only the [single-index model](single_index.md) accepts `residual_method`.

A [sector factor](sector_factor.md) portfolio accepts `sector_options` for optional settings such as `(β_scale = fill(0.3, 4),)` for four stocks. The nested options can change `rf`, `Δt`, `min_obs`, the intercept and drift settings, and the fitted generators. Supply the prices, tickers, market, sector labels, state count and degrees of freedom at the top level.

## Tune
The [`tune`](@ref tune(::MyPortfolioModel, ::Array{Float64,2})) function tunes each hidden Markov model of the portfolio with the single-asset [`tune`](@ref tune(::MyJumpHiddenMarkovModel, ::Array{Float64,1})), and returns a new portfolio. The input portfolio is not changed. What we tune depends on the dependence model:

- __General factor model:__ We tune each factor coordinate and nonzero own residual on its stored training series.
- __Copula:__ We tune the model of each asset on the growth rates of that asset.
- __Single-index and hybrid:__ We tune the model of each asset and the market model. A hybrid portfolio then tunes the models of the assets that the hybrid model holds, in a second pass.
- __Sector factor:__ We tune the market model, each sector model, and each own model. The own scales `ψ` stay as they are.

The keywords are those of the single-asset `tune`, except that `p_neg` and `N_tail` default to `nothing`, which keeps the values of each model. With a `seed`, we reseed the global random number generator before each model is tuned.

Each model searches the whole grid, and a portfolio has many models. Start with a small grid.

## Simulate
The [`simulate`](@ref simulate(::MyPortfolioModel, ::Int64)) function returns a `Dict{String,NamedTuple}`, keyed by ticker. Each entry holds the same three matrices as the single-asset `simulate` (`growth_rates`, `states`, and `episodes`), with one row for each day and one column for each path. How we draw the paths depends on the dependence model:

- __General factor model:__ Stock states are zero. An episode flag marks a jump in the stock residual or a contributing shared coordinate. The market entry contains its own growth rates and the states and episode flags of the first coordinate. The episode flags for stocks and the market use `BitMatrix` storage.
- __Copula:__ For each path, we draw uniform numbers from the copula and simulate one path of each asset from its own model. Then we sort the growth rates of each asset and put them in the order of the ranks of its uniform numbers. The `states` and `episodes` stay in the order of the path before this reorder.
- __Single-index and hybrid:__ The growth rates come from `sample_dependence`. Because these paths have no states, `states` is `0` and `episodes` is `false`. A hybrid portfolio requires at least three days. It drops day one and returns `number_of_steps - 1` days.
- __Sector factor:__ An asset has `states` equal to `0`, and `episodes` is `true` on the days when the market, the sector, or the own draw of the asset is in a jump episode. The result also has an entry for the market ticker, with the states and episodes of the market model.

For a sector portfolio, the parent seed, path number, component type and component index together identify a random stream. Passing an integer seed leaves the caller's random stream unchanged. With `seed = nothing`, the portfolio draws one parent seed from the caller, so calling `Random.seed!` with the same integer before each run reproduces the result.

```julia
paths = JumpHMM.simulate(portfolio, 252; number_of_paths = 1000, seed = 5660);
paths["JPM"].growth_rates     # the growth rates of JPM (1/year), days × paths
```

## Validate
The [`validate`](@ref validate(::MyPortfolioModel, ::Array{Float64,2})) function returns a `Dict{String,MyValidationReportModel}`, keyed by ticker. It validates the model of each asset against the growth rates of that asset, with the single-asset [`validate`](@ref validate(::MyJumpHiddenMarkovModel, ::Array{Float64,1})). A general factor portfolio validates the nonzero own residuals on their fitted series. A sector factor portfolio validates each own model against the residual series it was fit to (`own_levels`) instead, because the own model describes the residual of the asset after its sector term.

The Kolmogorov–Smirnov and Anderson–Darling pass rates use cutoffs for independent observations. Serial dependence can change the fraction of paths that pass, even for a correctly specified model.

```julia
reports = JumpHMM.validate(portfolio, prices; number_of_paths = 100, seed = 5660);
reports["JPM"].ks_pass_rate   # the fraction of paths with a Kolmogorov-Smirnov p-value above α
```

## Price columns
The portfolio stores the column of each ticker in the price matrix, the market included, in `tickers_map`. For the general factor model, `tune` uses the fitted factor coordinates and residuals, and `validate` uses the fitted residuals. To check performance on later dates, simulate a market of the appropriate length and compare its stock growth rates with those observed on the later dates. For models that read price columns during tuning or validation, pass `tickers_map` if the supplied column order changes, and pass `market_col` to `tune` when needed.
