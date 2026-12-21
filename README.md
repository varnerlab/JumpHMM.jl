# JumpHMM.jl

[![CI](https://github.com/varnerlab/JumpHMM.jl/actions/workflows/CI.yml/badge.svg)](https://github.com/varnerlab/JumpHMM.jl/actions/workflows/CI.yml)
[![Documentation](https://github.com/varnerlab/JumpHMM.jl/actions/workflows/documentation.yml/badge.svg)](https://varnerlab.github.io/JumpHMM.jl/dev/)

JumpHMM.jl fits hidden Markov models to daily stock growth rates and simulates paths with or without a replay buffer and jump episodes. For a portfolio, the default general factor model shares simulated market, economic and sector movements across stocks and draws each stock's residual separately. The manuscript describes the single-asset model and its multi-asset extension.

> Alswaidan, A. and Varner, J. D. *A Hidden Markov Model with a Replay Buffer for Multi-Asset Equity Simulation*. [Current manuscript (PDF)](https://github.com/varnerlab/HMM-w-jumps-paper/blob/main/arxiv-paper/Paper_v1.pdf).

## Installation
Install the package by running the following command in the Julia REPL:

```julia
using Pkg
Pkg.add(url = "https://github.com/varnerlab/JumpHMM.jl.git")
```

## Getting started
This example fits a single-asset model on the first 750 synthetic daily growth rates and tunes the episode settings on those same observations. It then simulates 100 paths of the same length as the 250 held-out growth rates.

```julia
import JumpHMM
using Random

# make a synthetic share price series: 1000 trading days, more volatile from day 601 to day 700 -
Random.seed!(1234);
number_of_days = 1000;
Δt = 1/252;                 # one trading day, in years
S = Array{Float64,1}(undef, number_of_days + 1);
S[1] = 100.0;               # the first share price (USD/share)
for t ∈ 1:number_of_days
    σ = 0.15;               # the volatility of a calm day (1/sqrt(year))
    if t > 600 && t <= 700
        σ = 0.45;           # the volatility of a volatile day (1/sqrt(year))
    end
    # compute the next share price, where 0.08 is the drift of the share price (1/year) -
    S[t+1] = S[t] * exp((0.08 - 0.5 * σ^2) * Δt + σ * sqrt(Δt) * randn());
end

g = JumpHMM.excess_growth_rates(S; rf = 0.0, Δt = Δt);  # the growth rates (1/year)

training = g[1:750]
model = JumpHMM.build(JumpHMM.MyJumpHiddenMarkovModel,
    (growth_rates = training, number_of_states = 20, ν = 5.0))
tuned_model = JumpHMM.tune(model, training;
    ϵ_range = range(1e-4, 5e-3; length = 6), λ_range = range(10.0, 160.0; length = 6),
    number_of_paths = 100, w_κ = 0.20, acf_lags = 25, seed = 5660)
paths = JumpHMM.simulate(tuned_model, length(g[751:end]); number_of_paths = 100, seed = 15661)
```

The grid search chooses episode frequency and mean duration together. For each setting, `tune` calculates the squared errors in clustering and excess kurtosis within each path that contains an episode, then averages the combined scores. The independent draws in `paths` can include paths without episodes. Their `episodes` flags identify the groups. To compare the observed and simulated clustering and excess kurtosis for 100 episode-containing paths at the later horizon, use `JumpHMM.episode_fit_score(tuned_model, g[751:end]; seed=15661)`.

## Making calm and rough periods last

A replay buffer gives the model a memory of its last few days. On an ordinary day, the model replays a random day of the buffer with probability `p_replay`, and turns it up or down at random. By default the recall is perfect, and the replayed day takes the stored state. With `N_recall` above zero, the replayed day lands within `N_recall` states of the stored state, so a calm stretch holds small moves of different sizes. The `tune_replay` function chooses the buffer length and the replay probability from the volatility clustering of the training data. We tune the buffer without jump episodes and simulate from the result:

```julia
replay_model = JumpHMM.tune_replay(model, training; seed = 5660)
replay_paths = JumpHMM.simulate(replay_model, length(g[751:end]); number_of_paths = 100, seed = 15661)
```

The buffer is off by default. The [replay guide](https://varnerlab.github.io/JumpHMM.jl/dev/replay/) explains the three settings, and the [documentation](https://varnerlab.github.io/JumpHMM.jl/dev/) explains each step and the models of many assets.

## Simulating several stocks

The default portfolio fits the market, any supplied economic factors and all sector loadings before fitting one generator to each stock-specific residual. Supply a price column per ticker, one label per nonmarket ticker when using sectors, and one row per price change when supplying economic factors.

```julia
portfolio = JumpHMM.build(JumpHMM.MyPortfolioModel, (
    prices = prices, tickers = tickers, market = "SPY", sector = labels,
    economic_factors = x, number_of_states = 100, ν = 5.0,
    replay = true, reversal = true))
markets = JumpHMM.simulate(portfolio, 252; number_of_paths = 10, seed = 5660)
```

The key `replay = true` tunes a replay buffer for every factor and every stock residual, and `reversal = true` lets each series give back part of its recent moves. Both keys are `false` by default. The [general factor guide](https://varnerlab.github.io/JumpHMM.jl/dev/general_factor/) describes the factor ordering, reduced models and price paths.

## Disclaimer and Risks
__This content is offered solely for training and informational purposes__. No offer or solicitation to buy or sell securities or derivative products or any investment or trading advice or strategy is made, given, or endorsed by the teaching team.

__Trading involves risk__. Carefully review your financial situation before investing in securities, futures contracts, options, or commodity interests. Past performance, whether actual or indicated by historical tests of strategies, is no guarantee of future performance or success. Trading is generally inappropriate for someone with limited resources, investment or trading experience, or a low-risk tolerance. Only risk capital that is not required for living expenses.

__You are fully responsible for any investment or trading decisions you make__. Such decisions should be based solely on evaluating your financial circumstances, investment or trading objectives, risk tolerance, and liquidity needs.

## License
MIT License. See `LICENSE`.
