# JumpHMM.jl

JumpHMM.jl fits hidden Markov models to daily stock growth rates and simulates paths with or without a replay buffer and jump episodes. For a portfolio, the default general factor model shares simulated market, economic and sector movements across stocks and draws each stock's residual separately. The manuscript describes the single-asset model and its multi-asset extension.

> Alswaidan, A. and Varner, J. D. *A Hidden Markov Model with a Replay Buffer for Multi-Asset Equity Simulation*. [Current manuscript (PDF)](https://github.com/varnerlab/HMM-w-jumps-paper/blob/main/arxiv-paper/Paper_v1.pdf).

## Growth rates
We model growth rates, not share prices. The growth rate of a share price ``S`` over one time step ``\Delta t``, in years, is

```math
g = \frac{1}{\Delta t} \ln\left(\frac{S(t + \Delta t)}{S(t)}\right)
```

in units of 1/year. The excess growth rate subtracts the risk-free rate ``r_f``, in 1/year, from ``g``.

For several assets, start with the [general factor model](general_factor.md). It shares simulated market, economic and sector paths across stocks.

## Stylized facts
Three empirical features of daily stock growth rates motivate the model.

- __Heavy tails:__ Large moves happen more often than a normal distribution allows. The excess kurtosis of the growth rate is above zero.
- __Little linear autocorrelation:__ The growth rate on one day says almost nothing about the growth rate on the next day.
- __Volatility clustering:__ Large moves tend to follow large moves. The autocorrelation of the absolute growth rate stays positive for many days.

In the SPY study, paths without a replay buffer or jump episodes reproduced much of the observed tail weight but lost most of their volatility clustering within a week. A [replay buffer](replay.md) makes calm and rough periods last. A [jump episode](jump_episodes.md) forces a run of large moves, for example for a stress scenario. The [reversal model](reversal.md) lets a path give back part of its recent moves.

## Installation
Install the package by running the following command in the Julia REPL:

```julia
using Pkg
Pkg.add(url = "https://github.com/varnerlab/JumpHMM.jl.git")
```

## Calling the package
We load the package with `import JumpHMM`, and we write the package name in front of every type and function:

```julia
import JumpHMM

model = JumpHMM.build(JumpHMM.MyJumpHiddenMarkovModel, (growth_rates = g, number_of_states = 100, ν = 5.0));
```

The package name keeps these functions apart from functions with the same names in other packages, for example a `build` function in another package you load. Every code example on these pages follows this rule.

## Disclaimer and Risks
__This content is offered solely for training and informational purposes__. No offer or solicitation to buy or sell securities or derivative products or any investment or trading advice or strategy is made, given, or endorsed by the teaching team.

__Trading involves risk__. Carefully review your financial situation before investing in securities, futures contracts, options, or commodity interests. Past performance, whether actual or indicated by historical tests of strategies, is no guarantee of future performance or success. Trading is generally inappropriate for someone with limited resources, investment or trading experience, or a low-risk tolerance. Only risk capital that is not required for living expenses.

__You are fully responsible for any investment or trading decisions you make__. Such decisions should be based solely on evaluating your financial circumstances, investment or trading objectives, risk tolerance, and liquidity needs.
