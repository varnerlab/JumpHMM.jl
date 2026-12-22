# Tuning

```@meta
CurrentModule = JumpHMM
```

This page explains how to choose the jump settings. The [Replay Buffer](replay.md#Choosing-the-settings) page explains how to choose the replay settings, which we tune first when a model uses both.

The trigger probability controls how often an eligible day starts a duration draw. The Poisson mean sets its length, including draws of zero. The choice of settings depends on which feature of the observed growth rates the simulator needs to reproduce.

## Fitting persistence and fat tails together

The [`tune`](@ref tune(::MyJumpHiddenMarkovModel, ::Array{Float64,1})) function chooses the jump settings `ϵ` and `λ` from a grid. For each pair on the grid, we simulate paths and compare them with the growth rates of the data on two features. The autocorrelation of the absolute growth rate measures volatility clustering, and the excess kurtosis measures the heavy tails.

### Conditional simulation score
The score of one simulated path is

```math
J = \sum_{\ell=1}^{L} \left(a_{\ell} - \hat{a}_{\ell}\right)^{2} + w_{\kappa} \left(\kappa - \hat{\kappa}\right)^{2}
```

where ``a_{\ell}`` and ``\hat{a}_{\ell}`` are the autocorrelations of the absolute growth rate at a lag of ``\ell`` days in the data and in the path, and ``L`` is the number of lags (`acf_lags`). The excess kurtosis of the data is ``\kappa``, the excess kurtosis of the path is ``\hat{\kappa}``, and the weight ``w_{\kappa}`` (`w_κ`) sets how much the kurtosis error counts.

Supply nonempty candidate ranges and a finite nonnegative weight. The observed and simulated histories each need at least two finite growth rates with varying magnitudes. Set `w_κ = 0.0` to score clustering alone.

We score only the paths with at least one day in a jump episode, and we average the scores of those paths. The tuned model gets the pair with the lowest mean score. If no pair gives a path with an episode, `tune` warns and returns the first pair of the grid.

### SPY worked example

The daily SPY notebook uses the following grid and settings on its training growth rates.

```julia
tuned_model = JumpHMM.tune(model, g_train;
    ϵ_range = range(1e-4, 5e-3; length = 6),
    λ_range = range(10.0, 160.0; length = 6),
    number_of_paths = 100, w_κ = 0.20, acf_lags = 25, seed = 5660)
```

Each pair receives 100 candidate paths. At low trigger probabilities only a fraction contain a realized episode and contribute to the score. For an independent evaluation at a later horizon, [`episode_fit_score`](@ref) draws until it has the requested number of qualifying paths. It reports the mean simulated autocorrelation curve and mean pathwise excess kurtosis alongside their observed values.

### Calibrating an unconditional generator

Use `episode_fit_score(model, g; ϵ, λ, condition_on_episode=false)` to score every simulation of the observed length. Its two errors compare the ensemble mean correlation curve of absolute growth rates and the mean pathwise excess kurtosis of signed growth rates with the corresponding observed statistics. A candidate belongs to the sampled Pareto front if no other tested candidate has smaller error on at least one feature and no larger error on the other. In the manuscript, the [SPY calibration script](https://github.com/varnerlab/HMM-w-jumps-paper/blob/main/code/general-factor/fit_spy_pareto.jl) evaluates a grid and additional Pareto-search proposals. It selects the smallest clustering error among tested settings that meet the excess-kurtosis tolerance, then repeats the comparison with fresh simulations.

## Volatility clustering on later dates

Fit the ordinary states on a training prefix. Give [`episode_acf_grid`](@ref) the subsequent observations and candidate pairs of trigger probability and mean duration. Include a pair with zero trigger probability as the ordinary comparison. At each lag, the function averages the correlation of absolute growth rates across complete simulated paths. The error is the mean absolute gap between that curve and the observed curve. Repeat on successive validation periods with expanding training prefixes, then rank the settings by average error across periods. Report volatility and the growth-rate distribution alongside this score. The same clustering error can occur at very different levels of volatility.

The correlation at each lag requires varying absolute growth rates on both sides of the lag. If a contributing path has undefined statistics, `episode_acf_grid` and `episode_fit_score` report an error and stop. Each grid pair starts from the same `seed`, while successive batches in a single fit continue the same stream. Both functions restore the caller’s random stream, including when scoring fails.

## Next-day growth-rate prediction

[`episode_log_scores`](@ref) evaluates the density of each observed growth rate using the preceding growth rates. Use a model with replay disabled. Pass the training and validation history together to initialize the filter, then sum only the validation scores. Higher scores favor settings that predict daily observations more accurately. A good next-day score can arise from short tail visits even when observed clusters last weeks.

## Grid size
The default grid has ``20 \times 16 = 320`` pairs. With the default `200` paths for each pair, `tune` simulates 64,000 paths, each as long as the data. Start with a small grid, as in the [Getting Started](getting_started.md) example.
