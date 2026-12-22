# Reversal

```@meta
CurrentModule = JumpHMM
```

Stock growth rates tend to give back a small part of their recent moves. The growth rates of consecutive days have a small negative correlation, and over a few months the gains and losses partly cancel. A hidden Markov model does not reproduce the reversal over a few months, so its growth rates over long holding periods vary too much. The [`MyReversalModel`](@ref) type adds the reversal around any generator.

## Measuring the reversal
The [`variance_ratio`](@ref) function compares the mean square of ``k``-day sums of centered growth rates with ``k`` times the daily variance and corrects for estimating the daily mean. Days with no correlation in time give a ratio near `1`, and reversal gives a ratio below `1`:

```julia
JumpHMM.variance_ratio(g, 63);   # the ratio over a holding period of 63 trading days
```

## The model
Let ``y_t`` be the growth rate on day ``t`` minus its mean ``\mu``. The reversal model is

```math
y_t = a\, y_{t-1} - \kappa\, d_{t-1} + x_t, \qquad d_t = \rho\, d_{t-1} + y_t
```

where ``x_t`` is the shock on day ``t``. The coefficient ``a`` is the effect of the day before, and it is negative when a gain tends to be followed by a loss. The running total ``d_t`` adds up the values of ``y`` through day ``t``. Each day the total keeps a fraction ``\rho`` of its value, so older days count less. The coefficient ``\kappa`` pulls the growth rate against the running total of the day before.

## Using the model with a generator
We estimate the reversal from the growth rates, remove it, and fit the hidden Markov model to the shocks that remain. To simulate, we draw shocks from the hidden Markov model and add the reversal back:

```@example reversal
import JumpHMM
using Random

# make 2000 growth rates (1/year) that give back part of their recent moves -
truth = JumpHMM.build(JumpHMM.MyReversalModel, (μ = 0.1, a = -0.1, κ = 0.02, ρ = 0.95));
g = JumpHMM.add_reversal(truth, 2.5 .* randn(MersenneTwister(5660), 2000));

# estimate the reversal, and compute the shocks -
reversal = JumpHMM.estimate_reversal([g])[1];
shocks = JumpHMM.remove_reversal(reversal, g);
(before = JumpHMM.variance_ratio(g, 63), after = JumpHMM.variance_ratio(shocks, 63))
```

```@example reversal
# fit the generator to the shocks, simulate, and add the reversal back -
model = JumpHMM.build(JumpHMM.MyJumpHiddenMarkovModel, (growth_rates = shocks, number_of_states = 20, ν = 5.0));
paths = JumpHMM.simulate(model, 252; number_of_paths = 1, seed = 5660);
g_simulated = JumpHMM.add_reversal(reversal, paths.growth_rates[:, 1]);
length(g_simulated)
```

## How the reversal is estimated
The [`estimate_reversal`](@ref) function takes a group of series. Each series gets its own mean ``\mu`` and its own ``a``, the autocorrelation of its growth rates at a lag of one day. The group shares ``\kappa`` and ``\rho``, because one series holds too few separate periods of several months to estimate them on its own. We try each pair on a grid, compute the shocks of every series, and average the variance ratios of the shocks over the group at 10, 21, 42, 63, and 126 days. We keep the pair whose averages are closest to `1`.

At each horizon we square the overlapping sums of shocks centered on their daily mean. We divide their mean square by the horizon times the daily mean square of centered shocks. For `n` observations and horizon `k`, the factor `(n - 1) / (n - k)` corrects for estimating the daily mean. The ratio averages to one over all orderings of a nonconstant sample.

The recursion is stable only if `κ < (1 + a) * (1 + ρ)` under the individual parameter bounds. The search skips pairs that violate this condition or yield shocks that are constant to rounding precision for any series. It reports an error if no pair can be scored.

The general factor simulator discards at least `ceil(5 / (1 - ρ))` days. It doubles this count until the omitted contribution to stationary growth-rate variance is at most 0.01% under independent shocks of equal finite variance. With dependent shocks this calculation is a guide to the warm-up length.

Each series must have more days than the longest horizon plus one. With a few series, the estimates of ``\kappa`` and ``\rho`` are uncertain. Check the variance ratios of the simulated paths before you rely on them.

The [general factor model](general_factor.md) applies the reversal to every factor and every stock-specific residual with the key `reversal = true`.
