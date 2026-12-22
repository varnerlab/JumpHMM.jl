# Replay Buffer

```@meta
CurrentModule = JumpHMM
```

Without a replay buffer, the state on an ordinary day depends only on the state of the day before. One small move in the middle of a crash looks the same to the model as one small move in a calm year. After a few days, a simulated path has lost track of whether the market was calm or rough, and its large moves end up spread over many months.

A replay buffer gives the model a memory of the last `N_buffer` trading days. A calm stretch fills the buffer with small moves, so the model tends to draw more small moves. A rough stretch fills the buffer with large moves, so the rough stretch tends to last. The recall can be perfect or imperfect. Perfect recall retrieves a stored state exactly. Imperfect recall can retrieve a nearby state. In either case an independent coin flip chooses between that state and its mirror. This page explains the three replay settings, how [`simulate`](@ref simulate(::MyJumpHiddenMarkovModel, ::Int64)) uses them, and how to choose them from data.

## The replay settings
The replay settings are fields of the [`MyJumpHiddenMarkovModel`](@ref) and keys of its `build`:

| Setting | What it measures | Default |
|:---|:---|:---|
| `N_buffer` | The length of the buffer, in trading days | `10` |
| `p_replay` | The probability that an ordinary day replays a day of the buffer | `0.0`, no replay |
| `N_recall` | The largest change in state number during recall, before mirroring | `0`, perfect recall |

With `p_replay = 0.0`, the buffer has no effect, and `simulate` draws the same random numbers as a model without one.

```julia
model = JumpHMM.build(JumpHMM.MyJumpHiddenMarkovModel, (
    growth_rates = g,
    number_of_states = 100,
    ν = 5.0,
    N_buffer = 10,     # the length of the replay buffer (trading days)
    p_replay = 0.9,    # the probability that an ordinary day replays a day of the buffer
    N_recall = 8       # the recall error (states)
));
```

The replay settings do not change the estimates. The model has the same states, transition matrix, and emissions as a model built from the same growth rates without a buffer.

## How simulate uses the buffer
On each ordinary day, the [`simulate`](@ref simulate(::MyJumpHiddenMarkovModel, ::Int64)) function takes these steps:

1. __Replay or move:__ With probability `p_replay`, the day is a replayed day. Otherwise, the next state is drawn from the row of the transition matrix for the current state.
2. __Replayed day:__ We pick one of the `N_buffer` days in the buffer at random. We then move the state of that day by a random step between `-N_recall` and `N_recall`, where every step is equally likely. A step past the lowest or the highest state turns back. The new state is the resulting state ``k`` or its mirror state ``N + 1 - k``, with equal probability, where ``N`` is the number of states. A large loss in the buffer can therefore come back as a large loss or a large gain.
3. __Growth rate:__ The new state emits a new growth rate from its Student-t distribution. A replayed day is about as large as a day in the buffer, and it does not copy that day's growth rate.
4. __Store:__ The new state replaces the oldest state in the buffer.

The states of a jump episode also enter the buffer, so the days after an episode tend to stay rough for a while. The warm-up uses ordinary days only. With one slot, the initial state and buffer agree and use the stationary replay law unless you specify a starting state. With more slots, independent draws from the ordinary chain's stationary distribution fill the buffer.

With replay enabled, `simulate` discards `ceil(5 * N_buffer / (1 - p_replay))` days before the first retained transition. This rule estimates how long it takes to refresh the buffer. A persistent chain can take longer to settle. Increase `extra_warmup` and compare first-day state frequencies across paths with the long-run frequencies from a simulation without jumps. An explicit `start` fixes day 1 after the warm-up.

## Perfect and imperfect recall
With `N_recall = 0`, the model recalls the stored state exactly before choosing whether to mirror it. The buffer can then fill with copies of the same few states, and some months of a simulated path hold moves of almost the same size, up and down. A recall error of a few states keeps the calm or rough character of the buffer and lets the size of the moves vary within a month. The recall error also changes the clustering and the losses of the simulated paths, so compare both settings on your own data. In a model of many stocks, the months of equal-sized moves of one series are mostly averaged out by the other series.

## Keeping the average growth rate
The states are ordered around the median growth rate, not around the mean. The mirror state of a small gain is a small loss of a slightly different size, so replay changes the long-run share of each state. With jumps disabled, the shares are the stationary distribution of the matrix

```math
p \, R \, \frac{I + M}{2} + (1 - p)\, T
```

where ``p`` is `p_replay`, the entry in row ``i`` and column ``j`` of ``R`` is the probability that the stored state ``i`` is recalled as state ``j``, ``I`` is the identity matrix, ``M`` moves each state to its mirror state, and ``T`` is the transition matrix. The [`replay_distribution`](@ref) function returns the shares conditional on an ordinary day.

When jumps are enabled, a forced day can precede an ordinary transition or occupy a buffer slot. The calculation looks back over one-day ordinary steps and positive-length episodes. It weights the ordinary and forced state distributions by the probability that the preceding day or a randomly selected slot came from each kind of step.

The simulator subtracts the difference between the ordinary-day locations with and without replay, holding the jump settings fixed. For `ν > 1` this preserves the stationary mean on ordinary days. The adjustment also applies to forced days, whose mean can therefore change. For `ν ≤ 1` the Student-t mean does not exist and the adjustment compares locations only.

## Choosing the settings
The [`tune_replay`](@ref) function chooses `N_buffer` and `p_replay` from the volatility clustering of the data:

```julia
model = JumpHMM.build(JumpHMM.MyJumpHiddenMarkovModel, (growth_rates = g, number_of_states = 100, ν = 5.0));
tuned_model = JumpHMM.tune_replay(model, g; seed = 5660);
(tuned_model.N_buffer, tuned_model.p_replay)
```

An integer seed restarts the same random stream for every pair. With `seed = nothing`, the search continues the current stream. For each pair of settings on the default grid, we simulate 40 paths as long as the data and average the autocorrelation of the absolute growth rates over the paths. The score of the pair is

```math
\frac{1}{L} \sum_{\ell=1}^{L} \left| \bar{a}_{\ell} - a_{\ell} \right|
```

where ``a_{\ell}`` is the autocorrelation of the absolute growth rate at a lag of ``\ell`` days in the data, ``\bar{a}_{\ell}`` is the average over the simulated paths, and ``L`` is the number of lags (`acf_lags`, 126 by default). The tuned model gets the pair with the lowest score. The score does not use the excess kurtosis, the signed growth rates, or the losses, so check those on the simulated paths afterward. The search keeps the recall error `N_recall` of the model it is given.

## Replay and jump episodes
Replay and jump episodes do different work. Replay makes calm and rough periods last on ordinary days. A jump episode forces a run of tail days, which is useful for a stress scenario. A model can use both. Tune the replay settings first, because `tune_replay` turns the jump episodes off while it scores a pair. The [`tune`](@ref tune(::MyJumpHiddenMarkovModel, ::Array{Float64,1})) function keeps the replay settings of the model it is given.

## What replay does not change
Replay turns moves up or down at random, so it weakens the correlation between the signed growth rates of consecutive days. The [Reversal](reversal.md) page explains how to restore that correlation.

The decoding functions [`decode`](@ref), [`forward_filter`](@ref), and [`log_likelihood`](@ref) use the transition matrix and do not follow the buffer. The [`episode_log_scores`](@ref) function throws an `ArgumentError` for a model with `p_replay` above zero.
