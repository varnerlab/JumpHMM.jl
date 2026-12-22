# Decoding

```@meta
CurrentModule = JumpHMM
```

Three functions use a model to analyze a series of growth rates. Each function starts from the stationary distribution on day 1, moves with the transition matrix, and uses the Student-t emission density of each state. The jump settings `ϵ`, `λ`, `p_neg`, and `N_tail` and the replay settings `N_buffer`, `p_replay`, and `N_recall` are not used.

The emission density of state ``k`` at the growth rate ``g`` is

```math
f_k(g) = \frac{1}{\sigma_k}\, f_{\nu}\!\left(\frac{g - \mu_k}{\sigma_k}\right)
```

where ``\mu_k`` and ``\sigma_k`` are the location and the scale of state ``k``, and ``f_{\nu}`` is the density of a Student-t distribution with ``\nu`` degrees of freedom. Each function works with logarithms, so that the product of many small probabilities does not round to zero. Supply at least one growth rate. All three functions reject `NaN` observations with an `ArgumentError`.

## Most likely states
The [`decode`](@ref) function finds the most likely sequence of states for the growth rates, with the Viterbi algorithm. It returns an `Array{Int64,1}` with the state of each day, from `1` to `number_of_states`. If the observations admit no path, as with an infinite growth rate, `decode` throws an `ArgumentError`.

```julia
states = JumpHMM.decode(model, g);   # the most likely state on each day
```

## State probabilities
The [`forward_filter`](@ref) function computes the probability of each state on each day, given the growth rates up to that day, ``P(s_t = k \mid g_1, \dots, g_t)``, where ``s_t`` is the state on day ``t``. It returns a matrix with one row for each day and one column for each state, and each row adds to one.

```julia
probabilities = JumpHMM.forward_filter(model, g);   # days × states
```

An unreachable state has probability zero. If no state can explain a day, the filter assigns equal probabilities to all states for that day and continues from those probabilities.

## Log-likelihood
The [`log_likelihood`](@ref) function computes the log of the joint density of the observed growth rates with the forward algorithm. It returns `-Inf` if every state gives some day a likelihood of zero.

```julia
ll = JumpHMM.log_likelihood(model, g);
```
