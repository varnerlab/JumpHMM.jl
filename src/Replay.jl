"""
    replay_distribution(model::MyJumpHiddenMarkovModel) -> Array{Float64,1}

Compute the long-run state shares conditional on an ordinary day. A forced tail
day can be the previous day or an older day in the buffer. The calculation
averages over the lengths of those episodes. With jumps disabled the shares
solve the balance equation of the ordinary transition and replay mixture.
With both mechanisms disabled they equal the stationary distribution of the chain.

### Arguments
- `model::MyJumpHiddenMarkovModel`: The model

### Returns
- `Array{Float64,1}`: The long-run fraction of ordinary days in each state. The fractions add to one

### Example
```julia
model = JumpHMM.build(JumpHMM.MyJumpHiddenMarkovModel, (growth_rates = G, number_of_states = 100, ν = 5.0, N_buffer = 10, p_replay = 0.8));
share = JumpHMM.replay_distribution(model);
```
"""
function replay_distribution(model::MyJumpHiddenMarkovModel)::Array{Float64,1}

    # Use the ordinary state law for the comparison without replay.
    return _ordinary_shares(model, model.p_replay)
end

"""Find the state distribution conditional on an ordinary day at a given replay probability."""
function _ordinary_shares(model, p_replay)

    # Without episodes or replay the ordinary transition matrix is sufficient.
    number_of_states = model.number_of_states
    N_recall = model.N_recall

    # Reuse the fitted chain when neither mechanism changes the state.
    if p_replay == 0 && (model.ϵ == 0 || model.λ == 0)
        return copy(model.stationary)
    end

    # Separate the transition and replay kernels so they can use different histories.
    T = (1.0 - p_replay) .* model.transition
    R = zeros(number_of_states, number_of_states)

    # a replayed day takes each state within N_recall of the stored state, or its mirror state, with equal probability -
    p_state = p_replay / (2 * (2 * N_recall + 1));
    for k ∈ 1:number_of_states
        for step ∈ -N_recall:N_recall
            j = _recalled_state(k, step, number_of_states);
            R[k, j] += p_state;
            R[k, number_of_states + 1 - j] += p_state; # mirror the recalled state
        end
    end

    # At an eligible date the preceding block was one ordinary day or a positive episode.
    if model.ϵ == 0 || model.λ == 0
        return stationary_distribution(T + R)
    end
    duration = Poisson(model.λ)
    ordinary = (1 - model.ϵ) + model.ϵ * exp(-model.λ)
    tail = zeros(number_of_states)
    width = min(model.N_tail, number_of_states)
    tail[1:width] .+= model.p_neg / width
    tail[end-width+1:end] .+= (1 - model.p_neg) / width # the two tails can overlap

    # Count ordinary predecessors by looking back over independent blocks.
    in_buffer = 1.0

    # Only an active buffer needs the probabilities at older lags.
    if p_replay > 0
        lags = zeros(model.N_buffer)
        lags[1] = ordinary
        lengths = model.ϵ .* pdf.(duration, 1:model.N_buffer)

        # An episode shorter than the lag leaves an earlier eligible date to inspect.
        for j in 2:model.N_buffer
            lags[j] = ordinary * lags[j-1]

            # Skip a complete forced block and resume at its preceding eligible date.
            for k in 1:(j-1)
                lags[j] += lengths[k] * lags[j-k] # skip the k forced days
            end
        end
        in_buffer = mean(lags)
    end

    # A forced predecessor has the tail law regardless of the last ordinary state.
    kernel = ordinary .* T .+ in_buffer .* R
    kernel .+= tail' * ((1 - ordinary) .* T .+ (1 - in_buffer) .* R)
    return stationary_distribution(kernel)
end

"""
    _replay_shift(model::MyJumpHiddenMarkovModel) -> Float64

Subtract the change in ordinary-day location at the same jump settings. This
preserves the stationary ordinary-day mean for Student-t emissions with ν > 1.
For ν ≤ 1 the shift compares locations only because the mean does not exist.

### Arguments
- `model::MyJumpHiddenMarkovModel`: The model

### Returns
- `Float64`: The difference in ordinary-day locations with and without the buffer. The value is `0.0` if `p_replay` is `0.0`

### Example
```julia
shift = JumpHMM._replay_shift(model);
```
"""
function _replay_shift(model::MyJumpHiddenMarkovModel)::Float64

    # a model without replay has nothing to correct -
    if (model.p_replay == 0.0)
        return 0.0;
    end

    # return -
    return dot(replay_distribution(model), model.emission_μ) - dot(_ordinary_shares(model, 0.0), model.emission_μ);
end

"""
    _recalled_state(s::Int64, step::Int64, number_of_states::Int64) -> Int64

Move a stored state by `step` states. A step past the lowest or the highest state turns back, so that the result is always a state of
the model.

### Arguments
- `s::Int64`: The stored state
- `step::Int64`: The number of states to move, positive or negative. Its size must be below `number_of_states`
- `number_of_states::Int64`: The number of states of the model

### Returns
- `Int64`: The recalled state, from `1` to `number_of_states`

### Example
```julia
s = JumpHMM._recalled_state(2, -4, 100); # 3. The step passes state 1 and turns back
```
"""
function _recalled_state(s::Int64, step::Int64, number_of_states::Int64)::Int64

    # move -
    j = s + step;

    # turn back at the two ends -
    if (j < 1)
        j = 1 - j;
    end
    if (j > number_of_states)
        j = 2 * number_of_states + 1 - j;
    end

    # return -
    return j;
end

"""
    _replay_state(buffer::Array{Int64,1}, number_of_states::Int64, N_recall::Int64) -> Int64

Draw the state of a replayed day. We pick a random day of the buffer, move its state by a random step of at most `N_recall` states, and
then use the result or its mirror state with equal probability. The mirror of state `k` is `number_of_states + 1 - k`, so a large loss can
come back as a large loss or a large gain. With `N_recall = 0` we draw no random step.

### Arguments
- `buffer::Array{Int64,1}`: The states of the most recent days
- `number_of_states::Int64`: The number of states of the model
- `N_recall::Int64`: The recall error, in states

### Returns
- `Int64`: The state of the replayed day

### Example
```julia
s = JumpHMM._replay_state([3, 50, 98], 100, 0); # perfect recall: 3, 50, 98, or one of the mirror states 98, 51, 3
```
"""
function _replay_state(buffer::Array{Int64,1}, number_of_states::Int64, N_recall::Int64)::Int64

    # pick a random day of the buffer -
    s = buffer[rand(1:length(buffer))];

    # imperfect recall: land on a random state close to the stored state -
    if (N_recall > 0)
        s = _recalled_state(s, rand(-N_recall:N_recall), number_of_states);
    end

    # turn the day up or down at random -
    if (rand() < 0.5)
        s = number_of_states + 1 - s;
    end

    # return -
    return s;
end

"""
    _store_state!(buffer::Array{Int64,1}, oldest::Int64, s::Int64) -> Int64

Store the state of today in the buffer, in place of the oldest day.

### Arguments
- `buffer::Array{Int64,1}`: The states of the most recent days. We change it
- `oldest::Int64`: The position of the oldest day in the buffer
- `s::Int64`: The state of today

### Returns
- `Int64`: The position of the day that is now the oldest

### Example
```julia
buffer = [1, 2, 3];
oldest = JumpHMM._store_state!(buffer, 1, 7); # buffer is [7, 2, 3], and oldest is 2
```
"""
function _store_state!(buffer::Array{Int64,1}, oldest::Int64, s::Int64)::Int64

    # overwrite the oldest day -
    buffer[oldest] = s;

    # the next position holds the day that is now the oldest. After the last position we start over at the first -
    oldest += 1;
    if (oldest > length(buffer))
        oldest = 1;
    end

    # return -
    return oldest;
end

"""
    _ordinary_state(s::Int64, row_samplers::Array{<:Categorical,1}, buffer::Array{Int64,1},
        p_replay::Float64, N_recall::Int64) -> Int64

Draw the state of an ordinary day. With probability `p_replay` the day replays a day of the buffer. Otherwise the state comes
from the row of the transition matrix for state `s`. With `p_replay = 0.0` we draw no extra random number.

### Arguments
- `s::Int64`: The state of the day before
- `row_samplers::Array{<:Categorical,1}`: One sampler for each row of the transition matrix
- `buffer::Array{Int64,1}`: The states of the most recent days
- `p_replay::Float64`: The probability that an ordinary day replays a day of the buffer
- `N_recall::Int64`: The recall error, in states

### Returns
- `Int64`: The state of the ordinary day

### Example
```julia
using Distributions: Categorical
row_samplers = [Categorical(model.transition[s, :]) for s ∈ 1:model.number_of_states];
s = JumpHMM._ordinary_state(1, row_samplers, [3, 50, 98], 0.8, 8);
```
"""
function _ordinary_state(s::Int64, row_samplers::Array{<:Categorical,1}, buffer::Array{Int64,1},
    p_replay::Float64, N_recall::Int64)::Int64

    # replay a day of the buffer. A model without replay never checks, so it draws no random number here -
    if (p_replay > 0.0)
        if (rand() < p_replay)
            return _replay_state(buffer, length(row_samplers), N_recall);
        end
    end

    # return -
    return rand(row_samplers[s]);
end

"""
    tune_replay(model::MyJumpHiddenMarkovModel, growth_rates::Array{Float64,1}; N_range = [5, 10, 21, 42, 63, 126],
        p_range = [0.0, 0.2, 0.4, 0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95], number_of_paths::Int64 = 40, acf_lags::Int64 = 126,
        seed::Union{Int64,Nothing} = nothing) -> MyJumpHiddenMarkovModel

Search a grid of replay settings (`N_buffer`, `p_replay`) for the pair whose simulated paths best match the volatility clustering of the
data. For each pair, we simulate paths as long as the data, and average the autocorrelation of the absolute growth rates over the paths.
The score is the mean absolute difference between that average and the autocorrelation in the data. Jump episodes are off while we score,
so the buffer alone has to match the clustering. The score does not use the kurtosis or the losses of the paths.

### Arguments
- `model::MyJumpHiddenMarkovModel`: The model to tune. We copy it, and we do not change it
- `growth_rates::Array{Float64,1}`: The growth rates of the data

### Returns
- `MyJumpHiddenMarkovModel`: A copy of `model` with the best `N_buffer` and `p_replay`. The recall error and the jump settings are the ones of `model`

### Optional Arguments
- `N_range`: The candidate buffer lengths, in trading days. Each value is at least `1`. Default: `[5, 10, 21, 42, 63, 126]`
- `p_range`: The candidate replay probabilities. Each value is at least `0` and below `1`. Default: `[0.0, 0.2, 0.4, 0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95]`
- `number_of_paths::Int64`: The number of paths to simulate for each pair, at least `1`. Default: `40`
- `acf_lags::Int64`: The number of lags of the autocorrelation. We shorten it if the data is too short. Default: `126`
- `seed::Union{Int64,Nothing}`: Each pair restarts from this seed. With `nothing`, successive pairs continue the same stream. Default: `nothing`

### Example
```julia
model = JumpHMM.build(JumpHMM.MyJumpHiddenMarkovModel, (growth_rates = G, number_of_states = 100, ν = 5.0));
tuned = JumpHMM.tune_replay(model, G; seed = 5660);
```
"""
function tune_replay(model::MyJumpHiddenMarkovModel, growth_rates::Array{Float64,1}; N_range = [5, 10, 21, 42, 63, 126],
    p_range = [0.0, 0.2, 0.4, 0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95], number_of_paths::Int64 = 40, acf_lags::Int64 = 126,
    seed::Union{Int64,Nothing} = nothing)::MyJumpHiddenMarkovModel

    # The autocorrelation target needs finite, varying magnitudes and positive lags.
    if acf_lags < 1 || !all(isfinite, growth_rates) || allequal(abs.(growth_rates))
        throw(ArgumentError("acf_lags must be positive and growth_rates must have finite, varying magnitudes"))
    end

    # check the settings before any simulation. Each comparison is false for NaN, so a NaN value is rejected -
    if (number_of_paths < 1)
        throw(ArgumentError("number_of_paths must be at least 1, got $(number_of_paths)"));
    end
    if (length(growth_rates) < 3)
        throw(ArgumentError("growth_rates must hold at least three values, got $(length(growth_rates))"));
    end
    if (isempty(N_range) == true || isempty(p_range) == true)
        throw(ArgumentError("N_range and p_range must each hold at least one value"));
    end
    for N_candidate ∈ N_range
        # Reject a fractional or unrepresentable buffer before the first draw.
        if !(N_candidate isa Real && 1 <= N_candidate <= typemax(Int64) && isinteger(N_candidate))
            throw(ArgumentError("every value of N_range must be at least 1, got $(N_candidate)"));
        end
    end
    for p_candidate ∈ p_range
        # Check the probability after conversion to the model's storage type.
        if !(p_candidate isa Real && 0 <= Float64(p_candidate) < 1)
            throw(ArgumentError("every value of p_range must be at least 0 and below 1, got $(p_candidate)"));
        end
    end

    # Check the longest warm-up before any candidate can consume a draw.
    if maximum(p_range) > 0
        _warmup_count(Int64(maximum(N_range)), Float64(maximum(p_range)))
    end

    # the volatility clustering of the data: the autocorrelation of the absolute growth rates -
    number_of_steps = length(growth_rates);
    lags = collect(1:min(acf_lags, number_of_steps - 1));
    acf_observed = autocor(abs.(growth_rates), lags);

    # Fail before simulation if the observed curve cannot be evaluated.
    if !all(isfinite, acf_observed)
        throw(ArgumentError("growth_rates give a nonfinite autocorrelation"))
    end

    # initialize -
    best_score = Inf;
    best_N = first(N_range);
    best_p = first(p_range);
    scored_without_replay = false;

    # main loop - try every pair. The buffer length has no effect when p_replay is zero, so we score that case once -
    for N_candidate ∈ N_range
        for p_candidate ∈ p_range
            if (p_candidate == 0.0 && scored_without_replay == true)
                continue;
            end
            if (p_candidate == 0.0)
                scored_without_replay = true;
            end

            # a copy of the model with this pair and without jump episodes -
            candidate = deepcopy(model);
            candidate.N_buffer = Int64(N_candidate)

            # Give the single disabled case a grid-order-independent label.
            if p_candidate == 0 && !isnothing(seed)
                candidate.N_buffer = Int64(minimum(N_range))
            end
            candidate.p_replay = Float64(p_candidate);
            candidate.ϵ = 0.0;

            # average the autocorrelation of the absolute growth rates over the paths -
            paths = simulate(candidate, number_of_steps; number_of_paths = number_of_paths, seed = seed);
            acf_simulated = zeros(length(lags));
            for p ∈ 1:number_of_paths
                acf_simulated .+= autocor(abs.(paths.growth_rates[:, p]), lags) ./ number_of_paths;
            end

            # keep this pair if its score is the lowest so far -
            score = mean(abs.(acf_simulated .- acf_observed));
            pair = (candidate.N_buffer, candidate.p_replay)

            # Every simulated curve must define a score.
            if !isfinite(score)
                throw(ArgumentError("nonfinite simulated autocorrelation for replay settings $pair"))
            end

            # Break exact seeded ties by buffer length and then probability.
            if score < best_score || (score == best_score && !isnothing(seed) && pair < (best_N, best_p))
                best_score = score;
                best_N = candidate.N_buffer;
                best_p = Float64(p_candidate);
            end
        end
    end

    # A search must have actually evaluated a finite score.
    if !isfinite(best_score)
        throw(ArgumentError("no replay candidate has a finite score"))
    end

    # return a copy of the model with the best pair -
    tuned = deepcopy(model);
    tuned.N_buffer = best_N;
    tuned.p_replay = best_p;
    return tuned;
end
