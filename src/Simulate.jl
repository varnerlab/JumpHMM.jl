"""Validate all editable state-selection probabilities before drawing."""
function _check_jump_probabilities(ϵ, p_neg, p_replay)

    # Ordered comparisons exclude NaN as well as probabilities outside the interval.
    if !(0 <= ϵ <= 1)
        throw(ArgumentError("ϵ must lie in [0, 1]"))
    end

    # Either tail can be chosen with certainty.
    if !(0 <= p_neg <= 1)
        throw(ArgumentError("p_neg must lie in [0, 1]"))
    end

    # Replay must leave a positive probability of an ordinary transition.
    if !(0 <= p_replay < 1)
        throw(ArgumentError("p_replay must lie in [0, 1)"))
    end
end

"""Round a five-time-constant warm-up upward, allowing for floating-point roundoff."""
function _warmup_count(length_scale::Int, persistence::Float64)

    # Floating-point multiplication avoids integer overflow before the range check.
    count = 5.0 * length_scale / (1.0 - persistence)

    # Reject a discard count outside the signed integer range.
    if !isfinite(count) || count >= 2.0^63 || count < 0
        throw(ArgumentError("warm-up count is outside the Int64 range"))
    end

    # Remove only a few units of rounding error at an integer boundary.
    if abs(count - round(count)) <= 4 * eps(count)
        return round(Int, count)
    end
    return ceil(Int, count)
end

"""
    simulate(model::MyJumpHiddenMarkovModel, number_of_steps::Int64; number_of_paths::Int64 = 1000,
        start::Union{Int64,Nothing} = nothing, seed::Union{Int64,Nothing} = nothing, extra_warmup::Int64 = 0) -> NamedTuple

Simulate growth rates, hidden states and episode flags. Day 1 always emits an ordinary growth rate.
On later days outside an episode, the probability of drawing a Poisson duration with mean `λ` is `ϵ`.
A positive duration forces that many tail draws, subject to the remaining path length. Zero leaves the day ordinary.

An ordinary transition uses the transition matrix or, with probability `p_replay`, a state from the last
`N_buffer` days. Recall moves at most `N_recall` states from the stored state before an independent choice
between that state and its mirror. With replay enabled the simulator first discards ordinary warm-up days.
For persistent chains, compare draws across several values of `extra_warmup` to check sensitivity to initialization.

### Arguments
- `model::MyJumpHiddenMarkovModel`: The model to simulate from
- `number_of_steps::Int64`: The number of days in each path. Must be at least `1`

### Returns
- `NamedTuple`: Three matrices with one row for each day and one column for each path.
    - `growth_rates::Array{Float64,2}`: The simulated growth rates
    - `states::Array{Int64,2}`: The state on each day
    - `episodes::Array{Bool,2}`: A flag that is `true` if the day is part of a jump episode

### Optional Arguments
- `number_of_paths::Int64`: The number of paths to simulate, at least `1`. Default: `1000`
- `start::Union{Int64,Nothing}`: The state of day 1, from `1` to `number_of_states`. With `nothing`, a stationary draw initializes the path. Replay adds a warm-up and one more ordinary step before the first emission. An explicit state fixes day 1. Default: `nothing`
- `extra_warmup::Int64`: Additional ordinary days to discard with replay enabled. Default: `0`
- `seed::Union{Int64,Nothing}`: The seed of the global random number generator. If `nothing`, the generator is not reseeded. Default: `nothing`

### Example
```julia
model = JumpHMM.build(JumpHMM.MyJumpHiddenMarkovModel, (growth_rates = G, number_of_states = 100, ν = 5.0, ϵ = 1e-3, λ = 90.0));
paths = JumpHMM.simulate(model, 252; number_of_paths = 100, seed = 5660);
```
"""
function simulate(model::MyJumpHiddenMarkovModel, number_of_steps::Int64; number_of_paths::Int64 = 1000,
    start::Union{Int64,Nothing} = nothing, seed::Union{Int64,Nothing} = nothing, extra_warmup::Int64 = 0)::NamedTuple

    # check the number of days, the number of paths, and the start state -
    if (number_of_steps < 1)
        throw(ArgumentError("number_of_steps must be at least 1, got $(number_of_steps)"));
    end
    if (number_of_paths < 1)
        throw(ArgumentError("number_of_paths must be at least 1, got $(number_of_paths)"));
    end
    if (isnothing(start) == false)
        if (start < 1 || start > model.number_of_states)
            throw(ArgumentError("start must be a state from 1 to $(model.number_of_states), got $(start)"));
        end
    end

    # Validate mutable fields and count discarded days before seeding or allocating.
    _check_jump_probabilities(model.ϵ, model.p_neg, model.p_replay)

    # A user may edit the duration or tail width after fitting.
    if !isfinite(model.λ) || model.λ < 0 || !(1 <= model.N_tail <= model.number_of_states)
        throw(ArgumentError("λ must be finite and nonnegative and N_tail must be a valid width"))
    end

    # Check the buffer and the number of extra discarded days.
    if model.N_buffer < 1 || !(0 <= model.N_recall < model.number_of_states) || extra_warmup < 0
        throw(ArgumentError("invalid N_buffer, N_recall or extra_warmup"))
    end
    start_days = 0
    N_buffer = 1

    # Disabled replay needs only one dummy storage slot.
    if model.p_replay > 0
        N_buffer = model.N_buffer
        start_days = _warmup_count(N_buffer, model.p_replay)

        # Guard the combined discard count against integer overflow.
        if extra_warmup > typemax(Int) - start_days
            throw(ArgumentError("extra_warmup gives too many discarded days"))
        end
        start_days += extra_warmup
    end

    # seed the global random number generator, if we were given a seed -
    if (isnothing(seed) == false)
        Random.seed!(seed);
    end

    # initialize -
    number_of_states = model.number_of_states;
    ϵ = model.ϵ;
    p_neg = model.p_neg;
    N_tail = model.N_tail;
    jump_length = Poisson(model.λ);
    growth_rates = Array{Float64,2}(undef, number_of_steps, number_of_paths);
    states = Array{Int64,2}(undef, number_of_steps, number_of_paths);
    episodes = Array{Bool,2}(undef, number_of_steps, number_of_paths);

    # row_samplers[s] draws the next state from row s of the transition matrix, and start_sampler draws a start state -
    row_samplers = [Categorical(model.transition[s, :]) for s ∈ 1:number_of_states];
    start_sampler = Categorical(model.stationary);

    # the states a jump episode can reach: the lowest N_tail states and the highest N_tail states -
    bottom_states = collect(1:min(N_tail, number_of_states));
    top_states = collect(max(1, number_of_states - N_tail + 1):number_of_states);

    # The ordinary warm-up excludes episodes. With one slot its exact law is available.
    p_replay = model.p_replay
    N_recall = model.N_recall
    shift = _replay_shift(model)
    buffer = ones(Int64, N_buffer)

    # For one slot the effective Markov chain supplies the initial law.
    if p_replay > 0 && N_buffer == 1
        ordinary = deepcopy(model)
        ordinary.ϵ = 0.0
        start_sampler = Categorical(replay_distribution(ordinary))
    end

    # main simulation loop -
    for p ∈ 1:number_of_paths

        # Every new path starts with a fresh buffer and its first write at slot one.
        oldest = 1

        # day 1: use the given start state, or draw one from the stationary distribution, then emit -
        s = 0;
        if (isnothing(start) == true)
            s = rand(start_sampler);
        else
            s = start;
        end
        if (p_replay > 0.0)

            # fill the buffer with draws from the stationary distribution, then run the ordinary days before day 1 -
            for i ∈ 1:N_buffer
                buffer[i] = rand(start_sampler);
            end
            # With one slot the stored state and the previous state are the same.
            if N_buffer == 1
                buffer[1] = s
            end
            z = s;
            for _ ∈ 1:start_days
                z = _ordinary_state(z, row_samplers, buffer, p_replay, N_recall);
                oldest = _store_state!(buffer, oldest, z);
            end

            # day 1 follows those days, unless we were given a start state -
            if (isnothing(start) == true)
                s = _ordinary_state(z, row_samplers, buffer, p_replay, N_recall);
            end
        end
        oldest = _store_state!(buffer, oldest, s);
        states[1, p] = s;
        growth_rates[1, p] = sample_emission(model, s) - shift;
        episodes[1, p] = false;

        # days 2, 3, ... until the path is full -
        t = 2;
        while (t <= number_of_steps)

            # does a jump episode start today? A model with ϵ = 0 never checks, so it draws no random number here -
            episode_starts = false;
            if (ϵ > 0.0)
                if (rand() < ϵ)
                    episode_starts = true;
                end
            end

            if (episode_starts == true)

                # draw how many days the episode lasts -
                K = rand(jump_length);
                if (K == 0)

                    # the episode has zero days, so today is an ordinary day: move using the transition matrix or the buffer -
                    s = _ordinary_state(s, row_samplers, buffer, p_replay, N_recall);
                    oldest = _store_state!(buffer, oldest, s);
                    states[t, p] = s;
                    growth_rates[t, p] = sample_emission(model, s) - shift;
                    episodes[t, p] = false;
                    t += 1;
                else

                    # each day of the episode jumps into the bottom tail (a crash) or the top tail (a rally) -
                    for _ ∈ 1:K

                        # stop if the path is full, even if the episode is not over -
                        if (t > number_of_steps)
                            break;
                        end

                        if (rand() < p_neg)
                            s = rand(bottom_states);
                        else
                            s = rand(top_states);
                        end
                        oldest = _store_state!(buffer, oldest, s);
                        states[t, p] = s;
                        growth_rates[t, p] = sample_emission(model, s) - shift;
                        episodes[t, p] = true;
                        t += 1;
                    end
                end
            else

                # ordinary day: move using the transition matrix or the buffer -
                s = _ordinary_state(s, row_samplers, buffer, p_replay, N_recall);
                oldest = _store_state!(buffer, oldest, s);
                states[t, p] = s;
                growth_rates[t, p] = sample_emission(model, s) - shift;
                episodes[t, p] = false;
                t += 1;
            end
        end
    end

    # return -
    return (growth_rates = growth_rates, states = states, episodes = episodes);
end
