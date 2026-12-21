"""
    simulate(model::MyJumpHiddenMarkovModel, number_of_steps::Int64; number_of_paths::Int64 = 1000,
        start::Union{Int64,Nothing} = nothing, seed::Union{Int64,Nothing} = nothing) -> NamedTuple

Simulate synthetic growth rate paths from a jump hidden Markov model. Day 1 of each path starts in a state and emits a growth rate.
Every later day is an ordinary day or a day of a jump episode. On an ordinary day, the model draws the next state from the transition matrix. On a day of a jump
episode, the model draws one of the tail states. If the model has a replay buffer (`p_replay` above zero), an ordinary day instead replays a random day of the last
`N_buffer` days with probability `p_replay`: it lands within `N_recall` states of the stored state and is turned up or down at random. The model then simulates and drops some days before day 1 to fill the buffer. A jump episode starts with probability `ϵ` on a given day and lasts a Poisson(`λ`) number of days.
An episode length of zero makes the day an ordinary day. An episode that would run past the last day stops at the last day.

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
- `start::Union{Int64,Nothing}`: The state of day 1, from `1` to `number_of_states`. If `nothing`, the start state is drawn from the stationary distribution. Default: `nothing`
- `seed::Union{Int64,Nothing}`: The seed of the global random number generator. If `nothing`, the generator is not reseeded. Default: `nothing`

### Example
```julia
model = JumpHMM.build(JumpHMM.MyJumpHiddenMarkovModel, (growth_rates = G, number_of_states = 100, ν = 5.0, ϵ = 1e-3, λ = 90.0));
paths = JumpHMM.simulate(model, 252; number_of_paths = 100, seed = 5660);
```
"""
function simulate(model::MyJumpHiddenMarkovModel, number_of_steps::Int64; number_of_paths::Int64 = 1000,
    start::Union{Int64,Nothing} = nothing, seed::Union{Int64,Nothing} = nothing)::NamedTuple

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

    # the replay buffer holds the states of the last N_buffer days. Before day 1 we simulate ordinary days until the buffer has settled -
    N_buffer = model.N_buffer;
    p_replay = model.p_replay;
    N_recall = model.N_recall;
    shift = _replay_shift(model);
    buffer = ones(Int64, N_buffer);
    oldest = 1;
    start_days = 0;
    if (p_replay > 0.0)
        start_days = ceil(Int64, 5 * N_buffer / (1.0 - p_replay));
    end

    # main simulation loop -
    for p ∈ 1:number_of_paths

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
