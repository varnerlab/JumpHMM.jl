"""
    _emission_logpdf(law, model, state, value)

Evaluate a Student-t emission. Use the usual density for ordinary observations.
In the tails, form the logarithm of the squared deviation before squaring can
overflow. For large degrees of freedom the beta function avoids subtracting
two nearly equal log-gamma values.
"""
function _emission_logpdf(law, model::MyJumpHiddenMarkovModel, state::Int64, value::Float64)::Float64

    # Infinite observations have zero density under every emission -
    if isinf(value)
        return -Inf
    end

    # Preserve the usual calculation when the normalizer and tail are well resolved -
    ν = model.ν

    # Use the distribution method for ordinary degrees of freedom.
    if 1e-12 <= ν <= 1e5
        result = logpdf(law, value)

        # An overflowing standardized square needs the logarithmic calculation below -
        if isfinite(result)
            return result
        end
    end

    # Recover log distance when subtracting opposite-signed finite values overflows -
    location = model.emission_μ[state]
    distance = abs(value - location)
    log_distance = log(distance)

    # Halve both operands before subtraction and restore the factor of two in log space.
    if isinf(distance)
        log_distance = log(abs(value / 2 - location / 2)) + log(2.0)
    end

    # log(1 + z²/ν) stays finite even when z² is too large to represent -
    log_scale = log(model.emission_σ[state])
    ratio = 2 * (log_distance - log_scale) - log(ν)
    tail = max(ratio, 0.0) + log1p(exp(-abs(ratio)))

    # At tiny ν, B(ν/2, 1/2) approaches 2/ν, and ν/2 itself can underflow -
    if ν < eps(Float64)
        normalizer = log(ν) / 2 - log(2.0)
    else
        normalizer = -log(ν) / 2 - logbeta(ν / 2, 0.5)
    end
    return normalizer - log_scale - ((ν + 1) / 2) * tail
end

"""
    _log_incoming(log_mass, log_transition, destination)

Sum the incoming probabilities in log space. A destination with no incoming
mass has log probability `-Inf` and contributes zero to the day’s total.
"""
function _log_incoming(log_mass::Array{Float64,1}, log_transition::Array{Float64,2}, destination::Int64)::Float64

    # Find the largest log mass reaching this destination -
    largest = -Inf

    # Inspect every possible predecessor.
    for j in eachindex(log_mass)
        largest = max(largest, log_mass[j] + log_transition[j, destination])
    end

    # An unreachable state needs no rescaling -
    if largest == -Inf
        return -Inf
    end

    # Shift the largest summand to one before adding the contributions -
    total = 0.0

    # Accumulate the rescaled incoming probabilities.
    for j in eachindex(log_mass)
        total += exp(log_mass[j] + log_transition[j, destination] - largest)
    end
    return largest + log(total)
end

"""
    decode(model::MyJumpHiddenMarkovModel, growth_rates::Array{Float64,1}) -> Array{Int64,1}

Find the most likely sequence of states for a sequence of growth rates (the Viterbi algorithm). The calculation is done with logarithms.
Each state emits a growth rate from a location-scale Student-t distribution, built from the emission location, the emission scale, and the model's `ν`.
Decoding uses the ordinary chain. If no path can produce the observations, `decode` raises an `ArgumentError`.

### Arguments
- `model::MyJumpHiddenMarkovModel`: The model that describes the growth rates
- `growth_rates::Array{Float64,1}`: The growth rates, one for each day. Supply at least one value. A `NaN` raises an `ArgumentError`

### Returns
- `Array{Int64,1}`: The most likely state on each day, a number from `1` to `number_of_states`

### Example
```julia
model = JumpHMM.build(JumpHMM.MyJumpHiddenMarkovModel, (growth_rates = G, number_of_states = 100, ν = 5.0, ϵ = 1e-3, λ = 90.0));
states = JumpHMM.decode(model, G);
```
"""
function decode(model::MyJumpHiddenMarkovModel, growth_rates::Array{Float64,1})::Array{Int64,1}

    # check the growth rates -
    if (isempty(growth_rates) == true)
        throw(ArgumentError("growth_rates must not be empty"));
    end

    # A NaN has no likelihood and cannot support a state comparison -
    if any(isnan, growth_rates)
        throw(ArgumentError("growth_rates must not contain NaN"))
    end

    # initialize -
    number_of_states = model.number_of_states;
    number_of_steps = length(growth_rates);
    ν = model.ν;
    log_transition = log.(model.transition);
    emissions = [model.emission_μ[k] + model.emission_σ[k] * TDist(ν) for k ∈ 1:number_of_states];
    delta = Array{Float64,2}(undef, number_of_steps, number_of_states);
    psi = Array{Int64,2}(undef, number_of_steps, number_of_states);

    # day 1: the log of the stationary probability plus the log of the emission density -
    for k ∈ 1:number_of_states
        log_start = -Inf;
        if (model.stationary[k] > 0.0)
            log_start = log(model.stationary[k]);
        end
        delta[1, k] = log_start + _emission_logpdf(emissions[k], model, k, growth_rates[1]);
        psi[1, k] = 0;
    end

    # every later day: for each state, keep the best previous state -
    for t ∈ 2:number_of_steps
        for k ∈ 1:number_of_states
            best_value = -Inf;
            best_state = 1;
            for j ∈ 1:number_of_states
                value = delta[t-1, j] + log_transition[j, k];
                if (value > best_value)
                    best_value = value;
                    best_state = j;
                end
            end
            delta[t, k] = best_value + _emission_logpdf(emissions[k], model, k, growth_rates[t]);
            psi[t, k] = best_state;
        end
    end

    # Once every path is impossible, all later path scores stay at minus infinity -
    if !any(isfinite, view(delta, number_of_steps, :))
        throw(ArgumentError("growth_rates admit no feasible state path"))
    end

    # backtrack from the best state on the last day -
    states = Array{Int64,1}(undef, number_of_steps);
    states[number_of_steps] = argmax(delta[number_of_steps, :]);
    for t ∈ (number_of_steps-1):-1:1
        states[t] = psi[t+1, states[t+1]];
    end

    # return -
    return states;
end

"""
    forward_filter(model::MyJumpHiddenMarkovModel, growth_rates::Array{Float64,1}) -> Array{Float64,2}

Compute the probability of each state on each day, given the growth rates up to that day (the forward algorithm). The calculation is done with logarithms.
Each state emits a growth rate from a location-scale Student-t distribution, built from the emission location, the emission scale, and the model's `ν`.
Filtering uses the ordinary chain. If every state has zero likelihood on a day, that day gets the same probability for every state.

### Arguments
- `model::MyJumpHiddenMarkovModel`: The model that describes the growth rates
- `growth_rates::Array{Float64,1}`: The growth rates, one for each day. Supply at least one value. A `NaN` raises an `ArgumentError`

### Returns
- `Array{Float64,2}`: The state probabilities, one row for each day and one column for each state. Each row sums to `1`

### Example
```julia
model = JumpHMM.build(JumpHMM.MyJumpHiddenMarkovModel, (growth_rates = G, number_of_states = 100, ν = 5.0, ϵ = 1e-3, λ = 90.0));
filtered = JumpHMM.forward_filter(model, G);
```
"""
function forward_filter(model::MyJumpHiddenMarkovModel, growth_rates::Array{Float64,1})::Array{Float64,2}

    # check the growth rates -
    if (isempty(growth_rates) == true)
        throw(ArgumentError("growth_rates must not be empty"));
    end

    # A NaN has no likelihood and cannot support a state comparison -
    if any(isnan, growth_rates)
        throw(ArgumentError("growth_rates must not contain NaN"))
    end

    # initialize -
    number_of_states = model.number_of_states;
    number_of_steps = length(growth_rates);
    ν = model.ν;
    emissions = [model.emission_μ[k] + model.emission_σ[k] * TDist(ν) for k ∈ 1:number_of_states];
    log_transition = log.(model.transition);
    alpha = Array{Float64,2}(undef, number_of_steps, number_of_states);
    log_alpha = Array{Float64,1}(undef, number_of_states);
    log_alpha_new = Array{Float64,1}(undef, number_of_states);

    # day 1: the log of the stationary probability plus the log of the emission density -
    for k ∈ 1:number_of_states
        log_start = -Inf;
        if (model.stationary[k] > 0.0)
            log_start = log(model.stationary[k]);
        end
        log_alpha[k] = log_start + _emission_logpdf(emissions[k], model, k, growth_rates[1]);
    end

    # turn the log values into probabilities: subtract the largest value, exponentiate, and divide by the sum -
    largest_log_value = maximum(log_alpha);
    if (isfinite(largest_log_value) == true)
        alpha[1, :] .= exp.(log_alpha .- largest_log_value) ./ sum(exp.(log_alpha .- largest_log_value));
    else

        # every state has zero likelihood, so give every state the same probability -
        alpha[1, :] .= 1.0 / number_of_states;
        log_alpha .= -log(number_of_states);
    end

    # every later day -
    for t ∈ 2:number_of_steps
        for k ∈ 1:number_of_states

            # Add the observation only to the mass that can reach state k -
            incoming = _log_incoming(log_alpha, log_transition, k)
            log_alpha_new[k] = incoming + _emission_logpdf(emissions[k], model, k, growth_rates[t])
        end

        # keep the log values for the next day, and store the probabilities for this day -
        largest_log_value = maximum(log_alpha_new);
        if (isfinite(largest_log_value) == true)
            log_alpha .= log_alpha_new;
            alpha[t, :] .= exp.(log_alpha_new .- largest_log_value) ./ sum(exp.(log_alpha_new .- largest_log_value));
        else

            # every state has zero likelihood, so give every state the same probability -
            alpha[t, :] .= 1.0 / number_of_states;
            log_alpha .= -log(number_of_states);
        end
    end

    # return -
    return alpha;
end

"""
    log_likelihood(model::MyJumpHiddenMarkovModel, growth_rates::Array{Float64,1}) -> Float64

Compute the log-likelihood of a sequence of growth rates under the model (the forward algorithm). The calculation is done with logarithms.
Each state emits a growth rate from a location-scale Student-t distribution, built from the emission location, the emission scale, and the model's `ν`.
The calculation uses the ordinary chain. If every state has zero likelihood on a day, the log-likelihood is `-Inf`.

### Arguments
- `model::MyJumpHiddenMarkovModel`: The model that describes the growth rates
- `growth_rates::Array{Float64,1}`: The growth rates, one for each day. Supply at least one value. A `NaN` raises an `ArgumentError`

### Returns
- `Float64`: The log-likelihood of the growth rates

### Example
```julia
model = JumpHMM.build(JumpHMM.MyJumpHiddenMarkovModel, (growth_rates = G, number_of_states = 100, ν = 5.0, ϵ = 1e-3, λ = 90.0));
ll = JumpHMM.log_likelihood(model, G);
```
"""
function log_likelihood(model::MyJumpHiddenMarkovModel, growth_rates::Array{Float64,1})::Float64

    # check the growth rates -
    if (isempty(growth_rates) == true)
        throw(ArgumentError("growth_rates must not be empty"));
    end

    # A NaN has no likelihood and cannot support a state comparison -
    if any(isnan, growth_rates)
        throw(ArgumentError("growth_rates must not contain NaN"))
    end

    # initialize -
    number_of_states = model.number_of_states;
    number_of_steps = length(growth_rates);
    ν = model.ν;
    emissions = [model.emission_μ[k] + model.emission_σ[k] * TDist(ν) for k ∈ 1:number_of_states];
    log_transition = log.(model.transition);
    log_alpha = Array{Float64,1}(undef, number_of_states);
    log_alpha_new = Array{Float64,1}(undef, number_of_states);
    total_log_likelihood = 0.0;

    # day 1: the log of the stationary probability plus the log of the emission density -
    for k ∈ 1:number_of_states
        log_start = -Inf;
        if (model.stationary[k] > 0.0)
            log_start = log(model.stationary[k]);
        end
        log_alpha[k] = log_start + _emission_logpdf(emissions[k], model, k, growth_rates[1]);
    end

    # add the log of the day's total to the log-likelihood, and divide it out of the state values -
    largest_log_value = maximum(log_alpha);
    if (isfinite(largest_log_value) == true)
        log_Z = largest_log_value + log(sum(exp.(log_alpha .- largest_log_value)));
        total_log_likelihood += log_Z;
        log_alpha .-= log_Z;
    else

        # every state has zero likelihood, so the growth rates are impossible under the model -
        return -Inf;
    end

    # every later day -
    for t ∈ 2:number_of_steps
        for k ∈ 1:number_of_states

            # Add the observation only to the mass that can reach state k -
            incoming = _log_incoming(log_alpha, log_transition, k)
            log_alpha_new[k] = incoming + _emission_logpdf(emissions[k], model, k, growth_rates[t])
        end

        # add the log of the day's total to the log-likelihood, and divide it out of the state values -
        largest_log_value = maximum(log_alpha_new);
        if (isfinite(largest_log_value) == true)
            log_Z = largest_log_value + log(sum(exp.(log_alpha_new .- largest_log_value)));
            total_log_likelihood += log_Z;
            log_alpha .= log_alpha_new .- log_Z;
        else

            # every state has zero likelihood, so the growth rates are impossible under the model -
            return -Inf;
        end
    end

    # return -
    return total_log_likelihood;
end
