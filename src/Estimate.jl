# --- Estimation steps for a single-asset model ------------------------------------------------------------------------- #

"""
    laplace_boundaries(growth_rates::Array{Float64,1}, number_of_states::Int64) -> NamedTuple

Fit a Laplace distribution to the growth rates, and use its quantiles to cut the growth rates into
`number_of_states` states that are equally likely under the fitted distribution.

### Arguments
- `growth_rates::Array{Float64,1}`: The growth rates. Every value must be finite, and the values must not all be equal
- `number_of_states::Int64`: The number of states. It must be at least `1`

### Returns
- `NamedTuple`: The location `μ`, the scale `b`, and the `number_of_states + 1` state `boundaries`. The first boundary is `-Inf` and the last boundary is `Inf`

### Example
```julia
growth_rates = JumpHMM.excess_growth_rates(prices);
partition = JumpHMM.laplace_boundaries(growth_rates, 100);
```
"""
function laplace_boundaries(growth_rates::Array{Float64,1}, number_of_states::Int64)::NamedTuple

    # check: every growth rate is finite, otherwise the Laplace fit is not defined -
    number_of_growth_rates = length(growth_rates);
    for i ∈ 1:number_of_growth_rates
        if isfinite(growth_rates[i]) == false
            throw(ArgumentError("every value in growth_rates must be finite, got $(growth_rates[i]) at position $(i)"));
        end
    end

    # check: the growth rates must vary, otherwise there is no Laplace scale to fit -
    all_equal = true;
    for i ∈ 1:number_of_growth_rates
        if growth_rates[i] != growth_rates[1]
            all_equal = false;
        end
    end
    if number_of_growth_rates < 2 || all_equal == true
        throw(ArgumentError("growth_rates must have at least two different values"));
    end

    # A partition needs at least one state.
    if number_of_states < 1
        throw(ArgumentError("number_of_states must be positive"))
    end

    # Estimate at unit scale if direct deviations could overflow or underflow.
    scale = maximum(abs, growth_rates)

    # Allow enough range to sum all absolute deviations.
    if scale >= floatmax(Float64) / (2 * number_of_growth_rates) || scale < floatmin(Float64)
        μ, b = params(fit_mle(Laplace, growth_rates ./ scale))
        μ *= scale
        b *= scale
    else
        μ, b = params(fit_mle(Laplace, growth_rates))
    end

    # Equal or nonfinite fitted quantiles cannot define separate states.
    if !isfinite(μ) || !isfinite(b) || b <= 0
        throw(ArgumentError("growth_rates do not yield a representable Laplace scale"))
    end

    # the probabilities that cut the distribution into equally likely states -
    cutoffs = collect(range(0.0, 1.0, length = number_of_states + 1));

    # the boundaries are the quantiles at these probabilities -
    laplace = Laplace(μ, b);
    boundaries = Array{Float64,1}(undef, number_of_states + 1);
    for i ∈ 1:(number_of_states + 1)
        boundaries[i] = quantile(laplace, cutoffs[i]);
    end

    # the outer states reach to infinity -
    boundaries[1] = -Inf;
    boundaries[end] = Inf

    # A collapsed interval cannot hold a distinct state.
    _check_boundaries(boundaries)

    # return -
    return (μ = μ, b = b, boundaries = boundaries);
end

"""Require a nonempty sequence of strictly increasing state intervals."""
function _check_boundaries(boundaries)

    # Strict order rejects duplicate edges, including signed zeros, and NaNs.
    if length(boundaries) < 2
        throw(ArgumentError("boundaries must contain at least two edges"))
    end

    # Check each pair of adjacent edges.
    for i in 2:length(boundaries)

        # The adjacent pair must define a representable interval.
        if !(boundaries[i-1] < boundaries[i])
            throw(ArgumentError("boundaries must increase strictly at edge $i"))
        end
    end
end

"""
    assign_states(boundaries::Array{Float64,1}, growth_rates::Array{Float64,1}) -> Array{Int64,1}

Give each growth rate the number of the state that contains it. State `k` holds the growth rates from
`boundaries[k]` up to, but not including, `boundaries[k+1]`. The last state also holds its upper boundary.

### Arguments
- `boundaries::Array{Float64,1}`: The state boundaries, with `number_of_states + 1` entries
- `growth_rates::Array{Float64,1}`: The growth rates

### Returns
- `Array{Int64,1}`: The state of each growth rate

### Example
```julia
states = JumpHMM.assign_states(boundaries, growth_rates);
```
"""
function assign_states(boundaries::Array{Float64,1}, growth_rates::Array{Float64,1})::Array{Int64,1}

    # initialize -
    _check_boundaries(boundaries)
    number_of_states = length(boundaries) - 1;
    number_of_growth_rates = length(growth_rates);
    states = Array{Int64,1}(undef, number_of_growth_rates);

    # main loop -
    for i ∈ 1:number_of_growth_rates

        # Both endpoints belong to the domain. No state contains NaN.
        if !(first(boundaries) <= growth_rates[i] <= last(boundaries))
            throw(ArgumentError("growth_rates[$i] is outside the partition"))
        end

        # Numeric order treats signed zeros equally. Include the last edge in the last bin.
        k = searchsortedlast(boundaries, growth_rates[i]; lt = <)
        states[i] = min(k, number_of_states)
    end

    # return -
    return states;
end

"""Check the state domain before any array access or counting."""
function _check_states(states, number_of_states)

    # A single observation also needs a valid label, even without a transition.
    if number_of_states < 1 || isempty(states)
        throw(ArgumentError("supply a positive number_of_states and nonempty states"))
    end

    # Validate every label before counting observations.
    for i in eachindex(states)

        # Only existing labels can contribute to the estimates.
        if !(1 <= states[i] <= number_of_states)
            throw(ArgumentError("states[$i] is outside 1:$number_of_states"))
        end
    end
end

"""
    estimate_transition(states::Array{Int64,1}, number_of_states::Int64) -> Array{Float64,2}

Estimate the transition matrix by counting how often each state is followed by each other state.
A state that is never followed by anything gets a row of equal probabilities.

### Arguments
- `states::Array{Int64,1}`: The state at each time step
- `number_of_states::Int64`: The number of states

### Returns
- `Array{Float64,2}`: The transition matrix. Row `i` holds the probabilities of moving from state `i` to each state

### Example
```julia
T = JumpHMM.estimate_transition(states, 100);
```
"""
function estimate_transition(states::Array{Int64,1}, number_of_states::Int64)::Array{Float64,2}

    # initialize -
    _check_states(states, number_of_states)
    T = zeros(Float64, number_of_states, number_of_states);

    # count each move from one state to the next -
    for i ∈ 2:length(states)
        T[states[i-1], states[i]] += 1.0;
    end

    # turn the counts of each row into probabilities -
    for row ∈ 1:number_of_states
        total = sum(T[row, :]);
        if total > 0.0
            T[row, :] ./= total;
        else
            T[row, :] .= 1.0 / number_of_states;
        end
    end

    # return -
    return T;
end

"""
    stationary_distribution(T::Array{Float64,2}) -> Array{Float64,1}

Compute the stationary distribution `π` of a transition matrix, the distribution that satisfies `πT = π`.
The rows must be probability vectors. Transient states have zero weight. Multiple closed classes give no unique solution and raise an `ArgumentError`.

### Arguments
- `T::Array{Float64,2}`: The transition matrix

### Returns
- `Array{Float64,1}`: The stationary distribution

### Example
```julia
π̄ = JumpHMM.stationary_distribution(T);
```
"""
function stationary_distribution(T::Array{Float64,2})::Array{Float64,1}

    # Require a valid transition law before replacing a balance equation.
    n = size(T, 1)

    # Check shape and entry bounds separately from row sums.
    if n < 1 || size(T, 2) != n || !all(isfinite, T) || minimum(T) < 0
        throw(ArgumentError("T must be nonempty, square, finite and nonnegative"))
    end

    # Verify that each state specifies a probability distribution.
    for row in eachrow(T)

        # Allow rounding from the accumulation of probabilities.
        if abs(sum(row) - 1) > 32 * n * eps(Float64)
            throw(ArgumentError("each row of T must sum to one"))
        end
    end

    # A vertex that reaches every state in the reversed graph is in the unique closed class.
    seen = falses(n)
    root = 1

    # Find the last root of the reverse traversal.
    for j in 1:n

        # Start the next traversal only at a vertex that has not yet been reached.
        if !seen[j]
            root = j
            _mark_reachable!(seen, T', root)
        end
    end
    fill!(seen, false)
    _mark_reachable!(seen, T', root)

    # Every state must have a path to the same closed class.
    if !all(seen)
        throw(ArgumentError("T has multiple closed classes and no unique stationary distribution"))
    end

    # Forward reachability from the root excludes every transient state exactly.
    fill!(seen, false)
    _mark_reachable!(seen, T, root)
    weights = zeros(n)
    weights[seen] = _closed_weights(T[seen, seen])
    return weights
end

"""Mark all vertices reachable along strictly positive transition probabilities."""
function _mark_reachable!(seen, T, root)

    # Visit each vertex once without applying a probability cutoff.
    stack = [root]
    seen[root] = true

    # Visit pending vertices until the reachable set is complete.
    while !isempty(stack)
        i = pop!(stack)

        # Follow outgoing edges, including arbitrarily weak links.
        for j in eachindex(seen)

            # Queue each newly discovered neighbor once.
            if !seen[j] && T[i, j] > 0
                seen[j] = true
                push!(stack, j)
            end
        end
    end
end

"""Solve a closed class, using subtraction-free elimination for weak connections."""
function _closed_weights(T)

    # Preserve the original solve for well-conditioned balance equations.
    n = size(T, 1)
    A = transpose(T) - I
    A[n, :] .= 1.0
    b = zeros(n)
    b[n] = 1.0
    factor = lu(A; check = false)

    # Use the original factors only if the reciprocal condition estimate is adequate.
    if issuccess(factor) && LinearAlgebra.LAPACK.gecon!('1', factor.factors, opnorm(A, 1)) > sqrt(eps(Float64))
        weights = factor \ b

        # Very small or negative weights also need a relative-accuracy check.
        if minimum(weights) > sqrt(eps(Float64))
            return weights ./ sum(weights)
        end
    end

    # Grassmann–Taksar–Heyman elimination uses outgoing rates instead of 1 - T[k,k].
    for k in n:-1:2
        earlier = 1:(k-1)
        outgoing = sum(view(T, k, earlier))

        # An elimination step needs a positive exit probability.
        if outgoing <= 0
            throw(ArgumentError("T has unresolvable transitions within a closed class"))
        end
        T[earlier, k] ./= outgoing
        T[earlier, earlier] .+= T[earlier, k] * T[k, earlier]'
    end

    # Restore the eliminated states in reverse order and normalize their weights.
    weights = ones(n)

    # Recover each successive relative weight.
    for k in 2:n
        earlier = 1:(k-1)
        weights[k] = dot(view(weights, earlier), view(T, earlier, k))
    end

    # Reject underflow or overflow before normalization.
    if !isfinite(sum(weights)) || minimum(weights) <= 0
        throw(ArgumentError("T has stationary weights outside the supported numerical range"))
    end
    return weights ./ sum(weights)
end

"""Compute sample moments at a safe scale if direct summation loses the variance."""
function _emission_moments(values)

    # Constant states will use the global scale.
    if allequal(values)
        return first(values), 0.0
    end
    location, scale = mean(values), std(values)

    # Rescale the entire sample if squared deviations left the working range.
    if !isfinite(location) || !isfinite(scale) || scale == 0
        unit = maximum(abs, values)
        normalized = values ./ unit
        location = mean(normalized) * unit
        scale = std(normalized) * unit
    end

    # The generator needs a representable positive scale.
    if !isfinite(location) || !isfinite(scale) || scale <= 0
        throw(ArgumentError("growth_rates require a finite positive emission scale"))
    end
    return location, scale
end

"""
    estimate_emissions(states::Array{Int64,1}, growth_rates::Array{Float64,1}, number_of_states::Int64;
        ν::Float64 = 5.0, min_obs::Int64 = 2) -> NamedTuple

Estimate the Student-t emission distribution of each state from the growth rates in that state.
A state with fewer than `min_obs` growth rates, or with a standard deviation below `1e-12`, uses the
standard deviation of all growth rates. A state with fewer than `min_obs` growth rates also uses the mean of all growth rates.

### Arguments
- `states::Array{Int64,1}`: The state at each time step
- `growth_rates::Array{Float64,1}`: The growth rates
- `number_of_states::Int64`: The number of states

### Returns
- `NamedTuple`: The location `μ`, the scale `σ`, the number of growth rates `n`, and the flag `fallback` of each state

### Optional Arguments
- `ν::Float64`: The degrees of freedom of the emission distributions. It is not used in the estimates. Default: `5.0`
- `min_obs::Int64`: The fewest growth rates a state needs to use its own estimates. Must be at least two. Default: `2`

### Example
```julia
emissions = JumpHMM.estimate_emissions(states, growth_rates, 100);
```
"""
function estimate_emissions(states::Array{Int64,1}, growth_rates::Array{Float64,1}, number_of_states::Int64;
    ν::Float64 = 5.0, min_obs::Int64 = 2)::NamedTuple

    # initialize -
    _check_states(states, number_of_states)

    # Require one valid label per observation and a nonconstant series.
    if length(growth_rates) != length(states) || !all(isfinite, growth_rates) || allequal(growth_rates)
        throw(ArgumentError("growth_rates must be finite, vary, and match states in length"))
    end

    # A sample standard deviation needs two observations.
    if min_obs < 2
        throw(ArgumentError("min_obs must be at least 2"))
    end

    # The global moments supply a fallback for every sparse state.
    μ_global, σ_global = _emission_moments(growth_rates)
    μ = Array{Float64,1}(undef, number_of_states);
    σ = Array{Float64,1}(undef, number_of_states);
    n = Array{Int64,1}(undef, number_of_states);
    fallback = Array{Bool,1}(undef, number_of_states);

    # main loop -
    for k ∈ 1:number_of_states

        # the growth rates that are in state k -
        indexes = Array{Int64,1}();
        for t ∈ eachindex(states)
            if states[t] == k
                push!(indexes, t);
            end
        end
        number_of_observations = length(indexes);
        n[k] = number_of_observations;

        if number_of_observations ≥ min_obs

            # enough growth rates: use the estimates of this state -
            μ_k, σ_k = _emission_moments(growth_rates[indexes])
            μ[k] = μ_k;
            if σ_k < 1e-12

                # all growth rates of this state are equal: borrow the global scale -
                σ[k] = σ_global;
                fallback[k] = true;
            else
                σ[k] = σ_k;
                fallback[k] = false;
            end
        else

            # too few growth rates: use the global estimates -
            μ[k] = μ_global;
            σ[k] = σ_global;
            fallback[k] = true;
        end
    end

    # return -
    return (μ = μ, σ = σ, n = n, fallback = fallback);
end

"""
    sample_emission(model::MyJumpHiddenMarkovModel, k::Int64) -> Float64

Draw `μ_k + σ_k * t` for state `k`, where `t` has a Student-t distribution with `ν` degrees of freedom. For `ν < 0.1`, the sampler uses a logarithmic scale and reports an `ArgumentError` if the draw exceeds the range of `Float64`.

### Arguments
- `model::MyJumpHiddenMarkovModel`: The model
- `k::Int64`: The state to draw from

### Returns
- `Float64`: The growth rate

### Example
```julia
g = JumpHMM.sample_emission(model, 50);
```
"""
function sample_emission(model::MyJumpHiddenMarkovModel, k::Int64)::Float64

    # For small ν, generate the square root of a gamma draw in log coordinates.
    if model.ν < 0.1
        half = model.ν / 2
        normal = randn()
        log_scale = 0.5 * (log(half) - log(rand(Gamma(1 + half)))) + randexp() / model.ν
        magnitude = exp(log(abs(normal)) + log(model.emission_σ[k]) + log_scale)
        sample = model.emission_μ[k] + copysign(magnitude, normal)

        # An unrepresentable tail event must never be silently discarded or redrawn.
        if !isfinite(sample)
            throw(ArgumentError("Student-t emission with ν=$(model.ν) exceeds the Float64 range"))
        end
        return sample
    end

    # Preserve the original draw sequence at ordinary degrees of freedom.
    return model.emission_μ[k] + model.emission_σ[k] * rand(TDist(model.ν));
end
