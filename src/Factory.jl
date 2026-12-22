"""
    _check_keys(data::NamedTuple, allowed::Array{Symbol,1}, model::Type)

Throw an `ArgumentError` if `data` has a key that is not in `allowed`. The message names the unknown key and lists the allowed keys.
If the unknown key is the Greek letter `ε` (U+03B5) and `ϵ` (U+03F5) is an allowed key, the message says that the probability that a jump
episode starts on a given day is `ϵ`, typed `\\epsilon`.

### Arguments
- `data::NamedTuple`: The inputs of a `build` call
- `allowed::Array{Symbol,1}`: The keys that the `build` method reads
- `model::Type`: The type that the `build` method makes. We name it in the message

### Returns
- `Nothing`: The function returns `nothing` if every key is allowed

### Example
```julia
JumpHMM._check_keys((ρ = 0.5,), [:ρ], JumpHMM.MyGaussianBivariateCopulaModel); # no error
```
"""
function _check_keys(data::NamedTuple, allowed::Array{Symbol,1}, model::Type)::Nothing

    # main loop - check each key of data against the allowed keys -
    for key ∈ keys(data)
        if (key ∈ allowed) == false

            # the list of allowed keys for the message -
            allowed_list = join(string.(allowed), ", ");

            # the Greek letter ε looks like ϵ, so we point to the key the caller meant -
            if (key == :ε && (:ϵ ∈ allowed) == true)
                throw(ArgumentError("build($(nameof(model))) has no key ε (U+03B5). The probability that a jump episode starts on a given day is ϵ (U+03F5), typed \\epsilon. The allowed keys are $(allowed_list)"));
            end
            throw(ArgumentError("build($(nameof(model))) has no key $(key). The allowed keys are $(allowed_list)"));
        end
    end

    # return -
    return nothing;
end

"""
    _check_type(name::Symbol, value::Any, expected::Type)

Throw an `ArgumentError` if `value` is not of type `expected`. The message names the key and gives the type of the value.
We use it in `build`, so that a wrong type is rejected before any fitting starts.

### Arguments
- `name::Symbol`: The name of the key, used in the message
- `value::Any`: The value of the key
- `expected::Type`: The type the value must have

### Returns
- `Nothing`: The function returns `nothing` if `value` has the type `expected`

### Example
```julia
JumpHMM._check_type(:ν, 5.0, Float64); # no error
```
"""
function _check_type(name::Symbol, value::Any, expected::Type)::Nothing

    # check: the value has the type we need -
    if (isa(value, expected) == false)
        throw(ArgumentError("$(name) must be of type $(expected), got a value of type $(typeof(value))"));
    end

    # return -
    return nothing;
end

"""
    _market_index(tickers::Array{String,1}, market::String) -> Int64

Find the position of the market ticker in `tickers`. We return `0` if `market` is not in `tickers`.

### Arguments
- `tickers::Array{String,1}`: The tickers, one for each column of the prices
- `market::String`: The ticker of the market

### Returns
- `Int64`: The position of `market` in `tickers`, or `0` if `market` is not in `tickers`

### Example
```julia
j = JumpHMM._market_index(["SPY", "JPM", "XOM"], "SPY"); # 1
```
"""
function _market_index(tickers::Array{String,1}, market::String)::Int64

    # initialize - 0 means not found -
    market_index = 0;

    # main loop - stop at the first ticker that matches -
    for j ∈ eachindex(tickers)
        if (tickers[j] == market)
            market_index = j;
            break;
        end
    end

    # return -
    return market_index;
end

"""
    build(model::Type{MyJumpHiddenMarkovModel}, data::NamedTuple) -> MyJumpHiddenMarkovModel

Estimate a hidden Markov model of the growth rates of one asset. We cut the growth rates into states,
count the moves between states, estimate the emission distribution of each state, and solve for the stationary distribution.

### Arguments
- `model::Type{MyJumpHiddenMarkovModel}`: The type to build
- `data::NamedTuple`: The inputs. The required keys are:
    - `growth_rates::Array{Float64,1}`: The growth rates, at least two finite values that are not all equal
    - `number_of_states::Int64`: The number of states, at least `1`
    - `ν::Float64`: The degrees of freedom of the Student-t emission distributions, above `0`

### Returns
- `MyJumpHiddenMarkovModel`: The estimated model

### Optional Arguments
The optional keys of `data` and their defaults are:
- `ϵ::Float64`: The probability that a jump episode starts on a given day, between `0` and `1`. A value of `0.0` means no jumps. Default: `0.0`
- `λ::Float64`: The mean of the Poisson episode length, in trading days, above `0`. Default: `1.0`
- `p_neg::Float64`: The probability that a day of a jump episode is in the negative tail, between `0` and `1`. Default: `0.52`
- `N_tail::Int64`: The number of states in each tail that a jump episode can reach, at least `1`. The stored width is limited to the number of states. Default: `5`
- `Δt::Float64`: The time step of the growth rates, in years. Default: `1/252`
- `min_obs::Int64`: The fewest growth rates a state needs to use its own emission estimates. Must be at least two. Default: `2`
- `N_buffer::Int64`: The length of the replay buffer, in trading days, at least `1`. It has no effect if `p_replay` is `0.0`. Default: `10`
- `p_replay::Float64`: The probability that an ordinary day replays a day of the buffer, at least `0` and below `1`. A value of `0.0` means no replay. Default: `0.0`
- `N_recall::Int64`: The recall error, in states, at least `0` and below `number_of_states`. The bound applies before the independent mirror choice. Zero preserves the stored state before that choice. It has no effect if `p_replay` is `0.0`. Default: `0`

Any other key throws an `ArgumentError`. Each key must have the type shown. For example, write `ν = 5.0`, not `ν = 5`.

### Example
```julia
model = JumpHMM.build(JumpHMM.MyJumpHiddenMarkovModel, (
    growth_rates = growth_rates,
    number_of_states = 100,
    ν = 5.0
));
```
"""
function build(model::Type{MyJumpHiddenMarkovModel}, data::NamedTuple)::MyJumpHiddenMarkovModel

    # check: every key is one we know -
    _check_keys(data, [:growth_rates, :number_of_states, :ν, :ϵ, :λ, :p_neg, :N_tail, :Δt, :min_obs, :N_buffer, :p_replay, :N_recall], model);

    # check: the required keys are present -
    if haskey(data, :growth_rates) == false
        throw(ArgumentError("growth_rates is required"));
    end
    if haskey(data, :number_of_states) == false
        throw(ArgumentError("number_of_states is required"));
    end
    if haskey(data, :ν) == false
        throw(ArgumentError("ν is required"));
    end
    growth_rates = data.growth_rates;
    number_of_states = data.number_of_states;
    ν = data.ν;

    # set the optional keys to their defaults, then replace the ones that were given -
    ϵ = 0.0;
    λ = 1.0;
    p_neg = 0.52;
    N_tail = 5;
    Δt = 1/252;
    min_obs = 2;
    N_buffer = 10;
    p_replay = 0.0;
    N_recall = 0;
    if haskey(data, :ϵ) == true
        ϵ = data.ϵ;
    end
    if haskey(data, :λ) == true
        λ = data.λ;
    end
    if haskey(data, :p_neg) == true
        p_neg = data.p_neg;
    end
    if haskey(data, :N_tail) == true
        N_tail = data.N_tail;
    end
    if haskey(data, :Δt) == true
        Δt = data.Δt;
    end
    if haskey(data, :min_obs) == true
        min_obs = data.min_obs;
    end
    if haskey(data, :N_buffer) == true
        N_buffer = data.N_buffer;
    end
    if haskey(data, :p_replay) == true
        p_replay = data.p_replay;
    end
    if haskey(data, :N_recall) == true
        N_recall = data.N_recall;
    end

    # check: each value has the type we need -
    _check_type(:growth_rates, growth_rates, Array{Float64,1});
    _check_type(:number_of_states, number_of_states, Int64);
    _check_type(:ν, ν, Float64);
    _check_type(:ϵ, ϵ, Float64);
    _check_type(:λ, λ, Float64);
    _check_type(:p_neg, p_neg, Float64);
    _check_type(:N_tail, N_tail, Int64);
    _check_type(:Δt, Δt, Float64);
    _check_type(:min_obs, min_obs, Int64);
    _check_type(:N_buffer, N_buffer, Int64);
    _check_type(:p_replay, p_replay, Float64);
    _check_type(:N_recall, N_recall, Int64);

    # The partition needs a positive state count and finite positive degrees of freedom.
    if (number_of_states >= 1) == false
        throw(ArgumentError("number_of_states must be at least 1, got $(number_of_states)"));
    end

    # Require a proper Student-t emission law.
    if !(isfinite(ν) && ν > 0.0)
        throw(ArgumentError("ν must be greater than 0, got $(ν)"));
    end
    # Validate the probabilities in exactly the same way as simulation does.
    _check_jump_probabilities(ϵ, p_neg, p_replay)
    _check_time_step(Δt)

    # Prevent a state from estimating its scale from one return.
    if min_obs < 2
        throw(ArgumentError("min_obs must be at least 2"))
    end

    # Check the Poisson mean before creating a duration sampler.
    if !(isfinite(λ) && λ > 0.0)
        throw(ArgumentError("λ must be positive and finite"))
    end
    if (N_tail >= 1) == false
        throw(ArgumentError("N_tail must be at least 1, got $(N_tail)"));
    end
    if (N_buffer >= 1) == false
        throw(ArgumentError("N_buffer must be at least 1, got $(N_buffer)"));
    end
    if (N_recall >= 0 && N_recall < number_of_states) == false
        throw(ArgumentError("N_recall must be at least 0 and below number_of_states = $(number_of_states), got $(N_recall)"));
    end
    number_of_finite = 0;
    for i ∈ eachindex(growth_rates)
        if isfinite(growth_rates[i]) == true
            number_of_finite += 1;
        end
    end
    if number_of_finite < 2 || number_of_finite != length(growth_rates)
        throw(ArgumentError("growth_rates must hold at least two values, and every value must be finite"));
    end

    # cut the growth rates into states -
    partition = laplace_boundaries(growth_rates, number_of_states);
    states = assign_states(partition.boundaries, growth_rates);

    # count the moves between states -
    T = estimate_transition(states, number_of_states);

    # estimate the emission distribution of each state -
    emissions = estimate_emissions(states, growth_rates, number_of_states; ν = ν, min_obs = min_obs);

    # solve for the stationary distribution -
    π̄ = stationary_distribution(T);

    # build an empty model, then fill in the fields -
    m = MyJumpHiddenMarkovModel();
    m.number_of_states = number_of_states;
    m.laplace_μ = partition.μ;
    m.laplace_b = partition.b;
    m.boundaries = partition.boundaries;
    m.transition = T;
    m.stationary = π̄;
    m.emission_μ = emissions.μ;
    m.emission_σ = emissions.σ;
    m.emission_n = emissions.n;
    m.emission_fallback = emissions.fallback;
    m.ν = ν;
    m.ϵ = ϵ;
    m.λ = λ;
    m.p_neg = p_neg;
    m.N_tail = min(N_tail, number_of_states) # store the effective width even in small chains
    m.Δt = Δt;
    m.N_buffer = N_buffer;
    m.p_replay = p_replay;
    m.N_recall = N_recall;

    # return -
    return m;
end

"""
    build(model::Type{MyReversalModel}, data::NamedTuple) -> MyReversalModel

Build a reversal model from its parameters. Use [`estimate_reversal`](@ref) to choose the parameters from data.

### Arguments
- `model::Type{MyReversalModel}`: The type to build
- `data::NamedTuple`: The inputs. The required keys are:
    - `μ::Float64`: The mean growth rate, a finite number
    - `a::Float64`: The effect of the growth rate of the day before, between `-1` and `1`
    - `κ::Float64`: The pull against the running total of earlier growth rates, at least `0`
    - `ρ::Float64`: The weight the running total keeps from one day to the next, at least `0` and below `1`

### Returns
- `MyReversalModel`: The model

### Example
```julia
reversal = JumpHMM.build(JumpHMM.MyReversalModel, (μ = 0.0, a = -0.1, κ = 0.01, ρ = 0.95));
```
"""
function build(model::Type{MyReversalModel}, data::NamedTuple)::MyReversalModel

    # check: every key is one we know, every key is given, and each value has the type we need -
    required = [:μ, :a, :κ, :ρ];
    _check_keys(data, required, model);
    for key ∈ required
        if haskey(data, key) == false
            throw(ArgumentError("$(key) is required"));
        end
        _check_type(key, data[key], Float64);
    end

    # check: the values are in range. Each comparison is false for NaN, so a NaN value is rejected -
    if isfinite(data.μ) == false
        throw(ArgumentError("μ must be finite, got $(data.μ)"));
    end
    if (abs(data.a) < 1.0) == false
        throw(ArgumentError("a must be between -1 and 1, got $(data.a)"));
    end
    if (data.κ >= 0.0 && isfinite(data.κ)) == false
        throw(ArgumentError("κ must be at least 0 and finite, got $(data.κ)"));
    end
    if (data.ρ >= 0.0 && data.ρ < 1.0) == false
        throw(ArgumentError("ρ must be at least 0 and below 1, got $(data.ρ)"));
    end

    # The joint recursion must decay after an impulse.
    if data.κ >= (1 + data.a) * (1 + data.ρ)
        throw(ArgumentError("κ must be below (1 + a)(1 + ρ) for stability"))
    end

    # build an empty model, then fill in the fields -
    m = MyReversalModel();
    m.μ = data.μ;
    m.a = data.a;
    m.κ = data.κ;
    m.ρ = data.ρ;

    # return -
    return m;
end

"""
    build(model::Type{MyGaussianCopulaModel}, data::NamedTuple) -> MyGaussianCopulaModel

Fit a Gaussian copula to the growth rates of several assets. We replace each column of growth rates by its average ranks divided by the
number of rows plus one, and take the correlation matrix of these uniform numbers.

### Arguments
- `model::Type{MyGaussianCopulaModel}`: The type to build
- `data::NamedTuple`: The inputs. The required keys are:
    - `growth_rates::Array{Float64,2}`: The growth rates, one row per day and one column per asset. We need at least one column, at least two rows, and at least two distinct values per column. Every value must be finite

### Returns
- `MyGaussianCopulaModel`: The fitted copula

### Example
```julia
copula = JumpHMM.build(JumpHMM.MyGaussianCopulaModel, (growth_rates = R,));
```
"""
function build(model::Type{MyGaussianCopulaModel}, data::NamedTuple)::MyGaussianCopulaModel

    # check: every key is one we know -
    _check_keys(data, [:growth_rates], model);

    # check: the required key is present, and the matrix is usable -
    if haskey(data, :growth_rates) == false
        throw(ArgumentError("growth_rates is required"));
    end
    growth_rates = data.growth_rates;
    _check_type(:growth_rates, growth_rates, Array{Float64,2});
    _check_copula_growth_rates(growth_rates);

    # estimate the correlation matrix of the uniform numbers -
    U = _uniform_ranks(growth_rates);
    Σ = _valid_correlation(cor(U));

    # build an empty model, then fill in the fields -
    m = MyGaussianCopulaModel();
    m.Σ = Σ;

    # return -
    return m;
end

"""
    build(model::Type{MyStudentTCopulaModel}, data::NamedTuple) -> MyStudentTCopulaModel

Fit a Student-t copula to the growth rates of several assets. We estimate the correlation matrix as for the Gaussian copula.
We choose the largest finite log-likelihood over `3, 4, 5, 6, 7, 8, 10, 15, 20, 30` degrees of freedom.
With one asset every choice gives a uniform rank, so we use `30`. An empty set of finite scores raises an `ArgumentError`.

### Arguments
- `model::Type{MyStudentTCopulaModel}`: The type to build
- `data::NamedTuple`: The inputs. The required keys are:
    - `growth_rates::Array{Float64,2}`: The growth rates, one row per day and one column per asset. We need at least one column, at least two rows, and at least two distinct values per column. Every value must be finite

### Returns
- `MyStudentTCopulaModel`: The fitted copula

### Example
```julia
copula = JumpHMM.build(JumpHMM.MyStudentTCopulaModel, (growth_rates = R,));
```
"""
function build(model::Type{MyStudentTCopulaModel}, data::NamedTuple)::MyStudentTCopulaModel

    # check: every key is one we know -
    _check_keys(data, [:growth_rates], model);

    # check: the required key is present, and the matrix is usable -
    if haskey(data, :growth_rates) == false
        throw(ArgumentError("growth_rates is required"));
    end
    growth_rates = data.growth_rates;
    _check_type(:growth_rates, growth_rates, Array{Float64,2});
    _check_copula_growth_rates(growth_rates);

    # estimate the correlation matrix of the uniform numbers -
    U = _uniform_ranks(growth_rates);
    Σ = _valid_correlation(cor(U));

    # pick the degrees of freedom with the largest log-likelihood -
    best_ll = -Inf;
    best_ν = NaN;
    factor = cholesky(Symmetric(Σ));

    # Reuse the same triangular factor for all degrees of freedom.
    for ν_candidate ∈ [3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 10.0, 15.0, 20.0, 30.0]
        ll = _studentt_copula_loglik(U, factor, ν_candidate);

        # All one-asset copulas are uniform. Keep the historical largest grid point in that tie.
        if isfinite(ll) && (ll > best_ll || size(U, 2) == 1)
            best_ll = ll;
            best_ν = ν_candidate;
        end
    end

    # A default degree of freedom would disguise an unsuccessful search.
    if !isfinite(best_ll)
        throw(ArgumentError("growth_rates gave no finite Student-t copula log-likelihood"));
    end

    # build an empty model, then fill in the fields -
    m = MyStudentTCopulaModel();
    m.Σ = Σ;
    m.ν = best_ν;

    # return -
    return m;
end

"""
    build(model::Type{MyGaussianBivariateCopulaModel}, data::NamedTuple) -> MyGaussianBivariateCopulaModel

Build a Gaussian copula for two assets from its parameter.

### Arguments
- `model::Type{MyGaussianBivariateCopulaModel}`: The type to build
- `data::NamedTuple`: The inputs. The required keys are:
    - `ρ::Float64`: The correlation, strictly between `-1` and `1`

### Returns
- `MyGaussianBivariateCopulaModel`: The copula

### Example
```julia
copula = JumpHMM.build(JumpHMM.MyGaussianBivariateCopulaModel, (ρ = 0.5,));
```
"""
function build(model::Type{MyGaussianBivariateCopulaModel}, data::NamedTuple)::MyGaussianBivariateCopulaModel

    # check: every key is one we know -
    _check_keys(data, [:ρ], model);

    # check: the required keys are present -
    if haskey(data, :ρ) == false
        throw(ArgumentError("ρ is required"));
    end
    ρ = data.ρ;
    _check_type(:ρ, ρ, Float64);

    # check: the parameters are in range -
    if (ρ > -1.0 && ρ < 1.0) == false
        throw(ArgumentError("ρ must be strictly between -1 and 1, got $(ρ)"));
    end

    # build an empty model, then fill in the fields -
    m = MyGaussianBivariateCopulaModel();
    m.ρ = ρ;

    # return -
    return m;
end

"""
    build(model::Type{MyStudentTBivariateCopulaModel}, data::NamedTuple) -> MyStudentTBivariateCopulaModel

Build a Student-t copula for two assets from its correlation and degrees of freedom.
For `ν >= 1e8` the pair calculations use the Gaussian limit. An unrepresentable tail quantile raises an `ArgumentError`.

### Arguments
- `model::Type{MyStudentTBivariateCopulaModel}`: The type to build
- `data::NamedTuple`: The inputs. The required keys are:
    - `ρ::Float64`: The correlation, strictly between `-1` and `1`
    - `ν::Float64`: The degrees of freedom, finite and above `0`

### Returns
- `MyStudentTBivariateCopulaModel`: The copula

### Example
```julia
copula = JumpHMM.build(JumpHMM.MyStudentTBivariateCopulaModel, (ρ = 0.5, ν = 5.0));
```
"""
function build(model::Type{MyStudentTBivariateCopulaModel}, data::NamedTuple)::MyStudentTBivariateCopulaModel

    # check: every key is one we know -
    _check_keys(data, [:ρ, :ν], model);

    # check: the required keys are present -
    if haskey(data, :ρ) == false
        throw(ArgumentError("ρ is required"));
    end
    if haskey(data, :ν) == false
        throw(ArgumentError("ν is required"));
    end
    ρ = data.ρ;
    ν = data.ν;
    _check_type(:ρ, ρ, Float64);
    _check_type(:ν, ν, Float64);

    # check: the parameters are in range -
    if (ρ > -1.0 && ρ < 1.0) == false
        throw(ArgumentError("ρ must be strictly between -1 and 1, got $(ρ)"));
    end

    # Reject an undefined pair distribution.
    if !(isfinite(ν) && ν > 0.0)
        throw(ArgumentError("ν must be finite and above 0, got $(ν)"));
    end

    # build an empty model, then fill in the fields -
    m = MyStudentTBivariateCopulaModel();
    m.ρ = ρ;
    m.ν = ν;

    # return -
    return m;
end

"""
    build(model::Type{MyClaytonBivariateCopulaModel}, data::NamedTuple) -> MyClaytonBivariateCopulaModel

Build a Clayton copula for two assets from its parameter.

### Arguments
- `model::Type{MyClaytonBivariateCopulaModel}`: The type to build
- `data::NamedTuple`: The inputs. The required keys are:
    - `θ::Float64`: The dependence parameter, finite and above `0`

### Returns
- `MyClaytonBivariateCopulaModel`: The copula

### Example
```julia
copula = JumpHMM.build(JumpHMM.MyClaytonBivariateCopulaModel, (θ = 2.0,));
```
"""
function build(model::Type{MyClaytonBivariateCopulaModel}, data::NamedTuple)::MyClaytonBivariateCopulaModel

    # check: every key is one we know -
    _check_keys(data, [:θ], model);

    # check: the required keys are present -
    if haskey(data, :θ) == false
        throw(ArgumentError("θ is required"));
    end
    θ = data.θ;
    _check_type(:θ, θ, Float64);

    # check: the parameters are in range -
    if !(isfinite(θ) && θ > 0.0)
        throw(ArgumentError("θ must be finite and above 0, got $(θ)"));
    end

    # build an empty model, then fill in the fields -
    m = MyClaytonBivariateCopulaModel();
    m.θ = θ;

    # return -
    return m;
end

"""
    build(model::Type{MyGumbelBivariateCopulaModel}, data::NamedTuple) -> MyGumbelBivariateCopulaModel

Build a Gumbel copula for two assets. The assets are independent at `θ = 1` and have upper tail dependence at `θ > 1`.

### Arguments
- `model::Type{MyGumbelBivariateCopulaModel}`: The type to build
- `data::NamedTuple`: The inputs. The required keys are:
    - `θ::Float64`: The dependence parameter, finite and at least `1`

### Returns
- `MyGumbelBivariateCopulaModel`: The copula

### Example
```julia
copula = JumpHMM.build(JumpHMM.MyGumbelBivariateCopulaModel, (θ = 2.0,));
```
"""
function build(model::Type{MyGumbelBivariateCopulaModel}, data::NamedTuple)::MyGumbelBivariateCopulaModel

    # check: every key is one we know -
    _check_keys(data, [:θ], model);

    # check: the required keys are present -
    if haskey(data, :θ) == false
        throw(ArgumentError("θ is required"));
    end
    θ = data.θ;
    _check_type(:θ, θ, Float64);

    # check: the parameters are in range -
    if !(isfinite(θ) && θ ≥ 1.0)
        throw(ArgumentError("θ must be finite and at least 1, got $(θ)"));
    end

    # build an empty model, then fill in the fields -
    m = MyGumbelBivariateCopulaModel();
    m.θ = θ;

    # return -
    return m;
end

"""
    build(model::Type{MyFrankBivariateCopulaModel}, data::NamedTuple) -> MyFrankBivariateCopulaModel

Build a Frank copula for two assets from its parameter.

### Arguments
- `model::Type{MyFrankBivariateCopulaModel}`: The type to build
- `data::NamedTuple`: The inputs. The required keys are:
    - `θ::Float64`: The dependence parameter, finite

### Returns
- `MyFrankBivariateCopulaModel`: The copula

### Example
```julia
copula = JumpHMM.build(JumpHMM.MyFrankBivariateCopulaModel, (θ = 3.0,));
```
"""
function build(model::Type{MyFrankBivariateCopulaModel}, data::NamedTuple)::MyFrankBivariateCopulaModel

    # check: every key is one we know -
    _check_keys(data, [:θ], model);

    # check: the required keys are present -
    if haskey(data, :θ) == false
        throw(ArgumentError("θ is required"));
    end
    θ = data.θ;
    _check_type(:θ, θ, Float64);

    # check: the parameters are in range -
    if isfinite(θ) == false
        throw(ArgumentError("θ must be finite, got $(θ)"));
    end

    # build an empty model, then fill in the fields -
    m = MyFrankBivariateCopulaModel();
    m.θ = θ;

    # return -
    return m;
end

"""
    build(model::Type{MyVineEdgeModel}, data::NamedTuple) -> MyVineEdgeModel

Build one edge of a vine copula. The two endpoints and the conditioning assets must have distinct positive indices. The edge stores a copy of the conditioning indices.

### Arguments
- `model::Type{MyVineEdgeModel}`: The type to build
- `data::NamedTuple`: The inputs. The required keys are:
    - `first::Int64`: The index of the first asset of the edge
    - `second::Int64`: The index of the second asset of the edge
    - `conditioned::Array{Int64,1}`: The indices of the assets that the edge is conditioned on
    - `copula::AbstractBivariateCopulaModel`: The bivariate copula of the edge

### Returns
- `MyVineEdgeModel`: The edge

### Example
```julia
edge = JumpHMM.build(JumpHMM.MyVineEdgeModel, (first = 1, second = 2, conditioned = Int64[], copula = copula));
```
"""
function build(model::Type{MyVineEdgeModel}, data::NamedTuple)::MyVineEdgeModel

    # check: every key is one we know -
    _check_keys(data, [:first, :second, :conditioned, :copula], model);

    # check: the required keys are present -
    if haskey(data, :first) == false
        throw(ArgumentError("first is required"));
    end
    if haskey(data, :second) == false
        throw(ArgumentError("second is required"));
    end
    if haskey(data, :conditioned) == false
        throw(ArgumentError("conditioned is required"));
    end
    if haskey(data, :copula) == false
        throw(ArgumentError("copula is required"));
    end

    # check: each value has the type we need -
    _check_type(:first, data.first, Int64);
    _check_type(:second, data.second, Int64);
    _check_type(:conditioned, data.conditioned, Array{Int64,1});
    _check_type(:copula, data.copula, AbstractBivariateCopulaModel);

    # Each asset can appear only once, either as an endpoint or in the conditioning set.
    indices = [data.first; data.second; data.conditioned];

    # Both endpoints and all conditioning indices must be distinct and positive.
    if minimum(indices) < 1 || !allunique(indices)
        throw(ArgumentError("first, second and conditioned must contain distinct positive asset indices"));
    end

    # build an empty model, then fill in the fields -
    m = MyVineEdgeModel();
    m.first = data.first;
    m.second = data.second;
    m.conditioned = copy(data.conditioned);
    m.copula = data.copula;

    # return -
    return m;
end

"""
    build(model::Type{MyVineCopulaModel}, data::NamedTuple) -> MyVineCopulaModel

Fit a C-vine copula to the growth rates of several assets. We replace each column of growth rates by its average ranks divided by the
number of rows plus one. We order the assets by the sum of the absolute Kendall's tau with every other asset, largest first.
Then we build the vine tree by tree. In tree `k`, the `k`-th asset in this order is paired with each later asset, and we pick the
bivariate copula of each edge by AIC among the Gaussian, Student-t, Clayton, Gumbel, and Frank families.
The search omits Frank at perfect rank agreement or reversal. At perfect agreement it also omits Clayton and Gumbel.

### Arguments
- `model::Type{MyVineCopulaModel}`: The type to build
- `data::NamedTuple`: The inputs. The required keys are:
    - `growth_rates::Array{Float64,2}`: The growth rates, one row per day and one column per asset. We need at least one column, at least two rows, and at least two distinct values per column. Every value must be finite

### Returns
- `MyVineCopulaModel`: The fitted vine copula

### Example
```julia
vine = JumpHMM.build(JumpHMM.MyVineCopulaModel, (growth_rates = R,));
```
"""
function build(model::Type{MyVineCopulaModel}, data::NamedTuple)::MyVineCopulaModel

    # check: every key is one we know -
    _check_keys(data, [:growth_rates], model);

    # check: the required key is present, and the matrix is usable -
    if haskey(data, :growth_rates) == false
        throw(ArgumentError("growth_rates is required"));
    end
    growth_rates = data.growth_rates;
    _check_type(:growth_rates, growth_rates, Array{Float64,2});
    _check_copula_growth_rates(growth_rates);

    # initialize -
    U = _uniform_ranks(growth_rates);
    n, d = size(U);

    # order the assets by the sum of the absolute Kendall's tau with every other asset -
    tau_sums = zeros(d);
    for i ∈ 1:d

        # Each unordered pair contributes once to both assets' scores.
        for j ∈ (i+1):d
            τ = abs(corkendall(U[:, i], U[:, j]));
            tau_sums[i] += τ;
            tau_sums[j] += τ;
        end
    end
    order = sortperm(tau_sums, rev = true);
    V = U[:, order];

    # the pseudo-observations of each asset, which become conditional uniform numbers from tree to tree -
    pseudo = [V[:, j] for j ∈ 1:d];
    edges = Array{MyVineEdgeModel,1}[];

    # main loop - one tree at a time -
    for k ∈ 1:(d-1)
        tree_edges = MyVineEdgeModel[];
        new_pseudo = Array{Array{Float64,1},1}(undef, d);

        # the k-th asset is the center of tree k -
        center_data = pseudo[k];

        # Fit the dependence of each remaining asset with this tree's root.
        for j ∈ (k+1):d
            paired_data = pseudo[j];

            # pick the copula of the edge, then build the edge -
            cop = _select_bicop(center_data, paired_data);
            edge = build(MyVineEdgeModel, (first = order[k], second = order[j], conditioned = order[1:(k-1)], copula = cop));
            push!(tree_edges, edge);

            # the conditional uniform numbers of the paired asset, given the center -
            h_values = zeros(n);

            # Condition one observation at a time.
            for i ∈ 1:n
                h_values[i] = _bicop_hfunc(cop, paired_data[i], center_data[i]);

                # Check each conditional rank before using it in the next tree.
                if !(0.0 < h_values[i] < 1.0)
                    throw(ArgumentError("invalid conditional rank in tree $(k), asset $(order[j]), row $(i)"));
                end
            end
            new_pseudo[j] = h_values;
        end

        # update the pseudo-observations for the next tree -
        for j ∈ (k+1):d
            pseudo[j] = new_pseudo[j];
        end
        push!(edges, tree_edges);
    end

    # build an empty model, then fill in the fields -
    m = MyVineCopulaModel();
    m.number_of_assets = d;
    m.order = order;
    m.edges = edges;

    # return -
    return m;
end

"""
    _check_market_regression(growth_rates, market_growth_rates)

Require at least one response, finite observations on matching days, and a market
whose slope can be estimated separately from the intercept.
"""
function _check_market_regression(growth_rates::Array{Float64,2}, market_growth_rates::Array{Float64,1})::Nothing

    # Every response must have one observation on each market date.
    days, assets = size(growth_rates);

    # Require at least one response over a common observation window.
    if assets == 0 || days < 2 || length(market_growth_rates) != days
        throw(ArgumentError("growth_rates must cover at least one asset and match at least two days of market_growth_rates"));
    end

    # Identify the offending stock column before computing any regression coefficients.
    for i ∈ axes(growth_rates, 2)

        # The bootstrap and regression use a common set of dates.
        if !all(isfinite, view(growth_rates, :, i))
            throw(ArgumentError("growth_rates for asset column $(i) must be finite on all market dates"));
        end
    end

    # A constant market can appear to have a tiny positive variance after rounding.
    if !all(isfinite, market_growth_rates) || allequal(market_growth_rates)
        throw(ArgumentError("market_growth_rates must be finite and vary over the fit window"));
    end

    # Both the intercept and slope must be identifiable in floating point.
    market_variance = var(market_growth_rates);

    # A fitted generator cannot identify a constant market regressor.
    if !isfinite(market_variance) || market_variance <= 0 || rank(hcat(ones(days), market_growth_rates)) < 2
        throw(ArgumentError("market_growth_rates must identify a slope and intercept with finite positive market variance"));
    end

    # All regressions share the same valid design.
    return nothing;
end

"""
    _check_tickers(tickers, prices)

Require a distinct ticker for every price column before constructing a column map.
"""
function _check_tickers(tickers::Array{String,1}, prices::Array{Float64,2})::Nothing

    # Report both counts so callers can locate a missing price column.
    if length(tickers) != size(prices, 2)
        throw(ArgumentError("tickers has $(length(tickers)) labels but prices has $(size(prices, 2)) columns"));
    end

    # A repeated key would replace the model or column index of the earlier asset.
    if isempty(tickers) || !allunique(tickers)
        throw(ArgumentError("tickers must contain one unique label per column of prices and at least one label"));
    end

    # Every ticker identifies one price history.
    return nothing;
end

"""
    build(model::Type{MySingleIndexDependenceModel}, data::NamedTuple) -> MySingleIndexDependenceModel

Fit a single-index model to the growth rates of several assets. For each asset, we regress its growth rates on the growth rates of the market,
`g_i = α_i + β_i g_m + ε_i`, using ordinary least squares. We keep the residuals of each asset, and we build a hidden Markov model of the market.

### Arguments
- `model::Type{MySingleIndexDependenceModel}`: The type to build
- `data::NamedTuple`: The inputs. The required keys are:
    - `growth_rates::Array{Float64,2}`: The growth rates of the assets, one row per day and one column per asset
    - `market_growth_rates::Array{Float64,1}`: The growth rates of the market. The length must equal the number of rows of `growth_rates`, and the values must not all be equal
    - `number_of_states::Int64`: The number of states of the hidden Markov model of the market
    - `ν::Float64`: The degrees of freedom of the Student-t emission distributions of the market model

### Returns
- `MySingleIndexDependenceModel`: The fitted model

### Optional Arguments
The optional keys of `data` and their defaults are:
- `market_prices::Union{Array{Float64,1},Nothing}`: One more price than there are market growth rates. The price changes must reproduce `market_growth_rates` with the given `rf` and `Δt`. If `nothing`, we rebuild prices from `market_growth_rates`, starting at `100.0`, and fit the market model to the growth rates of the rebuilt prices. Default: `nothing`
- `rf::Float64`: The risk-free rate, per year. Default: `0.0`
- `Δt::Float64`: The time step of the growth rates, in years. Default: `1/252`
- `min_obs::Int64`: The fewest growth rates a state of the market model needs to use its own emission estimates. Default: `2`
- `residual_method::Symbol`: How `sample_dependence` draws the residuals, either `:bootstrap` or `:gaussian`. Default: `:bootstrap`

### Example
```julia
model = JumpHMM.build(JumpHMM.MySingleIndexDependenceModel, (
    growth_rates = G[:, 2:end],
    market_growth_rates = G[:, 1],
    number_of_states = 20,
    ν = 5.0
));
```
"""
function build(model::Type{MySingleIndexDependenceModel}, data::NamedTuple)::MySingleIndexDependenceModel

    # check: every key is one we know -
    _check_keys(data, [:growth_rates, :market_growth_rates, :number_of_states, :ν, :market_prices, :rf, :Δt, :min_obs,
        :residual_method], model);

    # check: the required keys are present -
    if haskey(data, :growth_rates) == false
        throw(ArgumentError("growth_rates is required"));
    end
    if haskey(data, :market_growth_rates) == false
        throw(ArgumentError("market_growth_rates is required"));
    end
    if haskey(data, :number_of_states) == false
        throw(ArgumentError("number_of_states is required"));
    end
    if haskey(data, :ν) == false
        throw(ArgumentError("ν is required"));
    end
    growth_rates = data.growth_rates;
    market_growth_rates = data.market_growth_rates;
    number_of_states = data.number_of_states;
    ν = data.ν;

    # set the optional keys to their defaults, then replace the ones that were given -
    market_prices = nothing;
    rf = 0.0;
    Δt = 1/252;
    min_obs = 2;
    residual_method = :bootstrap;
    if haskey(data, :market_prices) == true
        market_prices = data.market_prices;
    end
    if haskey(data, :rf) == true
        rf = data.rf;
    end
    if haskey(data, :Δt) == true
        Δt = data.Δt;
    end
    if haskey(data, :min_obs) == true
        min_obs = data.min_obs;
    end
    if haskey(data, :residual_method) == true
        residual_method = data.residual_method;
    end

    # check: each value has the type we need -
    _check_type(:growth_rates, growth_rates, Array{Float64,2});
    _check_type(:market_growth_rates, market_growth_rates, Array{Float64,1});
    _check_type(:number_of_states, number_of_states, Int64);
    _check_type(:ν, ν, Float64);
    _check_type(:market_prices, market_prices, Union{Array{Float64,1},Nothing});
    _check_type(:rf, rf, Float64);
    _check_type(:Δt, Δt, Float64);
    _check_type(:min_obs, min_obs, Int64);
    _check_type(:residual_method, residual_method, Symbol);

    # check: the residual method is known, and the market matches the assets -
    if residual_method != :bootstrap && residual_method != :gaussian
        throw(ArgumentError("residual_method must be :bootstrap or :gaussian, got :$(residual_method)"));
    end
    (number_of_days, number_of_assets) = size(growth_rates);
    _check_market_regression(growth_rates, market_growth_rates);

    # Use the same market window for the regression and the market generator.
    if isnothing(market_prices)

        # Preserve the historical round trip through prices when none are supplied.
        market_prices = prices_from_growth_rates(market_growth_rates, 100.0; rf = rf, Δt = Δt);
    elseif length(market_prices) != number_of_days + 1 # each change uses two consecutive prices
        throw(ArgumentError("market_prices must have one more entry than market_growth_rates"));
    end

    # Allow rounding from both the price ratio and annualization of each rate.
    market_changes = excess_growth_rates(market_prices; rf = rf, Δt = Δt);

    # Compare individual dates so one large return cannot hide a mismatch on another day.
    for t ∈ eachindex(market_changes)

        # Allow a few rounding errors in the annualized rate and the risk-free adjustment.
        tolerance = 32 * eps(Float64) * max(inv(Δt), abs(rf), abs(market_growth_rates[t]));

        # Compare corresponding dates up to price conversion error.
        if !isapprox(market_changes[t], market_growth_rates[t]; atol = tolerance, rtol = 0.0)
            throw(ArgumentError("market_prices disagree with market_growth_rates on day $(t)"));
        end
    end

    # Fit the market generator to the checked price changes.
    market_model = build(MyJumpHiddenMarkovModel, (
        growth_rates = market_changes,
        number_of_states = number_of_states,
        ν = ν,
        Δt = Δt,
        min_obs = min_obs
    ));

    # The market mean and variance enter each stock regression.
    market_mean = mean(market_growth_rates);
    market_variance = var(market_growth_rates);

    # regress each asset on the market, and keep the residuals -
    α = Array{Float64,1}(undef, number_of_assets);
    β = Array{Float64,1}(undef, number_of_assets);
    σ_ε = Array{Float64,1}(undef, number_of_assets);
    residuals = Array{Float64,2}(undef, number_of_days, number_of_assets);
    for i ∈ 1:number_of_assets
        asset_growth_rates = growth_rates[:, i];
        β[i] = cov(asset_growth_rates, market_growth_rates) / market_variance;
        α[i] = mean(asset_growth_rates) - β[i] * market_mean;
        residuals[:, i] = asset_growth_rates .- α[i] .- β[i] .* market_growth_rates;
        σ_ε[i] = std(residuals[:, i]);
    end

    # build an empty model, then fill in the fields -
    m = MySingleIndexDependenceModel();
    m.α = α;
    m.β = β;
    m.σ_ε = σ_ε;
    m.residuals = residuals;
    m.residual_method = residual_method;
    m.market_model = market_model;

    # return -
    return m;
end

"""
    build(model::Type{MyHybridSingleIndexDependenceModel}, data::NamedTuple) -> MyHybridSingleIndexDependenceModel

Fit a hybrid single-index model from a matrix of prices. We build a hidden Markov model of the market and one of each other asset,
regress the growth rates of each asset on the growth rates of the market to get `α`, `β`, and `r²`, and fit a copula to the residuals.

### Arguments
- `model::Type{MyHybridSingleIndexDependenceModel}`: The type to build
- `data::NamedTuple`: The inputs. The required keys are:
    - `tickers::Array{String,1}`: A unique label for each column of `prices`. Include `market` and at least one other ticker
    - `prices::Array{Float64,2}`: The prices, one row per day and one column per ticker
    - `market::String`: The ticker of the market
    - `number_of_states::Int64`: The number of states of each hidden Markov model
    - `ν::Float64`: The degrees of freedom of the Student-t emission distributions

### Returns
- `MyHybridSingleIndexDependenceModel`: The fitted model. The tickers of the model are the tickers without the market, in their original order

### Optional Arguments
The optional keys of `data` and their defaults are:
- `copula::Type`: The type of the copula fit to the residuals, a subtype of `AbstractDependenceModel` with `build` and `sample_dependence` methods. Default: `MyStudentTCopulaModel`
- `rf::Float64`: The risk-free rate, per year. Default: `0.0`
- `Δt::Float64`: The time step of the growth rates, in years. Default: `1/252`
- `min_obs::Int64`: The fewest growth rates a state needs to use its own emission estimates. Default: `2`
- `r2_preserve_threshold::Float64`: The threshold in [0, 1] at or above which the model targets the fitted residual variance. Default: `0.80`
- `idiosyncratic_floor::Float64`: The minimum residual share of marginal path variance below the threshold, in [0, 1]. Default: `0.10`

### Example
```julia
model = JumpHMM.build(JumpHMM.MyHybridSingleIndexDependenceModel, (
    tickers = tickers,
    prices = P,
    market = "SPY",
    number_of_states = 20,
    ν = 5.0
));
```
"""
function build(model::Type{MyHybridSingleIndexDependenceModel}, data::NamedTuple)::MyHybridSingleIndexDependenceModel

    # check: every key is one we know -
    _check_keys(data, [:tickers, :prices, :market, :number_of_states, :ν, :copula, :rf, :Δt, :min_obs,
        :r2_preserve_threshold, :idiosyncratic_floor], model);

    # check: the required keys are present -
    if haskey(data, :tickers) == false
        throw(ArgumentError("tickers is required"));
    end
    if haskey(data, :prices) == false
        throw(ArgumentError("prices is required"));
    end
    if haskey(data, :market) == false
        throw(ArgumentError("market is required"));
    end
    if haskey(data, :number_of_states) == false
        throw(ArgumentError("number_of_states is required"));
    end
    if haskey(data, :ν) == false
        throw(ArgumentError("ν is required"));
    end
    tickers = data.tickers;
    prices = data.prices;
    market = data.market;
    number_of_states = data.number_of_states;
    ν = data.ν;

    # set the optional keys to their defaults, then replace the ones that were given -
    copula_type = MyStudentTCopulaModel;
    rf = 0.0;
    Δt = 1/252;
    min_obs = 2;
    r2_preserve_threshold = 0.80;
    idiosyncratic_floor = 0.10;
    if haskey(data, :copula) == true
        copula_type = data.copula;
    end
    if haskey(data, :rf) == true
        rf = data.rf;
    end
    if haskey(data, :Δt) == true
        Δt = data.Δt;
    end
    if haskey(data, :min_obs) == true
        min_obs = data.min_obs;
    end
    if haskey(data, :r2_preserve_threshold) == true
        r2_preserve_threshold = data.r2_preserve_threshold;
    end
    if haskey(data, :idiosyncratic_floor) == true
        idiosyncratic_floor = data.idiosyncratic_floor;
    end

    # check: each value has the type we need, and the copula is one we can fit to the residuals -
    _check_type(:tickers, tickers, Array{String,1});
    _check_type(:prices, prices, Array{Float64,2});
    _check_type(:market, market, String);
    _check_type(:number_of_states, number_of_states, Int64);
    _check_type(:ν, ν, Float64);
    _check_type(:rf, rf, Float64);
    _check_type(:Δt, Δt, Float64);
    _check_type(:min_obs, min_obs, Int64);
    _check_type(:r2_preserve_threshold, r2_preserve_threshold, Float64);
    _check_type(:idiosyncratic_floor, idiosyncratic_floor, Float64);

    # Both hybrid controls describe fractions of variance.
    if !(0.0 <= r2_preserve_threshold <= 1.0)
        throw(ArgumentError("r2_preserve_threshold must be a finite fraction in [0, 1]"));
    end

    # The residual floor cannot exceed the total asset variance.
    if !(0.0 <= idiosyncratic_floor <= 1.0)
        throw(ArgumentError("idiosyncratic_floor must be a finite fraction in [0, 1]"));
    end

    # Allow custom dependence types that supply a residual copula.
    is_copula_type = false;
    if (isa(copula_type, Type) == true)
        is_copula_type = (copula_type <: AbstractDependenceModel);
    end
    if (is_copula_type == false)
        throw(ArgumentError("copula must be a type that is a subtype of AbstractDependenceModel, such as MyStudentTCopulaModel, got $(copula_type)"));
    end

    # check: the tickers match the columns, and the market is one of them -
    number_of_columns = size(prices, 2);
    _check_tickers(tickers, prices);
    market_index = _market_index(tickers, market);
    if market_index == 0
        throw(ArgumentError("the market ticker $(market) is not in tickers"));
    end

    # compute the growth rates of every column, and of the market -
    growth_rates = excess_growth_rates(prices; rf = rf, Δt = Δt);
    market_growth_rates = growth_rates[:, market_index];
    asset_columns = setdiff(1:number_of_columns, [market_index]);
    _check_market_regression(growth_rates[:, asset_columns], market_growth_rates);
    σ_market = std(market_growth_rates);

    # build the hidden Markov model of the market -
    market_model = build(MyJumpHiddenMarkovModel, (
        growth_rates = excess_growth_rates(prices[:, market_index]; rf = rf, Δt = Δt),
        number_of_states = number_of_states,
        ν = ν,
        Δt = Δt,
        min_obs = min_obs
    ));

    # Keep the labels in the same order as the response columns.
    asset_tickers = tickers[asset_columns];
    number_of_assets = length(asset_tickers);

    # initialize -
    marginals = Dict{String,MyJumpHiddenMarkovModel}();
    α = Array{Float64,1}(undef, number_of_assets);
    β = Array{Float64,1}(undef, number_of_assets);
    r² = Array{Float64,1}(undef, number_of_assets);
    μ_asset = zeros(number_of_assets);
    σ²_ε = zeros(number_of_assets);
    residuals = Array{Float64,2}(undef, size(growth_rates, 1), number_of_assets);
    market_mean = mean(market_growth_rates);
    market_variance = var(market_growth_rates);

    # main loop: for each asset, build its hidden Markov model and regress it on the market -
    for k ∈ 1:number_of_assets
        j = asset_columns[k];

        # the hidden Markov model of the asset -
        marginals[asset_tickers[k]] = build(MyJumpHiddenMarkovModel, (
            growth_rates = excess_growth_rates(prices[:, j]; rf = rf, Δt = Δt),
            number_of_states = number_of_states,
            ν = ν,
            Δt = Δt,
            min_obs = min_obs
        ));

        # the regression of the asset on the market -
        asset_growth_rates = growth_rates[:, j];
        asset_mean = mean(asset_growth_rates);
        β[k] = cov(asset_growth_rates, market_growth_rates) / market_variance;
        α[k] = asset_mean - β[k] * market_mean;
        residual = asset_growth_rates .- α[k] .- β[k] .* market_growth_rates;
        residuals[:, k] = residual;

        # Remove the fitted stock location once and retain the residual variance even at zero R².
        μ_asset[k] = asset_mean;
        σ²_ε[k] = var(residual);

        # the R² of the regression: 0.0 if the asset growth rates are constant -
        SS_residual = dot(residual, residual);
        SS_total = dot(asset_growth_rates .- asset_mean, asset_growth_rates .- asset_mean);
        r²[k] = 0.0;
        if SS_total > 0.0
            r²[k] = 1.0 - SS_residual / SS_total;
        end
    end

    # fit the copula to the residuals -
    copula = build(copula_type, (growth_rates = residuals,));

    # build an empty model, then fill in the fields -
    m = MyHybridSingleIndexDependenceModel();
    m.α = α;
    m.β = β;
    m.r² = r²;
    m.σ_market = σ_market;
    m.μ_asset = μ_asset;
    m.σ²_ε = σ²_ε;
    m.marginals = marginals;
    m.copula = copula;
    m.market_model = market_model;
    m.tickers = asset_tickers;
    m.r2_preserve_threshold = r2_preserve_threshold;
    m.idiosyncratic_floor = idiosyncratic_floor;

    # return -
    return m;
end

"""
    build(model::Type{MySectorFactorModel}, data::NamedTuple) -> MySectorFactorModel

Fit a sector factor model from a matrix of prices: `g_i(t) = α_i + β_i(t) g_m(t) + δ_i f_s(t) + ψ_i ε_i(t)`.
We regress the growth rates of each asset on the growth rates of the market to get `α`, `β`, `r²`, and the residuals.
The factor of a sector is the mean residual of its assets (`sector_factors`), and `δ` is the sector loading of each asset (`sector_loadings`).
The own model of each asset is fit to its residual after the sector term (`own_residuals`).

We build a hidden Markov model of the growth rates of the market, of each sector factor, and of each leftover residual. We fit the sector and
own models to level series that start at `100.0` and compound the factor or residual, with `rf = 0`. The residual after the sector term
averages zero in the data, so the own draw is not centered. The scale `ψ` of each own draw follows from `own_variances` and the drift of
`β` (`own_scale`).

### Arguments
- `model::Type{MySectorFactorModel}`: The type to build
- `data::NamedTuple`: The inputs. The required keys are:
    - `tickers::Array{String,1}`: A unique label for each column of `prices`. Include `market` and at least one other ticker
    - `prices::Array{Float64,2}`: The prices, one row per day and one column per ticker
    - `market::String`: The ticker of the market
    - `sector::Array{String,1}`: The sector label of each asset, in the order of the tickers without the market. Every sector needs at least two assets
    - `number_of_states::Int64`: The number of states of each hidden Markov model
    - `ν::Float64`: The degrees of freedom of the Student-t emission distributions

### Returns
- `MySectorFactorModel`: The fitted model. The tickers of the model are the tickers without the market, in their original order

### Optional Arguments
The optional keys of `data` and their defaults are:
- `rf::Float64`: The risk-free rate, per year, used for the growth rates of the prices. Default: `0.0`
- `Δt::Float64`: The time step of the growth rates, in years. Default: `1/252`
- `min_obs::Int64`: The fewest growth rates a state needs to use its own emission estimates. Default: `2`
- `intercept_pull::Float64`: A finite multiplier for each intercept’s distance from the mean, `α = ᾱ + intercept_pull (α̂ - ᾱ)`. A value of `1.0` keeps the fitted intercepts, and `0.0` gives every asset the mean intercept. Default: `1.0`
- `β_halflife::Float64`: The finite positive half-life of the drift of `β`, in trading days. Default: `126.0`
- `β_scale::Union{Array{Float64,1},Nothing}`: The finite nonnegative drift scale of `β` for each asset. If `nothing`, every scale is `0.0`, which keeps `β` fixed. Default: `nothing`
- `market_model::Union{MyJumpHiddenMarkovModel,Nothing}`: A market model to use instead of the one we would fit. Default: `nothing`
- `sector_models::Union{Array{MyJumpHiddenMarkovModel,1},Nothing}`: The sector models to use instead of the ones we would fit, one per sector, in sorted label order. Default: `nothing`
- `own_models::Union{Array{MyJumpHiddenMarkovModel,1},Nothing}`: The own models to use instead of the ones we would fit, one per asset, in asset order. Default: `nothing`

### Example
```julia
model = JumpHMM.build(JumpHMM.MySectorFactorModel, (
    tickers = tickers,
    prices = P,
    market = "SPY",
    sector = sector,
    number_of_states = 20,
    ν = 5.0
));
```
"""
function build(model::Type{MySectorFactorModel}, data::NamedTuple)::MySectorFactorModel

    # check: every key is one we know -
    _check_keys(data, [:tickers, :prices, :market, :sector, :number_of_states, :ν, :rf, :Δt, :min_obs, :intercept_pull,
        :β_halflife, :β_scale, :market_model, :sector_models, :own_models], model);

    # check: the required keys are present -
    if haskey(data, :tickers) == false
        throw(ArgumentError("tickers is required"));
    end
    if haskey(data, :prices) == false
        throw(ArgumentError("prices is required"));
    end
    if haskey(data, :market) == false
        throw(ArgumentError("market is required"));
    end
    if haskey(data, :sector) == false
        throw(ArgumentError("sector is required"));
    end
    if haskey(data, :number_of_states) == false
        throw(ArgumentError("number_of_states is required"));
    end
    if haskey(data, :ν) == false
        throw(ArgumentError("ν is required"));
    end
    tickers = data.tickers;
    prices = data.prices;
    market = data.market;
    sector = data.sector;
    number_of_states = data.number_of_states;
    ν = data.ν;

    # set the optional keys to their defaults, then replace the ones that were given -
    rf = 0.0;
    Δt = 1/252;
    min_obs = 2;
    intercept_pull = 1.0;
    β_halflife = 126.0;
    β_scale = nothing;
    market_model = nothing;
    sector_models = nothing;
    own_models = nothing;
    if haskey(data, :rf) == true
        rf = data.rf;
    end
    if haskey(data, :Δt) == true
        Δt = data.Δt;
    end
    if haskey(data, :min_obs) == true
        min_obs = data.min_obs;
    end
    if haskey(data, :intercept_pull) == true
        intercept_pull = data.intercept_pull;
    end
    if haskey(data, :β_halflife) == true
        β_halflife = data.β_halflife;
    end
    if haskey(data, :β_scale) == true
        β_scale = data.β_scale;
    end
    if haskey(data, :market_model) == true
        market_model = data.market_model;
    end
    if haskey(data, :sector_models) == true
        sector_models = data.sector_models;
    end
    if haskey(data, :own_models) == true
        own_models = data.own_models;
    end

    # check: each value has the type we need, before any fitting -
    _check_type(:tickers, tickers, Array{String,1});
    _check_type(:prices, prices, Array{Float64,2});
    _check_type(:market, market, String);
    _check_type(:sector, sector, Array{String,1});
    _check_type(:number_of_states, number_of_states, Int64);
    _check_type(:ν, ν, Float64);
    _check_type(:rf, rf, Float64);
    _check_type(:Δt, Δt, Float64);
    _check_type(:min_obs, min_obs, Int64);
    _check_type(:intercept_pull, intercept_pull, Float64);
    _check_type(:β_halflife, β_halflife, Float64);
    _check_type(:β_scale, β_scale, Union{Array{Float64,1},Nothing});
    _check_type(:market_model, market_model, Union{MyJumpHiddenMarkovModel,Nothing});
    _check_type(:sector_models, sector_models, Union{Array{MyJumpHiddenMarkovModel,1},Nothing});
    _check_type(:own_models, own_models, Union{Array{MyJumpHiddenMarkovModel,1},Nothing});

    # Required HMM settings also apply when every generator is supplied.
    if number_of_states < 1 || min_obs < 2 || !isfinite(ν) || ν <= 0.0
        throw(ArgumentError("number_of_states must be positive, min_obs at least 2 and ν finite and positive"));
    end

    # A nonfinite pull would invalidate all fitted intercepts.
    if !isfinite(intercept_pull)
        throw(ArgumentError("intercept_pull must be finite"));
    end

    # check: the tickers match the columns, and the market is one of them -
    number_of_columns = size(prices, 2);
    _check_tickers(tickers, prices);
    market_index = _market_index(tickers, market);
    if market_index == 0
        throw(ArgumentError("the market ticker $(market) is not in tickers"));
    end

    # the assets are every column except the market -
    asset_columns = Array{Int64,1}();
    for j ∈ 1:number_of_columns
        if j != market_index
            push!(asset_columns, j);
        end
    end
    asset_tickers = tickers[asset_columns];
    number_of_assets = length(asset_tickers);

    # check: one sector label and one drift scale per asset. No drift scales means zeros, a fixed β -
    if length(sector) != number_of_assets
        throw(ArgumentError("sector has $(length(sector)) labels but there are $(number_of_assets) assets"));
    end
    if isnothing(β_scale) == true
        β_scale = zeros(number_of_assets);
    end
    _check_sector_drift(β_halflife, β_scale, number_of_assets);

    # compute the growth rates of every column, then split off the market and the assets -
    all_growth_rates = excess_growth_rates(prices; rf = rf, Δt = Δt);
    market_growth_rates = all_growth_rates[:, market_index];
    growth_rates = all_growth_rates[:, asset_columns];
    _check_market_regression(growth_rates, market_growth_rates);

    # regress each asset on the market with ordinary least squares, and keep the residuals -
    X = hcat(ones(length(market_growth_rates)), market_growth_rates);
    α̂ = zeros(number_of_assets);
    β̂ = zeros(number_of_assets);
    r² = zeros(number_of_assets);
    E = similar(growth_rates);
    for i ∈ 1:number_of_assets
        coefficients = X \ growth_rates[:, i];
        α̂[i] = coefficients[1];
        β̂[i] = coefficients[2];
        E[:, i] = growth_rates[:, i] .- X * coefficients;
        r²[i] = 1 - var(E[:, i]) / var(growth_rates[:, i]);
    end

    # the sector factors and loadings. These throw for a sector with one asset, or a covariance that is not positive -
    sf = sector_factors(E, sector);
    δ = sector_loadings(E, sector);

    # the position of the sector of each asset in the sorted labels -
    sector_index = zeros(Int64, number_of_assets);
    for i ∈ 1:number_of_assets
        for s ∈ eachindex(sf.sectors)
            if sf.sectors[s] == sector[i]
                sector_index[i] = s;
            end
        end
    end

    # the residual each asset has left after its sector term, and the variances that size its own draw -
    U = own_residuals(E, sf.F, δ, sector_index);
    variances = own_variances(E, sf.F, U, δ, sector_index; tickers = asset_tickers);
    σ²_m = var(market_growth_rates);
    μ_m = mean(market_growth_rates);

    # the intercepts, pulled toward their mean by intercept_pull -
    ᾱ = mean(α̂);
    α = ᾱ .+ intercept_pull .* (α̂ .- ᾱ);

    # A finite but excessive pull can still overflow the fitted intercepts.
    if !all(isfinite, α)
        throw(ArgumentError("intercept_pull must give finite intercepts"));
    end

    # check: given models come one per asset and one per sector -
    if isnothing(own_models) == false
        if length(own_models) != number_of_assets
            throw(ArgumentError("own_models has $(length(own_models)) models but there are $(number_of_assets) assets"));
        end
    end
    if isnothing(sector_models) == false
        if length(sector_models) != length(sf.sectors)
            throw(ArgumentError("sector_models has $(length(sector_models)) models but there are $(length(sf.sectors)) sectors"));
        end
    end

    # the market model: use the given one, or fit one to the market prices -
    if isnothing(market_model) == true
        market_model = build(MyJumpHiddenMarkovModel, (
            growth_rates = excess_growth_rates(prices[:, market_index]; rf = rf, Δt = Δt),
            number_of_states = number_of_states,
            ν = ν,
            Δt = Δt,
            min_obs = min_obs
        ));
    end

    # compound each sector factor into a level series that starts at 100.0. We fit each sector model to the growth rates of
    # its level series. This round trip is redundant, but it keeps the numbers equal to the earlier version -
    sector_levels = 100.0 .* exp.(vcat(zeros(1, size(sf.F, 2)), cumsum(sf.F .* Δt; dims = 1)));

    # the sector models: copy the given list, or fit one model to each sector level series, with rf = 0 -
    if isnothing(sector_models) == false
        sector_models = copy(sector_models);
    else
        sector_models = Array{MyJumpHiddenMarkovModel,1}();
        for s ∈ eachindex(sf.sectors)
            sector_model = build(MyJumpHiddenMarkovModel, (
                growth_rates = excess_growth_rates(sector_levels[:, s]; rf = 0.0, Δt = Δt),
                number_of_states = number_of_states,
                ν = ν,
                Δt = Δt,
                min_obs = min_obs
            ));
            push!(sector_models, sector_model);
        end
    end

    # compound each leftover residual into a level series that starts at 100.0, the same way -
    own_levels = 100.0 .* exp.(vcat(zeros(1, size(U, 2)), cumsum(U .* Δt; dims = 1)));

    # the own models: copy the given list, or fit one model to each own level series, with rf = 0 -
    if isnothing(own_models) == false
        own_models = copy(own_models);
    else
        own_models = Array{MyJumpHiddenMarkovModel,1}();
        for i ∈ 1:number_of_assets
            own_model = build(MyJumpHiddenMarkovModel, (
                growth_rates = excess_growth_rates(own_levels[:, i]; rf = 0.0, Δt = Δt),
                number_of_states = number_of_states,
                ν = ν,
                Δt = Δt,
                min_obs = min_obs
            ));
            push!(own_models, own_model);
        end
    end

    # the scale of each own draw under this drift of β -
    ψ = zeros(number_of_assets);
    for i ∈ 1:number_of_assets
        σ²_drift = drift_variance(β_halflife, β_scale[i]) * (σ²_m + μ_m^2); # second moment of the market
        ψ[i] = own_scale(variances.σ²_own[i], variances.σ²_u[i], σ²_drift; ticker = asset_tickers[i]);
    end

    # build an empty model, then fill in the fields -
    m = MySectorFactorModel();
    m.tickers = asset_tickers;
    m.sector = copy(sector);
    m.sectors = sf.sectors;
    m.sector_index = sector_index;
    m.α = α;
    m.β = β̂;
    m.δ = δ;
    m.r² = r²;
    m.ψ = ψ;
    m.σ²_own = variances.σ²_own;
    m.σ²_u = variances.σ²_u;
    m.σ²_m = σ²_m;
    m.μ_m = μ_m;
    m.β_halflife = β_halflife;
    m.β_scale = copy(β_scale);
    m.market_model = market_model;
    m.sector_models = sector_models;
    m.own_models = own_models;
    m.sector_levels = sector_levels;
    m.own_levels = own_levels;

    # return -
    return m;
end

"""
    build(model::Type{MyPortfolioModel}, data::NamedTuple) -> MyPortfolioModel

Fit a portfolio of assets from price histories. The default general factor model fits generators to shared factors
and stock-specific residuals. A portfolio built with a market factor stores the nonmarket assets in `tickers`.

### Arguments
- `model::Type{MyPortfolioModel}`: The type to build
- `data::NamedTuple`: The inputs. The required keys are:
    - `tickers::Array{String,1}`: A unique label for each column of `prices`
    - `prices::Array{Float64,2}`: The prices, one row per day and one column per ticker
    - `number_of_states::Int64`: The number of states of each hidden Markov model
    - `ν::Float64`: The degrees of freedom of the Student-t emission distributions

### Returns
- `MyPortfolioModel`: The fitted model

### Optional Arguments
The optional keys of `data` and their defaults are:
- `dependence::Type`: Default: `MyGeneralFactorModel`. Other choices are the Gaussian, Student-t and vine copulas, the single-index and hybrid single-index models, and `MySectorFactorModel`.
- `economic_factors`: Optional days-by-factors matrix for the general factor model, aligned to price changes.
- `cholesky_step`: Mix the general model's factor paths with their fitted Cholesky factor. Default: true.
- `hmm_options`: Jump and replay settings for the general factor model (ϵ, λ, p_neg, N_tail, N_buffer, p_replay and N_recall).
- `replay`, `replay_options`, `reversal`: Give the generators of the general factor model a tuned replay buffer and a reversal term. See the build of `MyGeneralFactorModel`. Default: `false` for `replay` and `reversal`
- `market::String`: The ticker of the market. The default general factor model requires it. It is required for the single-index, hybrid, and sector factor models, and it must be in `tickers`. Default: `""`
- `rf::Float64`: The risk-free rate, per year, used for the growth rates of the prices. Default: `0.0`
- `Δt::Float64`: The time step of the growth rates, in years. Default: `1/252`
- `min_obs::Int64`: The fewest growth rates a state needs to use its own emission estimates. Default: `2`
- `residual_method::Symbol`: How a single-index model draws the residuals, either `:bootstrap` or `:gaussian`. Default: `:bootstrap`
- `sector::Array{String,1}`: One label per ticker except the market. Required for the sector factor model and optional for the general factor model. Default: `String[]`
- `sector_options::NamedTuple`: Optional settings for the sector factor model only, such as `(β_halflife = 63.0,)`. All required inputs belong at the portfolio level. Default: `NamedTuple()`

### Example
```julia
portfolio = JumpHMM.build(JumpHMM.MyPortfolioModel, (
    tickers = tickers,
    prices = P,
    dependence = JumpHMM.MyStudentTCopulaModel,
    number_of_states = 20,
    ν = 5.0
));
```
"""
function build(model::Type{MyPortfolioModel}, data::NamedTuple)::MyPortfolioModel

    # Check the top-level keys before reading the model-specific options.
    _check_keys(data, [:tickers, :prices, :dependence, :number_of_states, :ν, :market, :rf, :Δt, :min_obs, :residual_method,
        :sector, :sector_options, :economic_factors, :cholesky_step, :hmm_options, :replay, :replay_options, :reversal], model);

    # check: the required keys are present -
    if haskey(data, :tickers) == false
        throw(ArgumentError("tickers is required"));
    end
    if haskey(data, :prices) == false
        throw(ArgumentError("prices is required"));
    end
    if haskey(data, :number_of_states) == false
        throw(ArgumentError("number_of_states is required"));
    end
    if haskey(data, :ν) == false
        throw(ArgumentError("ν is required"));
    end
    tickers = data.tickers;
    prices = data.prices;
    dependence = get(data, :dependence, MyGeneralFactorModel);
    number_of_states = data.number_of_states;
    ν = data.ν;

    # set the optional keys to their defaults, then replace the ones that were given -
    market = "";
    rf = 0.0;
    Δt = 1/252;
    min_obs = 2;
    residual_method = :bootstrap;
    sector = String[];
    sector_options = NamedTuple();
    if haskey(data, :market) == true
        market = data.market;
    end
    if haskey(data, :rf) == true
        rf = data.rf;
    end
    if haskey(data, :Δt) == true
        Δt = data.Δt;
    end
    if haskey(data, :min_obs) == true
        min_obs = data.min_obs;
    end
    if haskey(data, :residual_method) == true
        residual_method = data.residual_method;
    end
    if haskey(data, :sector) == true
        sector = data.sector;
    end
    if haskey(data, :sector_options) == true
        sector_options = data.sector_options;
    end

    # check: the dependence model is given as a type, such as MyGaussianCopulaModel, and not as a model -
    if (isa(dependence, Type) == false)
        throw(ArgumentError("dependence must be a type, such as JumpHMM.MyGaussianCopulaModel, got a value of type $(typeof(dependence))"));
    end

    # check: each value has the type we need, before any fitting -
    _check_type(:tickers, tickers, Array{String,1});
    _check_type(:prices, prices, Array{Float64,2});
    _check_type(:number_of_states, number_of_states, Int64);
    _check_type(:ν, ν, Float64);
    _check_type(:market, market, String);
    _check_type(:rf, rf, Float64);
    _check_type(:Δt, Δt, Float64);
    _check_type(:min_obs, min_obs, Int64);
    _check_type(:residual_method, residual_method, Symbol);
    _check_type(:sector, sector, Array{String,1});
    _check_type(:sector_options, sector_options, NamedTuple);

    # check: one ticker for each column of prices -
    number_of_columns = size(prices, 2);
    _check_tickers(tickers, prices);

    # check: the dependence type is one we know, and the market and sector labels it needs are given -
    is_copula = (dependence <: MyGaussianCopulaModel) || (dependence <: MyStudentTCopulaModel) || (dependence <: MyVineCopulaModel);
    is_single_index = dependence <: MySingleIndexDependenceModel;
    is_hybrid = dependence <: MyHybridSingleIndexDependenceModel;
    is_sector = dependence <: MySectorFactorModel;
    is_general = dependence == MyGeneralFactorModel;
    if !is_general && any(k -> haskey(data, k), (:economic_factors, :cholesky_step, :hmm_options, :replay, :replay_options, :reversal))
        throw(ArgumentError("economic_factors, cholesky_step, hmm_options, replay, replay_options and reversal require MyGeneralFactorModel"))
    end

    # A sector fit may override optional parameters but must use the portfolio's assets and price columns.
    if haskey(data, :sector_options) && !is_sector
        throw(ArgumentError("sector_options requires MySectorFactorModel"));
    end

    # Only optional sector settings may override the inputs passed by the wrapper.
    allowed = (:rf, :Δt, :min_obs, :intercept_pull, :β_halflife, :β_scale, :market_model, :sector_models, :own_models);

    # Check the nested overrides before merging the portfolio settings.
    for key ∈ keys(sector_options)

        # Name the nested key because a required key like market is valid at the top level.
        if key ∉ allowed
            throw(ArgumentError("sector_options does not accept $(key). Allowed keys are $(join(allowed, ", "))"));
        end
    end

    # Only the two factor models assign sector labels to stocks.
    if haskey(data, :sector) && !(is_general || is_sector)
        throw(ArgumentError("sector requires MyGeneralFactorModel or MySectorFactorModel"));
    end

    # The hybrid fit uses a copula for its residuals.
    if haskey(data, :residual_method) && !is_single_index
        throw(ArgumentError("residual_method requires MySingleIndexDependenceModel"));
    end

    # Check the dependence type before dispatching to a model builder.
    if (is_copula || is_single_index || is_hybrid || is_sector || is_general) == false
        throw(ArgumentError("unsupported dependence model: $(dependence)"));
    end
    if (is_single_index || is_hybrid || is_sector || is_general) == true
        if isempty(market) == true
            throw(ArgumentError("market is required for $(dependence)"));
        end
    end
    if is_sector == true
        if isempty(sector) == true
            throw(ArgumentError("sector (one label for each ticker except the market) is required for $(dependence)"));
        end
    end

    # the column of each ticker in the price matrix. We size the dictionary before we fill it, because the order of its keys depends on its size -
    tickers_map = Dict{String,Int64}();
    sizehint!(tickers_map, number_of_columns);
    for j ∈ 1:number_of_columns
        tickers_map[tickers[j]] = j;
    end

    # build an empty model, and fill in the fields that every dependence type shares -
    m = MyPortfolioModel();
    m.tickers_map = tickers_map;
    m.market_ticker = market;
    m.rf = rf;
    m.Δt = Δt;

    # The general factor model takes aligned growth rates. Economic factors are already transformed.
    if is_general
        market_index = _market_index(tickers, market)

        # Identify the market before extracting the stock columns.
        if market_index == 0
            throw(ArgumentError("tickers must be unique and include the named market"))
        end
        if size(prices, 1) < 3 || length(tickers) < 2 || !isfinite(rf) || !isfinite(Δt) || Δt <= 0
            throw(ArgumentError("supply at least three price dates, a market, one or more assets, positive finite prices and Δt, and finite rf"))
        end
        for j in axes(prices, 2)
            series = view(prices, :, j)
            start = _history_start(series, 3)
            if (j == market_index && start != 1) || minimum(view(series, start:length(series))) <= 0
                throw(ArgumentError("the market must cover every price date and observed prices must be positive"))
            end
        end
        columns = findall(!=(market_index), eachindex(tickers))
        G = excess_growth_rates(prices; rf = rf, Δt = Δt)
        options = get(data, :hmm_options, NamedTuple())
        _check_type(:hmm_options, options, NamedTuple)
        _check_keys(options, [:ϵ, :λ, :p_neg, :N_tail, :N_buffer, :p_replay, :N_recall], model)
        options = merge(options, (number_of_states = number_of_states, ν = ν, Δt = Δt, min_obs = min_obs))
        m.dependence = build(MyGeneralFactorModel, (growth_rates = G[:, columns], market_growth_rates = G[:, market_index],
            sector = sector, economic_factors = get(data, :economic_factors, zeros(size(G, 1), 0)),
            cholesky_step = get(data, :cholesky_step, true), hmm_options = options, replay = get(data, :replay, false),
            replay_options = get(data, :replay_options, NamedTuple()), reversal = get(data, :reversal, false)))
        m.tickers = tickers[columns]
        m.marginals = Dict{String,MyJumpHiddenMarkovModel}()
        for (i, ticker) in enumerate(m.tickers)
            if !isnothing(m.dependence.own_models[i])
                m.marginals[ticker] = m.dependence.own_models[i]
            end
        end
    end

    # copula: a hidden Markov model for each asset, then a copula fit to the growth rates of all the assets -
    if is_copula == true

        # A copula needs a complete panel of observed prices on matching dates.
        if size(prices, 1) < 3 || !all(isfinite, prices) || minimum(prices) <= 0 || !isfinite(Δt) || Δt <= 0 || !isfinite(rf)
            throw(ArgumentError("supply at least three dates of positive finite copula prices, positive finite Δt and finite rf"));
        end

        # Fit each marginal to its own column before fitting dependence.
        marginals = Dict{String,MyJumpHiddenMarkovModel}();
        for j ∈ 1:number_of_columns
            marginals[tickers[j]] = build(MyJumpHiddenMarkovModel, (
                growth_rates = excess_growth_rates(prices[:, j]; rf = rf, Δt = Δt),
                number_of_states = number_of_states,
                ν = ν,
                Δt = Δt,
                min_obs = min_obs
            ));
        end
        growth_rates = excess_growth_rates(prices; rf = rf, Δt = Δt);
        m.tickers = copy(tickers);
        m.marginals = marginals;
        m.dependence = build(dependence, (growth_rates = growth_rates,));

        # a copula portfolio has no market, so the stored market ticker is empty -
        m.market_ticker = "";
    end

    # single index: the single-index model, then a hidden Markov model for each asset except the market -
    if is_single_index == true
        market_index = _market_index(tickers, market);
        if market_index == 0
            throw(ArgumentError("the market ticker $(market) is not in tickers"));
        end
        asset_columns = Array{Int64,1}();
        for j ∈ 1:number_of_columns
            if j != market_index
                push!(asset_columns, j);
            end
        end
        growth_rates = excess_growth_rates(prices; rf = rf, Δt = Δt);
        dependence_model = build(dependence, (
            growth_rates = growth_rates[:, asset_columns],
            market_growth_rates = growth_rates[:, market_index],
            market_prices = prices[:, market_index],
            number_of_states = number_of_states,
            ν = ν,
            rf = rf,
            Δt = Δt,
            min_obs = min_obs,
            residual_method = residual_method
        ));
        marginals = Dict{String,MyJumpHiddenMarkovModel}();
        for j ∈ asset_columns
            marginals[tickers[j]] = build(MyJumpHiddenMarkovModel, (
                growth_rates = excess_growth_rates(prices[:, j]; rf = rf, Δt = Δt),
                number_of_states = number_of_states,
                ν = ν,
                Δt = Δt,
                min_obs = min_obs
            ));
        end
        m.tickers = tickers[asset_columns];
        m.marginals = marginals;
        m.dependence = dependence_model;
    end

    # hybrid single index: the model holds the hidden Markov models of the assets, and the portfolio shares them -
    if is_hybrid == true
        dependence_model = build(dependence, (
            tickers = tickers,
            prices = prices,
            market = market,
            number_of_states = number_of_states,
            ν = ν,
            rf = rf,
            Δt = Δt,
            min_obs = min_obs
        ));
        m.tickers = dependence_model.tickers;
        m.marginals = dependence_model.marginals;
        m.dependence = dependence_model;
    end

    # sector factor: the model holds the own models, so the marginals are the own models in the order of the tickers -
    if is_sector == true
        sector_data = merge((
            tickers = tickers,
            prices = prices,
            market = market,
            sector = sector,
            number_of_states = number_of_states,
            ν = ν,
            rf = rf,
            Δt = Δt,
            min_obs = min_obs
        ), sector_options);
        dependence_model = build(dependence, sector_data);

        # the own model of each asset. We size the dictionary before we fill it, because the order of its keys sets which model
        # draws first when the portfolio is tuned or validated without a seed -
        marginals = Dict{String,MyJumpHiddenMarkovModel}();
        sizehint!(marginals, length(dependence_model.tickers));
        for i ∈ eachindex(dependence_model.tickers)
            marginals[dependence_model.tickers[i]] = dependence_model.own_models[i];
        end
        m.tickers = dependence_model.tickers;
        m.marginals = marginals;
        m.dependence = dependence_model;

        # sector_options can replace rf and Δt, so the portfolio stores the values that the sector build used -
        m.rf = sector_data.rf;
        m.Δt = sector_data.Δt;
    end

    # return -
    return m;
end

"""
    build(::Type{MyGeneralFactorModel}, data::NamedTuple)

Identify the shared factors and fit a jump HMM to each factor coordinate and
each nonzero stock-specific residual. Supply `growth_rates` (days by assets)
and `market_growth_rates` (one per day). Leading NaNs mark dates before a stock's history begins.
Stock regressions and residual generators use each stock's observed dates, and daily sector means
use the members present that day. The market and economic series must cover all dates. Optional `economic_factors` has one
column per aligned series. Optional `sector` has one label per asset.
Omitting either block fits the corresponding reduced model. By default,
`cholesky_step=true` whitens the shared factors before fitting. Setting it
to false fits each shared factor directly.

Use `hmm_options` for the single-series build settings. The defaults are
100 states, ν = 5, ϵ = 0.0001, λ = 100 and Δt = 1/252 year. Supply annualized
log growth rates when compounding prices with the sampling method.

Set `replay=true` to give every generator a replay buffer whose length and probability
`tune_replay` chooses from that generator's training series. `replay_options` passes
`N_range`, `p_range`, `number_of_paths`, `acf_lags` and `seed` to the search. The seed
defaults to 5660. Each generator uses a separate tuning stream derived from the seed and its index. Pass `nothing` to leave the streams unseeded. The searches run on the available
threads, and each search keeps the recall error `N_recall` set in `hmm_options`. Set `reversal=true` to fit each generator to the shocks left after
`estimate_reversal`. The factor coordinates share one pull and decay, and the
stock-specific residuals share another. Both keys default to `false`.

```julia
model = JumpHMM.build(JumpHMM.MyGeneralFactorModel, (
    growth_rates = G, market_growth_rates = market, sector = labels, economic_factors = x))
```
"""
function build(model::Type{MyGeneralFactorModel}, data::NamedTuple)::MyGeneralFactorModel
    _check_keys(data, [:growth_rates, :market_growth_rates, :economic_factors, :sector,
        :cholesky_step, :hmm_options, :replay, :replay_options, :reversal], model)
    if !haskey(data, :growth_rates) || !haskey(data, :market_growth_rates)
        throw(ArgumentError("growth_rates and market_growth_rates are required"))
    end
    G = data.growth_rates
    market = data.market_growth_rates
    _check_type(:growth_rates, G, Matrix{Float64})
    _check_type(:market_growth_rates, market, Vector{Float64})
    days, assets = size(G)
    x = get(data, :economic_factors, zeros(days, 0))
    sector = get(data, :sector, String[])
    whiten = get(data, :cholesky_step, true)
    _check_type(:economic_factors, x, Matrix{Float64})
    _check_type(:sector, sector, Vector{String})
    _check_type(:cholesky_step, whiten, Bool)
    if assets < 1 || days < 2 || length(market) != days || size(x, 1) != days
        throw(ArgumentError("supply at least one asset and two aligned days for all series"))
    end
    if !all(isfinite, market) || !all(isfinite, x)
        throw(ArgumentError("the market and economic factors must be finite on every date"))
    end
    if !isempty(sector) && (length(sector) != assets || any(isempty, sector))
        throw(ArgumentError("sector must give one nonempty label per asset"))
    end
    options = get(data, :hmm_options, NamedTuple())
    _check_type(:hmm_options, options, NamedTuple)
    _check_keys(options, [:number_of_states, :ν, :ϵ, :λ, :p_neg, :N_tail, :Δt, :min_obs, :N_buffer, :p_replay, :N_recall], model)
    use_replay = get(data, :replay, false)
    use_reversal = get(data, :reversal, false)
    replay_options = get(data, :replay_options, NamedTuple())
    _check_type(:replay, use_replay, Bool)
    _check_type(:reversal, use_reversal, Bool)
    _check_type(:replay_options, replay_options, NamedTuple)
    _check_keys(replay_options, [:N_range, :p_range, :number_of_paths, :acf_lags, :seed], model)
    settings = merge((number_of_states = 100, ν = 5.0, ϵ = 1e-4, λ = 100.0, Δt = 1/252), options)
    # Reject unused options and invalid seeds before starting threaded searches.
    if !use_replay && !isempty(replay_options)
        throw(ArgumentError("replay_options requires replay=true"))
    end
    seed = get(replay_options, :seed, 5660)

    # Validate the seed before launching worker tasks.
    if !(seed isa Union{Nothing,Int})
        throw(ArgumentError("replay seed must be an integer or nothing"))
    end
    if !isfinite(settings.Δt) || settings.Δt <= 0 || get(settings, :min_obs, 2) < 2
        throw(ArgumentError("Δt must be positive and finite and min_obs must be at least two"))
    end

    # Fit the market and economic loadings together. Each right-hand side is one stock.
    X = hcat(ones(days), market, x)
    starts = [_history_start(col, 2) for col in eachcol(G)]
    Θ, E = _fit_factor_loadings(X, G, starts)

    # Average the residuals by sector, then regress every stock on every sector.
    sectors = String[]
    F = zeros(days, 0)
    Δ = zeros(0, assets)
    U = E
    if !isempty(sector)
        sf = _available_sector_factors(E, sector, starts)
        sectors, F = sf.sectors, sf.F

        # Compare each sector mean with its source data before regressing on it.
        for (j, label) in enumerate(sectors)
            scale = 0.0

            # Match each member to its own observed history.
            for i in _sector_members(sector, label)
                rows = starts[i]:days
                scale = max(scale, norm(view(G, rows, i)), norm(view(E, rows, i)))
            end

            # A sector made only of cancellation error has no identified loading.
            if norm(view(F, :, j)) <= 32 * eps(Float64) * scale
                throw(ArgumentError("sector $label has no measurable residual variation"))
            end
        end
        Δ, U = _fit_factor_loadings(F, E, starts)
    end

    # Independent draws in the fitted coordinates are mixed back by the sampler.
    Y = hcat(market, x, F)
    μ = zeros(size(Y, 2))
    A = Matrix{Float64}(I, size(Y, 2), size(Y, 2))
    Z = Y
    if whiten
        μ = vec(mean(Y; dims = 1))
        A, Z = _whiten_factors(Y .- μ')
    end

    # Collect the training series of every generator. A residual explained to roundoff has none.
    factor_series = [Z[:, j] for j in axes(Z, 2)]
    own_series = Vector{Float64}[]
    own_assets = Int[]
    for i in axes(U, 2)
        rows = starts[i]:days
        residual = U[rows, i]
        if norm(residual) <= 32 * eps(Float64) * norm(view(G, rows, i))
            U[rows, i] .= 0.0
        else
            push!(own_series, residual)
            push!(own_assets, i)
        end
    end

    # Fit the reversal of the factors together and of the residuals together, and keep the shocks.
    factor_reversals = Vector{Union{Nothing,MyReversalModel}}(nothing, length(factor_series))
    own_reversals = Vector{Union{Nothing,MyReversalModel}}(nothing, assets)
    if use_reversal
        factor_reversals .= estimate_reversal(factor_series)
        factor_series = [remove_reversal(factor_reversals[j], factor_series[j]) for j in eachindex(factor_series)]
        if !isempty(own_series)
            own_reversals[own_assets] .= estimate_reversal(own_series)
            own_series = [remove_reversal(own_reversals[own_assets[k]], own_series[k]) for k in eachindex(own_series)]
        end
    end

    # Fit one generator to each series, and give it a replay buffer if asked.
    series = vcat(factor_series, own_series)
    generators = [build(MyJumpHiddenMarkovModel, merge(settings, (growth_rates = g,))) for g in series]
    if use_replay
        N_range = get(replay_options, :N_range, [5, 10, 21, 42, 63, 126])
        p_range = get(replay_options, :p_range, [0.0, 0.2, 0.4, 0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95])
        number_of_paths = get(replay_options, :number_of_paths, 40)
        acf_lags = get(replay_options, :acf_lags, 126)

        # Assign streams by generator index so scheduling cannot change a seeded fit.
        Threads.@threads for k in eachindex(generators)
            generators[k] = tune_replay(generators[k], series[k]; N_range = N_range, p_range = p_range,
                number_of_paths = number_of_paths, acf_lags = acf_lags, seed = _replay_seed(seed, k))
        end
    end
    factor_models = generators[1:length(factor_series)]
    own_models = Vector{Union{Nothing,MyJumpHiddenMarkovModel}}(nothing, assets)
    own_models[own_assets] .= generators[length(factor_series)+1:end]
    return MyGeneralFactorModel(sectors, Θ, Δ, μ, A, Z, U, factor_models, own_models, settings.Δt, factor_reversals, own_reversals)
end
