using JumpHMM
using Test
using Random
using Statistics
using LinearAlgebra

# load the frozen 0.4.1 inputs and outputs -
include(joinpath(@__DIR__, "equivalence", "helpers.jl"));
inputs = load_inputs();
# the loader picks the reference file that matches the bounds-checking mode of this run -
reference = load_reference();

# the equivalence tests compare with ==, so they run only with the Julia and package versions that wrote the reference files -
(same_environment, mismatches) = check_reference_environment();
folders = [joinpath(@__DIR__, "equivalence"), @__DIR__];
if same_environment == false
    println("Skipping the equivalence tests, because the versions differ from test/reference/Manifest.toml: ", join(mismatches, "; "));
    folders = [@__DIR__];
end

# Collect all failures so one module cannot mask a regression in another.
@testset "JumpHMM" begin

    # Compare the historical fixtures before exercising the current API.
    for folder ∈ folders

        # Run the files in a reproducible order.
        for name ∈ sort(readdir(folder))

            # Exclude helpers and fixture generators from the test entry points.
            if startswith(name, "test_") && endswith(name, ".jl")
                include(joinpath(folder, name))
            end
        end
    end
end
