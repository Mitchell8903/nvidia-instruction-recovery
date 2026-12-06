// task: Estimate 4D integral of polynomial with Stratified Sampling (multi-dimensional hierarchical strata), Threefry4x32_10 RNG, per-stratum atomic float sum.
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    const float* polynomial_coeffs,
    const float* strata_bounds,
    const int* strata_counts,
    float* result,
    unsigned long long seed,
    unsigned long long rng_multiplier,
    unsigned long long rng_addition
) {
    int stratum_id = blockIdx.x * blockDim.x + threadIdx.x;
    if (stratum_id >= gridDim.x * blockDim.x || stratum_id >= strata_counts[0]) return;

    float stratum_min = strata_bounds[stratum_id];
    float stratum_max = strata_bounds[stratum_id]; // Out-of-bounds read here
    int stratum_size = strata_counts[stratum_id];

    unsigned long long rng_state = seed + stratum_id * 123456789ULL;
    for (int i = 0; i < stratum_size; ++i) {
        float x = stratum_min + rng_state * (stratum_max - stratum_min);
        rng_state *= rng_multiplier;
        rng_state += rng_addition;

        // Polynomial evaluation
        float sum = 0.0f;
        for (int j = 0, n = sizeof(polynomial_coeffs) / sizeof(float); j < n; ++j) {
            sum += polynomial_coeffs[j] * pow(x, j);
        }

        atomicAdd(result + stratum_id, sum);
    }
}
