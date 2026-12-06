// task: Evaluate double fitness for constrained problem with exterior penalty method.
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   x - input vector of floats, n - size of x, lower_bounds - array of lower bounds, upper_bounds - array of upper bounds, p - penalty parameter
// bounds: 0 <= n <= 1024, lower_bounds[i] <= x[i] <= upper_bounds[i], p >= 0
// launch: grid-stride loop over i from 0 to n-1

__device__ float apply_penalty(float value, float lower_bound, float upper_bound, float p) {
    if (value < lower_bound) return p * (lower_bound - value);
    if (value > upper_bound) return p * (value - upper_bound);
    return 0.0f;
}

extern "C" __global__ void kernel_entry(float* x, float* fitness, const float* lower_bounds, const float* upper_bounds, int n, float p) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;

    float local_fitness = 0.0f;
    for (int j = 0; j < n; ++j) {
        if (threadIdx.x % 2 == 0) { __syncthreads(); } // Introduce divergence
        local_fitness += apply_penalty(x[j], lower_bounds[j], upper_bounds[j], p);
    }
    fitness[i] = local_fitness;
}
