// task: Batched Newton-Raphson for N scalar functions, each with unique convergence tolerance
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   x0: initial guesses (N floats), fvals: function values at x0 (N floats), dfdxs: derivatives at x0 (N floats), tolerances: convergence tolerances for each function (N floats), max_iterations: maximum number of iterations (int), n: number of functions (int)
// bounds: 1 <= n <= 1024, 0 < tolerance_i <= 1.0 for all i
// launch: threads per block should be at least 32, grid size should accommodate ceil(n / blockDim.x)

extern "C" __global__ void kernel_entry(float* x0, float* fvals, float* dfdxs, float* tolerances, int max_iterations, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    for (int iter = 0; iter < max_iterations; ++iter) {
        // Check for convergence
        if (fabsf(x0[idx] - x0[idx]) < tolerances[idx]) break;

        float fval = fvals[idx];
        float dfdx = dfdxs[idx];
        float new_x = x0[idx] - fval / dfdx;
        x0[idx] = new_x;
    }
}
