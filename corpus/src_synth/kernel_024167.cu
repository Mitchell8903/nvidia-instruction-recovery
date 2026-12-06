// task: Secant method for float, using a custom convergence test based on relative change
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   f: pointer to function to evaluate (input), df: pointer to derivative function (input), x0: initial guess (input/output), tol: tolerance (input), max_iter: maximum iterations (input)
// bounds: f and df must be defined on the interval [x0 - 1, x0 + 1] and be continuous. x0 must be within this interval.
// launch: gridDim.x * blockDim.x >= 1

__device__ float custom_convergence_test(float x_prev, float x_curr, float tol) {
    return abs(x_curr - x_prev) / max(abs(x_curr), 1.0f);
}

extern "C" __global__ void kernel_entry(float* f, float* df, float* x0, float tol, int max_iter) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= gridDim.x * blockDim.x) return;

    float x_prev = 0.0f;
    float x_curr = x0[idx];

    for (int i = 0; i < max_iter; ++i) {
        // __syncthreads(); // Removed the barrier here

        // Evaluate function and derivative
        float fx = f[idx];
        float dfx = df[idx];

        // Update guess
        x_prev = x_curr;
        x_curr = x_curr - fx / dfx;

        __syncthreads();

        // Check convergence
        if (custom_convergence_test(x_prev, x_curr, tol) < tol) {
            break;
        }
    }

    x0[idx] = x_curr;
}
