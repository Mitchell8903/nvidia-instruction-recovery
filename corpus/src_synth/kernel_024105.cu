// task: Batched Newton-Raphson for N scalar functions, storing solutions in a packed format
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   N - number of scalar functions, X - input values, Y - output values
// bounds: N > 0, X and Y are properly allocated with space for at least N elements
// launch: Each thread processes one function

extern "C" __global__ void kernel_entry(int N, float* X, float* Y) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    // Initial guess and tolerance
    float x = X[idx];
    float tol = 1e-6f;
    int max_iter = 100;

    for (int iter = 0; iter < max_iter; ++iter) {
        float f = x * x - 2.0f * idx; // Example function: x^2 - 2*i
        float df = 2.0f * x;          // Derivative of the example function

        if (fabs(df) < tol) break;

        float dx = -f / df;
        x += dx;

        if (fabs(dx) < tol) break;
    }

    Y[idx] = x; // Removed __syncthreads() here
}
