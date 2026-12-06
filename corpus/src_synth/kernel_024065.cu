// task: Newton-Raphson for double, with automatic restart strategy if divergence is detected
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(double* input, double* output, int size) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;

    double x = input[idx];
    double fx;
    double dfx;

    for (int i = 0; i < 100; ++i) {
        fx = x * x - 2.0; // Example function: f(x) = x^2 - 2
        dfx = 2.0 * x;     // Derivative of the example function

        double next_x = x - fx / dfx;
        if (next_x == x) {
            break; // Convergence
        }
        x = next_x;
    }

    if (threadIdx.x % 2 == 0) { __syncthreads(); } // Introduce barrier divergence

    output[idx] = x; // Store the result
}
