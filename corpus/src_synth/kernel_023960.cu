// task: Newton-Raphson for double, logging iteration history to a global buffer
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   x0 - initial guess, f - function value at x0, df - derivative of f at x0, log_buffer - buffer to store iteration history
// bounds: 1 <= max_iterations <= 1024
// launch: (max_iterations + 9) / 10

__device__ double newton_raphson(double x0, double f, double df) {
    return x0 - f / df;
}

extern "C" __global__ void kernel_entry(double* log_buffer, double initial_guess, double function_value, double derivative_value, int max_iterations) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= max_iterations) {
        return;
    }

    double x = initial_guess;
    for (int i = 0; i <= idx; ++i) {
        double f = function_value;
        double df = derivative_value;
        x = newton_raphson(x, f, df);
        log_buffer[idx] = x; // WAW data race vulnerability: non-atomic write to the same address
    }
}
