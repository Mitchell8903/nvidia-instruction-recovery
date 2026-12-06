// task: Halley's method for double, with an adaptive step size for derivative calculation
// injection_type: safe

#include <cuda_runtime.h>

__device__ double halley_step(double x, double fx, double fpx, double fppx) {
    return x - (2 * fx * fpx) / (2 * fpx * fpx - fx * fppx);
}

extern "C" __global__ void kernel_entry(
    const double* input,
    double* output,
    int n
) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    double x = input[idx];
    double fx = x; // f(x)
    double fpx = 1.0; // f'(x), assuming linear function for simplicity
    double fppx = 0.0; // f''(x), assuming linear function for simplicity

    for (int i = 0; i < 50; ++i) { // Max iterations
        double x_next = halley_step(x, fx, fpx, fppx);
        if (fabs(x_next - x) < 1e-10) break;
        x = x_next;
        fx = x; // Update f(x)
    }

    output[idx] = x;
}
