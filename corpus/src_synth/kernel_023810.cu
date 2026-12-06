// task: Batched Laguerre's method for N float polynomials (coefficients in global memory)
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* coefficients, float* roots, int* degrees, int num_polynomials) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_polynomials) return;

    const int degree = degrees[idx];
    float c[10]; // Coefficients
    for (int i = 0; i < degree + 1; ++i) {
        c[i] = coefficients[(idx * (degree + 1)) + i];
    }

    float x = c[degree]; // Initial guess
    const float tolerance = 1e-5f;
    const int max_iterations = 100;

    for (int iter = 0; iter < max_iterations; ++iter) {
        float fx = 0.0f, fpx = 0.0f;
        for (int i = degree; i > 0; --i) {
            fpx = fpx * x + c[i];
            fx = fx * x + fpx;
        }
        if (fabs(fx) < tolerance) break;

        float dx = fx / fpx;
        x -= dx;
    }

    roots[idx] = x;
}
