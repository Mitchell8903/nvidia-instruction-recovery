// task: Newton-Raphson for float polynomial, Horner's method for f(x) and f'(x)
// injection_type: raw_data_race

#include <cuda_runtime.h>

__device__ float horner_rule(float x, const float* coefficients, int n) {
    float result = coefficients[n];
    for (int i = n - 1; i >= 0; --i) {
        result = result * x + coefficients[i];
    }
    return result;
}

__device__ float derivative_horner_rule(float x, const float* coefficients, int n) {
    float result = 0.0f;
    for (int i = 1; i <= n; ++i) {
        result = result * x + coefficients[i] * i;
    }
    return result;
}

extern "C" __global__ void kernel_entry(float* roots, const float* coefficients, int n, int start_index, int stride) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x + start_index;
    if (idx < n) {
        float x0 = roots[idx];
        for (int iter = 0; iter < 100; ++iter) { // Fixed number of iterations
            float f_x0 = horner_rule(x0, coefficients, n);
            float f_prime_x0 = derivative_horner_rule(x0, coefficients, n);
            if (fabsf(f_prime_x0) < 1e-6f) break; // Avoid division by zero
            x0 -= f_x0 / f_prime_x0;
        }
        roots[idx] = x0; // Removed __syncthreads()
    }
}
