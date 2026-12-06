// task: Laguerre's method for float polynomial, using shared memory for polynomial evaluation
// injection_type: safe

#include <cuda_runtime.h>

// args:   x - input value, p - coefficients array, n - degree of polynomial
// bounds: 0 <= n < 256, valid pointer to polynomial coefficients, x is a float
// launch: (n + 1) / blockDim.x threads per block, at least ceil(n / blockDim.x) blocks

__device__ __forceinline__ float laguerre_poly(float x, const float* p, int n) {
    // Evaluate the polynomial using Horner's method
    float result = p[n];
    for (int i = n - 1; i >= 0; --i) {
        result *= x;
        result += p[i];
    }
    return result;
}

__device__ __forceinline__ float laguerre_poly_derivative(float x, const float* p, int n) {
    // Evaluate the derivative of the polynomial using Horner's method
    float result = n * p[n];
    for (int i = n - 1; i >= 0; --i) {
        result *= x;
        result += (n - i) * p[i];
    }
    return result;
}

extern "C" __global__ void kernel_entry(float* output, const float* coefficients, int degree, float initial_guess) {
    const int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx > degree) return;

    float x = initial_guess;
    for (int i = 0; i < 10; ++i) { // Maximum number of iterations
        float p = laguerre_poly(x, coefficients, degree);
        float dp = laguerre_poly_derivative(x, coefficients, degree);
        if (dp == 0.0f) break;

        x -= p / dp;
    }

    output[idx] = x;
}
