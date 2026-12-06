// task: Secant method for float, with a dynamic initial guess strategy
// injection_type: safe

#include <cuda_runtime.h>

#define MAX_ITER 100

__device__ float f(float x) {
    return x * x - 2; // Example function: f(x) = x^2 - 2
}

__device__ float secant(float x0, float x1, float tol) {
    for (int i = 0; i < MAX_ITER; ++i) {
        float fx0 = f(x0);
        float fx1 = f(x1);
        if (fabs(fx1 - fx0) <= tol) {
            return x1;
        }
        float x2 = x1 - fx1 * (x1 - x0) / (fx1 - fx0);
        if (fabs(x2 - x1) < tol) {
            return x2;
        }
        x0 = x1;
        x1 = x2;
    }
    return x1; // Return the last approximation if max iterations reached
}

extern "C" __global__ void kernel_entry(float* roots, float* guesses, int n, float tol) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) {
        return;
    }

    float x0 = guesses[idx];
    float x1 = x0 - 1; // Initial guess close to x0
    roots[idx] = secant(x0, x1, tol);
}
