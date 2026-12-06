// task: Steffensen's method for float, with a check for convergence within a block
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   f - function to solve, x0 - initial guess, tol - tolerance, max_iter - maximum iterations
// bounds: N/A
// launch: grid-stride loop, single block

__device__ float steffensen(float (*f)(float), float x0, float tol, int max_iter) {
    float x1 = x0;
    for (int i = 0; i <= max_iter; ++i) { // Change '<' to '<='
        float fx0 = f(x0);
        float f2x0 = f(fx0);
        if (fabsf(f2x0 - 2 * fx0) < tol) break; // Check for convergence
        x1 = x0 - fx0 * fx0 / (f2x0 - 2 * fx0);
        if (fabsf(x1 - x0) < tol) break; // Check for convergence
        x0 = x1;
    }
    return x1;
}

extern "C" __global__ void kernel_entry(float (*f)(float), float* x0, float* tol, int max_iter, float* result) {
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx >= gridDim.x * blockDim.x) return;

    float x1 = steffensen(f, x0[idx], tol[0], max_iter);
    result[idx] = x1;
}
