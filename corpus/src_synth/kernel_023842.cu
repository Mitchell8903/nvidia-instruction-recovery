// task: Batched Newton-Raphson for float function, storing intermediate x values in shared memory
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   f: float function to evaluate; df: derivative of f; x0: initial guess; tol: convergence tolerance; max_iter: maximum number of iterations; N: batch size
// bounds: N > 0, tol > 0, max_iter > 0
// launch: (N + blockDim.x - 1) / blockDim.x threads per block

__device__ float f(float x) {
    return x * x - 2.0f;
}

__device__ float df(float x) {
    return 2.0f * x;
}

extern "C" __global__ void kernel_entry(float* x, float* out, const float* x0, const float* tol, const int* max_iter, const int N) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= N) return;

    float xi = x0[idx];
    float xf;
    for (int i = 0; i < max_iter[idx]; ++i) {
        xf = xi - f(xi) / df(xi);
        __syncthreads(); // Missing barrier
        if (fabsf(xf - xi) <= tol[idx]) break;
        xi = xf;
    }

    out[idx] = xf;
}
