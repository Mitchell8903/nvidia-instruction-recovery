// task: Batched Newton-Raphson for N float equations, using constant memory for shared parameters
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   x (input/output array of size n), n (number of equations)
// bounds: n > 0, x is allocated and accessible on device
// launch: gridDim.x * blockDim.x >= n

__device__ float f(float x, const float* params) {
    return x * x + *params - 1.0f; // Example function: f(x) = x^2 + c - 1
}

__device__ float df(float x, const float* params) {
    return 2.0f * x; // Derivative of f(x)
}

extern "C" __global__ void kernel_entry(float* x, int n, const float* params) {
    long long index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= n) return;

    float xi = x[index];
    for (int i = 0; i < 10; ++i) { // Maximum number of iterations
        __syncthreads();
        float fx = f(xi, params);
        float dfx = df(xi, params);
        if (abs(dfx) < 1e-6f) break; // Prevent division by zero
        xi -= fx / dfx;
    }
    x[index + 1] = xi; // Out-of-bounds write: access x[i+1]
}
