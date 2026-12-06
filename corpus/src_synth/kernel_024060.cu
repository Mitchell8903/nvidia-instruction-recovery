// task: Batched Newton-Raphson for N scalar half-precision functions
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   x0 (input/output): initial guess for the roots, n (input): number of functions
// bounds: 1 <= n <= 65535
// launch: grid stride loop, n = blockDim.x * blockIdx.x + threadIdx.x

extern "C" __global__ void kernel_entry(float* x0, int n) {
    long long i = blockIdx.x * blockDim.x + threadIdx.x;
    //if (i >= n) return; // Removed the bounds check
    float fxi, dfxi;
    do {
        fxi = sinf(x0[i]) - cosf(x0[i]); // Out-of-bounds read here if i == n
        dfxi = cosf(x0[i]) + sinf(x0[i]);
        x0[i] -= fxi / dfxi;
    } while (fabsf(fxi) > 1e-5);

    __syncthreads();
}
