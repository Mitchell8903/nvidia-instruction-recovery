// task: Cooperative groups Newton-Raphson for double, reducing across threads for finite difference
// injection_type: safe

#include <cuda_runtime.h>

// args:   x0 (initial guess), f (function value), df (derivative value)
// bounds: x0 must be within valid range for f and df to be defined
// launch: At least 2 threads per block

extern "C" __global__ void kernel_entry(double *x, double *f, double *df, int n) {
    int tid = threadIdx.x;
    int bid = blockIdx.x;

    // Shared memory for Newton-Raphson reduction
    __shared__ double shared_x[128];
    __shared__ double shared_f[128];
    __shared__ double shared_df[128];

    // Initialize shared memory with global values
    if (tid < n) {
        shared_x[tid] = x[tid + bid * n];
        shared_f[tid] = f[tid + bid * n];
        shared_df[tid] = df[tid + bid * n];
    }
    __syncthreads();

    // Grid-stride loop for Newton-Raphson
    for (int step = 0; step < 10; ++step) {
        if (tid < n) {
            double dx = -shared_f[tid] / shared_df[tid];
            shared_x[tid] += dx;
        }
        __syncthreads();
    }

    // Reduce the results to a single value in shared memory
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s && tid + s < n) {
            shared_x[tid] += shared_x[tid + s];
        }
        __syncthreads();
    }

    // Write the result back to global memory
    if (tid == 0) {
        x[bid * n] = shared_x[0];
    }
}
