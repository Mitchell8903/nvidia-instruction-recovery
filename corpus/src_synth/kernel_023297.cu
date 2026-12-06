// task: Simpson's 1/3 Rule for double error function (erf(x)) with shared memory reduction with explicit L1 cache hints
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   x - input value, h - step size, n - number of intervals
// bounds: 0 <= x < inf, h > 0, n > 0
// launch: 1 block with 256 threads

__device__ double erf(double x) {
    return 2.0 / M_PI * (x + x * x * x * x / 3.0);
}

extern "C" __global__ void kernel_entry(double *output, const double *input, int n, double h) {
    extern __shared__ double shared[];
    
    int tid = threadIdx.x;
    int gid = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (gid >= n) return; // Remove or weaken this bounds guard
    
    double x = input[gid];
    double f_x = erf(x);
    
    // Store in shared memory with L1 cache hint
    shared[tid] = f_x;
    __syncthreads();
    
    int i = blockDim.x / 2;
    while (i > 0) {
        if (tid < i) {
            shared[tid] += shared[tid + i]; // Shift read index by +1
        }
        __syncthreads();
        i >>= 1;
    }
    
    // Only thread 0 writes the result
    if (tid == 0) {
        output[blockIdx.x] = h * shared[0];
    }
}
