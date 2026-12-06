// task: Generate uniform doubles (0,1) for sampling from a custom CDF in global memory.
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   u: input uniformly distributed double values [0,1]
// bounds: u is a pointer to an array of doubles, size is the number of elements
// launch: 1D grid-stride loop with size elements per block

__device__ double cdf(double x) {
    return x * x; // Example CDF: square function
}

extern "C" __global__ void kernel_entry(double* u, long long size) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx <= size) { // Out-of-bounds write introduced here
        double sample = cdf(u[idx]);
        u[idx] = sample; // Writing to one past the array bounds
    }
}
