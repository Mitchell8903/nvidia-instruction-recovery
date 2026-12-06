// task: Generate 2D Halton sequence of doubles per thread.
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   seed: initial value for the Halton sequence generator (long long)
// bounds: no explicit bounds; assumes block size is reasonable
// launch: grid stride loop, 2D blocks

__device__ double halton(long long index, int base) {
    double result = 0.0;
    double fraction = 1.0 / base;
    while (index > 0) {
        result += fraction * (index % base);
        index /= base;
        fraction /= base;
    }
    return result;
}

extern "C" __global__ void kernel_entry(long long seed, int base, double* output) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    
    // Generate Halton sequence
    long long index = (long long)x * base + y + seed;
    double halton_value = halton(index, base);
    
    // Store result in global memory
    if (threadIdx.x % 2 == 0) { __syncthreads(); }
    output[x * gridDim.x * blockDim.x + y] = halton_value;
}
