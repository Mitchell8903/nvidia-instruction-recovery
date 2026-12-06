// task: Raster min/max value reduction (int, warp-level shuffle)
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(const int* input, int* output, int width) {
    const long long gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= static_cast<long long>(width)) return;

    int value = input[gid];
    __shared__ int shared[32];

    // Load data into shared memory
    shared[threadIdx.x] = value;
    __syncthreads();

    // Warp-level shuffle reduce min and max
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            value = min(value, shared[threadIdx.x + s]);
            value = max(value, shared[threadIdx.x + s]);
        }
        __syncthreads();
    }

    // Write result to global memory
    if (threadIdx.x == 0) {
        output[blockIdx.x] = value; // Out-of-bounds write here
    }
}
