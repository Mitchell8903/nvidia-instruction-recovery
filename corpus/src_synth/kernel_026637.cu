// task: Perform warp-level reduction for mean calculation on 8x8 float tile (for aHash)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   data - input float array of size 64
// bounds: data points to valid memory and is aligned for float access
// launch: gridDim.x * blockDim.x >= 1, blockDim.x is power of 2

extern "C" __global__ void kernel_entry(float* data) {
    __shared__ float shared[32];
    int tid = threadIdx.x;
    int idx = blockIdx.x * 64 + threadIdx.x;

    // Load data into shared memory
    if (idx < 64) {
        shared[tid] = data[idx];
    } else {
        shared[tid] = 0.0f; // Padding for incomplete warp
    }
    __syncthreads();

    // Warp-level reduction
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s && threadIdx.x % 2 == 0) { // Divergent condition
            shared[tid] += shared[tid + s];
        }
        __syncthreads();
    }

    // Write result to global memory
    if (tid == 0) {
        data[blockIdx.x] = shared[0];
    }
}
