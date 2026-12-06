// task: Normalize probabilities using warp-level sum reduction (__shfl_down_sync) (float).
// injection_type: safe

#include <cuda_runtime.h>

// args:   probabilities: input array of probabilities
// bounds: probabilities points to a valid array of length >= blockDim.x
// launch: gridDim.x * blockDim.x should be <= number of elements in probabilities

__device__ float warp_reduce_sum(float val) {
    for (int offset = warpSize / 2; offset > 0; offset /= 2) {
        val += __shfl_down_sync(0xFFFFFFFF, val, offset);
    }
    return val;
}

extern "C" __global__ void kernel_entry(float* probabilities, float* output) {
    int tid = threadIdx.x;
    __shared__ float shared[32];

    // Load data into shared memory
    shared[tid] = tid < blockDim.x ? probabilities[blockIdx.x * blockDim.x + tid] : 0.0f;
    __syncthreads();

    // Perform reduction within warp
    shared[tid] = warp_reduce_sum(shared[tid]);
    __syncthreads();

    if (tid == 0) {
        output[blockIdx.x] = shared[0];
    }
}
