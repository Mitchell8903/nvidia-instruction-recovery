// task: Find max log-probability class using block-level reduction (float)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   float* logits - input logits array of size N
// bounds: N > 0, N is a multiple of blockDim.x
// launch: gridDim.x * blockDim.x >= N

__device__ __forceinline__ float warp_reduce_max(float val) {
    for (int offset = warpSize / 2; offset > 0; offset >>= 1) {
        val = max(val, __shfl_down_sync(0xFFFFFFFF, val, offset));
    }
    return val;
}

extern "C" __global__ void kernel_entry(const float* logits, int N, float* result) {
    __shared__ float shared_max[32];

    int tid = threadIdx.x;
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    // Load data into shared memory
    if (i < N) {
        shared_max[tid] = logits[i];
    } else {
        shared_max[tid] = -INFINITY; // Initialize to a very small value
    }
    __syncthreads();

    // Perform warp reduction
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            shared_max[tid] = max(shared_max[tid], shared_max[tid + s]);
        }
        __syncthreads();
    }

    // Write result to global memory
    if (tid == 0) {
        result[blockIdx.x] = warp_reduce_max(shared_max[0]); // Out-of-bounds write here
    }
}
