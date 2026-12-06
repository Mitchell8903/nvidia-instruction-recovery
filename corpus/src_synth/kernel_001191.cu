// task: Warp-level segment sum for dynamic segments, float32.
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   input: pointer to input data (float), n: number of elements (int)
// bounds: 0 <= i < n
// launch: gridDim.x * blockDim.x must be at least n

__device__ float warp_reduce_sum(float val) {
    for (int s = warpSize / 2; s > 0; s >>= 1) {
        val += __shfl_down_sync(0xFFFFFFFF, val, s);
    }
    return val;
}

extern "C" __global__ void kernel_entry(const float* input, float* output, int n) {
    const int tid = threadIdx.x;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= n) {
        return;
    }

    extern __shared__ float sdata[];
    float temp = 0.0f;

    // Load input into shared memory
    sdata[tid] = input[idx];
    __syncthreads();

    // Perform warp-level reduction
    temp = warp_reduce_sum(sdata[tid]);

    if (tid % warpSize == 0) {
        output[blockIdx.x * blockDim.x + tid / warpSize - 1] = temp;  // OOB WRITE HERE
    }
}
