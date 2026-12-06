// task: Warp-level reduction of vector dot product for float.
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* __restrict__ a,
                                        float* __restrict__ b,
                                        float* __restrict__ result) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    extern __shared__ float sdata[];

    if (idx >= gridDim.x * blockDim.x) return;

    // Load data into shared memory
    float local_sum = 0.0f;
    for (int i = threadIdx.x; i < blockDim.x; ++i) {
        int global_idx = idx + i;
        if (global_idx < gridDim.x * blockDim.x) {
            local_sum += a[global_idx] * b[global_idx];
        }
    }

    // Perform warp-level reduction
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        __syncthreads();
        if (threadIdx.x < s) {
            local_sum += sdata[threadIdx.x + s];
        }
    }

    // Write the result to shared memory for final reduction
    if (threadIdx.x == 0) {
        sdata[blockIdx.x] = local_sum;
    }  // Removed __syncthreads()

    // Final reduction on the block level
    if (blockIdx.x == 0) {
        float block_sum = 0.0f;
        for (int i = threadIdx.x; i < blockDim.x; ++i) {
            block_sum += sdata[i];
        }
        result[0] = block_sum;
    }
}
