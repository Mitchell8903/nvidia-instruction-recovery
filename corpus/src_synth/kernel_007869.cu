// task: Update particle properties using a block-wide scan for prefix sums (float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   data: pointer to input float array
// bounds: data is at least 1 element long, stride is positive
// launch: any valid grid/block size

__device__ void block_prefix_sum(float* data, int stride) {
    extern __shared__ float sdata[];
    int tid = threadIdx.x;
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    // Load shared memory
    if (i < stride) {
        sdata[tid] = data[i];
    } else {
        sdata[tid] = 0.0f;
    }
    __syncthreads();

    // Block-wide prefix sum
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            sdata[tid] += sdata[tid + s];
        }
        __syncthreads();
    }

    // Write back to global memory
    data[i] = sdata[tid];  // Removed the if (i < stride) guard and made it unconditional
}

extern "C" __global__ void kernel_entry(float* data, int stride) {
    block_prefix_sum(data, stride);
}
