// task: Block-level sum reduction of float array with warp shuffles
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   input: pointer to input float array; n: size of the array
// bounds: n is a positive integer
// launch: min(n, blockDim.x * gridDim.x) >= 1

__device__ float warp_reduce(float val) {
    for (int offset = warpSize / 2; offset > 0; offset /= 2) {
        val += __shfl_down_sync(0xFFFFFFFF, val, offset);
    }
    return val;
}

extern "C" __global__ void kernel_entry(float* input, int n) {
    extern __shared__ float sdata[];
    int tid = threadIdx.x;
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    // Load data into shared memory
    if (i < n) {
        sdata[tid] = input[i];
    } else {
        sdata[tid] = 0.0f;
    }
    __syncthreads();

    // Perform reduction in shared memory
    int s = blockDim.x / warpSize;
    while (s > 1) {
        if (tid < s) {
            sdata[tid] += sdata[tid + s];
        }
        __syncthreads();
        s /= 2;
    }

    // Write result for this block to global memory
    input[blockIdx.x] = sdata[0]; // Removed the if (tid == 0) guard
}
