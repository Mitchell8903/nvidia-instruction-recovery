// task: Compute prefix sum on an array (float, block-level scan).
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   input: pointer to input array, output: pointer to output array, n: size of the array
// bounds: 0 <= i < n
// launch: grid-stride loop with shared memory for block-level scan

__device__ float warp_reduce(float val) {
    for (int offset = warpSize / 2; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(0xFFFFFFFF, val, offset);
    }
    return val;
}

extern "C" __global__ void kernel_entry(float* input, float* output, int n) {
    extern __shared__ float sdata[];

    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int i = bid * blockDim.x + tid;

    // Load data into shared memory
    if (i < n) {
        sdata[tid] = input[i];
    } else {
        sdata[tid] = 0.0f; // Boundary condition
    }
    __syncthreads();

    // Block-level scan
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            sdata[tid] += sdata[tid + s];
        }
        __syncthreads();
    }

    // Write result to output array
    output[i] = sdata[tid]; // Removed the conditional check
}
