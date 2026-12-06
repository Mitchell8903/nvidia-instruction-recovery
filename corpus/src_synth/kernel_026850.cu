// task: Calculate mean of 8x8 float grid using a binary tree reduction implemented with __shfl_xor_sync
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* input, float* output) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int grid_size = 8 * gridDim.x;

    // Load data into shared memory
    __shared__ float sdata[8];
    long long idx = (long long)bid * 64 + tid * 8 + tid / 8;
    if (idx < grid_size) {
        for (int i = 0; i < 8; ++i) {
            sdata[i] = input[idx + i * grid_size];
        }
    } else {
        for (int i = 0; i < 8; ++i) {
            sdata[i] = 0.0f;
        }
    }

    // Perform binary tree reduction
    for (int s = 4; s > 0; s >>= 1) {
        float tmp = __shfl_xor_sync(0xFFFFFFFF, sdata[tid], s);
        if ((tid % (2 * s)) == 0) {
            sdata[tid] += tmp;
        }
        // Remove the syncthreads() here to introduce a WAR race
    }

    // Write result to global memory
    if (tid == 0) {
        output[bid] = sdata[0];
    }
}
