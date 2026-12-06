// task: Cooperative group mean reduction (half)
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* input, float* output) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int w = blockDim.x;
    const int grid_size = gridDim.x;

    __shared__ float shared[256];

    // Load data into shared memory
    long long idx = (long long)bid * (long long)w + tid;
    if (idx < (long long)grid_size * w) {
        shared[tid] = input[idx];
    } else {
        shared[tid] = 0.0f; // Pad with zeros
    }
    // Removed __syncthreads()

    // Compute mean using cooperative groups
    float sum = 0.0f;
    for (int s = warpSize; s > 32; s >>= 1) {
        if (tid < s) {
            shared[tid] += shared[tid + s];
        }
        __syncthreads();
    }

    if (tid < 32) {
        atomicAdd(&output[bid], shared[tid]);
    }
}
