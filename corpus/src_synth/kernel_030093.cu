// task: Remove duplicate float edges from a sorted list
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* input, float* output, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    // Ensure bounds are checked before reading shared memory
    __shared__ float s_data[256];
    s_data[threadIdx.x] = input[idx];

    // Removed the sync thread to introduce WAR race
    output[idx] = s_data[threadIdx.x];
    for (int i = 1; i < blockDim.x; ++i) {
        if (s_data[threadIdx.x] != s_data[(threadIdx.x + i) % blockDim.x]) {
            output[idx + i] = s_data[(threadIdx.x + i) % blockDim.x];
        }
    }
}
