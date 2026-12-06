// task: 1D forward Haar DWT with zero-padding and cooperative groups (float)
// injection_type: war_data_race

#include <cuda_runtime.h>

__device__ float max_value(float a, float b) {
    return (a > b) ? a : b;
}

extern "C" __global__ void kernel_entry(float* input, float* output, int length) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < length) {
        int level = 0;
        while ((1 << level) <= length) {
            int parent_idx = idx >> level;
            __syncthreads();
            if (threadIdx.x % 2 == 0) {
                output[parent_idx] = input[idx] + input[idx + 1];
            } else {
                output[parent_idx] = max_value(input[idx], input[idx + 1]);
            }
            // Removed the syncthreads here
            level++;
        }
    }
}
