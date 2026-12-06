// task: Apply a modified NS model to account for heavy vehicles (int)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   data - input array of integers
// bounds: data size must be at least gridDim.x * blockDim.x
// launch: gridDim.x * blockDim.x >= 1

__device__ int heaviness_adjustment(int value, int max_heaviness) {
    return value > max_heaviness ? max_heaviness : value;
}

extern "C" __global__ void kernel_entry(int* data, int size, int max_heaviness) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) {
        return;
    }

    int original_value = data[idx];
    int adjusted_value = heaviness_adjustment(original_value, max_heaviness);
    data[idx] = adjusted_value;  // Removed atomic protection
}
