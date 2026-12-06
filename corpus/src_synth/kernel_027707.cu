// task: Adaptive quantization for 16x16 block (texture-read spatial activity map, int16)
// injection_type: divergent_thread

// args:   activity_map: input texture read of int16 values, size [16*16]
// bounds: activity_map is 256 elements long
// launch: gridDim.x * blockDim.x == 16 and gridDim.y * blockDim.y == 16

#include <cuda_runtime.h>

__device__ int16_t find_min(int16_t a, int16_t b) {
    return (a < b) ? a : b;
}

__device__ int16_t find_max(int16_t a, int16_t b) {
    return (a > b) ? a : b;
}

extern "C" __global__ void kernel_entry(const int16_t* activity_map, int16_t* min_value, int16_t* max_value) {
    __shared__ int16_t shared_min[256];
    __shared__ int16_t shared_max[256];

    long long global_idx = (blockIdx.x * blockDim.x + threadIdx.x) * 16 + blockIdx.y * blockDim.y + threadIdx.y;
    shared_min[threadIdx.x * 16 + threadIdx.y] = activity_map[global_idx];
    shared_max[threadIdx.x * 16 + threadIdx.y] = activity_map[global_idx];

    __syncthreads();

    for (long long stride = blockDim.x * blockDim.y; stride > 0; stride /= 2) {
        if (threadIdx.x < stride / 2 && blockIdx.x == 0 && blockIdx.y == 0) {
            shared_min[threadIdx.x] = find_min(shared_min[threadIdx.x], shared_min[threadIdx.x + stride / 2]);
            shared_max[threadIdx.x] = find_max(shared_max[threadIdx.x], shared_max[threadIdx.x + stride / 2]);
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        min_value[blockIdx.y * blockDim.y + blockIdx.x] = shared_min[0];
        max_value[blockIdx.y * blockDim.y + blockIdx.x] = shared_max[0];
    }
}
