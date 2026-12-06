// task: Insert multiple points concurrently and resolve conflicts using atomicCAS (float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   data: pointer to shared memory array where points will be inserted
// bounds: 0 <= idx < blockDim.x * gridDim.x, 0 <= point_value <= 1.0f
// launch: Any valid launch configuration

__device__ float insert_point(float* data, int idx, float point_value) {
    if (idx >= blockDim.x * gridDim.x) return -1.0f; // Out of bounds check
    // Removed atomicCAS to introduce WAW race
    data[idx] = point_value; 
    return data[idx];
}

extern "C" __global__ void kernel_entry(float* data, const int* indices, const float* values) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= blockDim.x * gridDim.x) return; // Out of bounds check

    insert_point(data, indices[idx], values[idx]);
}
