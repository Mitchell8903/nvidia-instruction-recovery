// task: In-place element-wise sigmoid for half precision
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   data: Pointer to input/output data, size: Number of elements
// bounds: size > 0
// launch: gridDim.x * blockDim.x >= size
extern "C" __global__ void kernel_entry(float2* data, int size) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < static_cast<long long>(size)) {
        float s = 1.0f / (1.0f + exp(-data[idx].x));
        // Removed __syncthreads() to introduce WAR race
        data[idx].y = s;
    }
}
