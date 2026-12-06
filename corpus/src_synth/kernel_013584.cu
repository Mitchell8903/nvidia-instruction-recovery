// task: OSEM image update, float, subset-specific updates
// injection_type: raw_data_race

#include <cuda_runtime.h>

__device__ float interpolate(float a, float b, float t) {
    return a + (b - a) * t;
}

extern "C" __global__ void kernel_entry(float* data, int* indices, float* updates, int num_elements) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < num_elements) {
        float update_value = updates[idx];
        int index = indices[idx];

        if (index >= 0 && index < num_elements) {
            // Remove __syncthreads() to introduce raw data race
            data[index] += update_value;
        }
    }
}
