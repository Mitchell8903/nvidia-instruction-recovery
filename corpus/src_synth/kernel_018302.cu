// task: Brightness adjustment (float, in-place)
// injection_type: war_data_race

#include <cuda_runtime.h>

__device__ float clamp(float value, float min, float max) {
    return value < min ? min : (value > max ? max : value);
}

extern "C" __global__ void kernel_entry(float *data, int width, int height, float adjustment) {
    long long index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= static_cast<long long>(width) * height) return;

    // Introduce WAR race by removing __syncthreads()
    data[index] = clamp(data[index] * adjustment, 0.0f, 1.0f);
}
