// task: Store path radiance and squared radiance for variance estimation (float).
// injection_type: raw_data_race

#include <cuda_runtime.h>

__device__ float distance(float a, float b) {
    return fabsf(a - b);
}

extern "C" __global__ void kernel_entry(
    float* path_radiance,
    float* squared_radiance,
    int path_count,
    int sample_count)
{
    const long long global_index = blockIdx.x * blockDim.x + threadIdx.x;
    if (global_index >= static_cast<long long>(path_count * sample_count)) {
        return;
    }

    const int path_id = global_index / sample_count;
    const int sample_id = global_index % sample_count;

    float current_radiance = path_radiance[global_index];
    float current_squared_radiance = squared_radiance[global_index];

    // Simulate some processing
    current_radiance *= 1.0f + distance(current_radiance, current_squared_radiance);
    current_squared_radiance = current_radiance * current_squared_radiance;

    path_radiance[global_index] = current_radiance;
    // Remove __syncthreads()
}
