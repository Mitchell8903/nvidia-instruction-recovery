// task: Compute `int` mask for identifying regions of permafrost.
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int *permafrost_mask, float *temperature_data, int width, int height) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    const long long idy = blockIdx.y * blockDim.y + threadIdx.y;

    if (idx < width && idy < height) {
        const long long global_idx = idy * static_cast<long long>(width) + idx;

        float temperature = temperature_data[global_idx];
        permafrost_mask[global_idx] = 0; // Remove __syncthreads() here
        if (temperature <= 0.0f) {
            permafrost_mask[global_idx] = 1;
        }
    }
}
