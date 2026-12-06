// task: Evaluate `float` ocean surface net heat flux.
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    float* __restrict__ heat_flux,
    const float* __restrict__ temperature,
    const float* __restrict__ heat_capacity,
    int width,
    int height)
{
    long long x = blockIdx.x * blockDim.x + threadIdx.x;
    long long y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < 0 || x >= width || y < 0 || y >= height) {
        return;
    }

    float local_heat_flux = 0.0f;

    for (int dx = -1; dx <= 1; ++dx) {
        for (int dy = -1; dy <= 1; ++dy) {
            long long nx = x + dx;
            long long ny = y + dy;

            if (nx >= 0 && nx < width && ny >= 0 && ny < height) {
                local_heat_flux += heat_capacity[ny * width + nx] * temperature[ny * width + nx];
            }
        }
    }

    // Remove __syncthreads() to introduce race condition
    // __syncthreads();

    heat_flux[y * width + x] = local_heat_flux;
}
