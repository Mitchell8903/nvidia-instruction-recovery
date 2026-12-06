// task: Diagnose `float` ocean surface buoyancy flux.
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* buoyancy_flux, float* pressure, float* temperature, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < 0 || x >= width || y < 0 || y >= height) return;

    __shared__ float s_pressure[16][16];
    __shared__ float s_temperature[16][16];

    s_pressure[threadIdx.y][threadIdx.x] = pressure[y * width + x];
    s_temperature[threadIdx.y][threadIdx.x] = temperature[y * width + x];

    if (threadIdx.x < 8) {
        __syncthreads();
    }

    const int idx = y * width + x;
    buoyancy_flux[idx] = s_pressure[threadIdx.y][threadIdx.x] * s_temperature[threadIdx.y][threadIdx.x];
}
