// task: Determine `double` ocean geostrophic currents from sea surface height.
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   ssh: Sea Surface Height (float)
// bounds: 0 <= i < width, 0 <= j < height
// launch: grid-stride loop over 2D domain

__device__ double calculate_geostrophic_current(float ssh, float latitude) {
    // Geostrophic current formula (simplified version)
    return -9.81 * cos(latitude * M_PI / 180.0) * ssh;
}

extern "C" __global__ void kernel_entry(const float* ssh, float* u_geostrophic, int width, int height, float latitude) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int j = blockIdx.y * blockDim.y + threadIdx.y;

    if (i >= width || j >= height) return;

    // Shared memory for geostrophic current calculation
    __shared__ double u_shared[16][16];
    double u_current = calculate_geostrophic_current(ssh[j * width + i], latitude);
    u_shared[threadIdx.y][threadIdx.x] = u_current;
    __syncthreads();

    // Write result to global memory
    if (threadIdx.x == 0 && threadIdx.y == 0) {
        u_geostrophic[j * width + i + 1] = u_current; // Out-of-bounds write
    }
}
