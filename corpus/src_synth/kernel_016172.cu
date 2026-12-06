// task: Initialize 3D pressure field using an idealized vertical profile (double).
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(double* pressure, double* height, int width, int height_dim, int depth) {
    const long long x = blockIdx.x * blockDim.x + threadIdx.x;
    const long long y = blockIdx.y * blockDim.y + threadIdx.y;
    const long long z = blockIdx.z * blockDim.z + threadIdx.z;

    if (x < width && y < height_dim && z < depth) {
        double h = height[y];
        pressure[z * width * height_dim + y * width + x] = 1.0 / (h * h); // Removed __syncthreads()
    }
}
