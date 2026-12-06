// task: Set Neumann boundary conditions for a European put FDM grid (float).
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   data - pointer to the option price grid
// bounds: width, height - dimensions of the grid
// launch: 2D launch configuration

__device__ void neumann_boundary_conditions(float* data, int width, int height) {
    // Set boundary conditions for a European put FDM grid
    for (int x = 0; x < width; ++x) {
        data[x] = max(data[x], static_cast<float>(x)); // Left boundary condition
        data[(height - 1) * width + x] = max(data[(height - 1) * width + x], static_cast<float>(width - 1 - x)); // Right boundary condition
    }
    for (int y = 0; y < height; ++y) {
        data[y * width] = max(data[y * width], static_cast<float>(y)); // Bottom boundary condition
        data[y * width + (width - 1)] = max(data[y * width + (width - 1)], static_cast<float>(height - 1 - y)); // Top boundary condition
    }
}

extern "C" __global__ void kernel_entry(float* data, int width, int height) {
    long long x = blockIdx.x * blockDim.x + threadIdx.x;
    long long y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        // Apply Neumann boundary conditions
        neumann_boundary_conditions(data + y * width + x, width, height); // Removed __syncthreads()
    }
}
