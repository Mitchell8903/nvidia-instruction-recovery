// task: Initialize grid cell centers (float3 coordinates)
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float *centers, float cell_size, int width, int height) {
    // args:   centers - pointer to output array of grid cell centers (float3)
    // bounds: width > 0, height > 0, cell_size > 0
    // launch: (width + 127) / 128 * (height + 127) / 128

    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x <= width && y <= height) { // Change to out-of-bounds READ
        centers[3 * (y * width + x)] = static_cast<float>(x) * cell_size + 0.5f * cell_size;
        centers[3 * (y * width + x) + 1] = static_cast<float>(y) * cell_size + 0.5f * cell_size;
        centers[3 * (y * width + x) + 2] = 0.0f; // Assuming 2D cells
    }
}
