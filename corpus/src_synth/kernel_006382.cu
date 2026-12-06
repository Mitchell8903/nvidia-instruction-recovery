// task: Calculate surface tension forces for a fluid interface (float, curvature calculation)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   grid_size - size of the grid
// bounds: 0 <= x, y < grid_size
// launch: 1D grid with at least grid_size threads

__device__ float calculate_curvature(float h_x, float h_y) {
    return (h_x - h_y);
}

extern "C" __global__ void kernel_entry(int* heights, float* forces, int grid_size) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= static_cast<long long>(grid_size)) return;

    float curv = calculate_curvature(heights[idx - 1], heights[idx + 2]); // Out-of-bounds write
    forces[idx] = curv * 0.5f; // Example force calculation
}
