// task: General: Build a simple grid index for 2D float points (assign to cells)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   x_coords - input array of x coordinates, y_coords - input array of y coordinates, 
//         cell_ids - output array of cell IDs
// bounds: grid dimensions are known constants
// launch: 1D block with blockDim.x threads

__device__ __forceinline__ int computeCellId(float x, float y) {
    const float cellSize = 0.1f; // fixed cell size
    return (int)((x / cellSize) + 0.5f) * (int)(gridDim.y) + (int)((y / cellSize) + 0.5f);
}

extern "C" __global__ void kernel_entry(float* x_coords, float* y_coords, int* cell_ids, int num_points) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_points) return;

    float x = x_coords[idx];
    float y = y_coords[idx];

    // Bounds check
    if (x < 0.0f || x > gridDim.x * 0.1f || y < 0.0f || y > gridDim.y * 0.1f) return;

    int cellId = computeCellId(x, y);
    cell_ids[idx] = cellId; // Remove __syncthreads() here
}
