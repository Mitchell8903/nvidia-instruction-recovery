// task: Evaluate A* heuristic for 3D grid with non-uniform cell sizes (float, distance calculation).
// injection_type: oob_write

#include <cuda_runtime.h>

__device__ float compute_heuristic(int x, int y, int z, const float* cellSizes) {
    return (cellSizes[x] + cellSizes[y] + cellSizes[z]) / 3.0f;
}

extern "C" __global__ void kernel_entry(const int gridSizeX, const int gridSizeY, const int gridSizeZ,
                                          const float* cellSizes, float* heuristicGrid) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    int z = blockIdx.z * blockDim.z + threadIdx.z;

    if (x < gridSizeX && y < gridSizeY && z <= gridSizeZ) { // Injection here
        float heuristicValue = compute_heuristic(x, y, z, cellSizes);
        heuristicGrid[x + y * gridSizeX + (z + 1) * gridSizeX * gridSizeY] = heuristicValue; // Injection here
    }
}
