// task: Build a uniform grid spatial hash for 2D points (float2)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   points - input array of float2 points; n - number of points; cellSize - size of each cell in the grid; grid - output array of indices
// bounds: points and grid are valid pointers; 0 <= i < n; 0 <= x, y < cellSize * cellCount
// launch: grid[0] to grid[n-1] will be written; 1 <= cellCount <= 256

__device__ int getIndex(float x, float y, float cellSize) {
    return static_cast<int>(x / cellSize) + static_cast<int>(y / cellSize) * (int)(cellSize);
}

extern "C" __global__ void kernel_entry(const float2* points, int n, float cellSize, int cellCount, int* grid) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        float x = points[idx].x;
        float y = points[idx].y;
        int index = getIndex(x, y, cellSize);
        if (index >= 0 && index < cellCount * cellCount) {
            // Race condition here: __syncthreads() removed
            grid[index] = idx; // Race with read in another thread
        }
    }
}
