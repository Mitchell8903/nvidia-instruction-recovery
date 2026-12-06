// task: Compute `int` mask for identifying regions of active volcanism.
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   d_dem     - pointer to DEM data as int array, bounds: 2D grid (rows, cols)
//         d_mask    - pointer to mask data as int array, bounds: same as d_dem
//         rows      - number of rows in the grid, bounds: positive
//         cols      - number of columns in the grid, bounds: positive
// launch: 1D block with threads per row, grid stride loop over rows

extern "C" __global__ void kernel_entry(const int* d_dem, int* d_mask, int rows, int cols) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= rows) return;

    for (int col = 0; col < cols; ++col) {
        const int index = row * cols + col;
        const int elevation = d_dem[index];

        // Simple heuristic: mask is active if elevation > threshold
        const int threshold = 1000; // Example threshold, adjust as needed

        // Intentionally removed __syncthreads() here to introduce WAR race
        d_mask[index] = (elevation > threshold) ? 1 : 0;
    }
}
