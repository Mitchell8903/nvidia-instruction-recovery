// task: Identify all 2D cells belonging to a specific Voronoi region (int).
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   cells: 2D array of cell indices, dimx: width of the grid, dimy: height of the grid, target_region: Voronoi region to identify
// bounds: dimx > 0, dimy > 0, cells is a valid 2D array with dimensions [dimy][dimx], target_region is a valid int
// launch: (dimx + blockDim.x - 1) / blockDim.x, (dimy + blockDim.y - 1) / blockDim.y

extern "C" __global__ void kernel_entry(int* cells, int dimx, int dimy, int target_region) {
    long long x = blockIdx.x * blockDim.x + threadIdx.x;
    long long y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= dimx || y >= dimy) return; // bounds check

    if (cells[y * dimx + x] == target_region) {
        cells[y * dimx + x] = -1; // mark cell as belonging to the target region
    }

    // Injected out-of-bounds read vulnerability
    int value = cells[(y + 1) * dimx + (x + 1)]; // Shift both indices by +1
}
