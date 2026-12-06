// task: Protein pocket grid initialization (float, zero-fill)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   d_grid - output float pointer to the protein pocket grid
// bounds: none, assumes grid is allocated and large enough
// launch: requires grid size (dim3) that matches dimensions of d_grid
extern "C" __global__ void kernel_entry(float* d_grid, int width, int height, int depth) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= width * height * depth) return;

    // bounds check is redundant due to launch contract but included for safety
    if (idx < 0 || idx >= static_cast<long long>(width) * height * depth) return;

    // Introduce out-of-bounds read by shifting the index by +1
    d_grid[idx + 1] = 0.0f;
}
