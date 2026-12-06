// task: Update a grid for Adaptive Mesh Refinement (AMR) by marking cells for coarsening (int)
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int* grid, int* refine_flags, int* coarsen_flags, int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) {
        return;
    }

    int idx = y * width + x;

    // Check coarsening conditions
    if (refine_flags[idx] == 0 && refine_flags[idx - 1] == 0 && refine_flags[idx + 1] == 0 &&
        refine_flags[idx - width] == 0 && refine_flags[idx + width] == 0) {
        coarsen_flags[idx] = 1;
    } else {
        coarsen_flags[idx] = 0;
    }
}
