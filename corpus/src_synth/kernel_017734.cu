// task: Check for collision along line segment path in 2D (grid-based, float).
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   x0, y0, x1, y1 - endpoints of the line segment
// bounds: grid dimensions and extent
// launch: 32x32 threads per block, grid size determined by grid dimensions

extern "C" __global__ void kernel_entry(float *grid, int width, float x0, float y0, float x1, float y1) {
    const int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx < width) {
        float dx = x1 - x0;
        float dy = y1 - y0;
        float t = (idx - x0) / dx;
        float my = y0 + t * dy;

        int iy = __float2int_rn(my);
        if (iy >= 0 && iy < width) {
            float fmy = my - iy;
            // Remove the synchronization barrier
            float val = grid[iy];
            if (fmy > val) {
                grid[iy] = fmy;
            }
        }
    }
}
