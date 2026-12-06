// task: 2D explicit 5-point stencil for Heat equation (float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   gridX, gridY - dimensions of the grid
// bounds: all indices must be within [0, gridX) and [0, gridY)
// launch: gridDim.x * blockDim.x >= gridX and gridDim.y * blockDim.y >= gridY

extern "C" __global__ void kernel_entry(float* u_new, float* u_old, int gridX, int gridY) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < 0 || x >= gridX || y < 0 || y >= gridY) return;

    const float u_xx = __ldg(&u_old[(y + 1) % gridY * gridX + x]);
    const float u_yy = __ldg(&u_old[y * gridX + (x + 1) % gridX]);
    const float u_xy = __ldg(&u_old[(y + 1) % gridY * gridX + (x + 1) % gridX]);
    const float u_xm = __ldg(&u_old[(y + 1) % gridY * gridX + (x - 1 + gridX) % gridX]);
    const float u_ym = __ldg(&u_old[(y - 1 + gridY) * gridX + x]);

    // Introduce the race by removing the sync thread
    // u_new[y * gridX + x] = u_old[y * gridX + x] + 0.25f * (u_xx + u_yy + u_xy + u_xm + u_ym);
}
