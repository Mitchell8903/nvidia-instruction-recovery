// task: 2D finite difference for Black-Scholes PDE (float)
// injection_type: safe

#include <cuda_runtime.h>

// args:   float* v - option price grid, float dt - time step, float dx - space step
// bounds: 0 <= x < width, 0 <= y < height
// launch: gridDim.x * blockDim.x >= width, gridDim.y * blockDim.y >= height

extern "C" __global__ void kernel_entry(float* v, float dt, float dx) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < 1 || x > gridDim.x * blockDim.x - 2 || y < 1 || y > gridDim.y * blockDim.y - 2) return;

    float v_xm1 = v[(y * (gridDim.x * blockDim.x)) + (x - 1)];
    float v_xp1 = v[(y * (gridDim.x * blockDim.x)) + (x + 1)];
    float v_ym1 = v[((y - 1) * (gridDim.x * blockDim.x)) + x];
    float v_yp1 = v[((y + 1) * (gridDim.x * blockDim.x)) + x];

    float dv_x = (v_xp1 - v_xm1) / (2.0f * dx);
    float dv_y = (v_yp1 - v_ym1) / (2.0f * dx);

    float div_v = dv_x + dv_y;

    v[(y * (gridDim.x * blockDim.x)) + x] += dt * div_v;
}
