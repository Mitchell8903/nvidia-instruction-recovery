// task: 2D explicit RK2 for Wave equation (double)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   uin: input grid, out: output grid, dt: time step, dx: spatial step
// bounds: grid size is multiples of block size
// launch: gridDim.x * blockDim.x = grid width, gridDim.y * blockDim.y = grid height

extern "C" __global__ void kernel_entry(double* uin, double* out, double dt, double dx) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x <= 0 || x >= gridDim.x * blockDim.x - 1 || y <= 0 || y >= gridDim.y * blockDim.y - 1) {
        out[y * (gridDim.x * blockDim.x) + x] = uin[y * (gridDim.x * blockDim.x) + x];
        return;
    }

    const int idx = y * (gridDim.x * blockDim.x) + x;
    double k1 = dt / dx * (uin[idx - 1] - 2 * uin[idx] + uin[idx + 1]);
    // Removed __syncthreads() here
    double k2 = dt / dx * (uin[idx - 1] - 2 * uin[idx] + uin[idx + 1]);

    out[idx] = uin[idx] + 0.5 * (k1 + k2);
}
