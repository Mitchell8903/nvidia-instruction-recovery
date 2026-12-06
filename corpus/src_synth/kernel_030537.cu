// task: CEM DGTD update with shared memory for nodal values (float)
// injection_type: safe

#include <cuda_runtime.h>

// args:   x: nodal values, dx: grid spacing, dt: time step, alpha: diffusion coefficient
// bounds: x is 2D array with shape (ny, nx), dx and dt are scalars, alpha is scalar
// launch: [dim3(nx/16+1, ny), dim3(16, 16)]

extern "C" __global__ void kernel_entry(float* x, float dx, float dt, float alpha) {
    const int nx = blockDim.x * gridDim.x;
    const int ny = blockDim.y * gridDim.y;

    const int ix = blockIdx.x * blockDim.x + threadIdx.x;
    const int iy = blockIdx.y * blockDim.y + threadIdx.y;

    if (ix >= nx || iy >= ny) return;

    __shared__ float s_x[17][17];

    // Load boundary values
    for (int i = -1; i <= 2; ++i) {
        for (int j = -1; j <= 2; ++j) {
            int idx = iy + i * ny + ix + j;
            s_x[i+1][j+1] = (ix + i < nx && iy + j < ny) ? x[idx] : 0.0f;
        }
    }

    __syncthreads();

    float laplacian = 0.0f;
    for (int i = -1; i <= 1; ++i) {
        for (int j = -1; j <= 1; ++j) {
            if (!(i == 0 && j == 0)) {
                laplacian += s_x[i+1][j+1];
            }
        }
    }

    float update = x[iy * nx + ix] + alpha * dt * (laplacian / (dx * dx));
    x[iy * nx + ix] = update;
}
