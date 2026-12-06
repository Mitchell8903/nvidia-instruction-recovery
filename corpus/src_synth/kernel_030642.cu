// task: FDTD 2D acoustic update using shared memory for 8th order stencils (float)
// injection_type: safe

#include <cuda_runtime.h>

// args:   uin: input field, uout: output field, dx2: inverse of square of cell size, dt2: half time step squared
// bounds: grid size (nx, ny) is at least 9x9 for the stencil to work correctly
// launch: blockDim.x = 16, blockDim.y = 16, gridDim.x * blockDim.x <= nx, gridDim.y * blockDim.y <= ny

extern "C" __global__ void kernel_entry(float* uin, float* uout, const float dx2, const float dt2, int nx, int ny) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int idy = blockIdx.y * blockDim.y + threadIdx.y;

    if (idx >= nx || idy >= ny) return; // bounds check

    __shared__ float s_u[17][17];

    // Load data into shared memory with proper padding
    for (int i = -4; i <= 4; ++i) {
        for (int j = -4; j <= 4; ++j) {
            int sx = idx + i;
            int sy = idy + j;
            if (sx >= 0 && sx < nx && sy >= 0 && sy < ny) {
                s_u[i + 4][j + 4] = uin[sy * nx + sx];
            } else {
                s_u[i + 4][j + 4] = 0.0f; // padding
            }
        }
    }

    __syncthreads(); // ensure all data is loaded

    // Perform the update using the 8th order stencil
    float u_new = dt2 * (
        -1769.0f * s_u[4][4] +
         3056.0f * (s_u[3][4] + s_u[5][4]) -
          2820.0f * (s_u[2][4] + s_u[6][4]) +
           1920.0f * (s_u[1][4] + s_u[7][4]) -
            1080.0f * (s_u[0][4] + s_u[8][4]) +
             512.0f * (s_u[-1][4] + s_u[9][4]) -
              160.0f * (s_u[-2][4] + s_u[10][4]) +
               30.0f * (s_u[-3][4] + s_u[11][4]) -
                5.0f * (s_u[-4][4] + s_u[12][4])
    );

    // Write result to output field
    if (idx < nx - 1 && idy < ny - 1) {
        uout[idy * nx + idx] = u_new;
    }
}
