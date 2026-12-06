// task: 2D Acoustic FDM 5-point stencil, single precision, out-of-place
// injection_type: safe

#include <cuda_runtime.h>

// args:   in: input array, nx: number of x points, ny: number of y points, dt: time step, dx: spatial step, dy: spatial step, out: output array
// bounds: in[0:nx*ny], out[0:nx*ny]
// launch: [1, 1]<<<gridSize, blockSize>>> <<<numBlocksX, numBlocksY>>>

extern "C" __global__ void kernel_entry(float* in, int nx, int ny, float dt, float dx, float dy, float* out) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < 1 || x >= nx - 1 || y < 1 || y >= ny - 1) return;

    __shared__ float s_in[3][3];
    const int sm_x = threadIdx.x + 1;
    const int sm_y = threadIdx.y + 1;

    s_in[sm_y][sm_x] = in[y * nx + x];

    __syncthreads();

    const float laplacian = 
        -4.0f * s_in[sm_y][sm_x] +
         s_in[sm_y-1][sm_x] +
         s_in[sm_y+1][sm_x] +
         s_in[sm_y][sm_x-1] +
         s_in[sm_y][sm_x+1];

    out[y * nx + x] = in[y * nx + x] + dt * laplacian / (dx * dy);
}
