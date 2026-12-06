// task: Compute curvature flow for a 2D `float` level set function (one iteration)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   ls: Pointer to the input level set, nx: Width of the grid, ny: Height of the grid, dt: Time step, dx: Grid spacing in x direction, dy: Grid spacing in y direction
// bounds: 1 <= nx, ny <= 1024, dt > 0, dx > 0, dy > 0
// launch: (nx+32)/32 * (ny+32)/32, 32, 32

extern "C" __global__ void kernel_entry(float* ls, int nx, int ny, float dt, float dx, float dy) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x - 16;
    const int y = blockIdx.y * blockDim.y + threadIdx.y - 16;

    if (x < 0 || x >= nx || y < 0 || y >= ny) return;

    __shared__ float ls_sh[32][32];
    ls_sh[threadIdx.y][threadIdx.x] = ls[y * nx + x];

    // Removed __syncthreads() here

    const float laplacian = 
        (ls_sh[threadIdx.y-1][threadIdx.x  ] - 2.0f * ls_sh[threadIdx.y ][threadIdx.x] + ls_sh[threadIdx.y+1][threadIdx.x]) / (dx * dx) +
        (ls_sh[threadIdx.y  ][threadIdx.x-1] - 2.0f * ls_sh[threadIdx.y ][threadIdx.x] + ls_sh[threadIdx.y  ][threadIdx.x+1]) / (dy * dy);

    const float curvature = laplacian / (-ls_sh[threadIdx.y][threadIdx.x]);

    __syncthreads();

    if (x < nx && y < ny) {
        ls[y * nx + x] += dt * curvature;
    }
}
