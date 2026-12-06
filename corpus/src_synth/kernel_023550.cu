// task: 2D FVM update step on structured grid (double)
// injection_type: safe

#include <cuda_runtime.h>

// args:   f: pointer to input field, g: pointer to output field, dx: grid spacing in x-direction, dy: grid spacing in y-direction
// bounds: f and g are 2D arrays with dimensions [gridX][gridY]
// launch: grid size (blockX * blockY) should be at least (gridX + blockX - 1) / blockX and (gridY + blockY - 1) / blockY

extern "C" __global__ void kernel_entry(double* f, double* g, double dx, double dy, int gridX, int gridY) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < 0 || x >= gridX || y < 0 || y >= gridY) return;

    long long idx = y * (long long)gridX + x;

    double laplacian = 
        -f[idx] +
        (f[(y-1)*gridX + x] + f[(y+1)*gridX + x] + f[y*gridX + x-1] + f[y*gridX + x+1]) / 4.0;

    g[idx] = f[idx] + dx * dy * laplacian;
}
