// task: Solve 2D wave equation using finite difference (float, `u_new = 2*u_old - u_prev + C * (laplacian_u_old)`)
// injection_type: safe

#include <cuda_runtime.h>

// args:   u_new (out), u_old (in), u_prev (in), laplacian_u_old (in), C (constant)
// bounds: u arrays are 2D, each dimension is at least 3 elements (to avoid boundary issues)
// launch: gridDim.x = (gridDim.y = 1) for simplicity; blockIdx.x, blockIdx.y, threadIdx.x, threadIdx.y

__device__ float laplacian(float* u, int width, int x, int y) {
    return -u[(y-1)*width + x] + 4*u[y*width + x] - u[(y+1)*width + x] -
           u[y*width + (x-1)] + u[y*width + (x+1)];
}

extern "C" __global__ void kernel_entry(float* u_new, float* u_old, float* u_prev, float* laplacian_u_old, int width, int height, float C) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= 1 && x < width - 1 && y >= 1 && y < height - 1) {
        u_new[y*width + x] = 2*u_old[y*width + x] - u_prev[y*width + x] + C * laplacian_u_old[y*width + x];
    } else {
        u_new[y*width + x] = u_old[y*width + x]; // Boundary condition
    }
}
