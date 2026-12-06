// task: Solve 2D Poisson equation using Jacobi iteration (float, 5-point stencil, out-of-place)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   u_current[width*height]: current solution grid, in/out
// bounds: width > 0, height > 0, u_current initialized on device
// launch: (width/32+1) * (height/32+1), threads/block = (32, 32)

__device__ float laplacian(float* u, int x, int y, int width, int height) {
    float sum = 0.0f;
    if (x > 0) sum += u[(y * width + (x - 1))];
    if (x < width - 1) sum += u[(y * width + (x + 1))];
    if (y > 0) sum += u[((y - 1) * width + x)];
    if (y < height - 1) sum += u[((y + 1) * width + x)];
    sum -= 4.0f * u[y * width + x];
    return sum;
}

extern "C" __global__ void kernel_entry(float* u_current, float* u_next, int width, int height, float alpha) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    float laplacian_val = laplacian(u_current, x, y, width, height);
    u_next[y * width + x] = u_current[y * width + x] - alpha * laplacian_val; // Removed __syncthreads()
}
