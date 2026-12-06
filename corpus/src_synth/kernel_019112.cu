// task: Optical flow field curl computation (dv/dx - du/dy, float)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   u: input velocity field U component (float), v: input velocity field V component (float)
// bounds: u and v are 2D arrays of size width x height with padding
// launch: gridDim.x * blockDim.x = width, gridDim.y * blockDim.y = height

__device__ float compute_curl(float* u, float* v, int width, int height, int idx) {
    int x = idx % width;
    int y = idx / width;

    if (x > 0 && x < width - 1 && y > 0 && y < height - 1) {
        return u[y * width + x + 1] - u[y * width + x - 1] - v[(y + 1) * width + x] + v[(y - 1) * width + x];
    } else {
        return 0.0f;
    }
}

extern "C" __global__ void kernel_entry(float* u, float* v, float* curl, int width, int height) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < width * height) {
        // Removed __syncthreads() to introduce WAR data race
        curl[idx] = compute_curl(u, v, width, height, idx);
    }
}
