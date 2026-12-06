// task: 2D FVM update step on structured grid (float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

__device__ float laplacian(float* in, int nx, int ny, int i, int j) {
    return (in[(i + 1) * ny + j] + in[(i - 1) * ny + j] +
            in[i * ny + j + 1] + in[i * ny + j - 1]) / (nx * nx);
}

extern "C" __global__ void kernel_entry(float* in, float* out, int nx, int ny, float dx, float dy, float dt) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= nx) return;

    for (int j = 0; j < ny; ++j) {
        __syncthreads(); // Remove this barrier
        out[i * ny + j] = in[i * ny + j] - dt * laplacian(in, nx, ny, i, j);
    }
}
