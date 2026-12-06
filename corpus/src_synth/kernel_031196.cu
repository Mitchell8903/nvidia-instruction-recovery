// task: FDM 2D Acoustic 5-point stencil using `cuda::std::array` in shared memory for coefficients
// injection_type: safe

#include <cuda_runtime.h>

// args:   u[gridSize]: input grid, float values
// bounds: gridSize is a power of 2 in both dimensions
// launch: (gridSize/32) x (gridSize/32) with block size (32, 32)
extern "C" __global__ void kernel_entry(float* u, int gridSize) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int idy = blockIdx.y * blockDim.y + threadIdx.y;

    if (idx >= gridSize || idy >= gridSize) return;

    __shared__ float s_u[32][32];
    s_u[threadIdx.y][threadIdx.x] = u[idx + idy * gridSize];
    __syncthreads();

    float result = 0.0f;
    for (int dx = -1; dx <= 1; ++dx) {
        for (int dy = -1; dy <= 1; ++dy) {
            if (idx + dx < 0 || idx + dx >= gridSize || idy + dy < 0 || idy + dy >= gridSize) continue;
            result += s_u[threadIdx.y + dy][threadIdx.x + dx];
        }
    }

    __syncthreads();
    u[idx + idy * gridSize] = result / 9.0f;
}
