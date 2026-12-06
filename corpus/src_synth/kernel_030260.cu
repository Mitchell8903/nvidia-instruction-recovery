// task: FDTD 2D TMz Hx update (float)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   Ex: [inout] float pointer to Ex field
// bounds: Ex[0...nx][0...ny]
// launch: 1D launch with blockDim.x = nx, gridDim.x = ceil(ny / blockDim.y)
extern "C" __global__ void kernel_entry(float* Ex) {
    int nx = blockDim.x;
    int ny = blockDim.y * gridDim.x;
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= nx || y >= ny) return;

    long long idx = static_cast<long long>(y) * nx + x;

    __shared__ float s_Ex[16][16];

    // Load data into shared memory
    if (threadIdx.x < 15 && threadIdx.y < 15) {
        int idx_x = x - threadIdx.x;
        int idx_y = y - threadIdx.y;
        if (idx_x >= 0 && idx_x < nx && idx_y >= 0 && idx_y < ny) {
            s_Ex[threadIdx.y][threadIdx.x] = Ex[idx_y * nx + idx_x];
        } else {
            s_Ex[threadIdx.y][threadIdx.x] = 0.0f;
        }
    }

    __syncthreads();

    // Compute Hx update
    if (x > 0 && x < nx - 1) {
        Ex[idx] -= 0.5f * (s_Ex[threadIdx.y][threadIdx.x + 1] - s_Ex[threadIdx.y][threadIdx.x - 1]);
    }
}
