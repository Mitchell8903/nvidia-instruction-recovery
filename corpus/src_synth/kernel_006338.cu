// task: Compute 2D advection equation with high-order ENO scheme (float, reconstruction and flux calculation)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   uin: input field, size1: dimension along x-axis, size2: dimension along y-axis
// bounds: 0 <= x < size1, 0 <= y < size2
// launch: blockDim.x = blockDim.y = 16, gridDim.x * blockDim.x = ceil(size1 / blockDim.x), gridDim.y * blockDim.y = ceil(size2 / blockDim.y)
extern "C" __global__ void kernel_entry(float* uin, float* uout, int size1, int size2) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= size1 || y >= size2) return;

    const int idx = y * size1 + x;

    __shared__ float shmem[3][17];

    // Load data into shared memory
    for (int i = -2; i <= 2; ++i) {
        if (x + i < 0 || x + i >= size1) shmem[0][i + 8] = 0.0f;
        else shmem[0][i + 8] = uin[idx + i];
    }

    // Remove __syncthreads() here to introduce a RAW race
    // __syncthreads();

    // Apply ENO reconstruction and flux calculation
    float flux_x = (9 * (shmem[0][11] - shmem[0][7]) - 3 * (shmem[0][12] - shmem[0][6]) + (shmem[0][13] - shmem[0][5])) / 16.0f;
    float flux_y = (9 * (shmem[0][8] - shmem[0][4]) - 3 * (shmem[0][9] - shmem[0][3]) + (shmem[0][10] - shmem[0][2])) / 16.0f;

    // Update output field
    uout[idx] = uin[idx] - flux_x - flux_y;
}
