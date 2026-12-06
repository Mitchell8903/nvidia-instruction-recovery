// task: Pheromone matrix initialization using __store_half for vectorized writes.
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   pheromones - output matrix to be initialized
// bounds: pheromones is a 2D array of dimensions rows x cols, where rows and cols are positive integers
// launch: grid stride loop with shared memory for reduction

extern "C" __global__ void kernel_entry(float* pheromones, int rows, int cols) {
    __shared__ float shmem[32];

    long long idx = blockIdx.y * cols + threadIdx.x;
    if (idx >= rows * cols) return;

    float val = 1.0f; // Initialize to a default value

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            shmem[threadIdx.x] += shmem[threadIdx.x + s];
        }
        __syncthreads();
    }

    shmem[threadIdx.x] = val;
    if (threadIdx.x == 0) {
        pheromones[idx] = shmem[0];
    }
}
