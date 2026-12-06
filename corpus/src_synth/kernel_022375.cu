// task: MMAS pheromone initialization using shared memory (float).
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   num_cells: int - number of cells in the environment
// bounds: num_cells > 0, gridDim.x * blockDim.x >= num_cells
// launch: min(1024, num_cells) threads per block

extern "C" __global__ void kernel_entry(int num_cells, float* pheromone_field, const float init_value) {
    __shared__ float s_pheromone[256];

    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_cells) return;

    s_pheromone[threadIdx.x] = init_value;
    __syncthreads();

    if (threadIdx.x < 128) {
        s_pheromone[threadIdx.x] += s_pheromone[threadIdx.x + 128];
        __syncthreads();
    }
    if (threadIdx.x < 64) {
        s_pheromone[threadIdx.x] += s_pheromone[threadIdx.x + 64];
        __syncthreads();
    }
    if (threadIdx.x < 32) {
        s_pheromone[threadIdx.x] += s_pheromone[threadIdx.x + 32];
        __syncthreads();
    }
    if (threadIdx.x < 16) {
        s_pheromone[threadIdx.x] += s_pheromone[threadIdx.x + 16];
        __syncthreads();
    }
    if (threadIdx.x < 8) {
        s_pheromone[threadIdx.x] += s_pheromone[threadIdx.x + 8];
        __syncthreads();
    }
    if (threadIdx.x < 4) {
        s_pheromone[threadIdx.x] += s_pheromone[threadIdx.x + 4];
        __syncthreads();
    }
    if (threadIdx.x < 2) {
        s_pheromone[threadIdx.x] += s_pheromone[threadIdx.x + 2];
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        pheromone_field[idx] = s_pheromone[1]; // oob_write
    }
}
