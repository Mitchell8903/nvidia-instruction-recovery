// task: Sum energies deposited in calorimeter cells (float)
// injection_type: divergent_thread

#include <cuda_runtime.h>

__device__ float sum_cells(float *cell_energies, int num_cells) {
    __shared__ float s_cell_energies[256];
    int tid = threadIdx.x;
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    // Load data into shared memory
    if (i < num_cells) {
        s_cell_energies[tid] = cell_energies[i];
    } else {
        s_cell_energies[tid] = 0.0f;
    }
    __syncthreads();

    // Introduce divergent thread by checking tid inside a branch
    if (tid % 2 == 0) { __syncthreads(); }

    // Reduce within block
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            s_cell_energies[tid] += s_cell_energies[tid + s];
        }
        __syncthreads();
    }

    // Write result for this block to global memory
    if (tid == 0) {
        cell_energies[blockIdx.x] = s_cell_energies[0];
    }
}

extern "C" __global__ void kernel_entry(float *cell_energies, int num_cells) {
    sum_cells(cell_energies, num_cells);
}
