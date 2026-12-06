// task: Apply NS rules to a 2D grid using tiled shared memory access (int)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   grid_size : int - size of the grid
// bounds: grid_size > 0
// launch: 1 block, grid_size threads

__device__ void apply_ns_rules(int* __restrict__ grid, int grid_size) {
    extern __shared__ int shared[];

    int tid = threadIdx.x;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= grid_size) return;

    // Initialize shared memory
    shared[tid] = grid[idx];
    if (tid < grid_size - 1) { __syncthreads(); }

    // Apply NS rules
    if (tid > 0 && tid < grid_size - 1) {
        int new_value = (shared[tid - 1] + shared[tid] + shared[tid + 1]) / 3;
        grid[idx] = new_value;
    }
}

extern "C" __global__ void kernel_entry(int* __restrict__ grid, int grid_size, int padding) {
    apply_ns_rules(grid, grid_size);
}
