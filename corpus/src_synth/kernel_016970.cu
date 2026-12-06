// task: Simulate 1D ECA Rule 45 next state for `int8` cells with periodic boundaries, applying rule using bitwise XOR.
// injection_type: oob_write

#include <cuda_runtime.h>

__device__ int8_t apply_rule(int8_t cell, int8_t left, int8_t right) {
    return (cell ^ left ^ right);
}

extern "C" __global__ void kernel_entry(int8_t* cells, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    // Bounds check
    if (idx < 0 || idx >= n) {
        return;
    }

    // Load neighboring cells with periodic boundaries
    int8_t left = cells[(idx - 1 + n) % n];
    int8_t right = cells[(idx + 1) % n];

    // Apply rule and store result in shared memory
    __shared__ int8_t s_cells[512];
    s_cells[threadIdx.x] = apply_rule(cells[idx], left, right);
    __syncthreads();

    // Store result back to global memory with OOB write vulnerability
    cells[idx + 1] = s_cells[threadIdx.x]; // Shifted by +1
}
