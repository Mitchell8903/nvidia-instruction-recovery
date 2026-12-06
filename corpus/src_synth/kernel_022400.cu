// task: Select next node using roulette wheel for a single ant (double).
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   weights - array of edge weights (double)
// bounds: weights is at least as long as grid size and block size, non-negative
// launch: 1D grid, 1D block with size equal to the number of nodes

__device__ double roulette_wheel(double* weights, int index) {
    double total = 0.0;
    for (int i = 0; i <= blockDim.x; ++i) { // Out-of-bounds read here
        total += weights[index + i];
    }
    __syncthreads();

    double r = total * ((double)threadIdx.x / blockDim.x);
    double accum = 0.0;
    for (int i = 0; i < blockDim.x; ++i) {
        accum += weights[index + i];
        if (accum >= r) {
            return (double)(index + i);
        }
    }
    return -1.0; // Fallback, should not happen
}

extern "C" __global__ void kernel_entry(double* weights, int* next_node) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    next_node[idx] = (int)(roulette_wheel(weights, idx));
}
