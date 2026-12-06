// task: Update half precision moth positions with shared memory for sorted flames
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   positions: pointer to float array of moth positions
// bounds: positions is always at least (blockDim.x * gridDim.x) elements
// launch: at least 1 block, no upper limit on block size

extern "C" __global__ void kernel_entry(float* positions) {
    extern __shared__ float shared_positions[];

    // Calculate global index
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= blockDim.x * gridDim.x) return;

    // Load data into shared memory
    shared_positions[threadIdx.x] = positions[idx];
    __syncthreads();

    // Perform updates in shared memory
    float updated_position = shared_positions[threadIdx.x] * 0.99f; // Example update

    // Write back to global memory with out-of-bounds write
    positions[idx + 1] = updated_position; // Out-of-bounds write
}
