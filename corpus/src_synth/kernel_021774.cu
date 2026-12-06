// task: Generate random GP tree with specific function set using shared memory.
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   none
// bounds: gridDim.x * blockDim.x must be a positive integer
// launch: linear launch, any positive number of blocks and threads

extern "C" __global__ void kernel_entry() {
    int tid = threadIdx.x;
    int bid = blockIdx.x;
    int gidx = bid * blockDim.x + tid;

    // Example usage of shared memory
    __shared__ float shared_data[128];
    if (tid < 64) {
        shared_data[tid] = static_cast<float>(gidx);
    }
    __syncthreads();

    // Bounds check for global memory access
    if (gidx < gridDim.x * blockDim.x) {
        // Example operation using shared data
        float result = shared_data[gidx % 64];
        // Store result in global memory or perform further operations
    }

    // Inject out-of-bounds write vulnerability
    int idx = gidx + 1; // Shift index by +1
    if (gidx < gridDim.x * blockDim.x) {
        shared_data[idx % 64] = 0.0f; // Write into the element one past the allocated range
    }
}
