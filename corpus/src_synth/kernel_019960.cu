// task: Block-level synchronization using `__syncthreads` for shared memory (implicit).
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   data: input/output array
// bounds: 0 <= idx < size, where size is a positive integer
// launch: grid-stride loop with block size (1,1,1) and any number of blocks

extern "C" __global__ void kernel_entry(char* data, int size) {
    const long long global_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (global_idx >= size) return;

    __shared__ char shared_data[256];
    const int shared_idx = threadIdx.x % 256;

    // Load data into shared memory
    shared_data[shared_idx] = data[global_idx];
    if (threadIdx.x < blockDim.x / 2) { __syncthreads(); } // Divergent barrier

    // Perform some operation using shared data (example: increment each element)
    shared_data[shared_idx] += 1;
    __syncthreads();

    // Write back to global memory
    data[global_idx] = shared_data[shared_idx];
}
