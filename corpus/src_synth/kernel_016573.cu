// task: Perform a `grid_group` reduction to find the global minimum `long` event time across all blocks
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   long* output_ptr - pointer to store the global minimum event time
// bounds: launch with at least one block and one thread per block
// launch: grid-stride loop over threads, then reduce across blocks

__device__ long min_long(long a, long b) {
    return (a < b) ? a : b;
}

extern "C" __global__ void kernel_entry(long* event_times, long* output_ptr) {
    extern __shared__ long shared_min[];

    unsigned int tid = threadIdx.x;
    unsigned int bid = blockIdx.x;

    // Load data into shared memory
    if (tid < blockDim.x) {
        shared_min[tid] = event_times[bid * blockDim.x + tid];
    }
    __syncthreads();

    // Reduce within block using grid-stride loop
    for (unsigned int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            shared_min[tid] = min_long(shared_min[tid], shared_min[tid + s]);
        }
        __syncthreads();
    }

    // Write result to global memory
    if (tid == 0) {
        output_ptr[bid] = shared_min[0];
    }

    __syncthreads();

    // Reduce across blocks using grid-stride loop
    for (unsigned int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (bid < s && tid == 0) {
            output_ptr[bid] = min_long(output_ptr[bid], output_ptr[bid + s]);
        }
        __syncthreads();
    }

    // Final result in block 0
    if (tid == 0 && bid == 0) {
        *output_ptr = output_ptr[0];
    }
}
