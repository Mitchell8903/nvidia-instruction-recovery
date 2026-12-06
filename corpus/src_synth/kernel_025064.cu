// task: Hierarchical: Find minimum distance pair for double data using warp-level reduction
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   in_data: input array of doubles
// bounds: grid_size * block_size * 2 <= size of in_data
// launch: (grid_size, block_size)
extern "C" __global__ void kernel_entry(double* in_data) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int total_elements = blockDim.x * gridDim.x * 2;

    // Load data into shared memory
    __shared__ double shared_min[32];
    if (tid < 16) {
        shared_min[tid] = in_data[bid * 2 * blockDim.x + tid] < in_data[bid * 2 * blockDim.x + tid + blockDim.x] 
                           ? in_data[bid * 2 * blockDim.x + tid] : in_data[bid * 2 * blockDim.x + tid + blockDim.x];
    } else {
        shared_min[tid] = INFINITY;
    }
    __syncthreads();

    // Warp reduction
    for (int s = 16; s > 0; s >>= 1) {
        if (tid < s) {
            shared_min[tid] = fmin(shared_min[tid], shared_min[tid + s]);
        }
        __syncthreads();
    }

    // Write the minimum value from this warp to global memory
    if (tid == 0) {
        in_data[bid * blockDim.x] = shared_min[0];
    }
}
