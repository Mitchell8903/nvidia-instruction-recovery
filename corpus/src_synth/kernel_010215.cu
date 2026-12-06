// task: Perform a segment reduction (double) on path values using cooperative_groups::thread_block and dynamic shared memory.
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   double* path_values - input array of path values to reduce
// bounds: path_values is allocated with a size of at least 1, block size is power-of-two
// launch: grid-stride loop over all blocks, shared memory usage depends on block size

extern "C" __global__ void kernel_entry(double* path_values) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int bsz = blockDim.x;

    extern __shared__ double sdata[];

    // Load data into shared memory
    long long idx = static_cast<long long>(bid) * bsz + tid;
    if (idx < static_cast<long long>(gridDim.x) * bsz) {
        sdata[tid] = path_values[idx];
    } else {
        sdata[tid] = 0.0; // Initialize out-of-bound elements to zero
    }

    // Perform reduction in shared memory
    for (int s = bsz / 2; s > 0; s >>= 1) {
        if (tid < s) {
            sdata[tid] += sdata[tid + s];
        }
    }

    // Write result for this block to global memory
    if (tid == 0) {
        path_values[bid] = sdata[0];
    }
}
