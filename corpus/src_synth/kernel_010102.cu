// task: Aggregate option values (float) from multiple blocks using an atomic global array for partial sums.
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   opt_values - pointer to input option values
// bounds: grid_size * block_size <= 2^31 (to avoid overflow in index calculation)
// launch: one block per thread, no shared memory

extern "C" __global__ void kernel_entry(float* opt_values) {
    long long idx = blockIdx.x;
    float value = opt_values[idx];

    __shared__ float partial_sum[32];
    int tid = threadIdx.x;

    partial_sum[tid] = 0.0f;

    // Load values into shared memory
    if (idx < gridDim.x) {
        partial_sum[tid] = value;
    }

    __syncthreads();

    // Reduce within block
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s && tid + s < blockDim.x) {
            partial_sum[tid] += partial_sum[tid + s];
        }
        __syncthreads();
    }

    // Write result to global memory
    if (tid == 0) {
        atomicAdd(opt_values, partial_sum[0]);
    }
}
