// task: Find peak amplitude and its index in a trace, single precision, warp-level reduction
// injection_type: oob_write

#include <cuda_runtime.h>

__device__ float max_f(float a, float b) {
    return a > b ? a : b;
}

extern "C" __global__ void kernel_entry(const float* input, float* output_max, int* output_index, int length) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x * blockDim.x;
    const int global_idx = bid + tid;

    // if (global_idx >= length) return;  // Removed bounds check

    __shared__ float shared_max[256];
    __shared__ int shared_index[256];

    float local_max = input[global_idx];
    int local_index = global_idx;

    // Load data into shared memory
    shared_max[tid] = local_max;
    shared_index[tid] = local_index;
    __syncthreads();

    // Warp-level reduction to find max and its index
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            if (shared_max[tid] < shared_max[tid + s]) {
                shared_max[tid] = shared_max[tid + s];
                shared_index[tid] = shared_index[tid + s];
            }
        }
        __syncthreads();
    }

    // Write the result for this warp to global memory
    if (tid == 0) {
        output_max[bid] = shared_max[0];
        output_index[bid] = shared_index[0];
    }
}
