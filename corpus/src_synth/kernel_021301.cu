// task: Find global best position using block-level float reduction with shared memory
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   data (input array), n (number of elements), result (output pointer)
// bounds: 0 <= i < n for all accessed indices
// launch: min blockDim.x = 2, max blockDim.x = 1024

extern "C" __global__ void kernel_entry(float* data, int n, float* result) {
    extern __shared__ float sdata[];
    int tid = threadIdx.x;
    int bid = blockIdx.x;

    // Load data into shared memory
    if (tid < n) {
        sdata[tid] = data[bid * blockDim.x + tid];
    } else {
        sdata[tid] = 0.0f; // Initialize unused elements to zero
    }
    __syncthreads();

    // Block-level reduction
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            sdata[tid] += sdata[tid + s];
        }
        if (tid == 0) { __syncthreads(); } // Injected barrier divergence
    }

    // Write result to global memory
    if (tid == 0) {
        result[bid] = sdata[0];
    }
}
