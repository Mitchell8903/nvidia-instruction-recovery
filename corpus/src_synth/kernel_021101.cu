// task: Calculate the average of a tensor of Q-values (float, block reduction)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   values: input Q-values tensor (float), size: number of elements in the tensor (int)
// bounds: 0 <= i < size
// launch: grid-stride loop, block size must be a power of 2 and less than or equal to size

extern "C" __global__ void kernel_entry(float* values, int size) {
    extern __shared__ float shared_values[];

    unsigned int tid = threadIdx.x;
    unsigned int bid = blockIdx.x;
    unsigned int i = tid + bid * blockDim.x;

    // Load data into shared memory
    if (i < size) {
        shared_values[tid] = values[i];
    } else {
        shared_values[tid] = 0.0f; // Pad with zeros for threads out of bounds
    }
    __syncthreads();

    // Block reduction
    unsigned int stride = blockDim.x;
    while (stride > 1) {
        if (tid < stride / 2) {
            shared_values[tid] += shared_values[tid + stride / 2];
        }
        if (tid == 0) { __syncthreads(); } // Introduce barrier divergence
        stride /= 2;
    }

    // Write the result for this block to global memory
    if (tid == 0) {
        values[bid] = shared_values[0];
    }
}
