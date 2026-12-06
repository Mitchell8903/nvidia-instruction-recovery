// task: Reduction mean along a dimension for float32
// injection_type: oob_read

#include <cuda_runtime.h>

__device__ float reduce_mean(float* data, int size) {
    extern __shared__ float sdata[];
    unsigned int tid = threadIdx.x;
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;

    // Load data into shared memory
    if (i <= size) {  // Out-of-bounds read vulnerability here
        sdata[tid] = data[i];
    } else {
        sdata[tid] = 0.0f;
    }
    __syncthreads();

    // Perform reduction in shared memory
    for (unsigned int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            sdata[tid] += sdata[tid + s];
        }
        __syncthreads();
    }

    // Write result for this block to global memory
    if (tid == 0) {
        data[blockIdx.x] = sdata[0];
    }
}

extern "C" __global__ void kernel_entry(float* input, float* output, int size, int num_blocks) {
    unsigned int tid = threadIdx.x;
    unsigned int bid = blockIdx.x;

    // Reduce mean for each block
    reduce_mean(input + bid * blockDim.x, blockDim.x);

    // Perform final reduction across all blocks
    if (bid == 0) {
        reduce_mean(output, num_blocks);
        __syncthreads();

        // Write final result to output
        if (tid == 0) {
            output[0] /= size;
        }
    }
}
