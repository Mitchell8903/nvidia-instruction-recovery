// task: Batch-wise sum reduction of bounding box coordinates (float)
// injection_type: oob_write

#include <cuda_runtime.h>

__device__ float reduce4(float a, float b, float c, float d) {
    return max(a, max(b, max(c, d)));
}

extern "C" __global__ void kernel_entry(float* input, float* output, int numBoxes) {
    extern __shared__ float sdata[];

    unsigned int tid = threadIdx.x;
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;

    if (i >= numBoxes * 6) return; // Bounds check

    // Load data into shared memory
    if (tid < 6) {
        sdata[tid] = input[i];
    }
    __syncthreads();

    // Perform reduction within each block
    for (unsigned int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            sdata[tid] += sdata[tid + s];
        }
        __syncthreads();
    }

    // Write the result for this block to global memory
    if (tid == 0) {
        output[blockIdx.x] = reduce4(sdata[0], sdata[1], sdata[2], sdata[3]);
    }
}
