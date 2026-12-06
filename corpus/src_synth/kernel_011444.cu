// task: Inclusive prefix sum of 1D float array using shared memory
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* input, float* output, int size) {
    __shared__ float shared[256];

    int tid = threadIdx.x;
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    // Load data into shared memory
    if (i < size) {
        shared[tid] = input[i];
    } else {
        shared[tid] = 0.0f;
    }
    __syncthreads();

    // Inclusive prefix sum in shared memory
    for (int s = 1; s <= blockDim.x / 2; s *= 2) {
        if (tid >= s) {
            shared[tid] += shared[tid - s];
        }
        __syncthreads();
    }

    // Write result to output array
    if (i < size) {
        output[i] = shared[tid];
    }
}
