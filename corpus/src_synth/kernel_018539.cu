// task: Reduce sum across a dimension (float)
// injection_type: oob_write

#include <cuda_runtime.h>

__device__ float reduce_sum(float value, int index) {
    __shared__ float shared[256];
    int tid = threadIdx.x;
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    // Introduce out-of-bounds write vulnerability by removing the bounds guard
    shared[tid] = (i <= index) ? value : 0.0f; // Change 'if (i < index)' to 'if (i <= index)'
    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            shared[tid] += shared[tid + s];
        }
        __syncthreads();
    }

    return (tid == 0) ? shared[0] : 0.0f;
}

extern "C" __global__ void kernel_entry(const float* input, float* output, int size) {
    *output = reduce_sum(*input, size);
}
