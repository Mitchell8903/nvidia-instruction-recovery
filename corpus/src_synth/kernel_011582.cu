// task: Reduction for sum of logarithms (product approximation) for float array
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   input_data: pointer to input float array, n: number of elements in array
// bounds: n >= 1
// launch: blockDim.x * gridDim.x >= n and n is a power of 2 for optimal performance

extern "C" __global__ void kernel_entry(float* input_data, int n) {
    extern __shared__ float sdata[];

    int tid = threadIdx.x;
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    // Load data into shared memory
    if (i <= n) {  // Out-of-bounds read vulnerability
        sdata[tid] = input_data[i];
    } else {
        sdata[tid] = 0.0f;
    }
    __syncthreads();

    // Reduction
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            sdata[tid] += sdata[tid + s];
        }
        __syncthreads();
    }

    // Write result for this block to global memory
    if (tid == 0) {
        input_data[blockIdx.x] = sdata[0];
    }
}
