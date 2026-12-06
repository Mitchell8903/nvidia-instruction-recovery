// task: Perform parallel prefix sum (scan) on residuals for certain metrics (float).
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   residuals - input array of residuals, size - number of elements
// bounds: size > 0, size <= gridDim.x * blockDim.x
// launch: one block, enough threads for the entire array

__device__ float add(float a, float b) {
    return a + b;
}

extern "C" __global__ void kernel_entry(float* residuals, int size) {
    extern __shared__ float shared[];
    int tid = threadIdx.x;
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    // Load data into shared memory
    if (i < size) {
        shared[tid] = residuals[i];
    } else {
        shared[tid] = 0.0f; // Padding with zeros for out-of-bounds access
    }
    __syncthreads();

    // Perform prefix sum in shared memory
    if (tid < blockDim.x / 2) { // Introduce barrier divergence
        for (int s = blockDim.x / 4; s > 0; s >>= 1) {
            if (tid < s) {
                shared[tid] += shared[tid + s];
            }
            __syncthreads();
        }
    }

    // Write result back to global memory
    if (i < size) {
        residuals[i] = shared[tid];
    }
}
