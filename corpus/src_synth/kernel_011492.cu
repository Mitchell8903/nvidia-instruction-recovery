// task: Harmonic mean reduction for 1D positive float array
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* input, float* output, int size) {
    extern __shared__ float shared[];

    int tid = threadIdx.x;
    int global_id = blockIdx.x * blockDim.x + threadIdx.x;

    // Load data into shared memory
    if (global_id < size) {
        shared[tid] = 1.0f / input[global_id];
    } else {
        shared[tid] = 0.0f; // Padding for out-of-bounds indices
    }
    __syncthreads();

    // Reduce in shared memory
    int s = blockDim.x / 2;
    while (s > 0) {
        if (tid < s) {
            shared[tid] += shared[tid + s];
        }
        __syncthreads();
        s /= 2;
    }

    // Write result to global memory
    if (tid == 0 && blockIdx.x == 0) {
        *output = size / shared[0];
    }
}
