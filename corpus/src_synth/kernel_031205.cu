// task: Find peak frequency of a trace segment using FFT and max reduction, single precision
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* input, float* output, int n) {
    __shared__ float shared_data[256];
    int tid = threadIdx.x;
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    // Bounds check
    if (i < n) {
        shared_data[tid] = input[i];
    } else {
        shared_data[tid] = 0.0f; // Initialize to zero for threads out of bounds
    }
    __syncthreads();

    int s = blockDim.x / 2;
    while (s > 0) {
        if (tid < s) {
            shared_data[tid] += shared_data[tid + s];
        }
        __syncthreads();
        s >>= 1;
    }

    if (tid == 0) {
        output[blockIdx.x] = shared_data[0];
    }
}
