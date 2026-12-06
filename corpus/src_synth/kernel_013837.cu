// task: Int32 1D Moving Average filter with atomic sum reduction
// injection_type: safe

#include <cuda_runtime.h>

// args:   input: Input array of integers
// bounds: none, assumes valid access to input data
// launch: threads per block = min(256, size), blocks per grid = (size + 255) / 256

extern "C" __global__ void kernel_entry(int* input, int* output, int size, int window_size) {
    extern __shared__ int shared[];

    int tid = threadIdx.x;
    int global_id = blockIdx.x * blockDim.x + threadIdx.x;

    if (global_id < size) {
        shared[tid] = input[global_id];
    } else {
        shared[tid] = 0; // Padding for window out of bounds
    }
    __syncthreads();

    int sum = 0;
    for (int i = -window_size / 2; i <= window_size / 2; ++i) {
        if (global_id + i >= 0 && global_id + i < size) {
            sum += shared[tid + i];
        }
    }

    if (global_id < size) {
        output[global_id] = sum;
    }
}
