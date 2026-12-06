// task: Global sum of int32 column over a sliding window using a fixed-size ring buffer in shared memory.
// injection_type: war_data_race

#include <cuda_runtime.h>

__device__ int sumWindow(const int* __restrict__ shared_buffer, int window_size) {
    int sum = 0;
    for (int i = 0; i < window_size; ++i) {
        sum += shared_buffer[i];
    }
    return sum;
}

extern "C" __global__ void kernel_entry(const int* d_input, int n, int window_size, int* d_output) {
    const int tid = threadIdx.x;
    extern __shared__ int s_buffer[];

    // Load data into shared memory
    int global_idx = blockIdx.x * blockDim.x + tid;
    if (global_idx < n) {
        s_buffer[tid] = d_input[global_idx];
    } else {
        s_buffer[tid] = 0; // Padding for out-of-bounds accesses
    }
    // Removed __syncthreads() here

    // Compute the sum in the window
    int window_start = tid - (window_size / 2);
    if (window_start < 0) {
        window_start = 0;
    }
    int window_end = tid + (window_size / 2);
    if (window_end >= n) {
        window_end = n - 1;
    }

    int local_sum = sumWindow(s_buffer + window_start, window_end - window_start + 1);

    // Store the result
    if (tid == 0) {
        d_output[blockIdx.x] = local_sum;
    }
}
