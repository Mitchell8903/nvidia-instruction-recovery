// task: Compute rolling standard deviation (double, sliding window, block reduction).
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   data: input array of doubles, window_size: size of the sliding window, output: output array for the result
// bounds: data must be at least (blockDim.x * gridDim.x) + window_size elements long
// launch: gridDim.x * blockDim.x >= window_size

extern "C" __global__ void kernel_entry(double* data, int window_size, double* output) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int global_id = bid * blockDim.x + tid;

    // Shared memory for the sliding window
    __shared__ double shared_data[256];
    int shared_idx = tid % 256;

    // Load data into shared memory with bounds checking
    if (global_id < window_size) {
        shared_data[shared_idx] = data[global_id];
    } else {
        shared_data[shared_idx] = 0.0;
    }
    __syncthreads();

    double sum = 0.0, sum_sq = 0.0;

    // Calculate the rolling sum and sum of squares
    for (int i = tid; i < window_size; i += blockDim.x) {
        sum += shared_data[(shared_idx + i) % 256];
        sum_sq += shared_data[(shared_idx + i) % 256] * shared_data[(shared_idx + i) % 256];
    }
    __syncthreads();

    // Block reduction to calculate the sum and sum of squares
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            sum += shared_data[(shared_idx + tid + s) % 256];
            sum_sq += shared_data[(shared_idx + tid + s) % 256] * shared_data[(shared_idx + tid + s) % 256];
        }
        __syncthreads();
    }

    // Calculate the standard deviation
    double mean = sum / window_size;
    double var = (sum_sq - (sum * sum) / window_size) / (window_size - 1);
    double stddev = sqrt(var);

    // Write the result to output array
    if (tid == 0) {
        output[bid] = stddev; // oob write: access to output[bid + 1]
    }
}
