// task: Grouped variance for float column (two-pass algorithm for sum and sum-of-squares).
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* values, float* sums, float* squares, int num_elements) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= num_elements - 1) return; // Change to index >= num_elements

    __shared__ float shared_sum[256];
    __shared__ float shared_square[256];

    shared_sum[threadIdx.x] = values[index]; // Shift read index by +1
    shared_square[threadIdx.x] = values[index] * values[index]; // Shift read index by +1
    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            shared_sum[threadIdx.x] += shared_sum[threadIdx.x + s];
            shared_square[threadIdx.x] += shared_square[threadIdx.x + s];
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        sums[blockIdx.x] = shared_sum[0];
        squares[blockIdx.x] = shared_square[0];
    }
}
