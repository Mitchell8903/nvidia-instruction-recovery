// task: K-Means: Compute total sum of squares (TSS) for float data
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    float* data,   // [input] Pointer to the data array
    int n,         // [input] Number of data points
    int d          // [input] Dimensionality of each data point
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= n) return;

    float sum_of_squares = 0.0f;
    for (int j = 0; j < d; ++j) {
        float diff = data[idx * d + j];
        sum_of_squares += diff * diff;
    }

    __shared__ float shared_sum[256];
    int tid = threadIdx.x;
    shared_sum[tid] = sum_of_squares;

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            shared_sum[tid] += shared_sum[tid + s];
        }
    }

    __syncthreads(); // Missing barrier here

    if (tid == 0) {
        atomicAdd(data + n, shared_sum[0]);
    }
}
