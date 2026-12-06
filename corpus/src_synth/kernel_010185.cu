// task: Compute sum of squares (double) of deviations for goodness-of-fit.
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(double* data, double* weights, double* output, int n, int m) {
    const long long index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= n) return;

    double sum_squares = 0.0;
    for (int j = 0; j < m; ++j) {
        const long long data_index = index * m + j;
        const double deviation = data[data_index] - weights[j];
        sum_squares += deviation * deviation;
    }

    __shared__ double shared_sum[256];
    int tid = threadIdx.x;
    shared_sum[tid] = sum_squares;
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            shared_sum[tid] += shared_sum[tid + s];
        }
        __syncthreads();
    }

    if (tid == 0) {
        atomicAdd(output, shared_sum[0]);
    }
}
