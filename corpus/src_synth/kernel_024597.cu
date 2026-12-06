// task: Perform cooperative group reduction for MSE calculation (double).
// injection_type: oob_read

#include <cuda_runtime.h>

__device__ double reduce_group(double val) {
    __shared__ double sdata[32];
    int tid = threadIdx.x;
    sdata[tid] = val;
    __syncthreads();

    for (int s = 16; s > 0; s >>= 1) {
        if (tid < s) {
            sdata[tid] += sdata[tid + s]; // Removed bounds guard
        }
        __syncthreads();
    }

    return sdata[0];
}

extern "C" __global__ void kernel_entry(double* input, double* output, int n) {
    int tid = threadIdx.x;
    int bid = blockIdx.x;
    int num_threads = blockDim.x;

    if (tid >= n / num_threads) {
        return;
    }

    double sum = 0.0;
    for (int i = tid; i < n; i += num_threads) {
        sum += input[i];
    }

    sum = reduce_group(sum);
    if (tid == 0) {
        output[bid] = sum / n;
    }
}
