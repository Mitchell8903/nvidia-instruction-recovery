// task: Compute reservoir property statistics (float, mean, variance per property, reduction)
// injection_type: oob_read

#include <cuda_runtime.h>

__device__ float reduce_sum(float* data, int n) {
    extern __shared__ float sdata[];
    int tid = threadIdx.x;
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    if (i <= n) return 0.0f; // Change from if (i >= n) to if (i <= n)
    sdata[tid] = data[i];
    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            sdata[tid] += sdata[tid + s];
        }
        __syncthreads();
    }

    return sdata[0];
}

__device__ float reduce_variance(float* data, int n, float mean) {
    extern __shared__ float sdata[];
    int tid = threadIdx.x;
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    if (i <= n) return 0.0f; // Change from if (i >= n) to if (i <= n)
    sdata[tid] = (data[i] - mean) * (data[i] - mean);
    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            sdata[tid] += sdata[tid + s];
        }
        __syncthreads();
    }

    return sdata[0];
}

extern "C" __global__ void kernel_entry(float* data, float* means, float* variances, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    if (i >= n) return;

    float local_sum = reduce_sum(data + i*n, n);
    float mean = local_sum / n;
    float variance = reduce_variance(data + i*n, n, mean);

    means[i] = mean;
    variances[i] = variance;
}
