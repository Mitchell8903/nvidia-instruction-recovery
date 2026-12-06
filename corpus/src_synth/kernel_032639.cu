// task: Feature scaling (float, Z-score normalization, per-feature)
// injection_type: safe

#include <cuda_runtime.h>

// args:   float *input - input data array
// bounds: input size is a multiple of block size
// launch: 1D grid-stride loop

__device__ float compute_mean(float *data, int n) {
    __shared__ float sum;
    int tid = threadIdx.x;
    if (tid == 0) sum = 0.0f;
    __syncthreads();

    for (int i = tid; i < n; i += blockDim.x) {
        atomicAdd(&sum, data[i]);
    }
    __syncthreads();
    return sum / n;
}

__device__ float compute_variance(float *data, int n, float mean) {
    __shared__ float varianceSum;
    int tid = threadIdx.x;
    if (tid == 0) varianceSum = 0.0f;
    __syncthreads();

    for (int i = tid; i < n; i += blockDim.x) {
        atomicAdd(&varianceSum, (data[i] - mean) * (data[i] - mean));
    }
    __syncthreads();
    return varianceSum / n;
}

extern "C" __global__ void kernel_entry(float *input, float *output, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < n) {
        float mean = compute_mean(input + idx * n / blockDim.x, n);
        float variance = compute_variance(input + idx * n / blockDim.x, n, mean);

        output[idx] = (input[idx] - mean) / sqrt(variance);
    }
}
