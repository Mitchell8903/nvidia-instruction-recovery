// task: Compute standard deviation of sequence lengths for a batch of reads (float, global reduction)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   data - input sequence lengths (float array), n - number of elements in data
// bounds: data must be non-empty, n > 0
// launch: grid-stride loop, dynamic parallelism not used

__device__ float computeSum(float* data, int n) {
    __shared__ float shared[256];
    int tid = threadIdx.x;
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    float sum = 0.0f;
    if (i <= n) { // Change here: remove bounds check
        sum = data[i];
    }
    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            shared[tid] += shared[tid + s];
        }
        __syncthreads();
    }

    return tid == 0 ? shared[0] : 0.0f;
}

__device__ float computeMean(float sum, int n) {
    return sum / static_cast<float>(n);
}

__device__ float computeVariance(float* data, float mean, int n) {
    __shared__ float shared[256];
    int tid = threadIdx.x;
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    float diff = 0.0f;
    if (i < n) {
        diff = data[i] - mean;
    }
    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            shared[tid] += shared[tid + s];
        }
        __syncthreads();
    }

    return tid == 0 ? shared[0] : 0.0f;
}

extern "C" __global__ void kernel_entry(float* data, float* result, int n) {
    float sum = computeSum(data, n);
    float mean = computeMean(sum, n);
    float variance = computeVariance(data, mean, n);

    if (threadIdx.x == 0) {
        *result = sqrtf(variance / static_cast<float>(n - 1));
    }
}
