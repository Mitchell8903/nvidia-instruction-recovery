// task: Compute gradients for LayerNorm variance for float32
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   input_data: input data array of size N * D
// bounds: input_data is well-formed for given N, D
// launch: grid stride loop over input data
extern "C" __global__ void kernel_entry(const float* input_data, float* output_grads, int N, int D) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * D) return;

    const int n = idx / D;
    const int d = idx % D;

    // Compute the mean
    __shared__ float shared_mean[256];
    float mean = 0.0f;
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        mean += input_data[n * D + i];
    }
    // __syncthreads(); // Removed synchronization barrier
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            mean += shared_mean[threadIdx.x + s];
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        shared_mean[blockIdx.x] = mean / D;
    }
    __syncthreads();

    // Compute the variance
    float var = 0.0f;
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        float diff = input_data[n * D + i] - shared_mean[blockIdx.x];
        var += diff * diff;
    }
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            var += shared_mean[threadIdx.x + s] * shared_mean[threadIdx.x + s];
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        shared_mean[blockIdx.x] = var / D;
    }
    __syncthreads();

    // Compute the gradient
    float grad = 0.0f;
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        float diff = input_data[n * D + i] - shared_mean[blockIdx.x];
        grad += diff * output_grads[idx];
    }
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            grad += shared_mean[threadIdx.x + s] * output_grads[idx];
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        output_grads[n * D + d] = grad / D;
    }
}
