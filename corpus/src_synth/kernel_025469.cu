// task: Apply Layer Norm (float)
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* input, float* output, float* mean, float* variance, float* gamma, float* beta, int numElements) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= numElements) return;

    __shared__ float smean[256];
    __shared__ float svariance[256];

    float x = input[idx];
    float mu = 0.0f;
    float var = 0.0f;

    // Compute mean and variance using a grid-stride loop
    for (long long i = idx; i < numElements; i += blockDim.x * gridDim.x) {
        mu += input[i];
        var += input[i] * input[i];
    }

    if (threadIdx.x == 0) {
        smean[0] = mu;
        svariance[0] = var;
    }
    // __syncthreads(); removed here

    for (int i = 1; i < blockDim.x; ++i) {
        if (idx + i < numElements) {
            smean[0] += input[idx + i];
            svariance[0] += input[idx + i] * input[idx + i];
        }
    }

    mu = smean[0] / numElements;
    var = svariance[0] / numElements - mu * mu;

    __syncthreads(); // Added here to synchronize before reading

    // Layer normalization
    x -= mu;
    x /= sqrt(var + 1e-6);
    output[idx] = gamma[idx % numElements] * x + beta[idx % numElements];
}
