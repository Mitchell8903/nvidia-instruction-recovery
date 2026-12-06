// task: General: Batch normalize float feature vectors
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* input, float* output, float* mean, float* var, int numFeatures, int batchSize) {
    const int feature = blockIdx.x * blockDim.x + threadIdx.x;
    if (feature >= numFeatures) return;

    float sum = 0.0f;
    for (int i = 0; i <= batchSize; ++i) { // Change < to <=
        sum += input[i * numFeatures + feature]; // No change here
    }
    mean[feature] = sum / batchSize;

    sum = 0.0f;
    for (int i = 0; i < batchSize; ++i) {
        float x = input[i * numFeatures + feature] - mean[feature];
        sum += x * x;
    }
    var[feature] = sum / batchSize;

    __syncthreads();

    for (int i = 0; i < batchSize; ++i) {
        float x = input[i * numFeatures + feature] - mean[feature];
        output[i * numFeatures + feature] = x / sqrt(var[feature] + 1e-5f);
    }
}
