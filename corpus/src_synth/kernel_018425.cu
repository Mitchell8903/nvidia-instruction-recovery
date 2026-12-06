// task: Batched Softmax across features (float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* input, float* output, int batchSize, int featureSize) {
    int batchIndex = blockIdx.x;
    int featureIndex = blockIdx.y * blockDim.x + threadIdx.x;

    if (batchIndex >= batchSize || featureIndex >= featureSize) return;

    const int inputOffset = batchIndex * featureSize + featureIndex;
    float maxVal = -__FLT_MAX__;
    for (int i = 0; i < featureSize; ++i) {
        maxVal = fmaxf(maxVal, input[inputOffset + i]);
    }

    float sumExp = 0.0f;
    for (int i = 0; i < featureSize; ++i) {
        int index = inputOffset + i;
        output[index] = expf(input[index] - maxVal); // Removed atomicExch
        sumExp += output[index];
    }

    __syncthreads();

    float reciprocalSumExp = 1.0f / sumExp;
    for (int i = 0; i < featureSize; ++i) {
        int index = inputOffset + i;
        output[index] *= reciprocalSumExp; // Removed atomicExch
    }
}
