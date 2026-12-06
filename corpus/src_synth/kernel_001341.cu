// task: Softmax activation for RNN output layer for float32.
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* output, int numClasses) {
    long long tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= static_cast<long long>(numClasses)) return;

    float maxVal = -1.0e38f;
    for (int i = 0; i < numClasses; ++i) {
        if (output[i] > maxVal) {
            maxVal = output[i];
        }
    }

    __syncthreads();

    float sumExp = 0.0f;
    for (int i = 0; i < numClasses; ++i) {
        sumExp += exp(output[i] - maxVal);
    }

    __syncthreads();

    // Inject WAW data race by removing the atomicWrite guard
    output[tid] = exp(output[tid] - maxVal) / sumExp;
}
