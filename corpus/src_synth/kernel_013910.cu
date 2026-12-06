// task: Half 1D Direct Convolution
// injection_type: safe

#include <cuda_runtime.h>

#define MIN(a, b) ((a) < (b) ? (a) : (b))

__device__ float dotProduct(float* a, float* b, int size) {
    float sum = 0.0f;
    for (int i = 0; i < size; ++i) {
        sum += a[i] * b[i];
    }
    return sum;
}

extern "C" __global__ void kernel_entry(float* input, float* filter, float* output, int inputSize, int filterSize, int stride) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < inputSize - filterSize + 1) {
        float sum = dotProduct(input + idx, filter, filterSize);
        output[idx] = sum;
    }
}
