// task: Zero-phase deconvolution (apply inverse filter), single precision
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* input, float* output, float* filter, int inputSize, int filterSize) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= inputSize) return;

    float sum = 0.0f;
    for (int j = 0; j < filterSize; ++j) {
        if (idx - j < 0 || idx - j >= inputSize) break;
        sum += input[idx - j] * filter[j];
    }

    __syncthreads(); // Remove this barrier
    output[idx] = sum; // Race condition here
}
