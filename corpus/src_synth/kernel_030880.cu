// task: LPC synthesis filter application (float)
// injection_type: oob_write

#include <cuda_runtime.h>

#define SAMPLE_SIZE 1024
#define FILTER_SIZE 32

__device__ float lpc_filter(float input, const float* coeffs) {
    float output = 0.0f;
    for (int i = 0; i < FILTER_SIZE; ++i) {
        output += coeffs[i] * input;
    }
    return output;
}

extern "C" __global__ void kernel_entry(float* input, float* output, const float* lpc_coeffs) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx <= SAMPLE_SIZE) {  // Change from idx < SAMPLE_SIZE to idx <= SAMPLE_SIZE
        output[idx] = lpc_filter(input[idx], lpc_coeffs);
    }
}
