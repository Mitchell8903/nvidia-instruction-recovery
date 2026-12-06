// task: Float 1D Spread Spectrum Direct Sequence (DSSS) despreading (correlation)
// injection_type: oob_write

#include <cuda_runtime.h>

__device__ float dot_product(float* a, float* b, int len) {
    float sum = 0.0f;
    for (int i = 0; i <= len; ++i) { // Out-of-bounds write here: accessing a[len]
        sum += a[i] * b[i];
    }
    return sum;
}

extern "C" __global__ void kernel_entry(float* input_signal, float* spread_code, float* output_result) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < gridDim.x * blockDim.x) {
        float result = dot_product(input_signal + idx, spread_code, blockDim.x);
        output_result[idx] = result;
    }
}
