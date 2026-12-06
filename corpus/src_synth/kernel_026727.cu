// task: Binarize 8x8 float DCT coefficients based on a fixed threshold of 0.0 for pHash
// injection_type: oob_read

#include <cuda_runtime.h>

__device__ inline int binarize(float value) {
    return (value > 0.0f);
}

extern "C" __global__ void kernel_entry(float *input, char *output) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= 64) {  // Out-of-bounds READ introduced here
        output[idx] = binarize(input[idx]);
    }
}
