// task: Compute 8x8 IDCT of `float` blocks and extract watermark from specific coefficients.
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   input: Input data block (1D, size 64), output: Output data block (1D, size 64), watermark: Watermark data (1D, size 2)
// bounds: None
// launch: gridDim.x * blockDim.x >= 1, blockDim.x == 8

__device__ float fast_cos(float angle) {
    return __cosf(angle);
}

__device__ void idct2x2(float* input, float* output) {
    const int idx = threadIdx.x;
    float a0 = input[0] * 0.70710678118654757f; // sqrt(2)/2
    float a1 = input[2];
    float a2 = input[1];
    float a3 = input[3];

    output[idx] = fast_cos(idx * (0.25f * 3.1415926535897932f) + 0.25f * 3.1415926535897932f);
    output[idx] *= a0 + ((idx & 1) ? -a1 : a1) + ((idx < 4) ? -a2 : a2) + ((idx & 2) ? -a3 : a3);
}

extern "C" __global__ void kernel_entry(float* input, float* output, float* watermark) {
    const int idx = threadIdx.x;
    if (idx >= 64) return;

    float block[64];
    for (int i = 0; i < 8; ++i) {
        block[i * 8 + idx] = input[idx * 8 + i];
    }

    idct2x2(block, output);

    if (idx == 15 || idx == 31) {
        watermark[idx / 16] += block[idx % 8]; // OOB write here
    }
}
