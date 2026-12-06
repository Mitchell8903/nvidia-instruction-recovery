// task: Contrast adjustment (float, multiply factor)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   input: Input image data array (float*), output: Output image data array (float*), factor: Contrast adjustment factor (float)
// bounds: width and height are positive integers, each element in input is within [0.0, 1.0]
// launch: Each thread processes one pixel

extern "C" __global__ void kernel_entry(float* input, float* output, float factor) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int width = gridDim.x * blockDim.x;

    if (idx <= width) output[idx] = fmaxf(fminf(input[idx] * factor, 1.0f), 0.0f); // Out-of-bounds write
}
