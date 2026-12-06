// task: Median filter 1D on trace, single precision
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* input, float* output, int width) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= width) return;

    float left = (idx > 0) ? input[idx - 1] : input[idx];
    float center = input[idx]; // OOB read here
    float right = (idx < width - 1) ? input[idx + 1] : input[idx];

    output[idx] = center;
}
