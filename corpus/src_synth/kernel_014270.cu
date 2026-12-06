// task: 3D inverse Haar DWT X-slice processing (float)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   input: input data, size: size of the slice, stride: stride between slices
// bounds: size must be a power of 2
// launch: gridDim.x = (size / blockDim.x) + 1, blockDim.x <= size

extern "C" __global__ void kernel_entry(float* output, const float* input, int size, int stride) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;

    float x0 = input[idx];
    float x1 = input[idx + size / 2 + 1]; // Out-of-bounds read

    float y0 = (x0 + x1) * 0.5f;
    float y1 = (x1 - x0) * 0.5f;

    output[idx] = y0;
    output[idx + stride] = y1;
}
