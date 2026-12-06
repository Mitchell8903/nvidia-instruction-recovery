// task: Apply logarithmic transform (C[i]=log(1+A[i])) to float image
// injection_type: safe

#include <cuda_runtime.h>

// args:   A - input image data, C - output image data
// bounds: A and C must be of same dimensions, both are at least 1x1
// launch: grid-stride loop with 2D blocks

extern "C" __global__ void kernel_entry(float* A, float* C, int width, int height) {
    const long long row = blockIdx.y * blockDim.y + threadIdx.y;
    const long long col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < height && col < width) {
        const long long idx = row * width + col;
        C[idx] = log(1.0f + A[idx]);
    }
}
