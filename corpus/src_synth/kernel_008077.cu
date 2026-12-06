// task: Threshold half image (A[i]>T ? 1.0h : 0.0h)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   A: input image, T: threshold value
// bounds: A is a 2D array with width W and height H
// launch: (H + blockDim.y - 1) / blockDim.y blocks in y-dimension; each block processes one row

extern "C" __global__ void kernel_entry(float* A, float T, int W, int H) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (y < H && x <= W) {  // Out-of-bounds write here
        A[y * W + x] = A[y * W + x] > T ? 1.0f : 0.0f;
    }
}
