// task: Spectral: Normalize rows of eigenvector matrix before K-Means (float)
// injection_type: safe

#include <cuda_runtime.h>

// args:   A[width*height]: input matrix; width: number of columns; height: number of rows
// bounds: width > 0, height > 0
// launch: grid stride loop, block size: (1, 1, 1)
extern "C" __global__ void kernel_entry(float* A, int width, int height) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= height) return;

    float sum = 0.0f;
    for (int col = 0; col < width; ++col) {
        sum += A[row * width + col];
    }

    __syncthreads();

    for (int col = 0; col < width; ++col) {
        A[row * width + col] /= sum;
    }
}
