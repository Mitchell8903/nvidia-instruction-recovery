// task: Matrix-matrix multiply (C=A*B) float, using constant memory for alpha and beta
// injection_type: waw_data_race

#include <cuda_runtime.h>

#define MATRIX_WIDTH 16
#define MATRIX_HEIGHT 16

__constant__ float c_alpha;
__constant__ float c_beta;

extern "C" __global__ void kernel_entry(float* A, float* B, float* C, int width) {
    const int row = blockIdx.y * MATRIX_HEIGHT + threadIdx.y;
    const int col = blockIdx.x * MATRIX_WIDTH + threadIdx.x;

    if (row < width && col < width) {
        float acc = 0.0f;
        for (int k = 0; k < width; ++k) {
            acc += A[row * width + k] * B[k * width + col];
        }
        C[row * width + col] = c_alpha * acc + c_beta * C[row * width + col]; // WAW race here
    }
}
