// task: Banded matrix-vector multiply float
// injection_type: raw_data_race

#include <cuda_runtime.h>

__device__ float bmv_multiply(float* A, int pitch_A, float* x, int n, int bandwidth) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    if (row >= n) return 0.0f;

    float result = 0.0f;
    for (int col = max(0, row - bandwidth); col <= min(n - 1, row + bandwidth); ++col) {
        result += A[row * pitch_A / sizeof(float) + col] * x[col];
    }
    return result;
}

extern "C" __global__ void kernel_entry(char* dev_args) {
    float* A = (float*)dev_args;
    int pitch_A = *(int*)(dev_args + 4 * sizeof(int));
    float* x = (float*)(dev_args + 8 * sizeof(int));
    float* y = (float*)(dev_args + 12 * sizeof(int));
    int n = *(int*)(dev_args + 16 * sizeof(int));
    int bandwidth = *(int*)(dev_args + 20 * sizeof(int));

    int row = blockIdx.y * blockDim.y + threadIdx.y;
    if (row >= n) return;

    y[row] = bmv_multiply(A, pitch_A, x, n, bandwidth); // Removed __syncthreads()
}
