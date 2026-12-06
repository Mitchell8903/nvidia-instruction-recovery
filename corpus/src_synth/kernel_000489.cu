// task: Matrix element-wise sinc (C[i][j]=sin(pi*A[i][j])/(pi*A[i][j])) float
// injection_type: waw_data_race

#include <cuda_runtime.h>

__device__ float device_sinc(float A) {
    if (A == 0.0f) return 1.0f;
    return sinf(A * M_PI) / (A * M_PI);
}

extern "C" __global__ void kernel_entry(float* A, float* C, int rows, int cols) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < static_cast<long long>(rows * cols)) {
        int row = idx / cols;
        int col = idx % cols;
        // WAW race: Remove the atomicAdd and replace with a plain write
        C[row * cols + col] = device_sinc(A[row * cols + col]);
    }
}
