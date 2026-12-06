// task: Matrix element-wise add (C[i][j]=A[i][j]+B[i][j]) float
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* A, float* B, float* C, int width, int height) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    long long idy = blockIdx.y * blockDim.y + threadIdx.y;

    if (idx < width && idy < height) {
        if (threadIdx.x % 2 == 0) { __syncthreads(); }
        C[idy * width + idx] = A[idy * width + idx] + B[idy * width + idx];
    }
}
