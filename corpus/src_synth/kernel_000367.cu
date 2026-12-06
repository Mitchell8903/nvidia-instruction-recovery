// task: Matrix element-wise bitwise left shift (C[i][j]=A[i][j]<<B[i][j]) int
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int* A, int* B, int* C, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        const long long idx = static_cast<long long>(y) * width + x;
        if (threadIdx.x % 2 == 0) {
            C[idx] = A[idx] << B[idx];
        }
    }

    __syncthreads();
}
