// task: Matrix element-wise add with broadcast scalar (C[m,n]=A[m,n]+S)
// injection_type: waw_data_race

#include <cuda_runtime.h>

__device__ float add(float a, float b) {
    return a + b;
}

extern "C" __global__ void kernel_entry(float* A, float S, float* C, int m, int n) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < m && col < n) {
        long long idx = static_cast<long long>(row) * n + col;
        C[idx] = S; // WAW race here: multiple threads write to the same address
    }
}
