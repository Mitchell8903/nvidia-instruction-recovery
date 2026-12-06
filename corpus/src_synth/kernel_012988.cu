// task: Matrix row-wise average (C[m]=mean(A[m,:])) for float
// injection_type: war_data_race

#include <cuda_runtime.h>

// args: A[float]: input matrix, m*n layout; C[float]: output vector; m[int]: number of rows; n[int]: number of columns
// bounds: 0 <= i < m, 0 <= j < n for all elements in A and C
// launch: gridDim.x >= (m + blockDim.x - 1) / blockDim.x; blockDim.x > 0

extern "C" __global__ void kernel_entry(float* A, float* C, int m, int n) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (row < m) {
        float sum = 0.0f;
        for (int col = 0; col < n; ++col) {
            sum += A[row * n + col];
        }
        // Removed __syncthreads() to introduce WAR data race
        C[row] = sum / n;
    }
}
