// task: Upper triangular matrix elements setting to zero
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   A: input/output matrix, n: size of the square matrix (n x n)
// bounds: A must be a square matrix with dimensions at least 1x1
// launch: 1D grid and block, where gridDim.x = ceil(n / blockDim.x)

extern "C" __global__ void kernel_entry(float* A, int n) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (row < n) {
        for (int col = 0; col <= row; ++col) {
            // Injected WAW data race by removing atomic write protection
            A[row * n + col] = 0.0f;
        }
    }
}
