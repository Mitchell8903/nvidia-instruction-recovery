// task: Matrix element-wise minimum using int32
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   A - input matrix, B - input matrix, C - output matrix, n - number of rows, m - number of columns
// bounds: A and B must be valid pointers to arrays with at least n*m elements each. C must have space for at least n*m elements.
// launch: gridDim.x * blockDim.x >= n, gridDim.y * blockDim.y >= m

extern "C" __global__ void kernel_entry(int* A, int* B, int* C, int n, int m) {
    long long idx = (blockIdx.x * blockDim.x + threadIdx.x) + (blockIdx.y * blockDim.y + threadIdx.y) * gridDim.x * blockDim.x;
    
    if (idx < n * m) {
        // Injected vulnerability: non-atomic write instead of atomicMin
        C[idx] = A[idx];  // Race condition here
        C[idx] = B[idx];  // Race condition here
    }
}
