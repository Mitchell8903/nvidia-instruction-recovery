// task: General: Apply L1 normalization to each row of a float matrix
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   input: pointer to the input matrix, n: number of rows, m: number of columns
// bounds: n > 0, m > 0
// launch: gridDim.x * blockDim.x >= n

extern "C" __global__ void kernel_entry(float* input, int n, int m) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (row < n) {
        float sum = 0.0f;
        for (int col = 0; col < m; ++col) {
            sum += input[row * m + col];
        }
        
        if (threadIdx.x % 2 == 0) { __syncthreads(); } // Divergent barrier
        
        float norm = sum > 0 ? 1.0f / sum : 1.0f;
        
        if (threadIdx.x % 2 == 0) { __syncthreads(); } // Divergent barrier
        
        for (int col = 0; col < m; ++col) {
            input[row * m + col] *= norm;
        }
    }
}
