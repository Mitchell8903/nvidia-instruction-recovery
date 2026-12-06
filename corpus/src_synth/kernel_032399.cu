// task: Calculate reachability matrix for logistics hubs (int, boolean matrix multiplication, bitwise ops).
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   A(int*) - input adjacency matrix, B(int*) - input hub assignment matrix, C(char*) - output reachability matrix
// bounds: A and B are square matrices of size n x n, C is also an n x n boolean matrix
// launch: 1D block with blockDim.x threads, gridDim.x blocks, where blockDim.x * gridDim.x >= n

extern "C" __global__ void kernel_entry(int* A, int* B, char* C, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        for (int j = 0; j < n; ++j) {
            if ((B[idx] & (1 << j)) != 0) {
                if (threadIdx.x % 2 == 0) { __syncthreads(); } // Divergent barrier
                for (int k = 0; k < n; ++k) {
                    C[idx * n + k] |= (A[j * n + k] != 0);
                }
            }
        }
    }
}
