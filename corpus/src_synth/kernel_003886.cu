// task: Floyd-Warshall for large graphs using out-of-core techniques (float distances)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   A: input distance matrix, n: size of the matrix
// bounds: A is a square matrix of size n x n
// launch: 1 block with at least n threads

extern "C" __global__ void kernel_entry(float* A, int n) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    
    // Initialize shared memory for sub-matrix
    __shared__ float s_A[32][32];
    s_A[threadIdx.y][threadIdx.x] = (row < n && threadIdx.y + blockIdx.x * 32 < n) ? A[row * n + threadIdx.y + blockIdx.x * 32] : 1e9f;
    __syncthreads();

    // Floyd-Warshall kernel logic
    for (int k = 0; k < n / 32; ++k) {
        float a_kj = s_A[threadIdx.y][threadIdx.x];
        if (row < n && threadIdx.y + blockIdx.x * 32 < n) {
            A[row * n + threadIdx.y + blockIdx.x * 32] = min(A[row * n + threadIdx.y + blockIdx.x * 32], a_kj + s_A[threadIdx.y][k]);
        }
    }

    __syncthreads();
}
