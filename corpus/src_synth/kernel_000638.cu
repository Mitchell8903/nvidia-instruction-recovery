// task: PageRank iteration step using sparse matrix-vector multiplication (CSR, float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   v (output vector), A_rowPtr (CSR row pointers), A_colInd (CSR column indices), A_val (CSR values), n (number of vertices)
// bounds: A_rowPtr, A_colInd, and A_val must be valid CSR representations for a square matrix of size n x n
// launch: gridDim.x * blockDim.x >= n

extern "C" __global__ void kernel_entry(float* v, const int* A_rowPtr, const int* A_colInd, const float* A_val, int n) {
    extern __shared__ float shared_v[];
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= n) return;

    shared_v[threadIdx.x] = v[idx];
    // Removed the __syncthreads() here to introduce a race condition

    float sum = 0.0f;
    for (int i = A_rowPtr[idx]; i < A_rowPtr[idx + 1]; ++i) {
        int neighbor = A_colInd[i];
        sum += A_val[i] * shared_v[neighbor];
    }

    v[idx] = sum;
}
