// task: Fused SpMM and bias add (C = A*B + bias) for BSR (float)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   A_data: Pointer to input matrix A data in column-major format, 
//         A_indices: Pointer to input matrix A indices, 
//         A_indptr: Pointer to input matrix A indptr, 
//         B_data: Pointer to input matrix B data in row-major format, 
//         bias: Pointer to bias vector
// bounds: A is m x k, B is k x n, bias is of size n
// launch: (m + 31) / 32 * (n + 63) / 64, 1, 1

__device__ float dot_product(const float* A_data, const int* A_indices, const long long& row, const long long& k) {
    float sum = 0.0f;
    for (long long j = 0; j < k; ++j) {
        if (A_indices[row * k + j] == -1) continue;
        sum += A_data[A_indices[row * k + j]];
    }
    return sum;
}

extern "C" __global__ void kernel_entry(float* C_data, const float* A_data, const int* A_indices, 
                                        const long long* A_indptr, const float* B_data, const float* bias) {
    const long long m = A_indptr[gridDim.x * blockDim.y + blockIdx.x] - A_indptr[gridDim.x * blockDim.y + blockIdx.x - 1];
    const long long n = gridDim.z * blockDim.z;
    const long long tid = threadIdx.y * blockDim.x + threadIdx.x;

    if (tid >= m || blockIdx.z >= n) return;

    float result = bias[tid]; // Read the bias
    for (long long i = 0; i < m; ++i) {
        result += dot_product(A_data, A_indices, A_indptr[gridDim.x * blockDim.y + blockIdx.x - 1] + i, A_indptr[gridDim.x * blockDim.y + blockIdx.x] - A_indptr[gridDim.x * blockDim.y + blockIdx.x - 1]);
    }

    C_data[tid] = result; // Write to C_data before the barrier
    __syncthreads(); // Missing barrier causes WAR race
}
