// task: Fused SpMM and element-wise max (C = max(A*B, D)) for CSR (float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   A - float* to CSR matrix data
//         B - float* to dense vector data
//         C - float* to output result data
//         D - float* to second input tensor data
// bounds: A is a valid CSR matrix with rows, cols, and non-zero elements
//         B has size equal to the number of columns in A
//         C has size equal to the number of non-zero elements in A
//         D has size equal to the number of non-zero elements in A
// launch: grid stride loop, launch config must match CSR matrix dimensions

__device__ float maxElementWise(float a, float b) {
    return (a > b) ? a : b;
}

extern "C" __global__ void kernel_entry(float* A_data, float* B, float* C, float* D, int* rowPtr, int* colInd, int numRows, int numCols) {
    long long globalIdx = blockIdx.x * blockDim.x + threadIdx.x;

    if (globalIdx < numRows) {
        int start = rowPtr[globalIdx];
        int end = rowPtr[globalIdx + 1];

        for (int k = start; k < end; ++k) {
            int col = colInd[k];
            float valA = A_data[k];
            float valB = B[col];
            float result = maxElementWise(valA * valB, D[k]);
            C[k] = result;  // Vulnerability: non-atomic write to the same address
        }
    }
}
