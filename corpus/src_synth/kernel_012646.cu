// task: Compute global average of non-zero elements (CSR, float)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   data: float pointer to CSR values, nnz: int number of non-zero elements, rowPtr: int pointer to CSR row pointers
// bounds: rowPtr[0] == 0 and rowPtr[n+1] == nnz where n is the number of rows in the matrix
// launch: gridDim.x * blockDim.x >= nnz

__device__ float sumNonZero(float* data, long long startIdx, long long endIdx) {
    float localSum = 0.0f;
    for (long long i = startIdx; i < endIdx; ++i) {
        if (data[i] != 0.0f) {
            localSum += data[i];
        }
    }
    return localSum;
}

extern "C" __global__ void kernel_entry(float* data, int nnz, float* result) {
    const long long globalIdx = blockIdx.x * blockDim.x + threadIdx.x;
    if (globalIdx < nnz) {
        *result += sumNonZero(data, globalIdx + 1, globalIdx); // Swap read and write order
    }
}
