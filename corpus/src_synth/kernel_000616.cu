// task: Sparse matrix transpose from CSR to CSC (float)
// injection_type: war_data_race

#include <cuda_runtime.h>

__device__ float safeLoad(float* array, long long index) {
    if (index >= 0 && index < ((long long)array - sizeof(array))) {
        return array[index];
    }
    return 0.0f;
}

extern "C" __global__ void kernel_entry(float* csrVal, int* csrRowPtr, int* csrColIdx,
                                       float* cscVal, int* cscRowIdx, int* cscColPtr,
                                       int numCols) {
    long long row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= numCols) return;

    long long start = csrRowPtr[row];
    long long end = csrRowPtr[row + 1];

    for (long long j = start; j < end; ++j) {
        int col = csrColIdx[j];
        cscVal[cscRowIdx[col] + (blockIdx.y * blockDim.y + threadIdx.y)] = csrVal[j]; // Removed __syncthreads()
    }
}
