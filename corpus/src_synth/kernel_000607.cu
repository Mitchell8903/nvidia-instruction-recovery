// task: COO SpMM for float (C=A*B), A sparse, B dense, C dense, output C using atomic additions
// injection_type: raw_data_race

#include <cuda_runtime.h>

__device__ __forceinline__ void safe_add(float* dest, float value) {
    unsigned int tid = threadIdx.x + blockIdx.x * blockDim.x;
    while (tid < 1024) { // Assuming max threads per block is 1024
        if (__syncthreads_or(dest[tid] != __float_as_int(0.0f))) {
            atomicAdd(&dest[tid], value);
        }
        tid += blockDim.x * gridDim.x;
    }
}

extern "C" __global__ void kernel_entry(int* rowPtrA, int* colIdxA, float* valA, float* B, float* C, int rowsA, int colsA) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < rowsA && col < colsA) {
        float sum = 0.0f;
        for (int k = rowPtrA[row]; k < rowPtrA[row + 1]; ++k) {
            sum += valA[k] * B[colIdxA[k] * colsA + col];
        }
        safe_add(&C[row * colsA + col], sum); // Removed __syncthreads() here
    }
}
