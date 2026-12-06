// task: SpMV for weighted adjacency matrix, float, CSR, one-row-per-thread with shared memory vector x
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   adjRowPtr: pointer to row start indices of the adjacency matrix (int*)
//         adjColIdx: pointer to column indices of the adjacency matrix (int*)
//         adjData:   pointer to weights of the adjacency matrix (float*)
//         x:       pointer to input vector x (float*)
//         y:       pointer to output vector y (float*)
// bounds: gridDim.x * blockDim.x rows in A
// launch: num threads = number of rows in A

extern "C" __global__ void kernel_entry(const int* adjRowPtr, const int* adjColIdx, const float* adjData, const float* x, float* y) {
    extern __shared__ float sharedX[];

    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= gridDim.x * blockDim.x) return;

    float sum = 0.0f;

    int rowStart = adjRowPtr[idx];
    int rowEnd = adjRowPtr[idx + 1];

    for (int i = rowStart; i < rowEnd; ++i) {
        int colIdx = adjColIdx[i];
        sharedX[threadIdx.x] = x[colIdx];
        __syncthreads();
        if (threadIdx.x % 2 == 0) { __syncthreads(); } // Divergent barrier
        sum += adjData[i] * sharedX[threadIdx.x];
        __syncthreads();
    }

    y[idx] = sum;
}
