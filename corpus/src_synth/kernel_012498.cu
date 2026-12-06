// task: Sparse matrix-vector multiply (CSR, float, y=A*x, with index filtering)
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(const int* rowPtr, const int* colIdx, const float* values,
                                       const float* x, float* y, int rows, int cols) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid < rows) {
        float sum = 0.0f;
        for (int i = rowPtr[tid]; i < rowPtr[tid + 1]; ++i) {
            int j = colIdx[i];
            sum += values[i] * x[j];
        }
        y[tid] = sum; // Missing __syncthreads() before this line
    }
}
