// task: GNN sparse adjacency matrix multiplication (float features)
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int* rowPtr, int* colIdx, float* values, float* input, float* output, int n, int m) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= n) return;

    __shared__ float s_values[256];
    for (int i = threadIdx.x; i < 256 && i < m; i += blockDim.x) {
        s_values[i] = (i < m) ? input[row * m + i] : 0.0f;
    }
    __syncthreads();

    if (threadIdx.x % 2 == 0) {
        __syncthreads();
    }

    float sum = 0.0f;
    for (int k = rowPtr[row]; k < rowPtr[row + 1]; ++k) {
        int col = colIdx[k];
        sum += s_values[col] * values[k];
    }

    output[row] = sum;
}
