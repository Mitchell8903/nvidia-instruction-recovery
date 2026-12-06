// task: COO SpMV for float, sort non-zeros by row-major and then by thread-block ID for coalescing
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int* rowPtr, int* colIdx, float* values, float* x, float* y, int numElements) {
    const int tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid >= numElements) return;

    const int row = rowPtr[tid];
    const int nextRow = rowPtr[tid + 1];

    for (int i = row; i < nextRow; ++i) {
        atomicAdd(&y[colIdx[i]], values[i] * x[tid]);
    }
}
