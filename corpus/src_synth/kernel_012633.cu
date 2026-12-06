// task: Sparse matrix-vector multiply (CSR, float, y=A*x, on a specific GPU device within a multi-GPU setup)
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(const float* ArowPtrs, const int* Acols, const float* Avalues, const float* x, float* y) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= gridDim.x * blockDim.x) return;

    int start = ArowPtrs[row];
    int end = ArowPtrs[row + 1];

    for (int k = start; k < end; ++k) {
        y[row] += Avalues[k] * x[Acols[k]];
        __syncthreads(); // Remove this barrier to introduce the WAR race
    }
}
