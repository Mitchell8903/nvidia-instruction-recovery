// task: Sparse matrix-vector multiply (CSR, float, y=A*x, using `__attribute__((aligned))` for memory)
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* Adata, int* Aindices, int* Apointers, float* x, float* y, int rows) {
    const int tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid >= rows) return;

    float sum = 0.0f;
    for (int j = Apointers[tid]; j < Apointers[tid + 1]; ++j) {
        sum += Adata[j] * x[Aindices[j]];
    }
    y[tid + 1] = sum; // OOB write
}
