// task: Sparse matrix-vector multiply (CSR, float, y=A*x, with output written to global memory with L1 cache bypass)
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    const float* x,
    const int* row_ptr,
    const int* col_ind,
    const float* val,
    float* y,
    int n,
    int nnz) {
    
    int tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid >= n) return;

    long long sum = 0.0f;
    for (int k = row_ptr[tid]; k < row_ptr[tid + 1]; ++k) {
        int j = col_ind[k];
        float v = val[k];
        sum += static_cast<long long>(v * x[j]);
    }

    y[tid] = static_cast<float>(sum);
}
