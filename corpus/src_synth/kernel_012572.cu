// task: Sparse matrix-vector multiply (CSR, float, y=A*x, using `__prof_trigger` for profiling)
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int* row_ptr, int* col_idx, float* vals, float* x, float* y, int rows, int cols) {
    __prof_trigger(0);
    
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= rows) return;

    float sum = 0.0f;
    for (int i = row_ptr[idx]; i <= row_ptr[idx + 1]; ++i) { // Out-of-bounds read here
        int col = col_idx[i];
        if (col >= cols) continue;
        sum += vals[i] * x[col];
    }
    
    y[idx] = sum;
}
