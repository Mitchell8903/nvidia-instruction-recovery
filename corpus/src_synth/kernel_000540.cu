// task: COO SpMV for float, explicit __stcs for output y (streaming stores)
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int* row_ptr, int* col_ind, float* val, float* x, float* y, int nrows) {
    extern __shared__ float s_x[];
    
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= nrows) return;

    s_x[threadIdx.x] = 0.0f;
    __syncthreads();

    for (int k = row_ptr[idx]; k < row_ptr[idx + 1]; ++k) {
        int j = col_ind[k];
        float v = val[k];
        atomicAdd(&s_x[j], v * x[idx]); // OOB write: j instead of j+1
    }

    __syncthreads();
    y[idx] = s_x[threadIdx.x];
}
