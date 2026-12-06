// task: ELL SpMV for float, using explicit __stcg for output (coherent global store)
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    const float* ell_values, const int* ell_indices, const float* x,
    float* y, int nrows, int ncols, int nnz_per_row)
{
    __shared__ float shared_vals[256];

    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= nrows) return;

    float sum = 0.0f;
    for (int j = 0; j <= nnz_per_row; ++j) { // Change < to <=
        int idx = row * nnz_per_row + j;
        if (ell_indices[idx] >= ncols) break;
        shared_vals[threadIdx.x] = ell_values[idx];
        __syncthreads();
        sum += shared_vals[threadIdx.x] * x[ell_indices[idx]];
        __syncthreads();
    }

    atomicAdd(&y[row], sum);
}
