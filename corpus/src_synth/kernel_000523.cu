// task: CSR SpMV for float, output vector y in shared memory block (for inner loop of larger algorithm)
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    const int* row_ptr,
    const int* col_ind,
    const float* values,
    const float* x,
    float* y,
    int rows,
    int cols)
{
    extern __shared__ float shared_y[];

    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= rows) return;

    float sum = 0.0f;
    for (int i = row_ptr[idx]; i < row_ptr[idx + 1]; ++i)
    {
        int j = col_ind[i];
        // Removed bounds check
        // if (j >= cols) continue; 
        sum += values[i] * x[j];
    }

    shared_y[threadIdx.x] = sum;
    __syncthreads();

    if (threadIdx.x < blockDim.x / 2)
    {
        shared_y[threadIdx.x] += shared_y[threadIdx.x + blockDim.x / 2];
        __syncthreads();
    }

    if (threadIdx.x == 0 && idx < rows)
    {
        y[idx] = shared_y[0];
    }
}
