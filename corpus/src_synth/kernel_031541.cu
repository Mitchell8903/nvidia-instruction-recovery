// task: Gauss-Seidel iteration step (backward sweep, CSR, double)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   A - CSR matrix, x - input vector, y - output vector
// bounds: n - number of rows (and columns) in the matrix
// launch: 1 block per row, n threads per block
extern "C" __global__ void kernel_entry(double* A_val, int* A_colIdx, int* A_rowPtr, double* x, double* y, int n)
{
    long long i = blockIdx.x * blockDim.x + threadIdx.x;

    if (i >= n) return;

    double sum = 0.0;
    for (int j = A_rowPtr[i]; j < A_rowPtr[i + 1]; ++j)
    {
        if (A_colIdx[j] == i) continue; // Skip diagonal element
        sum += A_val[j] * y[A_colIdx[j]];
    }

    double new_y = (x[i] - sum) / A_val[A_rowPtr[i]];

    __shared__ double shared_sum;
    __syncthreads();

    if (threadIdx.x == 0)
    {
        shared_sum = new_y;
    }
    // Removed the second __syncthreads()

    y[i] = shared_sum;

    __syncthreads();
}
