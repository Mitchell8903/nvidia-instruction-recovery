// task: Sparse matrix-vector multiply using texture fetched vector (float, y=A*x)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   A - sparse matrix in COO format with indices as shorts and values as floats
// bounds: A has at least nnz elements, x is of length m, y is of length n
// launch: gridDim.x = (n + blockDim.x - 1) / blockDim.x

extern "C" __global__ void kernel_entry(
    const short* A_i, const short* A_j, const float* A_v, const float* x, float* y,
    int m, int n, int nnz)
{
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= n) return;

    float sum = 0.0f;
    for (int i = 0; i < nnz; ++i)
    {
        short index_i = A_i[i];
        short index_j = A_j[i];
        float value_v = A_v[i];

        if (index_j == row)
        {
            sum += value_v * x[index_i];
        }
    }

    // Remove __syncthreads() here to create a RAW race
    // __syncthreads();

    y[row] = sum;
}
