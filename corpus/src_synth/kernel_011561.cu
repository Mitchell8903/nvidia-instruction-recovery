// task: Batched column-wise max reduction of 2D int matrices
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   d_input - input matrix (2D), d_output - output vector, nRows - number of rows, nCols - number of columns
// bounds: nRows > 0, nCols > 0
// launch: gridDim.x * blockDim.x >= nCols, gridDim.y * blockDim.y == nRows

__device__ int max_reduction(int a, int b) {
    return a > b ? a : b;
}

extern "C" __global__ void kernel_entry(const int* d_input, int* d_output, int nRows, int nCols) {
    const int row = blockIdx.y * blockDim.y + threadIdx.y;
    const int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < nRows && col < nCols) {
        int local_max = d_input[row * nCols + col];
        for (int i = 1; i <= nCols; ++i) { // Change from < to <=
            if ((long long)row * nCols + col + i >= nCols * nRows) break;
            local_max = max_reduction(local_max, d_input[row * nCols + col + i]); // Shift read index by +1
        }
        __shared__ int shared_max[256];
        const int tid = threadIdx.x;
        shared_max[tid] = local_max;
        __syncthreads();
        for (int s = blockDim.x / 2; s > 0; s >>= 1) {
            if (tid < s) {
                shared_max[tid] = max_reduction(shared_max[tid], shared_max[tid + s]);
            }
            __syncthreads();
        }
        if (tid == 0) {
            d_output[row] = shared_max[0];
        }
    }
}
