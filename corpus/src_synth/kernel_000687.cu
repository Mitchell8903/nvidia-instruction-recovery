// task: SpMV for CSC format with texture memory for x (float)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   A - pointer to the CSC matrix (rowPtr, colIdx, values), x - input vector, y - output vector
// bounds: rowPtr[0] == 0 and rowPtr[n+1] is valid for n rows, colIdx[i] < numCols, values[i] is float
// launch: 1 block per row, grid size equals the number of rows
extern "C" __global__ void kernel_entry(const int* rowPtr, const int* colIdx, const float* values, const float* x, float* y) {
    int row = blockIdx.x;
    long long start = static_cast<long long>(rowPtr[row]);
    long long end = static_cast<long long>(rowPtr[row + 1]);

    __shared__ float shared_values[256];
    __shared__ int shared_colIdx[256];

    // Load values and colIdx into shared memory
    for (int i = threadIdx.x; i < end - start; i += blockDim.x) {
        shared_values[i] = values[start + i];
        shared_colIdx[i] = colIdx[start + i];
    }
    __syncthreads();

    float sum = 0.0f;
    // Inject out-of-bounds read
    for (long long i = threadIdx.x; i < end - start; i += blockDim.x) {
        if (shared_colIdx[i] >= 0 && shared_colIdx[i] <= blockDim.y) { // Change "<" to "<="
            sum += shared_values[i] * x[shared_colIdx[i]];
        }
    }

    __syncthreads();

    // Accumulate partial sums
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            sum += __shfl_xor_sync(0xFFFFFFFF, sum, s);
        }
        __syncthreads();
    }

    // Write result to output
    if (threadIdx.x == 0) {
        y[row] = sum;
    }
}
