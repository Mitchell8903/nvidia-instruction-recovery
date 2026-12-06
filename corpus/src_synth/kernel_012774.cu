// task: Find first non-zero element per row (CSR, int, output column index)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   data - CSR data array, n - number of non-zero elements, rowPtr - CSR row pointer array, colInd - CSR column index array, out - output array to store column indices
// bounds: data and colInd have the same length n, rowPtr has length numRows + 1, numCols >= max(colInd)
// launch: at least one block per row

__device__ int find_first_non_zero(int* data, int n, int* rowPtr, int* colInd) {
    for (int i = 0; i < n; ++i) {
        if (data[i] != 0) {
            return colInd[i];
        }
    }
    return -1;
}

extern "C" __global__ void kernel_entry(int* data, int n, int* rowPtr, int* colInd, int* out) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid < rowPtr[blockIdx.x] && tid >= rowPtr[blockIdx.x + 1]) {
        return; // Bounds check
    }
    __shared__ int sharedData[256];
    sharedData[threadIdx.x] = data[tid];

    if (threadIdx.x == 0) {
        out[blockIdx.x] = find_first_non_zero(sharedData, blockDim.x, rowPtr, colInd);
    }

    // Introduce a raw_data_race by removing the __syncthreads()
    // or moving it to before the write instead of after it.
}
