// task: Convert COO to CSR format (float, with explicit shared memory for row counts)
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int* rowPtr, float* values, int* cols, const int nnz, const int rows) {
    __shared__ int rowCounts[256];

    int tid = threadIdx.x;
    int bid = blockIdx.x;

    // Initialize shared memory
    if (tid < 256) {
        rowCounts[tid] = 0;
    }
    __syncthreads();

    // Count non-zero elements per row in shared memory
    if (tid + bid * blockDim.x < nnz) {
        int r = cols[tid + bid * blockDim.x];
        atomicAdd(&rowCounts[r], 1);
    }

    // Prefix sum to compute rowPtr values
    for (int s = 1; s < 256; s <<= 1) {
        if (tid >= s && tid + s < 256) {  // Injected divergence
            rowCounts[tid + s] += rowCounts[tid];
        }
        __syncthreads();
    }

    // Write out the results to global memory
    if (tid == 0) {
        int offset = bid * rows;
        for (int i = 0; i < rows; ++i) {
            rowPtr[offset + i] = rowCounts[i];
        }
    }
}
