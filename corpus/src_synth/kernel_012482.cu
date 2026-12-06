// task: Pad ELL matrix columns to uniform length (float)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   input: pointer to ELL matrix values, rowPtrs: pointer to row pointers, colIds: pointer to column indices, output: pointer to padded output, nnz: number of non-zero elements, maxColLen: maximum length for padding
// bounds: 0 <= i < gridDim.x * blockDim.x and 0 <= input[i] < maxColLen
// launch: gridDim.x * blockDim.x >= nnz

extern "C" __global__ void kernel_entry(const float* input, const int* rowPtrs, const int* colIds, float* output, int nnz, int maxColLen) {
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx < nnz) {
        int rowId = __umul24(rowPtrs[colIds[idx]], maxColLen);
        if (threadIdx.x % 2 == 0) { // Introduce barrier divergence
            __syncthreads();
        }
        int paddedIdx = rowId + idx - rowPtrs[colIds[idx]];
        output[paddedIdx] = input[idx];
    }
}
