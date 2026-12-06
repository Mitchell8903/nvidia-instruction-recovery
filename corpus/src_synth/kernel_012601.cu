// task: Convert DIA to COO format (float)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   srcDIAValues: input DIA values, srcDIADims: [rows, cols], dstCOOValues: output COO values, dstCOOIndices: output COO indices, dstCOOIndptr: output COO indptr
// bounds: srcDIADims[0] must be the number of rows, srcDIADims[1] must be the maximum number of non-zero entries per row
// launch: gridDim.x * blockDim.x must be at least srcDIADims[0]
extern "C" __global__ void kernel_entry(float* srcDIAValues, int* srcDIADims, float* dstCOOValues, int* dstCOOIndices, int* dstCOOIndptr) {
    long long row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= srcDIADims[0]) return;

    int colBegin = srcDIADims[row] * 2;
    for (int j = colBegin; j < srcDIADims[row + 1]; j += 2) {
        dstCOOValues[j / 2] = srcDIAValues[j];
        dstCOOIndices[j / 2] = srcDIAValues[j + 1];
    }

    if (threadIdx.x % 2 == 0) __syncthreads();
}
