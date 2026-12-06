// task: Find minimum non-zero value in sparse matrix (CSR, float)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   A_val [float array], A_rowPtr [int array], A_colInd [int array], n [int]
// bounds: n > 0, A_rowPtr[0] = 0, A_rowPtr[n+1] = nnz (non-zero elements)
// launch: threads per block = 256, blocks per grid = ceil(nnz/256)

__device__ float findMinNonZero(float val) {
    return (val != 0.0f) ? val : __FLT_MAX__;
}

extern "C" __global__ void kernel_entry(const float* A_val, const int* A_rowPtr, const int* A_colInd, int n, float* minVal) {
    extern __shared__ float sharedMin[];

    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        sharedMin[threadIdx.x] = __FLT_MAX__;
        for (int rowIdx = A_rowPtr[idx]; rowIdx < A_rowPtr[idx + 1]; ++rowIdx) {
            sharedMin[threadIdx.x] = fminf(sharedMin[threadIdx.x], findMinNonZero(A_val[rowIdx]));
        }
    } else {
        sharedMin[threadIdx.x] = __FLT_MAX__;
    }

    // Removed the syncthreads here to introduce a WAR data race

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            sharedMin[threadIdx.x] = fminf(sharedMin[threadIdx.x], sharedMin[threadIdx.x + s]);
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        minVal[blockIdx.x] = sharedMin[0];
    }
}
