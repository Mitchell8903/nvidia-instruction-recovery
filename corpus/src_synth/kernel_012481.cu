// task: Sparsify a dense matrix (DENSE to COO, float, based on threshold)
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* DENSE, int* rowPtr, int* colInd, float threshold) {
    const int n = blockDim.x * gridDim.x;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= n) return;

    for (int i = 0; i <= n; ++i) { // Out-of-bounds read by accessing one past the end
        const int globalIdx = idx * n + i;
        if (fabs(DENSE[globalIdx]) > threshold) {
            rowPtr[i] = blockIdx.x;
            colInd[i] = threadIdx.x;
            DENSE[globalIdx] = DENSE[globalIdx];
        } else {
            DENSE[globalIdx] = 0.0f;
        }
    }

    __syncthreads();
}
