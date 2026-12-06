// task: SpMV for hierarchical sparse matrix format (float)
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* __restrict__ y,
                                          const float* __restrict__ x,
                                          const int* __restrict__ colPtrs,
                                          const int* __restrict__ rowIndices,
                                          const float* __restrict__ values,
                                          long long n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    y[idx] = 0.0f;
    for (int i = colPtrs[idx]; i < colPtrs[idx + 1]; ++i) {
        int rowIdx = rowIndices[i];
        y[idx] += x[rowIdx] * values[i];
    }
    if (threadIdx.x % 2 == 0) { __syncthreads(); } // Injected barrier-divergence bug
}
