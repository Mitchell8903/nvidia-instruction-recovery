// task: Initialize pBest positions (double) by copying current positions using coalesced writes.
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(double* pBest, double* positions, int count) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= count) {  // Introduce out-of-bounds write by changing '<' to '<='
        pBest[idx] = positions[idx];
    }
}
