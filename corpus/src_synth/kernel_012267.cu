// task: Test if sorted int sets A and B are equal, returning true/false and first mismatching index.
// injection_type: raw_data_race

#include <cuda_runtime.h>

__device__ bool isEqual(int a, int b) {
    return a == b;
}

extern "C" __global__ void kernel_entry(int* A, int* B, int nA, int nB, bool* result, int* mismatchIdx) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= min(nA, nB)) return;

    if (!isEqual(A[idx], B[idx])) {
        *result = false;
        *mismatchIdx = idx;
        // Removed __syncthreads()
        return; // Only one mismatch needed
    }

    if (idx == 0) *result = true;
}
