// task: PageRank iteration for double-precision (double ranks)
// injection_type: safe

#include <cuda_runtime.h>

#define EPSILON 1e-6

__device__ void updateRanks(double* __restrict__ oldRanks, double* __restrict__ newRanks, const double* __restrict__ adjacencyMatrix, long long n) {
    for (long long i = blockIdx.x * blockDim.x; i < n; i += blockDim.x * gridDim.x) {
        newRanks[i] = 0.15;
        for (long long j = 0; j < n; j++) {
            if (adjacencyMatrix[j * n + i] != 0) {
                newRanks[i] += 0.85 * oldRanks[j];
            }
        }
    }
}

extern "C" __global__ void kernel_entry(double* __restrict__ oldRanks, double* __restrict__ newRanks, const double* __restrict__ adjacencyMatrix, long long n) {
    updateRanks(oldRanks, newRanks, adjacencyMatrix, n);
}
