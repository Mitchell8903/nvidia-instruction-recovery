// task: Perform alternating-edges crossover for permutation problems.
// injection_type: oob_read

#include <cuda_runtime.h>

__device__ int index(long long i, long long j, long long n) {
    return i * n + j;
}

extern "C" __global__ void kernel_entry(char* perm1, char* perm2, char* result, long long n, long long startIdx) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        long long i = startIdx + 2 * idx;
        long long j = i + 1;
        // Out-of-bounds read: change i < n && j < n to i <= n && j <= n
        if (i <= n && j <= n) {
            result[index(idx, 0, n)] = perm1[i];
            result[index(idx, 1, n)] = perm2[j];
        }
    }
}
