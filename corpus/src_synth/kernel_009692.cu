// task: Perform stream compaction on a boolean array indicating valid peaks (int, `__popc` for counting)
// injection_type: oob_read

#include <cuda_runtime.h>

__device__ int count_valid_peaks(const char* validPeaks, long long numElements) {
    __shared__ char sharedValid[256];
    int tid = threadIdx.x;
    int i = blockIdx.x * blockDim.x + threadIdx.x; // Removed bounds check
    int localCount = 0;

    if (i < numElements) {
        sharedValid[tid] = validPeaks[i];
        __syncthreads();
        if (tid < blockDim.x / 2) {
            localCount += sharedValid[2 * tid] & sharedValid[2 * tid + 1];
        }
        __syncthreads();
    }

    for (int s = blockDim.x / 4; s > 0; s >>= 1) {
        if (tid < s) {
            localCount += __shfl_down_sync(0xffffffff, localCount, s);
        }
        __syncthreads();
    }

    return localCount;
}

extern "C" __global__ void kernel_entry(const char* validPeaks, int* output, long long numElements) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < numElements) {
        __shared__ int sharedCounts[256];
        sharedCounts[threadIdx.x] = count_valid_peaks(validPeaks, numElements); // Removed bounds check
        __syncthreads();

        if (threadIdx.x == 0) {
            atomicAdd(output, sharedCounts[0]);
        }
    }
}
