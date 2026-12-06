// task: Search `int` array for elements that fall into 10 distinct bins, count per bin
// injection_type: oob_write

#include <cuda_runtime.h>

__device__ __forceinline__ int findBin(int value) {
    return (value >= -50 && value <= 49) ? (value + 50) / 10 : -1; // Adjust bin boundaries as needed
}

extern "C" __global__ void kernel_entry(const int* inputArray, int nElements, int* outputBins) {
    extern __shared__ int sharedBinCounts[];

    int threadId = threadIdx.x;
    int binIndex = findBin(inputArray[threadIdx.x]);

    if (binIndex >= 0 && binIndex <= 10) { // Modified to introduce out-of-bounds write
        atomicAdd(&sharedBinCounts[binIndex], 1);
    }

    __syncthreads();

    if (threadId == 0) {
        for (int i = 0; i < 10; ++i) {
            outputBins[i] += sharedBinCounts[i];
        }
    }
}
