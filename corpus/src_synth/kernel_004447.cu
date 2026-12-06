// task: Batched bitonic sort for M arrays of size 64 (int)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   A - input array of M arrays of size 64 (int)
// bounds: M >= 1, each element in A is [0, 2^31-1]
// launch: gridDim.x * blockDim.x == M, blockDim.x <= 64

extern "C" __global__ void kernel_entry(int* A) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= 64) return;

    __shared__ int sharedA[64];
    sharedA[threadIdx.x] = A[idx];

    // Bitonic sort
    for (int s = 2; s <= 128; s <<= 1) {
        const int halfS = s >> 1;
        __syncthreads();

        if (threadIdx.x < halfS) {
            const int cmpIdx = idx ^ (halfS - 1);
            if ((idx & s) == 0 && sharedA[idx] > sharedA[cmpIdx]) {
                // Injected WAW data race here
                sharedA[idx] = sharedA[cmpIdx];
                sharedA[cmpIdx] = sharedA[idx];  // This line introduces a WAW race
            }
        }

        __syncthreads();
    }

    A[idx] = sharedA[threadIdx.x];
}
