// task: Batched cardinality of long long arrays, with atomic reduction across batches.
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   input: Pointer to array of long long values; nElements: Number of elements in each batch; nBatches: Number of batches; output: Pointer to array where results will be stored.
// bounds: input is not null; 0 <= nElements, nBatches; output is not null
// launch: gridDim.x = ceil(nBatches / blockDim.x)

extern "C" __global__ void kernel_entry(const long long* input, int nElements, int nBatches, long long* output) {
    const int batchIndex = blockIdx.x * blockDim.x + threadIdx.x;
    if (batchIndex >= nBatches) return;

    long long count = 0;
    for (int i = 0; i < nElements; ++i) {
        if (input[batchIndex * nElements + i] != 0) {
            ++count;
        }
    }

    // Atomic reduction across batches
    __shared__ long long sharedCount[32];
    int tid = threadIdx.x % warpSize;
    sharedCount[tid] = count;
    for (int s = warpSize / 2; s > 0; s >>= 1) {
        if (tid < s) {
            sharedCount[tid] += sharedCount[tid + s];
        }
        __syncthreads();
    }

    // Removed the atomicAdd guard
    output[blockIdx.x] = sharedCount[0]; // WAW data race vulnerability here
}
