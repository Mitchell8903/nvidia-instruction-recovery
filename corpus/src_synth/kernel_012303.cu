// task: Batched cardinality of int arrays, using dynamic parallelism for tree reduction.
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int* input, int* output, int* counts, int numArrays, int arraySize) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x * blockDim.x + threadIdx.x;

    __shared__ int sharedCounts[256];

    if (tid < 256) {
        sharedCounts[tid] = 0;
    }
    __syncthreads();

    for (int i = bid; i < numArrays; i += gridDim.x * blockDim.x) {
        const int* array = input + i * arraySize;
        for (int j = tid; j < arraySize; j += blockDim.x) {
            if (array[j] != 0) {
                atomicAdd(&sharedCounts[tid], 1);
            }
        }
    }

    __syncthreads();

    if (tid % 2 == 0) { // Introduce barrier divergence
        for (int s = blockDim.x / 2; s > 0; s >>= 1) {
            if (tid < s) {
                sharedCounts[tid] += sharedCounts[tid + s];
            }
            __syncthreads();
        }
    }

    __syncthreads();

    if (tid == 0) {
        output[blockIdx.x] = sharedCounts[0];
    }

    __syncthreads();

    for (int i = bid; i < numArrays; i += gridDim.x * blockDim.x) {
        counts[i] = sharedCounts[0];
    }
}
