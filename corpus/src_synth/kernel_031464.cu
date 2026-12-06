// task: Perform a block-wise bitonic sort on indices (int, shared memory)
// injection_type: oob_read

#include <cuda_runtime.h>

__device__ __forceinline__ void bitonicCompare(int* data, int i, int j) {
    if ((i & 1) == 0) {
        if (data[i] > data[j]) {
            int temp = data[i];
            data[i] = data[j];
            data[j] = temp;
        }
    } else {
        if (data[i] < data[j]) {
            int temp = data[i];
            data[i] = data[j];
            data[j] = temp;
        }
    }
}

extern "C" __global__ void kernel_entry(int* data, int n) {
    extern __shared__ int sharedData[];

    int tid = threadIdx.x;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    // Load data into shared memory
    sharedData[tid] = data[idx];
    __syncthreads();

    // Bitonic sort within the block
    for (int s = 1; s < blockDim.x; s *= 2) {
        bitonicCompare(sharedData, tid ^ s, tid);
        __syncthreads();
    }

    // Write back to global memory
    data[idx] = sharedData[tid];
    data[idx + 1] = sharedData[tid];  // Out-of-bounds read here
}
