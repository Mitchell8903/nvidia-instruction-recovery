// task: Perform a block-level comparison and swap for sorting int individuals.
// injection_type: raw_data_race

#include <cuda_runtime.h>

__device__ void bubbleSortBlock(int* data, int numElements) {
    if (numElements <= 1) return;

    for (int i = 0; i < numElements - 1; ++i) {
        // Removed __syncthreads()
        if (threadIdx.x + i * blockDim.x < numElements - 1) {
            if (data[threadIdx.x + i * blockDim.x] > data[threadIdx.x + (i + 1) * blockDim.x]) {
                int temp = data[threadIdx.x + i * blockDim.x];
                data[threadIdx.x + i * blockDim.x] = data[threadIdx.x + (i + 1) * blockDim.x];
                data[threadIdx.x + (i + 1) * blockDim.x] = temp;
            }
        }
    }
}

extern "C" __global__ void kernel_entry(int* dev_data, int numElements, int block_size) {
    __shared__ int shared_data[256];

    if (threadIdx.x < numElements) {
        shared_data[threadIdx.x] = dev_data[threadIdx.x];
    }

    // Removed __syncthreads()

    bubbleSortBlock(shared_data + threadIdx.x, min(256 - threadIdx.x, numElements - threadIdx.x));

    if (threadIdx.x < numElements) {
        dev_data[threadIdx.x] = shared_data[threadIdx.x];
    }
}
