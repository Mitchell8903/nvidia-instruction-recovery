// task: Batched Bitonic sort for 128 arrays of 32 floats (shared memory per block)
// injection_type: divergent_thread

#include <cuda_runtime.h>

#define ARRAY_SIZE 32
#define BLOCK_SIZE 128

__device__ void bitonicSort(float* data, int idx) {
    for (int s = 1; s <= ARRAY_SIZE; s <<= 1) {
        int i = idx ^ s;
        if ((i > idx) && (data[idx] < data[i])) {
            float t = data[idx];
            data[idx] = data[i];
            data[i] = t;
        }
    }
}

__device__ void bitonicMerge(float* data, int idx, int stride) {
    if (idx & stride) return;

    float t = data[idx ^ stride];
    if (data[idx] < t) {
        data[idx] = t;
    }
}

extern "C" __global__ void kernel_entry(float* data, char* offsets, int num_arrays, int array_size) {
    __shared__ float sharedData[BLOCK_SIZE];

    long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    // Load data into shared memory
    if (idx < num_arrays * array_size) {
        sharedData[threadIdx.x] = data[offsets[idx / array_size] + idx % array_size];
    }
    __syncthreads();

    int stride = 1;
    while (stride <= ARRAY_SIZE) {
        bitonicMerge(sharedData, threadIdx.x, stride);
        __syncthreads();
        stride <<= 1;
        if (threadIdx.x < stride / 2) {
            bitonicSort(sharedData, threadIdx.x);
        }
        __syncthreads();
    }

    // Write data back to global memory
    if (idx < num_arrays * array_size) {
        data[offsets[idx / array_size] + idx % array_size] = sharedData[threadIdx.x];
    }
}
