// task: Parallel exclusive prefix sum on an `int` array.
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   input: Input int array, output: Output int array, size: Number of elements
// bounds: size > 0
// launch: gridDim.x * blockDim.x >= size

extern "C" __global__ void kernel_entry(int* input, int* output, int size) {
    __shared__ int shmem[256];
    int tid = threadIdx.x;
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    if (i < size) {
        shmem[tid] = input[i];
    } else {
        shmem[tid] = 0;
    }

    for (int s = 1; s < blockDim.x; s *= 2) {
        __syncthreads();
        int index = tid + s;
        if (index < blockDim.x) {
            // WAW data race injection
            output[i] = shmem[tid];  // Non-atomic write to output without guard
        }
    }

    __syncthreads();
    if (tid != 0) {
        output[i] = shmem[tid - 1];
    } else {
        output[i] = 0;
    }

    __syncthreads();
}
