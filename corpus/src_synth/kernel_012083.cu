// task: Cardinality of a sorted int array, processing small blocks concurrently.
// injection_type: safe

#include <cuda_runtime.h>

// args:   input: pointer to the sorted array, len: length of the array
// bounds: input is a sorted array with unique elements, len > 0
// launch: grid size and block size are arbitrary, but block size should be small enough for shared memory

__device__ int count_cardinality(int* input, int len) {
    extern __shared__ int shared_data[];
    int idx = threadIdx.x;
    if (idx < len / blockDim.x) {
        shared_data[idx] = input[idx * blockDim.x];
    } else {
        shared_data[idx] = 0; // Padding
    }
    __syncthreads();

    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (idx < stride) {
            if (shared_data[idx] != shared_data[idx + stride]) {
                shared_data[idx] = idx + stride;
            }
        }
        __syncthreads();
    }

    return shared_data[0];
}

extern "C" __global__ void kernel_entry(int* input, int* output, int len) {
    int card = count_cardinality(input, len);
    if (threadIdx.x == 0) {
        output[blockIdx.x] = card;
    }
}
