// task: Linear search `float` array for first occurrence using shared memory cache for block-local segment
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   data (input float array), size (int, number of elements), target (float, value to search)
// bounds: size > 0, data pointer valid for [0, size-1]
// launch: grid-stride loop, shared memory block-local segment

__device__ int linear_search_block(float* data, int size, float target) {
    extern __shared__ float sdata[];

    int tid = threadIdx.x;
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    // Initialize shared memory
    if (i < size) {
        sdata[tid] = data[i];
    } else {
        sdata[tid] = 0.0f; // Padding value
    }
    __syncthreads();

    // Linear search within block-local segment
    int result = -1;
    for (int j = tid; j < blockDim.x && i + j <= size; j++) { // Change the index here
        if (sdata[j] == target) {
            result = i + j;
            break;
        }
    }

    return result;
}

extern "C" __global__ void kernel_entry(float* data, int size, float target, int* result) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < size) {
        int local_result = linear_search_block(data + idx, min(blockDim.x, size - idx), target);
        if (local_result != -1) {
            atomicMin(result, local_result); // Use atomicMin to find the global minimum index
        }
    }
}
