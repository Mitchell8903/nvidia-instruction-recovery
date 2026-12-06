// task: Perform a parallel merge of two sorted edge lists (float)
// injection_type: safe

#include <cuda_runtime.h>

// args:   a: first sorted edge list, b: second sorted edge list, result: output merged edge list
// bounds: a and b must be of equal length, result must have enough space for both lists
// launch: gridDim.x * blockDim.x should be at least twice the length of a/b

extern "C" __global__ void kernel_entry(float* a, float* b, float* result) {
    long long index = blockIdx.x * blockDim.x + threadIdx.x;
    long long len = (blockIdx.x == gridDim.x - 1) ? (blockDim.x * blockDim.x - index) : blockDim.x;

    for (long long i = 0; i < len / 2; ++i) {
        if (index + 2 * i < blockDim.x * blockIdx.x + blockDim.x) {
            result[index + 2 * i] = a[index + i];
        }
        if (index + 2 * i + 1 < blockDim.x * blockIdx.x + blockDim.x) {
            result[index + 2 * i + 1] = b[index + i];
        }
    }

    __syncthreads();
}
