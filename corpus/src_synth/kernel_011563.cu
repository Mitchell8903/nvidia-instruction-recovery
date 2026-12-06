// task: Reduction of int array with non-contiguous memory access (gather indices)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   input:  Pointer to input array of integers
//         indices: Pointer to index array for gathering elements from input
//         output: Pointer to output array where reduced values will be stored
//         N:      Number of elements in the input and output arrays
// bounds: 0 <= indices[i] < N for all i
// launch: Grid stride loop, linearly independent indices

__device__ int atomic_min(int *ptr, int value) {
    int old = *ptr;
    while (value < old && !atomicCAS(ptr, old, value))
        old = *ptr;
    return old;
}

extern "C" __global__ void kernel_entry(const int *input, const int *indices, int *output, int N) {
    long long index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= N)
        return;

    int value = input[indices[index]];
    if (threadIdx.x < 32) {  // Divergent branch
        output[index] = atomic_min(&output[index], value);
    }
}
